#include "allspark_ops.h"

#include <algorithm>

// pool

/**
 * @brief Borrows a suitably aligned block from the temporary pool.
 *
 * Searches for the smallest unused block satisfying capacity and alignment. If
 * none is suitable, allocates enough bytes to align the returned device
 * pointer. On an out-of-memory error, waits for the stream, releases cached
 * blocks while preserving outstanding borrows and retries once.
 *
 * @param size Minimum usable bytes; must be nonzero.
 * @param alignment The required power-of-two address alignment.
 * @param ctx The owning backend context, used to wait before an allocation
 * retry.
 * @return The borrowed block, or nullptr on a reported allocation failure.
 */
ggml_allspark_allocation * ggml_allspark_pool::alloc(size_t size, size_t alignment, ggml_backend_allspark_context & ctx) {
    GGML_ASSERT(&ctx.pool == this && ctx.device == device && ctx.stream == stream);
    GGML_ASSERT(alignment && (alignment & (alignment - 1)) == 0);
    if (!size || size > SIZE_MAX - (alignment - 1)) {
        return nullptr;
    }
    // Prefer the smallest adequate block, then the least strict adequate alignment.
    ggml_allspark_allocation * best = nullptr;
    for (auto & block : blocks) {
        if (block->used || block->capacity < size || block->alignment < alignment) {
            continue;
        }
        if (!best || block->capacity < best->capacity ||
            (block->capacity == best->capacity && block->alignment < best->alignment)) {
            best = block.get();
        }
    }
    if (best) {
        best->used = true;
        best->last_used = graph_id;
        stats.reuse_hits++;
        return best;
    }

    const size_t raw_bytes = size + alignment - 1;
    if (raw_bytes > SIZE_MAX - stats.reserved_bytes ||
        !ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device)) {
        return nullptr;
    }
    auto block = std::make_unique<ggml_allspark_allocation>();
    void * raw = nullptr;
    rtError_t status = malloc_device(&raw, raw_bytes);
    bool retried = false;
    if (status == rtErrorMemoryAllocation && std::any_of(blocks.begin(), blocks.end(), [](const auto & item) { return !item->used; })) {
        // Previously returned blocks may still be in use on the stream. Keep current borrows intact.
        GGML_LOG_DEBUG("AllSpark: pool[%d]: allocation of %zu bytes failed, trimming cached blocks and retrying\n", device, raw_bytes);
        if (!ggml_allspark_wait(ctx)) {
            return nullptr;
        }
        trim(0);
        stats.oom_retries++;
        retried = true;
        raw = nullptr;
        status = malloc_device(&raw, raw_bytes);
    }
    if (!ggml_allspark_check(status, "rtMalloc", device)) {
        return nullptr;
    }

    // Own the device allocation until the pool has successfully registered it.
    auto deleter = [this](void * ptr) { free_raw(ptr); };
    std::unique_ptr<void, decltype(deleter)> owner(raw, deleter);
    const uintptr_t addr = (uintptr_t) raw;
    if (!addr || raw_bytes > UINTPTR_MAX - addr) {
        GGML_LOG_ERROR("AllSpark: invalid pool allocation address on device %d\n", device);
        return nullptr;
    }
    const uintptr_t aligned = (addr + alignment - 1) & ~(uintptr_t) (alignment - 1);
    block->raw = raw;
    block->data = (void *) aligned;
    block->raw_bytes = raw_bytes;
    block->capacity = raw_bytes - (aligned - addr);
    block->alignment = alignment;
    block->last_used = graph_id;
    block->used = true;
    auto * result = block.get();
    blocks.push_back(std::move(block));
    owner.release();
    stats.new_allocations++;
    stats.reserved_bytes += raw_bytes;
    stats.peak_reserved_bytes = std::max(stats.peak_reserved_bytes, stats.reserved_bytes);
    stats.oom_retry_successes += retried;
    return result;
}

/**
 * @brief Returns a borrowed block for subsequent use on the same stream.
 *
 * Marks the block available without waiting or freeing its device allocation.
 * Stream ordering prevents later users from accessing the block before earlier
 * work is complete.
 *
 * @param block The borrowed block, or nullptr if no block was borrowed.
 * @param kernel_stream The stream on which the block was used.
 */
void ggml_allspark_pool::release_on_stream(ggml_allspark_allocation * block, rtStream_t kernel_stream) {
    GGML_ASSERT(kernel_stream == stream);
    if (block) {
        GGML_ASSERT(block->used);
        block->used = false;
    }
}

/**
 * @brief Returns all pool blocks after stream completion.
 *
 * Clears outstanding borrow flags after the stream has completed, including
 * deferred returns from failed submissions.
 *
 * @pre The stream is synchronized and no local borrowers remain.
 */
void ggml_allspark_pool::release_completed() {
    for (auto & block : blocks) {
        block->used = false;
    }
}

/**
 * @brief Frees the original runtime allocation on its owning device.
 *
 * The adjusted aligned address must not be passed to the runtime. Failure to
 * free is fatal.
 *
 * @param raw The original address returned by the runtime.
 */
void ggml_allspark_pool::free_raw(void * raw) {
    if (!ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device) ||
        !ggml_allspark_check(free_device(raw), "rtFree", device)) {
        GGML_ABORT("AllSpark: cannot free pool memory on device %d", device);
    }
}

/**
 * @brief Frees and removes the last cached block.
 *
 * Updates the reserved byte count before removing the allocation record.
 *
 * @pre The last block exists, is not borrowed and has no queued uses.
 */
void ggml_allspark_pool::free_last() {
    const auto & block = blocks.back();
    GGML_ASSERT(!block->used);
    free_raw(block->raw);
    GGML_ASSERT(stats.reserved_bytes >= block->raw_bytes);
    stats.reserved_bytes -= block->raw_bytes;
    blocks.pop_back();
}

/**
 * @brief Releases cached blocks to meet a reserved memory budget.
 *
 * Keeps outstanding borrows first, followed by recently used and smaller
 * blocks. Releases cached blocks from the end until the budget is met or only
 * borrowed blocks remain.
 *
 * @param limit The target reserved memory size in bytes.
 *
 * @pre The stream has completed.
 */
void ggml_allspark_pool::trim(size_t limit) {
    if (stats.reserved_bytes <= limit) {
        return;
    }
    std::sort(blocks.begin(), blocks.end(), [](const auto & a, const auto & b) {
        if (a->used != b->used) {
            return a->used;
        }
        if (a->last_used != b->last_used) {
            return a->last_used > b->last_used;
        }
        return a->raw_bytes < b->raw_bytes;
    });
    while (stats.reserved_bytes > limit && !blocks.empty() && !blocks.back()->used) {
        const size_t bytes = blocks.back()->raw_bytes;
        free_last();
        stats.trimmed_bytes += bytes;
    }
}

/**
 * @brief Frees all device allocations owned by the pool.
 *
 * Releases each allocation and removes its record.
 *
 * @pre The stream has completed and all blocks have been returned.
 */
void ggml_allspark_pool::clear() {
    while (!blocks.empty()) {
        free_last();
    }
}

/**
 * @brief Checks an ACLIB status and reports operator errors.
 *
 * Includes the tensor name, device and stream in failure diagnostics.
 *
 * @param status The ACLIB return status.
 * @param function The ACLIB function name.
 * @param tensor The graph node associated with the call.
 * @param ctx The executing backend context.
 * @return True on success, false otherwise.
 */
static bool ggml_allspark_aclib_check(allspark::aclib::Status status, const char * function, const ggml_tensor * tensor, const ggml_backend_allspark_context & ctx) {
    if (status != allspark::aclib::Status::kLibSuccess) {
        GGML_LOG_ERROR("AllSpark: %s failed for %s on device %d, stream %p: error %d\n", function, tensor->name, ctx.device, ctx.stream, (int) status);
        return false;
    }
    return true;
}

/**
 * @brief Submits an ACLIB operator and its optional output copy.
 *
 * Borrows workspace when needed and retains the operator and descriptors
 * until the stream completes. Returns pool blocks for same-stream reuse
 * once every use has been queued.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The graph node and destination of any output copy.
 * @param pending The operator and its bound descriptors, passed by ownership.
 * @param tmp The borrowed output block, empty for direct output.
 * @param output_bytes The number of bytes to copy from a temporary output.
 * @return True if the operator and any output copy were queued successfully.
 *
 * @note After a failed submission, queued work may still use deferred
 * borrows. The backend retains them until stream completion.
 */
static bool ggml_allspark_submit_aclib(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        std::unique_ptr<ggml_allspark_inflight_op> pending, ggml_allspark_pool_alloc & tmp, size_t output_bytes) {
    GGML_ASSERT(ctx.aclib.stream == ctx.stream && ctx.pool.stream == ctx.stream && ctx.pool.device == ctx.device);

    ggml_allspark_pool_alloc workspace(ctx);
    const bool submitted = std::visit([&](const auto & op) {
        int64_t bytes = 0;
        if (!ggml_allspark_aclib_check(op->GetWorkspaceSize(bytes), "GetWorkspaceSize", dst, ctx)) {
            return false;
        }
        if (bytes < 0 || (uint64_t) bytes > SIZE_MAX) {
            GGML_LOG_ERROR("AllSpark: invalid workspace size %lld for %s on device %d, stream %p\n",
                           (long long) bytes, dst->name, ctx.device, ctx.stream);
            return false;
        }
        if (bytes > 0) {
            if (!workspace.alloc((size_t) bytes, GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) {
                GGML_LOG_ERROR("AllSpark: workspace allocation failed for %s (%lld bytes) on device %d\n",
                               dst->name, (long long) bytes, ctx.device);
                return false;
            }
            if (!ggml_allspark_aclib_check(op->SetWorkspace(workspace.data()), "SetWorkspace", dst, ctx)) {
                return false;
            }
        }

        // The in-flight record stays at the same address when ownership moves.
        ctx.inflight.push_back(std::move(pending));
        tmp.defer_release();
        workspace.defer_release();
        return ggml_allspark_aclib_check(op->ExecutorASync(), "ExecutorASync", dst, ctx);
    }, pending->op);
    if (!submitted) {
        return false;
    }

    if (tmp.data()) {
        const rtError_t status = ctx.memcpy_async(dst->data, tmp.data(), output_bytes, rtMemcpyDeviceToDevice, ctx.stream);
        if (status != rtSuccess) {
            GGML_LOG_ERROR("AllSpark: rtMemcpyAsync failed for %s on device %d, stream %p: error %d\n",
                           dst->name, ctx.device, ctx.stream, (int) status);
            return false;
        }
    }

    workspace.allow_release();
    tmp.allow_release();
    return true;
}

/**
 * @brief Submits an ADD operation (dst = src0 + src1) to the backend stream.
 *
 * Uses a flat in-place operator for eligible contiguous F32 aliases of src0.
 * Other overlaps use a temporary output followed by a same-stream copy.
 *
 * @param ctx The backend context owning the stream and temporary memory pool.
 * @param dst The ADD destination tensor with its two sources.
 * @param plan The validated layouts and spans in src0, src1, dst order.
 * @return True if the operation and any required output copy were submitted
 * successfully, false on a reported failure.
 *
 * @pre The binary wrapper has validated all operand layouts and storage.
 *
 * @note Submission success does not imply device completion. Failed submissions
 * or exceptions may leave queued work and deferred borrows owned by the backend
 * until stream completion.
 */
bool ggml_allspark_add(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    GGML_ASSERT(dst->op == GGML_OP_ADD);

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const size_t output_bytes = plan.span_bytes[2];

    // Conservatively detect overlap using storage spans, including strided gaps.
    const bool overlaps_src0 = ggml_allspark_ranges_overlap(dst->data, output_bytes, src0->data, plan.span_bytes[0]);
    const bool overlaps_src1 = ggml_allspark_ranges_overlap(dst->data, output_bytes, src1->data, plan.span_bytes[1]);
    const bool inplace = dst->data == src0->data && !overlaps_src1 && dst->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_are_same_stride(dst, src0) &&
        ggml_is_contiguous(src1) && ggml_are_same_shape(src0, src1);

    ggml_allspark_tensor_layout flat;
    if (inplace) {
        flat.append(output_bytes / plan.element_size, 1);
    }

    ggml_allspark_pool_alloc tmp(ctx);
    if (!inplace && (overlaps_src0 || overlaps_src1) && !tmp.alloc(output_bytes, GGML_ALLSPARK_ALIGNMENT)) {
        GGML_LOG_ERROR("AllSpark: temporary output allocation failed for %s (%zu bytes) on device %d\n",
                       dst->name, output_bytes, ctx.device);
        return false;
    }
    void * output = tmp.data() ? tmp.data() : dst->data;

    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_bind_aclib_tensor(plan.dtype, src0->data, inplace ? flat : plan.layouts[0]),
                        ggml_allspark_bind_aclib_tensor(plan.dtype, src1->data, inplace ? flat : plan.layouts[1]) };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(plan.dtype, output, inplace ? flat : plan.layouts[2]) };
    if (inplace) {
        pending->op = std::make_unique<allspark::aclib::AddOp_>(pending->inputs, pending->outputs,
            allspark::aclib::AddAttrs(1.0), ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::AddOp>(pending->inputs, pending->outputs,
            allspark::aclib::AddAttrs(1.0), ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending), tmp, output_bytes);
}
