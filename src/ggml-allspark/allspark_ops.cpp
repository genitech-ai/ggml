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
 * @brief Enqueues an ACLIB binary operator and retains its descriptors and workspace.
 *
 * Workspace can be reused by later operations on this stream after submission.
 * The in-flight record owns the operator and its descriptors until completion.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The binary node used for diagnostics.
 * @param pending The operator and its bound descriptors, passed by ownership.
 * @return True on successful submission.
 *
 * @note A failed submission may leave queued work using the workspace.
 */
static bool ggml_allspark_submit_aclib(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        std::unique_ptr<ggml_allspark_inflight_op> pending) {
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
                GGML_LOG_ERROR("AllSpark: workspace allocation failed for %s (%lld bytes) on device %d, stream %p\n",
                               dst->name, (long long) bytes, ctx.device, ctx.stream);
                return false;
            }
            if (!ggml_allspark_aclib_check(op->SetWorkspace(workspace.data()), "SetWorkspace", dst, ctx)) {
                return false;
            }
        }

        // The in-flight record keeps the operator alive when ownership moves.
        ctx.inflight.push_back(std::move(pending));
        workspace.defer_release();
        return ggml_allspark_aclib_check(op->ExecutorASync(), "ExecutorASync", dst, ctx);
    }, pending->op);
    if (!submitted) {
        return false;
    }
    workspace.allow_release();
    return true;
}

/**
 * @brief Binds prepared binary operands to a new in-flight record.
 * @param dst Destination node and its sources.
 * @param plan Prepared operand descriptors.
 * @return A record owning the descriptors until stream completion.
 */
static std::unique_ptr<ggml_allspark_inflight_op> ggml_allspark_bind_binary(ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Enqueues ACLIB addition directly into the destination tensor.
 *
 * Supports the same storage type for both inputs and the output: F32, F16,
 * or BF16. Mixed-type ADD is currently unsupported. An exact alias of src0
 * with disjoint src1 storage uses the explicit in-place operator.
 * Both paths bind the prepared layouts, including any broadcast axes.
 *
 * @param ctx The backend context owning the stream and temporary memory pool.
 * @param dst The ADD destination tensor with its two sources.
 * @param plan The validated layouts, types and spans in src0, src1, dst order.
 * @return True if the addition was queued successfully.
 *
 * @note On submission failure, deferred borrows remain valid until stream
 * completion because earlier work may already have been queued.
 */
bool ggml_allspark_add(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    GGML_ASSERT(dst->op == GGML_OP_ADD);

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const bool overlaps_src0 = ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], src0->data, plan.span_bytes[0]);
    const bool overlaps_src1 = ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], src1->data, plan.span_bytes[1]);

    // Layout preparation has already checked that dst and src0 have the same shape.
    const bool inplace = dst->data == src0->data && !overlaps_src1 && ggml_are_same_stride(dst, src0);
    if ((overlaps_src0 || overlaps_src1) && !inplace) {
        GGML_LOG_ERROR("AllSpark: unsupported ADD output overlap for %s on device %d\n", dst->name, ctx.device);
        return false;
    }

    auto pending = ggml_allspark_bind_binary(dst, plan);
    if (inplace) {
        pending->op = std::make_unique<allspark::aclib::AddOp_>(pending->inputs, pending->outputs,
            allspark::aclib::AddAttrs(1.0), ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::AddOp>(pending->inputs, pending->outputs,
            allspark::aclib::AddAttrs(1.0), ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Binds prepared binary operands to a new in-flight record.
 * @param dst Destination node and its sources.
 * @param plan Prepared operand descriptors.
 * @return A record owning the descriptors until stream completion.
 */
static std::unique_ptr<ggml_allspark_inflight_op> ggml_allspark_bind_binary(ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {
        ggml_allspark_bind_aclib_tensor(plan.dtypes[0], dst->src[0]->data, plan.layouts[0]),
        ggml_allspark_bind_aclib_tensor(plan.dtypes[1], dst->src[1]->data, plan.layouts[1]),
    };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(plan.dtypes[2], dst->data, plan.layouts[2]) };
    return pending;
}

/**
 * @brief Submits element-wise multiplication with ACLIB broadcasting.
 * @param ctx Backend context owning the stream.
 * @param dst Multiplication destination and sources.
 * @param plan Prepared operand descriptors.
 * @return True when queued, false on submission failure.
 * @pre The binary wrapper prepared the operand layouts.
 */
bool ggml_allspark_mul(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    auto pending = ggml_allspark_bind_binary(dst, plan);
    pending->op = std::make_unique<allspark::aclib::MulOp>(pending->inputs, pending->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits element-wise subtraction with alpha equal to one.
 * @param ctx Backend context owning the stream.
 * @param dst Subtraction destination and sources.
 * @param plan Prepared operand descriptors including strides.
 * @return True when queued, false on submission failure.
 * @pre The binary wrapper prepared the operand layouts.
 */
bool ggml_allspark_sub(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    auto pending = ggml_allspark_bind_binary(dst, plan);
    pending->op = std::make_unique<allspark::aclib::SubOp>(pending->inputs, pending->outputs, allspark::aclib::SubAttrs(1.0), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks a unary node's descriptor types, shapes and strides.
 * @param dst Destination and its input; storage is not inspected.
 * @return True when both descriptors are representable and nonempty.
 */
bool ggml_allspark_unary_supported(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type ||
        ggml_allspark_dtype(dst->type) == allspark::aclib::DataType::kDefault) {
        return false;
    }
    for (const ggml_tensor * tensor : std::array<const ggml_tensor *, 2>{ dst->src[0], dst }) {
        const size_t element_size = ggml_type_size(tensor->type);
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            if (tensor->ne[axis] <= 0 || tensor->nb[axis] % element_size ||
                tensor->nb[axis] / element_size > INT64_MAX) {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Binds unary descriptors using four reversed ggml axes.
 * @param dst Destination node and input with representable metadata.
 * @return A record owning non-owning descriptors through stream completion.
 * @pre Input and output storage remains valid until stream completion.
 */
static std::unique_ptr<ggml_allspark_inflight_op> ggml_allspark_bind_unary(ggml_tensor * dst) {
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    for (ggml_tensor * tensor : { dst->src[0], dst }) {
        ggml_allspark_tensor_layout layout;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            layout.append(tensor->ne[axis], tensor->nb[axis] / ggml_type_size(tensor->type));
        }
        auto descriptor = ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(tensor->type), tensor->data, layout);
        (tensor == dst ? pending->outputs : pending->inputs).push_back(std::move(descriptor));
    }
    return pending;
}

/**
 * @brief Submits a row-wise F32 sum with a retained reduction axis.
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Sum destination and input.
 * @return True if queued, false on submission failure.
 */
bool ggml_allspark_sum_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    auto pending = ggml_allspark_bind_unary(dst);
    pending->op = std::make_unique<allspark::aclib::SumOp>(pending->inputs, pending->outputs,
        allspark::aclib::SumAttrs(int64_t(-1), true), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a contiguous F32 inclusive row-wise scan.
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Scan destination and input.
 * @return True if queued, false on submission failure.
 */
bool ggml_allspark_cumsum(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    auto pending = ggml_allspark_bind_unary(dst);
    pending->op = std::make_unique<allspark::aclib::CumsumOp>(pending->inputs, pending->outputs,
        allspark::aclib::CumsumAttrs(-1), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a periodic repeat using four reversed ggml axes.
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Repeat destination and input.
 * @return True if queued, false on submission failure.
 */
bool ggml_allspark_repeat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    std::vector<int64_t> repeats;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        repeats.push_back(dst->ne[axis] / dst->src[0]->ne[axis]);
    }
    auto pending = ggml_allspark_bind_unary(dst);
    pending->op = std::make_unique<allspark::aclib::RepeatOp>(pending->inputs, pending->outputs,
        allspark::aclib::RepeatAttrs(std::move(repeats)), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}
