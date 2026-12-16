#include "allspark_ops.h"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <climits>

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
 * @brief Enqueues an ACLIB operator and retains its descriptors and workspace.
 *
 * Workspace can be reused by later operations on this stream after submission.
 * The in-flight record owns the operator and its descriptors until completion.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The graph node used for diagnostics.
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
 * @brief Converts a ggml tensor's dimensions and byte strides to an ACLIB layout.
 * @param tensor Tensor metadata with an unquantized element type.
 * @return Layout with outermost axis first and strides in elements.
 * @pre Dimensions and strides are representable and the tensor is nonempty.
 */
static ggml_allspark_tensor_layout ggml_allspark_tensor_layout_for(const ggml_tensor * tensor) {
    ggml_allspark_tensor_layout layout;
    const size_t element_size = ggml_type_size(tensor->type);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        layout.append(tensor->ne[axis], tensor->nb[axis] / element_size);
    }
    return layout;
}

/**
 * @brief Computes a valid ACLIB end scalar for a ggml ARANGE node.
 * @param dst F32 output containing the ggml scalar parameters.
 * @param end Receives the original or adjusted end scalar.
 * @return True when the ACLIB length equals the ggml output length.
 */
static bool ggml_allspark_arange_end(const ggml_tensor * dst, double & end) {
    const double start = ggml_get_op_params_f32(dst, 0);
    end = ggml_get_op_params_f32(dst, 1);
    const double step = ggml_get_op_params_f32(dst, 2);
    const double length = static_cast<double>(dst->ne[0]);
    if (!std::isfinite(start) || !std::isfinite(end) || !std::isfinite(step) ||
        end <= start || step <= 0 || length <= 0) {
        return false;
    }
    if (std::ceil((end - start) / step) != length) {
        end = start + length * step;
        if (std::ceil((end - start) / step) != length) {
            end = std::nextafter(end, start);
        }
    }
    return std::isfinite(end) && std::abs(end) <= FLT_MAX && end > start &&
           std::ceil((end - start) / step) == length;
}

/**
 * @brief Checks descriptor and semantic restrictions for a supported node.
 * @param dst The graph node to inspect without accessing device storage.
 * @return True if the node can be submitted to its ACLIB operator.
 */
bool ggml_allspark_supports_node(const ggml_tensor * dst) {
    if (!dst) return false;
    if (dst->op == GGML_OP_ARANGE) {
        double end;
        return dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            ggml_allspark_arange_end(dst, end);
    }
    const ggml_tensor * src = dst->src[0];
    if (!src || ggml_is_empty(src)) return false;
    if (dst->op == GGML_OP_TOP_K || dst->op == GGML_OP_ARGSORT) {
        const int64_t max_columns = int64_t(INT32_MAX) + (dst->op == GGML_OP_TOP_K ? 1 : 0);
        if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 ||
            src->ne[0] > max_columns || !ggml_is_contiguous(dst)) return false;
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            if (src->nb[axis] % sizeof(float) || src->nb[axis] / sizeof(float) > INT64_MAX ||
                (axis && src->ne[axis] != dst->ne[axis])) return false;
        }
        if (dst->op == GGML_OP_TOP_K) return dst->ne[0] >= 0 && dst->ne[0] <= src->ne[0];
        const int order = ggml_get_op_params_i32(dst, 0);
        return dst->ne[0] == src->ne[0] &&
            (order == GGML_SORT_ORDER_DESC || order == GGML_SORT_ORDER_ASC);
    }
    if (dst->op == GGML_OP_FILL) {
        return !ggml_is_empty(dst) && !dst->view_src &&
            (src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16) &&
            dst->type == src->type && ggml_are_same_shape(src, dst) &&
            ggml_is_contiguous(src) && ggml_is_contiguous(dst);
    }
    return false;
}

/**
 * @brief Submits a TOP_K node with an independent temporary values output.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The index destination and input tensor.
 * @return True if submission succeeds.
 */
bool ggml_allspark_top_k(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (ggml_is_empty(dst)) return true;
    ggml_allspark_pool_alloc values(ctx);
    if (!values.alloc(ggml_nbytes(dst), GGML_ALLSPARK_ALIGNMENT)) return false;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32,
        dst->src[0]->data, ggml_allspark_tensor_layout_for(dst->src[0])) };
    const auto layout = ggml_allspark_tensor_layout_for(dst);
    pending->outputs = {
        ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, values.data(), layout),
        ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kInt32, dst->data, layout),
    };
    pending->op = std::make_unique<allspark::aclib::TopkOp>(pending->inputs, pending->outputs,
        allspark::aclib::TopkAttrs(dst->ne[0], -1, true, false), ctx.aclib);
    values.defer_release();
    const bool submitted = ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
    if (submitted) values.allow_release();
    return submitted;
}

/**
 * @brief Submits a full ascending or descending ARGSORT node.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The index destination and input tensor.
 * @return True if submission succeeds.
 */
bool ggml_allspark_argsort(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32,
        dst->src[0]->data, ggml_allspark_tensor_layout_for(dst->src[0])) };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kInt32,
        dst->data, ggml_allspark_tensor_layout_for(dst)) };
    pending->op = std::make_unique<allspark::aclib::ArgsortOp>(pending->inputs, pending->outputs,
        allspark::aclib::ArgsortAttrs(-1, ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC, false), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a non-in-place FILL node.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The destination, shape input and fill value.
 * @return True if submission succeeds.
 */
bool ggml_allspark_fill(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto dtype = dst->type == GGML_TYPE_F16 ? allspark::aclib::DataType::kFloat16 : allspark::aclib::DataType::kFloat32;
    float value = ggml_get_op_params_f32(dst, 0);
    if (dst->type == GGML_TYPE_F16) value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->mixed_inputs.tensors = { ggml_allspark_bind_aclib_tensor(dtype, dst->src[0]->data,
        ggml_allspark_tensor_layout_for(dst->src[0])) };
    pending->mixed_inputs.scalars.emplace_back(value);
    pending->outputs = { ggml_allspark_bind_aclib_tensor(dtype, dst->data, ggml_allspark_tensor_layout_for(dst)) };
    pending->op = std::make_unique<allspark::aclib::FullLikeOp>(pending->mixed_inputs, pending->outputs,
        allspark::aclib::FullLikeAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a one-dimensional F32 ARANGE node.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The output and start, stop and step parameters.
 * @return True if submission succeeds.
 */
bool ggml_allspark_arange(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    double end;
    if (!ggml_allspark_arange_end(dst, end)) return false;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->scalars = { allspark::aclib::Scalar(ggml_get_op_params_f32(dst, 0)),
        allspark::aclib::Scalar(end), allspark::aclib::Scalar(ggml_get_op_params_f32(dst, 2)) };
    ggml_allspark_tensor_layout layout;
    layout.append(dst->ne[0], 1);
    pending->outputs = { ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, dst->data, layout) };
    pending->op = std::make_unique<allspark::aclib::ArangeOp>(pending->scalars, pending->outputs,
        allspark::aclib::ArangeAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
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
 * @brief Selects the ACLIB division interface for the prepared operands.
 *
 * DivTrue accepts dense same-type operands with ordinary broadcasting.
 * Div also handles strides, split repeat axes and narrowing the quotient.
 *
 * @param ctx Backend context owning the stream.
 * @param dst The destination with src0 divided by src1.
 * @param plan Prepared descriptors and dispatch decision.
 * @return True on successful submission.
 */
bool ggml_allspark_div(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    auto pending = ggml_allspark_bind_binary(dst, plan);
    if (plan.use_div_true) {
        pending->op = std::make_unique<allspark::aclib::DivTrueOp>(pending->inputs, pending->outputs,
            allspark::aclib::DivTrueAttrs{}, ctx.aclib);
    } else {
        pending->mixed_inputs.tensors = std::move(pending->inputs);
        pending->op = std::make_unique<allspark::aclib::DivOp>(pending->mixed_inputs, pending->outputs,
            allspark::aclib::DivAttrs(std::nullopt), ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Binds a strided input and a dense output to a unary ACLIB operator.
 *
 * An overlapping or strided destination needs a temporary result. Copy only
 * the logical rows back to a strided view, leaving padding untouched.
 *
 * @tparam Op The ACLIB unary operator.
 * @tparam Attrs The corresponding attribute type.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Original destination with the input in src0.
 * @param plan Validated layouts and original byte spans.
 * @param attrs Attributes for the operator constructor.
 * @return True when the operator and any copies have been submitted.
 *
 * @note A failed submission may have queued work. In that case the borrow
 * remains outstanding until stream completion.
 */
template <class Op, class Attrs>
static bool ggml_allspark_unary_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        const ggml_allspark_unary_plan & plan, const Attrs & attrs) {
    const ggml_tensor * src = dst->src[0];
    const bool legacy = dst->op == GGML_OP_CLAMP || ggml_get_unary_op(dst) == GGML_UNARY_OP_ABS;
    if (legacy && (!ggml_allspark_tensor_storage(src, ctx.device, plan.span_bytes[0]) ||
        !ggml_allspark_tensor_storage(dst, ctx.device, plan.span_bytes[1]) ||
        (uintptr_t) src->data % plan.element_size || (uintptr_t) dst->data % plan.element_size)) {
        GGML_LOG_ERROR("AllSpark: invalid unary storage for %s on device %d\n", dst->name, ctx.device);
        return false;
    }

    const bool contiguous = ggml_is_contiguous(dst);
    const bool stage = !contiguous ||
        ggml_allspark_ranges_overlap(src->data, plan.span_bytes[0], dst->data, plan.span_bytes[1]);
    const size_t bytes = ggml_nelements(dst) * plan.element_size;
    ggml_allspark_pool_alloc temporary(ctx);
    if (stage && !temporary.alloc(bytes, GGML_ALLSPARK_ALIGNMENT)) {
        return false;
    }

    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs  = { ggml_allspark_bind_aclib_tensor(plan.dtype, src->data, plan.layouts[0]) };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(plan.dtype, stage ? temporary.data() : dst->data, plan.layouts[1]) };
    pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) {
        return false;
    }
    if (stage) {
        const size_t row_bytes = contiguous ? bytes : dst->ne[0] * plan.element_size;
        const size_t rows = bytes / row_bytes;
        for (size_t row = 0; row < rows; ++row) {
            const size_t i1 = row % dst->ne[1];
            const size_t i2 = row / dst->ne[1] % dst->ne[2];
            const size_t i3 = row / dst->ne[1] / dst->ne[2];
            char * out = (char *) dst->data + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
            const char * in = (const char *) temporary.data() + row * row_bytes;
            if (!ggml_allspark_check(ctx.memcpy_async(out, in, row_bytes, rtMemcpyDeviceToDevice, ctx.stream),
                                     "unary output copyback", ctx.device)) {
                return false;
            }
        }
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Prepares and submits an ABS node with no scalar attributes.
 *
 * @param ctx Backend context owning the stream.
 * @param dst The absolute value destination and source.
 * @return True if the computation was queued.
 */
bool ggml_allspark_abs(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::AbsOp>(ctx, dst, plan, allspark::aclib::AbsAttrs{});
}

/**
 * @brief Submits a sigmoid node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::SigmoidOp>(ctx, dst, plan, allspark::aclib::SigmoidAttrs{});
}

/**
 * @brief Submits a SiLU node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_silu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::SiluOp>(ctx, dst, plan, allspark::aclib::SiluAttrs{});
}

/**
 * @brief Submits softplus with beta one and threshold twenty.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_softplus(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::SoftplusOp>(ctx, dst, plan, allspark::aclib::SoftplusAttrs{1.0, 20.0});
}

/**
 * @brief Submits GELU using its tanh approximation.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_gelu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::GeluOp>(ctx, dst, plan, allspark::aclib::GeluAttrs{"tanh"});
}

/**
 * @brief Submits an exponential node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_exp(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::ExpOp>(ctx, dst, plan, allspark::aclib::ExpAttrs{});
}

/**
 * @brief Submits CLAMP using the original float bounds in lower, upper order.
 *
 * ACLIB converts the bounds to the input type and propagates NaNs.
 *
 * @param ctx Backend context owning the stream.
 * @param dst The CLAMP destination and source.
 * @return True if the computation was queued.
 */
bool ggml_allspark_clamp(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::ClampOp>(ctx, dst, plan,
            allspark::aclib::ClampAttrs(plan.bounds[0], plan.bounds[1]));
}

/**
 * @brief Validates a single-input operation's representable metadata.
 * @param dst The operation node with its input in src0.
 * @return True if the node can be represented by the selected ACLIB interface.
 */
bool ggml_allspark_supports_single(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type ||
        ggml_allspark_dtype(dst->type) == allspark::aclib::DataType::kDefault) {
        return false;
    }
    const auto * src = dst->src[0];
    const size_t element_size = ggml_type_size(dst->type);
    int64_t elements = 1;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] <= 0 || dst->ne[axis] <= 0 ||
            src->nb[axis] % element_size || dst->nb[axis] % element_size ||
            src->nb[axis] / element_size > INT64_MAX || dst->nb[axis] / element_size > INT64_MAX ||
            dst->ne[axis] > INT64_MAX / elements) {
            return false;
        }
        elements *= dst->ne[axis];
    }
    if ((uint64_t) elements > SIZE_MAX / element_size) return false;
    switch (dst->op) {
        case GGML_OP_SUM_ROWS:
            return dst->type == GGML_TYPE_F32 && dst->ne[0] == 1 &&
                dst->ne[1] == src->ne[1] && dst->ne[2] == src->ne[2] && dst->ne[3] == src->ne[3];
        case GGML_OP_REPEAT:
            for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                if (dst->ne[axis] % src->ne[axis]) return false;
            }
            return true;
        case GGML_OP_DUP:
            return ggml_are_same_shape(dst, src);
        case GGML_OP_SQRT:
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                ggml_are_same_shape(dst, src);
        default:
            return false;
    }
}

/**
 * @brief Binds single-input descriptors and submits an ACLIB operation.
 *
 * Results are staged in dense storage and copied back in stream order, so
 * arbitrary representable destination strides and input aliases are safe.
 * @tparam Op ACLIB operator type.
 * @tparam Attrs ACLIB attributes type.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Operation node whose input is src0.
 * @param attrs Attributes passed to the ACLIB constructor.
 * @return True when submission and copyback were queued.
 * @pre The node passes ggml_allspark_supports_single.
 */
template <class Op, class Attrs>
static bool ggml_allspark_single_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const Attrs & attrs) {
    const auto * src = dst->src[0];
    const size_t element_size = ggml_type_size(dst->type);
    const size_t bytes = ggml_nelements(dst) * element_size;
    ggml_allspark_pool_alloc temporary(ctx);
    if (!temporary.alloc(bytes, GGML_ALLSPARK_ALIGNMENT)) return false;
    ggml_allspark_tensor_layout input, output;
    int64_t dense_stride = 1;
    std::array<int64_t, GGML_MAX_DIMS> dense{};
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        dense[axis] = dense_stride;
        dense_stride *= dst->ne[axis];
    }
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / element_size);
        output.append(dst->ne[axis], dense[axis]);
    }
    const auto dtype = ggml_allspark_dtype(dst->type);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_bind_aclib_tensor(dtype, src->data, input) };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(dtype, temporary.data(), output) };
    pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (ggml_is_contiguous(dst)) {
        if (!ggml_allspark_check(ctx.memcpy_async(dst->data, temporary.data(), bytes,
                rtMemcpyDeviceToDevice, ctx.stream), "single output copyback", ctx.device)) return false;
        temporary.allow_release();
        return true;
    }
    const size_t chunk = dst->nb[0] == element_size ? dst->ne[0] : 1;
    for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < dst->ne[0]; i0 += chunk) {
                    const size_t offset = i0 * dst->nb[0] + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
                    const size_t source = (i0 + dense[1] * i1 + dense[2] * i2 + dense[3] * i3) * element_size;
                    if (!ggml_allspark_check(ctx.memcpy_async((char *) dst->data + offset,
                            (char *) temporary.data() + source, chunk * element_size,
                            rtMemcpyDeviceToDevice, ctx.stream), "single output copyback", ctx.device)) return false;
                }
            }
        }
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Submits a row sum retaining the reduced axis.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SUM_ROWS node with an F32 source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sum_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::SumOp>(
        ctx, dst, allspark::aclib::SumAttrs(int64_t(-1), true));
}

/**
 * @brief Submits a tensor tiling operation.
 * @param ctx Backend context owning the stream and pool.
 * @param dst REPEAT node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_repeat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_single(dst)) return false;
    std::vector<int64_t> repeats;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) repeats.push_back(dst->ne[axis] / dst->src[0]->ne[axis]);
    return ggml_allspark_single_op<allspark::aclib::RepeatOp>(ctx, dst, allspark::aclib::RepeatAttrs(repeats));
}

/**
 * @brief Submits a same-type logical tensor copy.
 * @param ctx Backend context owning the stream and pool.
 * @param dst DUP node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_dup(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::ContiguousOp>(
        ctx, dst, allspark::aclib::ContiguousAttrs{});
}

/**
 * @brief Submits an elementwise square root.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SQRT node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sqrt(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::SqrtOp>(
        ctx, dst, allspark::aclib::SqrtAttrs{});
}
