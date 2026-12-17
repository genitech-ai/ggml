#include "allspark_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>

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
 * @brief Resolves the scalar endpoint to the ggml sequence length.
 * @param dst The ARANGE output and its scalar parameters.
 * @param end The resolved host endpoint on success.
 * @return True if the scalar sequence is representable by ACLIB.
 */
static bool ggml_allspark_arange_end(const ggml_tensor * dst, double & end) {
    if (!dst || dst->type != GGML_TYPE_F32 || dst->ne[0] <= 0 ||
        dst->ne[1] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst)) return false;
    const float start = ggml_get_op_params_f32(dst, 0);
    const float stop = ggml_get_op_params_f32(dst, 1);
    const float step = ggml_get_op_params_f32(dst, 2);
    if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) || !(stop > start) || !(step > 0)) return false;
    const float count = std::ceil((stop - start) / step);
    if (!std::isfinite(count) || double(count) != double(dst->ne[0])) return false;
    end = double(stop);
    if (std::ceil((end - double(start)) / double(step)) != double(dst->ne[0])) {
        end = double(start) + double(dst->ne[0]) * double(step);
    }
    const double last = double(start) + double(dst->ne[0] - 1) * double(step);
    return std::isfinite(end) && std::abs(end) <= std::numeric_limits<float>::max() &&
           std::isfinite(last) && std::abs(last) <= std::numeric_limits<float>::max() &&
           end > double(start) && std::ceil((end - double(start)) / double(step)) == double(dst->ne[0]);
}

/**
 * @brief Checks whether an ARANGE node has a representable ACLIB sequence.
 * @param dst The F32 sequence output and its scalar parameters.
 * @return True when its length and scalar parameters can be submitted.
 */
bool ggml_allspark_supports_arange(const ggml_tensor * dst) {
    double end;
    return ggml_allspark_arange_end(dst, end);
}

/**
 * @brief Enqueues a one-dimensional F32 sequence on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported ARANGE output and its scalar parameters.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_arange(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    double end;
    if (!ggml_allspark_arange_end(dst, end)) return false;
    ggml_allspark_tensor_layout layout;
    layout.append(dst->ne[0], 1);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->scalars = {allspark::aclib::Scalar(double(ggml_get_op_params_f32(dst, 0))),
                        allspark::aclib::Scalar(end),
                        allspark::aclib::Scalar(double(ggml_get_op_params_f32(dst, 2)))};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, dst->data, layout)};
    pending->op = std::make_unique<allspark::aclib::ArangeOp>(pending->scalars, pending->outputs,
        allspark::aclib::ArangeAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks whether a non-inplace FILL node matches FullLike.
 * @param dst The fill output and its source tensor.
 * @return True for supported nonempty F32 and F16 tensors.
 */
bool ggml_allspark_supports_fill(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->view_src || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) ||
        ggml_is_empty(dst) || ggml_is_empty(dst->src[0]) ||
        !ggml_are_same_shape(dst, dst->src[0]) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(dst->src[0])) return false;
    return true;
}

/**
 * @brief Enqueues a non-inplace constant fill on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported FILL output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_fill(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_fill(dst)) return false;
    ggml_allspark_tensor_layout layout;
    int64_t stride = ggml_nelements(dst);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        stride /= dst->ne[axis];
        layout.append(dst->ne[axis], stride);
    }
    float value = ggml_get_op_params_f32(dst, 0);
    if (dst->type == GGML_TYPE_F16) value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
    const auto dtype = ggml_allspark_dtype(dst->type);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->mixed_inputs.tensors = {ggml_allspark_bind_aclib_tensor(dtype, dst->src[0]->data, layout)};
    pending->mixed_inputs.scalars = {allspark::aclib::Scalar(double(value))};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, layout)};
    pending->op = std::make_unique<allspark::aclib::FullLikeOp>(pending->mixed_inputs, pending->outputs,
        allspark::aclib::FullLikeAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks the currently implemented floating-point matrix multiplication paths.
 * @param dst The matrix multiplication node and its two inputs.
 * @return True for representable F32, F16 and BF16 matrices.
 */
bool ggml_allspark_supports_mul_mat(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1]) return false;
    const auto * left = dst->src[0];
    const auto * right = dst->src[1];
    if (dst->src[3] || (dst->src[2] && left->ne[0] == 0)) return false;
    if ((left->type != GGML_TYPE_F32 && left->type != GGML_TYPE_F16 && left->type != GGML_TYPE_BF16) ||
        (right->type != GGML_TYPE_F32 && right->type != GGML_TYPE_F16 && right->type != GGML_TYPE_BF16) ||
        dst->type != GGML_TYPE_F32 || ggml_is_empty(dst) ||
        left->ne[0] != right->ne[0] || dst->ne[0] != left->ne[1] || dst->ne[1] != right->ne[1]) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (left->nb[axis] % ggml_type_size(left->type) || right->nb[axis] % ggml_type_size(right->type) || dst->nb[axis] % sizeof(float)) return false;
        if (axis >= 2 && (left->ne[axis] <= 0 || right->ne[axis] % left->ne[axis] != 0 ||
                          dst->ne[axis] != right->ne[axis])) return false;
    }
    return true;
}

/**
 * @brief Submits batched floating-point matrix multiplication using Mm or Matmul.
 * @param ctx The backend context owning the stream.
 * @param dst The supported matrix multiplication node.
 * @return True if all matrix products were submitted.
 */
bool ggml_allspark_mul_mat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_mul_mat(dst)) return false;
    const auto * left = dst->src[0];
    const auto * right = dst->src[1];
    if (left->ne[0] == 0) {
        return ggml_allspark_check(rtMemsetAsync(dst->data, 0, ggml_nbytes(dst), ctx.stream), "mul_mat zero", ctx.device);
    }
    const bool matmul = (left->type == GGML_TYPE_F16 && right->type == GGML_TYPE_F16) ||
                        (left->type == GGML_TYPE_BF16 && (right->type == GGML_TYPE_BF16 || right->type == GGML_TYPE_F32));
    const auto target_type = matmul ? ggml_allspark_dtype(left->type) : allspark::aclib::DataType::kFloat32;
    const size_t target_size = matmul ? ggml_type_size(left->type) : sizeof(float);
    ggml_allspark_pool_alloc left_temp(ctx), right_temp(ctx), scale_temp(ctx);
    const bool convert_left = ggml_allspark_dtype(left->type) != target_type ||
        (matmul && (left->nb[0] != target_size || left->nb[1] != size_t(left->ne[0]) * target_size));
    const bool convert_right = ggml_allspark_dtype(right->type) != target_type ||
        (matmul && (right->nb[0] != target_size || right->nb[1] != size_t(right->ne[0]) * target_size));
    if (convert_left && !left_temp.alloc(size_t(left->ne[0]) * left->ne[1] * target_size, GGML_ALLSPARK_ALIGNMENT)) return false;
    if (convert_right && !right_temp.alloc(size_t(right->ne[0]) * right->ne[1] * target_size, GGML_ALLSPARK_ALIGNMENT)) return false;
    if (convert_left) left_temp.defer_release();
    if (convert_right) right_temp.defer_release();
    const auto * scale = dst->src[2];
    if (scale && (!scale_temp.alloc(size_t(scale->ne[0]) * sizeof(float), GGML_ALLSPARK_ALIGNMENT))) return false;
    if (scale) {
        scale_temp.defer_release();
        for (int64_t index = 0; index < scale->ne[0]; ++index) {
            if (!ggml_allspark_check(ctx.memcpy_async((char *) scale_temp.data() + index * sizeof(float),
                    (char *) scale->data + index * scale->nb[0], sizeof(float), rtMemcpyDeviceToDevice, ctx.stream),
                    "mul_mat scale copy", ctx.device)) return false;
        }
    }
    ggml_allspark_tensor_layout output;
    output.append(dst->ne[1], dst->nb[1] / sizeof(float));
    output.append(dst->ne[0], dst->nb[0] / sizeof(float));
    for (int64_t batch3 = 0; batch3 < right->ne[3]; ++batch3) {
        for (int64_t batch2 = 0; batch2 < right->ne[2]; ++batch2) {
            const size_t left_offset = (batch3 / (right->ne[3] / left->ne[3])) * left->nb[3] +
                                       (batch2 / (right->ne[2] / left->ne[2])) * left->nb[2];
            const size_t right_offset = batch3 * right->nb[3] + batch2 * right->nb[2];
            const size_t output_offset = batch3 * dst->nb[3] + batch2 * dst->nb[2];
            const ggml_tensor * tensors[2] = { right, left };
            const size_t offsets[2] = { right_offset, left_offset };
            const bool convert[2] = { convert_right, convert_left };
            void * buffers[2] = { right_temp.data(), left_temp.data() };
            allspark::aclib::Tensors_ptr inputs;
            for (int index = 0; index < 2; ++index) {
                const auto * src = tensors[index];
                const size_t size = ggml_type_size(src->type);
                ggml_allspark_tensor_layout layout, dense;
                layout.append(src->ne[1], src->nb[1] / size); layout.append(src->ne[0], src->nb[0] / size);
                dense.append(src->ne[1], src->ne[0]); dense.append(src->ne[0], 1);
                void * data = (char *) src->data + offsets[index];
                if (convert[index]) {
                    auto cast_op = std::make_unique<ggml_allspark_inflight_op>();
                    cast_op->inputs = {ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(src->type), data, layout)};
                    cast_op->outputs = {ggml_allspark_bind_aclib_tensor(target_type, buffers[index], dense)};
                    cast_op->op = std::make_unique<allspark::aclib::CastOp>(cast_op->inputs, cast_op->outputs, allspark::aclib::CastAttrs{}, ctx.aclib);
                    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(cast_op))) return false;
                    data = buffers[index]; layout = dense;
                }
                if (!matmul && index == 1) {
                    std::swap(layout.shape[0], layout.shape[1]);
                    std::swap(layout.strides[0], layout.strides[1]);
                }
                inputs.push_back(ggml_allspark_bind_aclib_tensor(target_type, data, layout));
            }
            auto pending = std::make_unique<ggml_allspark_inflight_op>();
            pending->inputs = std::move(inputs);
            pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, (char *) dst->data + output_offset, output)};
            if (matmul) pending->op = std::make_unique<allspark::aclib::MatmulOp>(pending->inputs, pending->outputs,
                allspark::aclib::MatmulAttrs(allspark::aclib::DataType::kFloat32, false, false), ctx.aclib);
            else pending->op = std::make_unique<allspark::aclib::MmOp>(pending->inputs, pending->outputs, allspark::aclib::MmAttrs{}, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
            if (scale) {
                ggml_allspark_tensor_layout scale_layout;
                scale_layout.append(1, scale->ne[0]); scale_layout.append(scale->ne[0], 1);
                auto multiply = std::make_unique<ggml_allspark_inflight_op>();
                auto result = ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, (char *) dst->data + output_offset, output);
                multiply->inputs = {result, ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, scale_temp.data(), scale_layout)};
                multiply->outputs = {result};
                multiply->op = std::make_unique<allspark::aclib::MulOp_>(multiply->inputs, multiply->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(multiply))) return false;
            }
        }
    }
    if (convert_left) left_temp.allow_release();
    if (convert_right) right_temp.allow_release();
    if (scale) scale_temp.allow_release();
    return true;
}

/**
 * @brief Checks whether an SSM_CONV node matches the sliding-window contract.
 * @param dst The convolution output and its two F32 sources.
 * @return True for representable sliding-window inputs.
 */
bool ggml_allspark_supports_ssm_conv(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1]) return false;
    const auto * src = dst->src[0];
    const auto * weights = dst->src[1];
    if (dst->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 ||
        src->ne[0] <= 0 || src->ne[1] <= 0 || src->ne[2] <= 0 || src->ne[3] != 1 ||
        weights->ne[0] <= 0 || weights->ne[1] != src->ne[1] || weights->ne[2] != 1 || weights->ne[3] != 1 ||
        dst->ne[0] != src->ne[1] || dst->ne[1] != src->ne[0] - weights->ne[0] + 1 ||
        dst->ne[1] < 0 || dst->ne[2] != src->ne[2] || dst->ne[3] != 1 ||
        src->nb[0] != sizeof(float) || src->nb[1] != size_t(src->ne[0]) * sizeof(float) ||
        weights->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) return false;
    return src->nb[2] % sizeof(float) == 0 && src->nb[2] / sizeof(float) <= INT64_MAX &&
           weights->nb[1] % sizeof(float) == 0 && weights->nb[1] / sizeof(float) <= INT64_MAX;
}

/**
 * @brief Enqueues a channelwise sliding-window dot product using Einsum.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported SSM_CONV output and its sources.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_ssm_conv(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_ssm_conv(dst)) return false;
    if (dst->ne[1] == 0) return true;
    const auto * src = dst->src[0];
    const auto * weights = dst->src[1];
    ggml_allspark_tensor_layout windows, kernel, output;
    windows.append(src->ne[2], src->nb[2] / sizeof(float));
    windows.append(src->ne[1], src->nb[1] / sizeof(float));
    windows.append(dst->ne[1], 1);
    windows.append(weights->ne[0], 1);
    kernel.append(weights->ne[1], weights->nb[1] / sizeof(float));
    kernel.append(weights->ne[0], 1);
    output.append(dst->ne[2], dst->nb[2] / sizeof(float));
    output.append(dst->ne[1], dst->nb[1] / sizeof(float));
    output.append(dst->ne[0], 1);
    const auto dtype = allspark::aclib::DataType::kFloat32;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, windows),
                       ggml_allspark_bind_aclib_tensor(dtype, weights->data, kernel)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::EinsumOp>(pending->inputs, pending->outputs,
        allspark::aclib::EinsumAttrs("sctk,ck->stc"), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks an in-place SET node's destination view and input metadata.
 * @param dst The SET output and its sources.
 * @return True when the requested rows are valid and nonoverlapping.
 */
bool ggml_allspark_supports_set(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->view_src ||
        ggml_get_op_params_i32(dst, 4) != 1 || dst->type != dst->src[0]->type ||
        dst->type != dst->src[1]->type || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_I32) ||
        !ggml_are_same_shape(dst, dst->src[0]) || !ggml_is_contiguous(dst->src[0]) ||
        ggml_is_empty(dst->src[0]) || ggml_is_empty(dst->src[1]) ||
        dst->src[1]->nb[0] != sizeof(int32_t) || ggml_nelements(dst->src[0]) < ggml_nelements(dst->src[1])) return false;
    const auto * src = dst->src[1];
    int32_t strides[3];
    for (int axis = 0; axis < 3; ++axis) {
        strides[axis] = ggml_get_op_params_i32(dst, axis);
        if (strides[axis] < 0 || strides[axis] % int(sizeof(int32_t)) ||
            src->nb[axis + 1] % sizeof(int32_t) || src->nb[axis + 1] / sizeof(int32_t) > INT64_MAX) return false;
    }
    const int32_t offset = ggml_get_op_params_i32(dst, 3);
    if (offset < 0 || offset >= (1 << 30) || offset % int(sizeof(int32_t))) return false;
    const uint64_t row_bytes = uint64_t(src->ne[0]) * sizeof(int32_t);
    const uint64_t capacity = ggml_nbytes(dst->src[0]);
    uint64_t last = uint64_t(offset);
    for (int axis = 0; axis < 3; ++axis) {
        const uint64_t count = uint64_t(src->ne[axis + 1] - 1);
        if (strides[axis] && count > (UINT64_MAX - last) / uint64_t(strides[axis])) return false;
        last += count * uint64_t(strides[axis]);
    }
    if (last > capacity || row_bytes > capacity - last) return false;
    std::vector<uint64_t> rows;
    try {
        for (int64_t i3 = 0; i3 < src->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < src->ne[2]; ++i2)
                for (int64_t i1 = 0; i1 < src->ne[1]; ++i1)
                    rows.push_back(uint64_t(i1) * strides[0] + uint64_t(i2) * strides[1] + uint64_t(i3) * strides[2]);
        std::sort(rows.begin(), rows.end());
    } catch (const std::bad_alloc &) {
        return false;
    }
    for (size_t index = 1; index < rows.size(); ++index) if (rows[index] - rows[index - 1] < row_bytes) return false;
    return true;
}

/**
 * @brief Enqueues an in-place SET using a staged input and row copies.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported SET node.
 * @return True if all copies were submitted, false otherwise.
 */
bool ggml_allspark_set(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_set(dst)) return false;
    const auto * src = dst->src[1];
    const auto dtype = ggml_allspark_dtype(dst->type);
    const size_t row_bytes = size_t(src->ne[0]) * sizeof(int32_t);
    ggml_allspark_pool_alloc temporary(ctx);
    if (!temporary.alloc(size_t(ggml_nelements(src)) * sizeof(int32_t), GGML_ALLSPARK_ALIGNMENT)) return false;
    ggml_allspark_tensor_layout input, packed;
    int64_t stride = ggml_nelements(src);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        stride /= src->ne[axis];
        input.append(src->ne[axis], src->nb[axis] / sizeof(int32_t));
        packed.append(src->ne[axis], stride);
    }
    auto gather = std::make_unique<ggml_allspark_inflight_op>();
    gather->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
    gather->outputs = {ggml_allspark_bind_aclib_tensor(dtype, temporary.data(), packed)};
    gather->op = std::make_unique<allspark::aclib::CopyOp>(gather->inputs, gather->outputs, allspark::aclib::CopyAttrs{}, ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(gather))) return false;
    ggml_allspark_tensor_layout row;
    row.append(src->ne[0], 1);
    size_t index = 0;
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1, ++index) {
                const size_t offset = size_t(ggml_get_op_params_i32(dst, 3)) + size_t(i1) * ggml_get_op_params_i32(dst, 0) +
                    size_t(i2) * ggml_get_op_params_i32(dst, 1) + size_t(i3) * ggml_get_op_params_i32(dst, 2);
                auto copy = std::make_unique<ggml_allspark_inflight_op>();
                copy->inputs = {ggml_allspark_bind_aclib_tensor(dtype, static_cast<char *>(temporary.data()) + index * row_bytes, row)};
                copy->outputs = {ggml_allspark_bind_aclib_tensor(dtype, static_cast<char *>(dst->data) + offset, row)};
                copy->op = std::make_unique<allspark::aclib::CopyOp>(copy->inputs, copy->outputs, allspark::aclib::CopyAttrs{}, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(copy))) return false;
            }
        }
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Checks whether CONCAT tensors have representable byte or scalar layouts.
 * @param dst The concatenation output and two inputs.
 * @return True for supported shapes, types and strides.
 */
bool ggml_allspark_supports_concat(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || dst->type != dst->src[0]->type ||
        dst->type != dst->src[1]->type || !ggml_is_contiguous(dst)) return false;
    const int dim = ggml_get_op_params_i32(dst, 0);
    if (dim < 0 || dim >= GGML_MAX_DIMS) return false;
    const bool quantized = ggml_is_quantized(dst->type);
    if (!quantized && dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16 &&
        dst->type != GGML_TYPE_I8 && dst->type != GGML_TYPE_I16 && dst->type != GGML_TYPE_I32) return false;
    const size_t element_size = quantized ? 1 : ggml_type_size(dst->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        const int64_t left = dst->src[0]->ne[axis];
        const int64_t right = dst->src[1]->ne[axis];
        if (left < 0 || right < 0 || (axis != dim && left != right) ||
            (axis == dim && left > INT64_MAX - right) ||
            dst->ne[axis] != (axis == dim ? left + right : left)) return false;
        for (int index = 0; index < 2; ++index) {
            const auto * src = dst->src[index];
            if (src->nb[axis] % element_size || src->nb[axis] / element_size > INT64_MAX) return false;
        }
    }
    if (quantized) {
        const int64_t block = ggml_blck_size(dst->type);
        if (dst->ne[0] % block || dst->src[0]->ne[0] % block || dst->src[1]->ne[0] % block ||
            dst->src[0]->nb[0] != ggml_type_size(dst->type) || dst->src[1]->nb[0] != ggml_type_size(dst->type)) return false;
    }
    const ggml_tensor * tensors[] = {dst, dst->src[0], dst->src[1]};
    for (const auto * tensor : tensors) {
        if (ggml_is_empty(tensor)) continue;
        uint64_t count = quantized ? ggml_row_size(tensor->type, tensor->ne[0]) : uint64_t(tensor->ne[0]);
        if (count > uint64_t(INT64_MAX) / element_size) return false;
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
            if (uint64_t(tensor->ne[axis]) > uint64_t(INT64_MAX) / element_size / count) return false;
            count *= uint64_t(tensor->ne[axis]);
        }
    }
    return true;
}

/**
 * @brief Enqueues CONCAT, materializing strided inputs where needed.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported CONCAT output and two inputs.
 * @return True if all operations were submitted, false otherwise.
 */
bool ggml_allspark_concat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_concat(dst)) return false;
    if (ggml_is_empty(dst)) return true;
    const bool quantized = ggml_is_quantized(dst->type);
    const size_t element_size = quantized ? 1 : ggml_type_size(dst->type);
    const auto dtype = quantized ? allspark::aclib::DataType::kUint8 : ggml_allspark_dtype(dst->type);
    const int dim = ggml_get_op_params_i32(dst, 0);
    ggml_allspark_tensor_layout output;
    int64_t output_stride = 1;
    int64_t output_dense[GGML_MAX_DIMS];
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        output_dense[axis] = output_stride;
        output_stride *= axis == 0 && quantized ? int64_t(ggml_row_size(dst->type, dst->ne[0])) : dst->ne[axis];
    }
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        output.append(axis == 0 && quantized ? int64_t(ggml_row_size(dst->type, dst->ne[0])) : dst->ne[axis], output_dense[axis]);
    }
    std::unique_ptr<ggml_allspark_pool_alloc> temporaries[2];
    allspark::aclib::Tensors_ptr inputs;
    for (int index = 0; index < 2; ++index) {
        const auto * src = dst->src[index];
        if (ggml_is_empty(src)) continue;
        ggml_allspark_tensor_layout source, dense;
        int64_t dense_stride = 1;
        int64_t strides[GGML_MAX_DIMS];
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            strides[axis] = dense_stride;
            dense_stride *= axis == 0 && quantized ? int64_t(ggml_row_size(src->type, src->ne[0])) : src->ne[axis];
        }
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            const int64_t extent = axis == 0 && quantized ? int64_t(ggml_row_size(src->type, src->ne[0])) : src->ne[axis];
            source.append(extent, axis == 0 && quantized ? 1 : src->nb[axis] / element_size);
            dense.append(extent, strides[axis]);
        }
        auto bound = ggml_allspark_bind_aclib_tensor(dtype, src->data, source);
        if (!ggml_is_contiguous(src) || ggml_is_empty(dst->src[1 - index])) {
            const bool direct = ggml_is_empty(dst->src[1 - index]);
            void * target = dst->data;
            if (!direct) {
                temporaries[index] = std::make_unique<ggml_allspark_pool_alloc>(ctx);
                if (!temporaries[index]->alloc(size_t(dense_stride) * element_size, GGML_ALLSPARK_ALIGNMENT)) return false;
                target = temporaries[index]->data();
                temporaries[index]->defer_release();
            }
            auto copy = std::make_unique<ggml_allspark_inflight_op>();
            copy->inputs = {bound};
            copy->outputs = {ggml_allspark_bind_aclib_tensor(dtype, target, dense)};
            copy->op = std::make_unique<allspark::aclib::ContiguousOp>(copy->inputs, copy->outputs,
                allspark::aclib::ContiguousAttrs{}, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(copy))) return false;
            if (direct) return true;
            bound = ggml_allspark_bind_aclib_tensor(dtype, target, dense);
        }
        inputs.push_back(bound);
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = std::move(inputs);
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::ConcatOp>(pending->inputs, pending->outputs,
        allspark::aclib::ConcatAttrs(GGML_MAX_DIMS - 1 - dim), ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    for (auto & temporary : temporaries) if (temporary) temporary->allow_release();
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
 * @brief Checks the implemented gated recurrent paths.
 * @param dst The recurrent node and its input tensors.
 * @return True for representable F32 inputs without replay state.
 */
bool ggml_allspark_supports_gated_delta_net(const ggml_tensor * dst) {
    if (!dst || dst->type != GGML_TYPE_F32 || dst->src[6]) return false;
    for (int index = 0; index < 6; ++index) {
        if (!dst->src[index] || dst->src[index]->type != GGML_TYPE_F32) return false;
    }
    const auto * query = dst->src[0];
    const auto * key = dst->src[1];
    const auto * value = dst->src[2];
    if (ggml_is_empty(dst->src[5]) || (value->ne[2] > 0 &&
        (ggml_is_empty(query) || ggml_is_empty(key) || ggml_is_empty(value) ||
         ggml_is_empty(dst->src[3]) || ggml_is_empty(dst->src[4])))) return false;
    if ((dst->src[3]->ne[0] != 1 && dst->src[3]->ne[0] != value->ne[0]) || value->ne[0] != query->ne[0] || value->ne[0] != key->ne[0] ||
        value->ne[2] != query->ne[2] || value->ne[2] != key->ne[2] || query->ne[1] <= 0 || key->ne[1] <= 0 ||
        query->ne[3] <= 0 || key->ne[3] <= 0 || value->ne[3] % query->ne[3] || value->ne[3] % key->ne[3]) return false;
    return ggml_is_contiguous_rows(query) && ggml_is_contiguous_rows(key) && ggml_is_contiguous_rows(value) &&
           ggml_is_contiguous(dst->src[3]) && ggml_is_contiguous(dst->src[4]) && ggml_is_contiguous(dst->src[5]);
}

/**
 * @brief Submits gated recurrent batches and copies snapshots.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported recurrent output node.
 * @return True if all operations were queued successfully.
 */
bool ggml_allspark_gated_delta_net(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_gated_delta_net(dst)) return false;
    const auto * value = dst->src[2];
    const int64_t dim = value->ne[0], heads = value->ne[1], steps = value->ne[2], batches = value->ne[3];
    const int64_t slots = ggml_get_op_params_i32(dst, 0);
    if (steps == 0) {
        return slots != 1 || ggml_allspark_check(ctx.memcpy_async(dst->data, dst->src[5]->data, ggml_nbytes(dst->src[5]),
            rtMemcpyDeviceToDevice, ctx.stream), "gated initial state copy", ctx.device);
    }
    const size_t row_bytes = size_t(dim) * sizeof(float);
    const size_t activation_bytes = size_t(steps) * heads * row_bytes;
    const size_t state_bytes = size_t(heads) * dim * row_bytes;
    const bool vector_gate = dst->src[3]->ne[0] != 1;
    ggml_allspark_pool_alloc packed_query(ctx), packed_key(ctx), packed_value(ctx), states(ctx), gate_exp(ctx), decayed(ctx), zero_gate(ctx);
    if (!packed_query.alloc(activation_bytes, GGML_ALLSPARK_ALIGNMENT) ||
        !packed_key.alloc(activation_bytes, GGML_ALLSPARK_ALIGNMENT) ||
        !packed_value.alloc(activation_bytes, GGML_ALLSPARK_ALIGNMENT) ||
        !states.alloc(size_t(steps) * state_bytes, GGML_ALLSPARK_ALIGNMENT)) return false;
    if (vector_gate && (!gate_exp.alloc(size_t(heads) * row_bytes, GGML_ALLSPARK_ALIGNMENT) ||
        !decayed.alloc(state_bytes, GGML_ALLSPARK_ALIGNMENT) || !zero_gate.alloc(size_t(heads) * sizeof(float), GGML_ALLSPARK_ALIGNMENT))) return false;
    packed_query.defer_release(); packed_key.defer_release(); packed_value.defer_release(); states.defer_release();
    if (vector_gate) {
        gate_exp.defer_release(); decayed.defer_release(); zero_gate.defer_release();
        if (!ggml_allspark_check(rtMemsetAsync(zero_gate.data(), 0, size_t(heads) * sizeof(float), ctx.stream),
                "gated zero", ctx.device)) return false;
    }
    ggml_allspark_tensor_layout activation, gate, state, all_states;
    activation.append(1, steps * heads * dim); activation.append(steps, heads * dim);
    activation.append(heads, dim); activation.append(dim, 1);
    gate.append(1, steps * heads); gate.append(steps, heads); gate.append(heads, 1);
    state.append(1, heads * dim * dim); state.append(heads, dim * dim); state.append(dim, dim); state.append(dim, 1);
    all_states.append(steps, heads * dim * dim); all_states.append(heads, dim * dim);
    all_states.append(dim, dim); all_states.append(dim, 1);
    const auto dtype = allspark::aclib::DataType::kFloat32;
    for (int64_t batch = 0; batch < batches; ++batch) {
        void * packed[3] = { packed_query.data(), packed_key.data(), packed_value.data() };
        for (int index = 0; index < 3; ++index) {
            const auto * src = dst->src[index];
            const int64_t src_batch = batch / (batches / src->ne[3]);
            for (int64_t step = 0; step < steps; ++step) {
                for (int64_t head = 0; head < heads; ++head) {
                    const size_t offset = size_t(src_batch) * src->nb[3] + size_t(step) * src->nb[2] + size_t(head % src->ne[1]) * src->nb[1];
                    void * target = (char *) packed[index] + (step * heads + head) * row_bytes;
                    if (!ggml_allspark_check(ctx.memcpy_async(target, (char *) src->data + offset, row_bytes,
                            rtMemcpyDeviceToDevice, ctx.stream), "gated input copy", ctx.device)) return false;
                }
            }
        }
        if (vector_gate) {
            ggml_allspark_tensor_layout single_activation, single_gate, vector_layout, matrix_layout;
            single_activation.append(1, heads * dim); single_activation.append(1, heads * dim);
            single_activation.append(heads, dim); single_activation.append(dim, 1);
            single_gate.append(1, heads); single_gate.append(1, heads); single_gate.append(heads, 1);
            vector_layout.append(heads, dim); vector_layout.append(1, dim); vector_layout.append(dim, 1);
            matrix_layout.append(heads, dim * dim); matrix_layout.append(dim, dim); matrix_layout.append(dim, 1);
            for (int64_t step = 0; step < steps; ++step) {
                const size_t gate_offset = size_t(batch * steps + step) * heads * row_bytes;
                auto exp_op = std::make_unique<ggml_allspark_inflight_op>();
                exp_op->inputs = {ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->src[3]->data + gate_offset, vector_layout)};
                exp_op->outputs = {ggml_allspark_bind_aclib_tensor(dtype, gate_exp.data(), vector_layout)};
                exp_op->op = std::make_unique<allspark::aclib::ExpOp>(exp_op->inputs, exp_op->outputs, allspark::aclib::ExpAttrs{}, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(exp_op))) return false;
                void * previous = step ? (char *) states.data() + (step - 1) * state_bytes : (char *) dst->src[5]->data + batch * state_bytes;
                auto mul_op = std::make_unique<ggml_allspark_inflight_op>();
                mul_op->inputs = {ggml_allspark_bind_aclib_tensor(dtype, previous, matrix_layout),
                                  ggml_allspark_bind_aclib_tensor(dtype, gate_exp.data(), vector_layout)};
                mul_op->outputs = {ggml_allspark_bind_aclib_tensor(dtype, decayed.data(), matrix_layout)};
                mul_op->op = std::make_unique<allspark::aclib::MulOp>(mul_op->inputs, mul_op->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(mul_op))) return false;
                auto fused = std::make_unique<ggml_allspark_inflight_op>();
                fused->inputs = {
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) packed_query.data() + step * heads * row_bytes, single_activation),
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) packed_key.data() + step * heads * row_bytes, single_activation),
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) packed_value.data() + step * heads * row_bytes, single_activation),
                    ggml_allspark_bind_aclib_tensor(dtype, zero_gate.data(), single_gate),
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->src[4]->data + (batch * steps + step) * heads * sizeof(float), single_gate),
                    ggml_allspark_bind_aclib_tensor(dtype, decayed.data(), state),
                };
                fused->outputs = {
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->data + (batch * steps + step) * heads * row_bytes, single_activation),
                    ggml_allspark_bind_aclib_tensor(dtype, (char *) states.data() + step * state_bytes, state),
                };
                fused->op = std::make_unique<allspark::aclib::FusedRecurrentGatedDeltaRuleOp>(fused->inputs, fused->outputs,
                    allspark::aclib::FusedRecurrentGatedDeltaRuleAttrs(0.0f, false, false), ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(fused))) return false;
            }
        } else {
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {
            ggml_allspark_bind_aclib_tensor(dtype, packed_query.data(), activation),
            ggml_allspark_bind_aclib_tensor(dtype, packed_key.data(), activation),
            ggml_allspark_bind_aclib_tensor(dtype, packed_value.data(), activation),
            ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->src[3]->data + batch * steps * heads * sizeof(float), gate),
            ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->src[4]->data + batch * steps * heads * sizeof(float), gate),
            ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->src[5]->data + batch * state_bytes, state),
        };
        pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, (char *) dst->data + batch * activation_bytes, activation),
                            ggml_allspark_bind_aclib_tensor(dtype, states.data(), all_states)};
        pending->op = std::make_unique<allspark::aclib::FusedRecurrentGatedDeltaRuleOp>(pending->inputs, pending->outputs,
            allspark::aclib::FusedRecurrentGatedDeltaRuleAttrs(0.0f, false, false), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        }
        for (int64_t slot = 0; slot < std::min(slots, steps); ++slot) {
            void * target = (char *) dst->data + batches * activation_bytes + (slot * batches + batch) * state_bytes;
            const void * source = (char *) states.data() + (steps - 1 - slot) * state_bytes;
            if (!ggml_allspark_check(ctx.memcpy_async(target, source, state_bytes, rtMemcpyDeviceToDevice, ctx.stream),
                    "gated snapshot copy", ctx.device)) return false;
        }
    }
    packed_query.allow_release(); packed_key.allow_release(); packed_value.allow_release(); states.allow_release();
    if (vector_gate) { gate_exp.allow_release(); decayed.allow_release(); zero_gate.allow_release(); }
    return true;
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
    const bool legacy = dst->op == GGML_OP_CLAMP || (dst->op == GGML_OP_UNARY && ggml_get_unary_op(dst) == GGML_UNARY_OP_ABS);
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
 * @brief Enqueues natural logarithm on the backend stream.
 *
 * Uses floating-point input and output of the same shape and type.
 * @param ctx The backend context owning the stream.
 * @param dst The LOG output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_log(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::LogOp>(ctx, dst, plan, allspark::aclib::LogAttrs{});
}

/**
 * @brief Checks whether a REPEAT node can be represented by ACLIB.
 *
 * @param dst The repeat output and its source tensor.
 * @return True if the repeat metadata is supported.
 */
bool ggml_allspark_supports_repeat(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type) return false;
    switch (dst->type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_I16: case GGML_TYPE_I32: break;
        default: return false;
    }
    const auto * src = dst->src[0];
    if (ggml_is_empty(dst)) return true;
    if (ggml_is_empty(src)) return false;
    const size_t size = ggml_type_size(src->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] <= 0 || dst->ne[axis] <= 0 || dst->ne[axis] % src->ne[axis] ||
            src->nb[axis] % size || src->nb[axis] / size > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues four-dimensional tensor repetition on the backend stream.
 *
 * Write directly to a disjoint contiguous output. Otherwise, stage the
 * result until the stream has consumed the source, then copy it back.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The repeat output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_repeat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_repeat(dst)) return false;
    if (ggml_is_empty(dst)) return true;
    using allspark::aclib::DataType;
    DataType dtype = DataType::kDefault;
    switch (dst->type) {
        case GGML_TYPE_F32: dtype = DataType::kFloat32; break;
        case GGML_TYPE_F16: dtype = DataType::kFloat16; break;
        case GGML_TYPE_BF16: dtype = DataType::kBfloat16; break;
        case GGML_TYPE_I16: dtype = DataType::kInt16; break;
        case GGML_TYPE_I32: dtype = DataType::kInt32; break;
        default: return false;
    }
    const auto * src = dst->src[0];
    const size_t element_size = ggml_type_size(src->type);
    ggml_allspark_tensor_layout source_layout, output_layout;
    std::vector<int64_t> repeats;
    int64_t stride = ggml_nelements(dst);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        source_layout.append(src->ne[axis], src->nb[axis] / element_size);
        stride /= dst->ne[axis];
        output_layout.append(dst->ne[axis], stride);
        repeats.push_back(dst->ne[axis] / src->ne[axis]);
    }
    size_t source_span = 0, output_span = 0;
    if (!ggml_allspark_nbytes(src, source_span) || !ggml_allspark_nbytes(dst, output_span)) return false;
    const bool contiguous = ggml_is_contiguous(dst);
    const bool stage = !contiguous || ggml_allspark_ranges_overlap(src->data, source_span, dst->data, output_span);
    ggml_allspark_pool_alloc temporary(ctx);
    if (stage && !temporary.alloc(ggml_nelements(dst) * element_size, GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) return false;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, source_layout)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, stage ? temporary.data() : dst->data, output_layout)};
    pending->op = std::make_unique<allspark::aclib::RepeatOp>(pending->inputs, pending->outputs,
        allspark::aclib::RepeatAttrs(repeats), ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (stage) {
        const size_t count = ggml_nelements(dst);
        for (size_t index = 0; index < count;) {
            int64_t i0, i1, i2, i3;
            ggml_unravel_index(dst, index, &i0, &i1, &i2, &i3);
            const size_t amount = contiguous ? count : (dst->nb[0] == element_size ? dst->ne[0] : 1);
            char * out = static_cast<char *>(dst->data) + i0 * dst->nb[0] + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
            const char * in = static_cast<const char *>(temporary.data()) + index * element_size;
            if (!ggml_allspark_check(ctx.memcpy_async(out, in, amount * element_size, rtMemcpyDeviceToDevice, ctx.stream),
                    "repeat output copyback", ctx.device)) return false;
            index += amount;
        }
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Checks whether a full SUM node is representable by ACLIB.
 * @param dst The scalar sum output and source tensor.
 * @return True for supported metadata.
 */
bool ggml_allspark_supports_sum(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type || ggml_nelements(dst) != 1) return false;
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) return false;
    const auto * src = dst->src[0];
    const size_t size = ggml_type_size(src->type);
    if (src->type != GGML_TYPE_F32 && src->nb[0] != size && !ggml_is_empty(src)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] < 0 || src->nb[axis] % size || src->nb[axis] / size > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues a full SUM or zero for an empty reduction domain.
 *
 * Workspace is borrowed from the stream pool and kept through execution.
 * @param ctx The backend context owning the stream and pool.
 * @param dst The scalar sum output and source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_sum(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_sum(dst)) return false;
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const DataType dtype = dst->type == GGML_TYPE_F32 ? DataType::kFloat32 :
        dst->type == GGML_TYPE_F16 ? DataType::kFloat16 : DataType::kBfloat16;
    const bool empty = ggml_is_empty(src);
    size_t source_span = 0;
    if (!ggml_allspark_nbytes(src, source_span)) return false;
    const size_t size = ggml_type_size(src->type);
    const bool stage = !empty && ggml_allspark_ranges_overlap(src->data, source_span, dst->data, size);
    ggml_allspark_pool_alloc temporary(ctx);
    if (stage && !temporary.alloc(size, GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) return false;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    if (!empty) {
        ggml_allspark_tensor_layout layout;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) layout.append(src->ne[axis], src->nb[axis] / size);
        pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, layout)};
    }
    pending->outputs = {std::make_shared<Tensor>(dtype, empty ? std::vector<int64_t>{1} : std::vector<int64_t>{},
        std::shared_ptr<void>(stage ? temporary.data() : dst->data, [](void *) {}))};
    if (empty) pending->op = std::make_unique<ZerosOp>(pending->inputs, pending->outputs, ZerosAttrs{}, ctx.aclib);
    else pending->op = std::make_unique<SumOp>(pending->inputs, pending->outputs, SumAttrs{}, ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (stage && !ggml_allspark_check(ctx.memcpy_async(dst->data, temporary.data(), size, rtMemcpyDeviceToDevice, ctx.stream),
            "sum output copyback", ctx.device)) return false;
    temporary.allow_release();
    return true;
}

/**
 * @brief Checks a PAD node against its ACLIB contract.
 * @param dst The pad output and source tensor.
 * @return True for representable supported metadata.
 */
bool ggml_allspark_supports_pad(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32) return false;
    const auto * src = dst->src[0];
    if (ggml_is_empty(dst)) return true;
    const bool circular = ggml_get_op_params_i32(dst, 8) != 0;
    if (circular && ggml_is_empty(src)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        const int64_t left = ggml_get_op_params_i32(dst, axis * 2);
        const int64_t right = ggml_get_op_params_i32(dst, axis * 2 + 1);
        if (circular && (left < 0 || right < 0)) return false;
        if (src->ne[axis] < 0 || dst->ne[axis] != src->ne[axis] + left + right || dst->ne[axis] <= 0 ||
            src->nb[axis] % sizeof(float) || src->nb[axis] / sizeof(float) > INT64_MAX) return false;
        if (!ggml_is_empty(src) && src->ne[axis] + std::min<int64_t>(left, 0) + std::min<int64_t>(right, 0) <= 0) return false;
    }
    return true;
}

/**
 * @brief Enqueues PAD or Zeros for an empty constant-mode source.
 *
 * The caller provides a supported F32 node and output storage.
 * @param ctx The backend context owning the stream and pool.
 * @param dst The pad output and source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_pad(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_pad(dst)) return false;
    if (ggml_is_empty(dst)) return true;
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const bool empty = ggml_is_empty(src);
    size_t source_span = 0, output_span = 0;
    if (!ggml_allspark_nbytes(src, source_span) || !ggml_allspark_nbytes(dst, output_span)) return false;
    const bool contiguous = ggml_is_contiguous(dst);
    const bool stage = !contiguous || (!empty && ggml_allspark_ranges_overlap(src->data, source_span, dst->data, output_span));
    ggml_allspark_pool_alloc temporary(ctx);
    if (stage && !temporary.alloc(ggml_nelements(dst) * sizeof(float), GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) return false;
    ggml_allspark_tensor_layout source_layout, output_layout;
    std::vector<int64_t> pads;
    int64_t stride = ggml_nelements(dst);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        if (!empty) source_layout.append(src->ne[axis], src->nb[axis] / sizeof(float));
        stride /= dst->ne[axis];
        output_layout.append(dst->ne[axis], stride);
    }
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        pads.push_back(ggml_get_op_params_i32(dst, 2 * axis));
        pads.push_back(ggml_get_op_params_i32(dst, 2 * axis + 1));
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    if (!empty) pending->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, src->data, source_layout)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, stage ? temporary.data() : dst->data, output_layout)};
    if (empty) pending->op = std::make_unique<ZerosOp>(pending->inputs, pending->outputs, ZerosAttrs{}, ctx.aclib);
    else pending->op = std::make_unique<PadOp>(pending->inputs, pending->outputs,
        PadAttrs(pads, ggml_get_op_params_i32(dst, 8) ? "circular" : "constant", 0.0), ctx.aclib);
    temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (stage) {
        const size_t count = ggml_nelements(dst);
        for (size_t index = 0; index < count;) {
            int64_t i0, i1, i2, i3;
            ggml_unravel_index(dst, index, &i0, &i1, &i2, &i3);
            const size_t amount = contiguous ? count : (dst->nb[0] == sizeof(float) ? dst->ne[0] : 1);
            char * out = static_cast<char *>(dst->data) + i0 * dst->nb[0] + i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
            const char * in = static_cast<const char *>(temporary.data()) + index * sizeof(float);
            if (!ggml_allspark_check(ctx.memcpy_async(out, in, amount * sizeof(float), rtMemcpyDeviceToDevice, ctx.stream),
                    "pad output copyback", ctx.device)) return false;
            index += amount;
        }
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Checks a row-wise ARGMAX node against the batch contract.
 * @param dst The I32 index output and F32 matrix source.
 * @return True for supported nonempty metadata.
 */
bool ggml_allspark_supports_argmax(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_I32 || dst->src[0]->type != GGML_TYPE_F32) return false;
    const auto * src = dst->src[0];
    return src->ne[0] > 0 && src->ne[0] <= INT32_MAX && src->ne[1] > 0 && src->ne[2] == 1 && src->ne[3] == 1 &&
        src->nb[0] == sizeof(float) && dst->ne[0] == src->ne[1] && dst->ne[1] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src->ne[1] <= INT64_MAX / src->ne[0] / int64_t(sizeof(float));
}

/**
 * @brief Enqueues row-wise ARGMAX with last-maximum tie semantics.
 *
 * Rows are reversed on the stream and indices mapped back to ggml order.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The I32 index output and F32 matrix source.
 * @return True if all operations were queued, false otherwise.
 * @note NaN input is outside the batch contract.
 */
bool ggml_allspark_argmax(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_argmax(dst)) return false;
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const size_t width = src->ne[0], rows = src->ne[1];
    ggml_allspark_pool_alloc reversed(ctx), indices(ctx), constants(ctx), result(ctx);
    if (!reversed.alloc(width * rows * sizeof(float), GGML_ALLSPARK_WORKSPACE_ALIGNMENT) ||
        !indices.alloc(rows * sizeof(int32_t), GGML_ALLSPARK_WORKSPACE_ALIGNMENT) ||
        !constants.alloc(rows * sizeof(int32_t), GGML_ALLSPARK_WORKSPACE_ALIGNMENT) ||
        !result.alloc(rows * sizeof(int32_t), GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) return false;
    reversed.defer_release();
    indices.defer_release();
    constants.defer_release();
    result.defer_release();
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < width; ++column) {
            const char * in = static_cast<const char *>(src->data) + row * src->nb[1] + (width - 1 - column) * sizeof(float);
            char * out = static_cast<char *>(reversed.data()) + (row * width + column) * sizeof(float);
            if (!ggml_allspark_check(ctx.memcpy_async(out, in, sizeof(float), rtMemcpyDeviceToDevice, ctx.stream),
                    "argmax reverse copy", ctx.device)) return false;
        }
    }
    auto input = std::make_shared<Tensor>(DataType::kFloat32, std::vector<int64_t>{int64_t(rows), int64_t(width)},
        std::shared_ptr<void>(reversed.data(), [](void *) {}));
    auto index = std::make_shared<Tensor>(DataType::kInt32, std::vector<int64_t>{int64_t(rows)},
        std::shared_ptr<void>(indices.data(), [](void *) {}));
    auto constant = std::make_shared<Tensor>(DataType::kInt32, std::vector<int64_t>{int64_t(rows)},
        std::shared_ptr<void>(constants.data(), [](void *) {}));
    auto output = std::make_shared<Tensor>(DataType::kInt32, std::vector<int64_t>{int64_t(rows)},
        std::shared_ptr<void>(result.data(), [](void *) {}));
    auto argmax = std::make_unique<ggml_allspark_inflight_op>();
    argmax->inputs = {input};
    argmax->outputs = {index};
    argmax->op = std::make_unique<ArgmaxOp>(argmax->inputs, argmax->outputs, ArgmaxAttrs(-1, false), ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(argmax))) return false;
    auto full = std::make_unique<ggml_allspark_inflight_op>();
    full->scalars = {Scalar(int64_t(width - 1))};
    full->outputs = {constant};
    full->op = std::make_unique<FullOp>(full->scalars, full->outputs, FullAttrs{}, ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(full))) return false;
    auto subtract = std::make_unique<ggml_allspark_inflight_op>();
    subtract->inputs = {constant, index};
    subtract->outputs = {output};
    subtract->op = std::make_unique<SubOp>(subtract->inputs, subtract->outputs, SubAttrs(1.0), ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(subtract))) return false;
    for (size_t row = 0; row < rows; ++row) {
        if (!ggml_allspark_check(ctx.memcpy_async(static_cast<char *>(dst->data) + row * dst->nb[0],
                static_cast<const char *>(result.data()) + row * sizeof(int32_t), sizeof(int32_t), rtMemcpyDeviceToDevice, ctx.stream),
                "argmax index copyback", ctx.device)) return false;
    }
    reversed.allow_release();
    indices.allow_release();
    constants.allow_release();
    result.allow_release();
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
        case GGML_OP_DUP:
            return ggml_are_same_shape(dst, src);
        case GGML_OP_SQRT:
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                ggml_are_same_shape(dst, src);
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            return dst->type == GGML_TYPE_F32 && ggml_are_same_shape(dst, src);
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
 * @brief Submits a same-type logical tensor copy.
 *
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

/**
 * @brief Submits F32 row layer normalization without affine inputs.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    float eps;
    memcpy(&eps, dst->op_params, sizeof(eps));
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::LayerNormOp>(
        ctx, dst, allspark::aclib::LayerNormAttrs({dst->ne[0]}, eps, false, false));
}

/**
 * @brief Submits F32 row RMS normalization without weights.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_rms_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    float eps;
    memcpy(&eps, dst->op_params, sizeof(eps));
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::RmsNormOp>(
        ctx, dst, allspark::aclib::RmsNormAttrs({dst->ne[0]}, eps));
}
