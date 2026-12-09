#pragma once

#include "common.h"
#include "op_tensor.h"

/**
 * @brief Submits an ADD operation (dst = src0 + src1) to the backend stream.
 *
 * Supports the same storage type for both inputs and the output: F32, F16,
 * or BF16. Mixed-type ADD is currently unsupported. An exact alias of src0
 * with disjoint src1 storage uses the explicit in-place operator.
 * Other output overlaps are rejected before submission.
 *
 * @param ctx The backend context owning the stream and temporary memory pool.
 * @param dst The ADD destination tensor with its two sources.
 * @param plan The validated types, layouts and spans for this node.
 * @return True if the operation was queued, false on a reported failure.
 *
 * @pre The binary wrapper has validated the layouts, type mappings and storage.
 *
 * @note Submission does not imply device completion. Deferred resources from
 * a failed submission remain owned by the backend until stream completion.
 */
bool ggml_allspark_add(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits an element-wise multiplication to the backend stream.
 *
 * Uses the prepared binary layouts and ACLIB mixed-dtype rules.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The multiplication destination and its two sources.
 * @param plan The prepared operand types and layouts.
 * @return True if queued successfully, false otherwise.
 * @note The backend retains descriptors until stream completion.
 */
bool ggml_allspark_mul(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits an element-wise subtraction to the backend stream.
 *
 * Uses the prepared binary layouts and an alpha of one.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The subtraction destination and its two sources.
 * @param plan The prepared operand types and layouts.
 * @return True if queued successfully, false otherwise.
 * @note The backend retains descriptors until stream completion.
 */
bool ggml_allspark_sub(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Prepares the operand layouts and submits a binary element-wise node.
 *
 * Prepares descriptors for all binary operations. ADD additionally checks
 * device ownership, storage bounds and alignment before dispatch. Other
 * binary operations stage overlapping outputs and copy them back on stream.
 *
 * @tparam binary_op The submission function for the dispatched operation.
 * @param ctx The backend context owning the execution stream.
 * @param dst The destination tensor with its two sources.
 * @return False on invalid layouts or rejected ADD storage, otherwise the submission result.
 *
 * @note The layout plan is valid only for the duration of the callback.
 */
template <auto binary_op>
static bool ggml_allspark_binary_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_binary_plan plan;
    if (!ggml_allspark_prepare_binary(dst, plan)) {
        GGML_LOG_ERROR("AllSpark: invalid operand layout or type for %s\n", dst ? dst->name : "(null)");
        return false;
    }
    if (dst->op == GGML_OP_ADD) {
        const std::array<const ggml_tensor *, 3> tensors = { dst->src[0], dst->src[1], dst };
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!ggml_allspark_tensor_storage(tensors[i], ctx.device, plan.span_bytes[i]) ||
                (uintptr_t) tensors[i]->data % plan.element_sizes[i]) {
                GGML_LOG_ERROR("AllSpark: invalid storage for %s operand of %s on device %d\n",
                               i == 2 ? "output" : (i == 0 ? "src0" : "src1"), dst->name, ctx.device);
                return false;
            }
        }
        return binary_op(ctx, dst, plan);
    }
    const bool overlap = ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[0]->data, plan.span_bytes[0]) ||
                         ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[1]->data, plan.span_bytes[1]);
    if (!overlap) {
        return binary_op(ctx, dst, plan);
    }
    ggml_allspark_pool_alloc temporary(ctx);
    if (!temporary.alloc(plan.span_bytes[2], GGML_ALLSPARK_ALIGNMENT)) {
        return false;
    }
    temporary.defer_release();
    ggml_tensor staged = *dst;
    staged.data = temporary.data();
    if (!binary_op(ctx, &staged, plan)) {
        return false;
    }
    const size_t element_size = plan.element_sizes[2];
    const bool contiguous_row = dst->nb[0] == element_size;
    const int64_t blocks = contiguous_row ? 1 : dst->ne[0];
    const size_t block_bytes = contiguous_row ? (size_t) dst->ne[0] * element_size : element_size;
    for (int64_t dim3 = 0; dim3 < dst->ne[3]; ++dim3) {
        for (int64_t dim2 = 0; dim2 < dst->ne[2]; ++dim2) {
            for (int64_t dim1 = 0; dim1 < dst->ne[1]; ++dim1) {
                for (int64_t dim0 = 0; dim0 < blocks; ++dim0) {
                    const size_t offset = dim0 * dst->nb[0] + dim1 * dst->nb[1] + dim2 * dst->nb[2] + dim3 * dst->nb[3];
                    if (!ggml_allspark_check(ctx.memcpy_async((char *) dst->data + offset,
                            (char *) staged.data + offset, block_bytes, rtMemcpyDeviceToDevice, ctx.stream),
                            "rtMemcpyAsync binary output", ctx.device)) {
                        return false;
                    }
                }
            }
        }
    }
    temporary.allow_release();
    return true;
}
