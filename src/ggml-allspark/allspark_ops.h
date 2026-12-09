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
 * @brief Submits element-wise multiplication on the backend stream.
 *
 * The descriptors refer to existing device storage until stream completion.
 * @param ctx The backend context owning the stream.
 * @param dst The multiplication node and its operands.
 * @param plan The prepared binary layouts and types.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_mul(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits element-wise subtraction with alpha equal to one.
 *
 * The descriptors refer to existing device storage until stream completion.
 * @param ctx The backend context owning the stream.
 * @param dst The subtraction node and its operands.
 * @param plan The prepared binary layouts and types.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_sub(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Prepares the operand layouts and submits a binary element-wise node.
 *
 * ADD checks device ownership, storage bounds and element alignment using the
 * spans from layout preparation. Other binary operations submit their prepared
 * layouts without imposing ADD-specific storage restrictions. When output
 * overlaps an input, they queue computation into a pool buffer and copy the
 * logical output back on the same stream.
 *
 * @tparam binary_op The submission function for the dispatched operation.
 * @param ctx The backend context owning the execution stream.
 * @param dst The destination tensor with its two sources.
 * @return False on invalid layouts or storage, otherwise the submission result.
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
    const std::array<const ggml_tensor *, 3> tensors = { dst->src[0], dst->src[1], dst };
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (dst->op == GGML_OP_ADD && (!ggml_allspark_tensor_storage(tensors[i], ctx.device, plan.span_bytes[i]) ||
            (uintptr_t) tensors[i]->data % plan.element_sizes[i])) {
            GGML_LOG_ERROR("AllSpark: invalid storage for %s operand of %s on device %d\n",
                           i == 2 ? "output" : (i == 0 ? "src0" : "src1"), dst->name, ctx.device);
            return false;
        }
    }
    if (dst->op == GGML_OP_ADD) {
        return binary_op(ctx, dst, plan);
    }
    std::array<size_t, 3> spans{};
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!ggml_allspark_nbytes(tensors[i], spans[i])) return false;
    }
    if (!ggml_allspark_ranges_overlap(dst->data, spans[2], dst->src[0]->data, spans[0]) &&
        !ggml_allspark_ranges_overlap(dst->data, spans[2], dst->src[1]->data, spans[1])) {
        return binary_op(ctx, dst, plan);
    }
    ggml_allspark_pool_alloc temporary(ctx);
    if (!temporary.alloc(spans[2], GGML_ALLSPARK_WORKSPACE_ALIGNMENT)) return false;
    ggml_tensor temporary_dst = *dst;
    temporary_dst.data = temporary.data();
    temporary.defer_release();
    if (!binary_op(ctx, &temporary_dst, plan)) return false;
    const size_t item_size = plan.element_sizes[2];
    const int64_t chunk_elements = dst->nb[0] == item_size ? dst->ne[0] : 1;
    const size_t chunk_bytes = size_t(chunk_elements) * item_size;
    for (int64_t index3 = 0; index3 < dst->ne[3]; ++index3) {
        for (int64_t index2 = 0; index2 < dst->ne[2]; ++index2) {
            for (int64_t index1 = 0; index1 < dst->ne[1]; ++index1) {
                for (int64_t index0 = 0; index0 < dst->ne[0]; index0 += chunk_elements) {
                    const size_t offset = index0 * dst->nb[0] + index1 * dst->nb[1] +
                                          index2 * dst->nb[2] + index3 * dst->nb[3];
                    if (!ggml_allspark_check(ctx.memcpy_async((char *) dst->data + offset,
                            (const char *) temporary.data() + offset, chunk_bytes,
                            rtMemcpyDeviceToDevice, ctx.stream), "rtMemcpyAsync D2D", ctx.device)) return false;
                }
            }
        }
    }
    temporary.allow_release();
    return true;
}
