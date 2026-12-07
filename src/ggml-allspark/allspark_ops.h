#pragma once

#include "common.h"
#include "op_tensor.h"

/**
 * @brief Submits an ADD operation (dst = src0 + src1) to the backend stream.
 *
 * Supports the same storage type for both inputs and the output: F32, F16,
 * or BF16. Mixed-type ADD is currently unsupported. An exact alias of src0
 * with disjoint src1 storage uses the explicit in-place operator if available.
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
 * @brief Prepares the operand layouts and submits a binary element-wise node.
 *
 * Checks device ownership, storage bounds and element alignment using the
 * spans from layout preparation before dispatching the operation.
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
        if (!ggml_allspark_tensor_storage(tensors[i], ctx.device, plan.span_bytes[i]) ||
            (uintptr_t) tensors[i]->data % plan.element_sizes[i]) {
            GGML_LOG_ERROR("AllSpark: invalid storage for %s operand of %s on device %d\n",
                           i == 2 ? "output" : (i == 0 ? "src0" : "src1"), dst->name, ctx.device);
            return false;
        }
    }
    return binary_op(ctx, dst, plan);
}
