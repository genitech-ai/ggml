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
 * @brief Submits element-wise multiplication with ACLIB broadcasting.
 * @param ctx Backend context owning the stream.
 * @param dst Multiplication destination and sources.
 * @param plan Prepared operand descriptors.
 * @return True when queued, false on submission failure.
 * @pre The binary wrapper prepared the operand layouts.
 */
bool ggml_allspark_mul(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits element-wise subtraction with alpha equal to one.
 * @param ctx Backend context owning the stream.
 * @param dst Subtraction destination and sources.
 * @param plan Prepared operand descriptors including strides.
 * @return True when queued, false on submission failure.
 * @pre The binary wrapper prepared the operand layouts.
 */
bool ggml_allspark_sub(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits floating-point division with ggml repetition semantics.
 *
 * @param ctx Backend context owning the stream.
 * @param dst The quotient with dividend and divisor in source order.
 * @param plan Validated layouts and the path chosen before output staging.
 * @return True on successful submission.
 */
bool ggml_allspark_div(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan);

/**
 * @brief Submits absolute value for F32, F16 or BF16 tensors.
 *
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The ABS node with a row-contiguous input and output.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_abs(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits sigmoid with the shared unary descriptor and staging path.
 * Requires nonempty, same-shape F32, F16 or BF16 input and output.
 * Noncontiguous or overlapping output is staged and copied back.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Sigmoid destination and input.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_sigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits SiLU with the shared unary descriptor and staging path.
 * Requires nonempty, same-shape F32, F16 or BF16 input and output.
 * Noncontiguous or overlapping output is staged and copied back.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst SiLU destination and input.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_silu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits Softplus with beta 1 and threshold 20.
 * Requires nonempty, same-shape F32, F16 or BF16 input and output.
 * Noncontiguous or overlapping output is staged and copied back.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Softplus destination and input.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_softplus(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits GELU using the tanh approximation.
 * Requires nonempty, same-shape F32, F16 or BF16 input and output.
 * Noncontiguous or overlapping output is staged and copied back.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst GELU destination and input.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_gelu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits natural exponentiation with the shared unary path.
 * Requires nonempty, same-shape F32, F16 or BF16 input and output.
 * Noncontiguous or overlapping output is staged and copied back.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Exponential destination and input.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_exp(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits CLAMP, preserving ACLIB NaN propagation.
 *
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The CLAMP node with ordered lower and upper bounds.
 * @return True if the operation and any copyback were queued.
 */
bool ggml_allspark_clamp(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Prepares the operand layouts and submits a binary element-wise node.
 *
 * ADD retains its existing storage checks. Other binary operations use a
 * stream-ordered temporary output when an input overlaps the destination.
 *
 * @tparam binary_op The submission function for the dispatched operation.
 * @param ctx The backend context owning the execution stream.
 * @param dst The destination tensor with its two sources.
 * @return False on invalid layouts, allocation or submission failure.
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
    const bool check_storage = dst->op == GGML_OP_ADD || dst->op == GGML_OP_DIV;
    for (size_t i = 0; check_storage && i < tensors.size(); ++i) {
        if (!ggml_allspark_tensor_storage(tensors[i], ctx.device, plan.span_bytes[i]) ||
            (uintptr_t) tensors[i]->data % plan.element_sizes[i]) {
            GGML_LOG_ERROR("AllSpark: invalid storage for %s operand of %s on device %d\n",
                           i == 2 ? "output" : (i == 0 ? "src0" : "src1"), dst->name, ctx.device);
            return false;
        }
    }
    if (dst->op != GGML_OP_ADD &&
        (ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[0]->data, plan.span_bytes[0]) ||
         ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[1]->data, plan.span_bytes[1]))) {
        ggml_allspark_pool_alloc temporary(ctx);
        if (!temporary.alloc(plan.span_bytes[2], GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        temporary.defer_release();
        if (!ggml_allspark_check(ctx.memcpy_async(temporary.data(), dst->data, plan.span_bytes[2],
                                                 rtMemcpyDeviceToDevice, ctx.stream), "binary output staging", ctx.device)) {
            return false;
        }
        // Keep aliased division on DivOp even though the staged output is disjoint.
        plan.use_div_true = false;
        ggml_tensor staged = *dst;
        staged.data = temporary.data();
        if (!binary_op(ctx, &staged, plan) ||
            !ggml_allspark_check(ctx.memcpy_async(dst->data, temporary.data(), plan.span_bytes[2],
                                                 rtMemcpyDeviceToDevice, ctx.stream), "binary output copyback", ctx.device)) {
            return false;
        }
        temporary.allow_release();
        return true;
    }
    return binary_op(ctx, dst, plan);
}
