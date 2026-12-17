#pragma once

#include "common.h"
#include "op_tensor.h"

/**
 * @brief Checks the currently implemented floating-point matrix multiplication paths.
 * @param dst The matrix multiplication node and its two inputs.
 * @return True for representable F32, F16 and BF16 matrices.
 */
bool ggml_allspark_supports_mul_mat(const ggml_tensor * dst);

/**
 * @brief Submits batched floating-point matrix multiplication using Mm or Matmul.
 * @param ctx The backend context owning the stream.
 * @param dst The supported matrix multiplication node.
 * @return True if all matrix products were submitted.
 */
bool ggml_allspark_mul_mat(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether an ARANGE node has a representable ACLIB sequence.
 * @param dst The F32 sequence output and its scalar parameters.
 * @return True when its length and scalar parameters can be submitted.
 */
bool ggml_allspark_supports_arange(const ggml_tensor * dst);

/**
 * @brief Enqueues a one-dimensional F32 sequence on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported ARANGE output and its scalar parameters.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_arange(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether a non-inplace FILL node matches FullLike.
 * @param dst The fill output and its source tensor.
 * @return True for supported nonempty F32 and F16 tensors.
 */
bool ggml_allspark_supports_fill(const ggml_tensor * dst);

/**
 * @brief Enqueues a non-inplace constant fill on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported FILL output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_fill(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks the implemented gated recurrent paths.
 * @param dst The recurrent node and its input tensors.
 * @return True for representable F32 inputs without replay state.
 */
bool ggml_allspark_supports_gated_delta_net(const ggml_tensor * dst);

/**
 * @brief Submits gated recurrent batches and copies snapshots.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported recurrent output node.
 * @return True if all operations were queued successfully.
 */
bool ggml_allspark_gated_delta_net(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether an SSM_CONV node matches the sliding-window contract.
 * @param dst The convolution output and its two F32 sources.
 * @return True for representable sliding-window inputs.
 */
bool ggml_allspark_supports_ssm_conv(const ggml_tensor * dst);

/**
 * @brief Enqueues a channelwise sliding-window dot product using Einsum.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported SSM_CONV output and its sources.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_ssm_conv(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks an in-place SET node's destination view and input metadata.
 * @param dst The SET output and its sources.
 * @return True when the requested rows are valid and nonoverlapping.
 */
bool ggml_allspark_supports_set(const ggml_tensor * dst);

/**
 * @brief Enqueues an in-place SET using a staged input and row copies.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported SET node.
 * @return True if all copies were submitted, false otherwise.
 */
bool ggml_allspark_set(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether CONCAT tensors have representable byte or scalar layouts.
 * @param dst The concatenation output and two inputs.
 * @return True for supported shapes, types and strides.
 */
bool ggml_allspark_supports_concat(const ggml_tensor * dst);

/**
 * @brief Enqueues CONCAT, materializing strided inputs where needed.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported CONCAT output and two inputs.
 * @return True if all operations were submitted, false otherwise.
 */
bool ggml_allspark_concat(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Enqueues natural logarithm on the backend stream.
 *
 * Uses floating-point input and output of the same shape and type.
 * @param ctx The backend context owning the stream.
 * @param dst The LOG output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_log(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether a REPEAT node can be represented by ACLIB.
 *
 * @param dst The repeat output and its source tensor.
 * @return True if the repeat metadata is supported.
 */
bool ggml_allspark_supports_repeat(const ggml_tensor * dst);

/**
 * @brief Enqueues four-dimensional tensor repetition on the backend stream.
 *
 * The source and destination must satisfy ggml_allspark_supports_repeat.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The repeat output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_repeat(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether a single-input operation has representable metadata.
 *
 * @param dst The graph node and its source.
 * @return True for the supported type, shape and stride combinations.
 */
bool ggml_allspark_supports_single(const ggml_tensor * dst);

/**
 * @brief Submits a row reduction with a retained last axis.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SUM_ROWS node with an F32 source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sum_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether a full SUM node is representable by ACLIB.
 * @param dst The scalar sum output and source tensor.
 * @return True for supported metadata.
 */
bool ggml_allspark_supports_sum(const ggml_tensor * dst);

/**
 * @brief Enqueues a full SUM or zero for an empty reduction domain.
 *
 * Workspace is borrowed from the stream pool and kept through execution.
 * @param ctx The backend context owning the stream and pool.
 * @param dst The scalar sum output and source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_sum(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a PAD node against its ACLIB contract.
 * @param dst The pad output and source tensor.
 * @return True for representable supported metadata.
 */
bool ggml_allspark_supports_pad(const ggml_tensor * dst);

/**
 * @brief Enqueues PAD or Zeros for an empty constant-mode source.
 *
 * The caller provides a supported F32 node and output storage.
 * @param ctx The backend context owning the stream and pool.
 * @param dst The pad output and source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_pad(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a row-wise ARGMAX node against the batch contract.
 * @param dst The I32 index output and F32 matrix source.
 * @return True for supported nonempty metadata.
 */
bool ggml_allspark_supports_argmax(const ggml_tensor * dst);

/**
 * @brief Enqueues row-wise ARGMAX with last-maximum tie semantics.
 *
 * Rows are reversed on the stream and indices mapped back to ggml order.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The I32 index output and F32 matrix source.
 * @return True if all operations were queued, false otherwise.
 * @note NaN input is outside the batch contract.
 */
bool ggml_allspark_argmax(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits a same-type logical tensor copy.
 *
 * @param ctx Backend context owning the stream and pool.
 * @param dst DUP node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_dup(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits a same-type elementwise square root.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SQRT node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sqrt(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits F32 row layer normalization without affine inputs.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits F32 row RMS normalization without weights.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_rms_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
 * @brief Submits a sigmoid node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits a SiLU node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_silu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits softplus with beta one and threshold twenty.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_softplus(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits GELU using its tanh approximation.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_gelu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits an exponential node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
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
