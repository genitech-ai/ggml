#pragma once

#include "common.h"

/**
 * @brief Checks XIELU metadata and recoverable raw attributes.
 * @param dst XIELU output and input metadata.
 * @return True when the node can be submitted.
 */
bool ggml_allspark_supports_xielu(const ggml_tensor * dst);

/**
 * @brief Enqueues XIELU with conversion and bounded tiles as needed.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Supported XIELU output and input.
 * @return True if all work was submitted.
 */
bool ggml_allspark_xielu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks ADD_ID types, shapes and row strides.
 * @param dst Indexed addition node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_add_id(const ggml_tensor * dst);

/**
 * @brief Enqueues indexed row addition.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported ADD_ID node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_add_id(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks IM2COL types, contiguous layouts and attributes.
 * @param dst Window extraction node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_im2col(const ggml_tensor * dst);

/**
 * @brief Enqueues a one- or two-dimensional window extraction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported IM2COL node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_im2col(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks the gated DSV4_HC_PRE path and its descriptors.
 * @param dst Reduction node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_dsv4_hc_pre(const ggml_tensor * dst);

/**
 * @brief Enqueues the gated DSV4_HC_PRE reduction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported DSV4_HC_PRE node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_dsv4_hc_pre(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks DSV4_HC_POST types and tensor descriptors.
 * @param dst Residual mixing node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_dsv4_hc_post(const ggml_tensor * dst);

/**
 * @brief Enqueues DSV4_HC_POST with an optional mixing matrix.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported DSV4_HC_POST node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_dsv4_hc_post(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks GELU_QUICK tensor types and row-contiguous input layouts.
 * @param dst Unary node with independent or in-place output.
 * @return True when ACLIB can represent the node.
 */
bool ggml_allspark_supports_gelu_quick(const ggml_tensor * dst);

/**
 * @brief Enqueues GELU_QUICK with its matching storage variant.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported unary node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_gelu_quick(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks ACC metadata for F32 accumulation into a subview.
 * @param dst The accumulation node and its two inputs.
 * @return True when the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_acc(const ggml_tensor * dst);

/**
 * @brief Enqueues the optional base copy and in-place subview addition.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported ACC node.
 * @return True if all operations were submitted.
 */
bool ggml_allspark_acc(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks outer-product types, batches and matrix descriptors.
 * @param dst Outer-product node and its inputs.
 * @return True when the specified ACLIB paths can represent the node.
 */
bool ggml_allspark_supports_out_prod(const ggml_tensor * dst);

/**
 * @brief Enqueues batchwise matrix products and required input conversions.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported outer-product node.
 * @return True if all operations were submitted.
 */
bool ggml_allspark_out_prod(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks COS metadata for a floating-point input and matching output.
 * @param dst COS node, including its input and optional in-place view.
 * @return True if the descriptors can be submitted.
 */
bool ggml_allspark_supports_cos(const ggml_tensor * dst);

/**
 * @brief Enqueues COS with the matching out-of-place or in-place ACLIB class.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported COS node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_cos(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks ROLL metadata for a nonempty F32 tensor.
 * @param dst ROLL node and its input.
 * @return True if the descriptors can be submitted.
 */
bool ggml_allspark_supports_roll(const ggml_tensor * dst);

/**
 * @brief Enqueues a four-axis ROLL using reversed ggml shifts.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported ROLL node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_roll(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks forward RoPE metadata before buffer allocation.
 *
 * @param dst The NORMAL, NEOX or IMROPE node.
 * @return True if its parameters and layouts can be submitted.
 */
bool ggml_allspark_supports_rope(const ggml_tensor * dst);

/**
 * @brief Rotates one Q or K tensor using token-specific coefficients.
 *
 * @param ctx Backend owning the stream, transfers and temporary storage.
 * @param dst Forward node with F32, F16 or BF16 input and matching output.
 * @return True on submission. Completion requires stream synchronization.
 */
bool ggml_allspark_rope(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a row-wise cumulative sum node for ACLIB submission.
 * @param dst The F32 cumulative sum node.
 * @return True for nonempty row-contiguous input and output.
 */
bool ggml_allspark_supports_cumsum(const ggml_tensor * dst);

/**
 * @brief Enqueues a cumulative sum for each logical input row.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported cumulative sum node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_cumsum(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a continuous F32 softmax node and optional mask.
 * @param dst The softmax node and input.
 * @return True when the node can be represented by ACLIB.
 */
bool ggml_allspark_supports_soft_max(const ggml_tensor * dst);

/**
 * @brief Enqueues F32 softmax with optional mask and in-place output.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported softmax node.
 * @return True if the operation was submitted.
 */
bool ggml_allspark_soft_max(ggml_backend_allspark_context & ctx, ggml_tensor * dst);


/**
 * @brief Checks a packed or split SwiGLU node.
 * @param dst The GLU node and its inputs.
 * @return True for representable packed tensors or split rows.
 */
bool ggml_allspark_supports_swiglu(const ggml_tensor * dst);

/** @brief Checks a GLU node for representable floating point rows.
 * @param dst The GLU node and its inputs.
 * @param split_packed Whether packed input uses two descriptors.
 * @return True if the node can be submitted.
 */
bool ggml_allspark_supports_glu(const ggml_tensor * dst, bool split_packed);

/**
 * @brief Enqueues a packed tensor or split SwiGLU rows.
 * Packed output overlapping its input is staged until submission completes.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits SwiGLU OAI rows with alpha and limit.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu_oai(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits clamped SwiGLU rows with limit.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu_clamp(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Checks elementwise inputs for row-wise ACLIB submission.
 * @param dst The node and its one or two inputs.
 * @param input_divisor Ratio between input and output row widths.
 * @return True if its type, shape and row strides are representable.
 */
bool ggml_allspark_supports_elementwise_rows(const ggml_tensor * dst, int64_t input_divisor);

/** @brief Submits ReGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_reglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits erf GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu_erf(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits quick GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu_quick(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Checks STEP metadata for representable nonempty floating tensors.
 * @param dst The unary node and source.
 * @return True if descriptors can be submitted.
 */
bool ggml_allspark_supports_step(const ggml_tensor * dst);

/** @brief Submits STEP using its out-of-place or in-place ACLIB class.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported unary node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_step(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a TOP_K node for the release-note contract.
 * @param dst The index output and F32 input.
 * @return True if the metadata is representable.
 */
bool ggml_allspark_supports_top_k(const ggml_tensor * dst);

/**
 * @brief Enqueues row-wise top-k indices and discards the values output.
 * @param ctx Backend context owning the stream and pool.
 * @param dst The supported TOP_K node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_top_k(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks floating-point, Q8_0 x Q8_0 and Q8_0 or IQ4_NL x F32 products.
 * @param dst Matrix multiplication node.
 * @return True for supported matrix pairs with a contiguous F32 result.
 */
bool ggml_allspark_supports_mul_mat(const ggml_tensor * dst);

/**
 * @brief Enqueues batched F32 Mm with stream-local conversion of quantized or floating operands.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported matrix multiplication node.
 * @return True if every batch was submitted.
 */
bool ggml_allspark_mul_mat(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks logical copies, scalar casts and Q4_0/Q8_0 decoding.
 * @param dst Copy node and source tensor.
 * @return True for supported copies, including empty views.
 */
bool ggml_allspark_supports_cpy(const ggml_tensor * dst);

/**
 * @brief Copies into the destination view, staging overlapping reads.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported copy node.
 * @return True if all copy operations were submitted.
 */
bool ggml_allspark_cpy(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a row-wise ARGSORT node for the release-note contract.
 * @param dst The index output and F32 input.
 * @return True if the metadata is representable.
 */
bool ggml_allspark_supports_argsort(const ggml_tensor * dst);

/**
 * @brief Enqueues a full row-wise index sort in the requested direction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst The supported ARGSORT node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_argsort(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks POOL_1D metadata for ACLIB submission.
 * @param dst Pooling node and input.
 * @return True when the descriptors and parameters are representable.
 */
bool ggml_allspark_supports_pool_1d(const ggml_tensor * dst);

/**
 * @brief Submits a supported one-dimensional pooling node.
 * @param ctx Backend context owning stream and temporary allocations.
 * @param dst Pooling node and input.
 * @return True when the operation is submitted successfully.
 */
bool ggml_allspark_pool_1d(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks POOL_2D metadata for ACLIB submission.
 * @param dst Pooling node and input.
 * @return True when the descriptors and parameters are representable.
 */
bool ggml_allspark_supports_pool_2d(const ggml_tensor * dst);

/**
 * @brief Submits a supported two-dimensional pooling node.
 * @param ctx Backend context owning stream and temporary allocations.
 * @param dst Pooling node and input.
 * @return True when the operation is submitted successfully.
 */
bool ggml_allspark_pool_2d(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks a resampling node for representable ACLIB metadata.
 * @param dst The UPSCALE output and F32 input.
 * @return True when the requested mode and shapes are supported.
 */
bool ggml_allspark_supports_upscale(const ggml_tensor * dst);

/**
 * @brief Enqueues index selection and spatial interpolation for UPSCALE.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The supported UPSCALE node.
 * @return True if all operations were submitted successfully.
 */
bool ggml_allspark_upscale(ggml_backend_allspark_context & ctx, ggml_tensor * dst);
#include "op_tensor.h"

/**
 * @brief Checks GET_ROWS metadata without requiring allocated device buffers.
 *
 * @param dst A dense I32 result for I32 tables, or F32 for F32, F16, BF16,
 * F8_E4M3, Q4_0, Q4_1 and Q8_0 tables. Indices must be I32.
 * @return True if the table, indices and result have compatible layouts.
 */
bool ggml_allspark_supports_get_rows(const ggml_tensor * dst);

/**
 * @brief Enqueues batched GET_ROWS with optional conversion to F32.
 *
 * @param ctx Backend context owning the stream and temporary storage.
 * @param dst Supported node with a result separate from both inputs.
 * @return True if all operations were submitted successfully.
 *
 * @note Q4_0 and Q8_0 decode only the selected rows. Indices may repeat
 * and must be in [0, src0->ne[1]).
 */
bool ggml_allspark_get_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks SET_ROWS scalar tensor metadata for ACLIB submission.
 * @param dst The output node and its update, index and destination sources.
 * @return True when the scalar path can be represented.
 */
bool ggml_allspark_supports_set_rows(const ggml_tensor * dst);

/**
 * @brief Enqueues in-place row updates and needed conversions.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The SET_ROWS node and its sources.
 * @return True when all operations are submitted.
 */
bool ggml_allspark_set_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether CONT can be represented by ACLIB.
 * @param dst The CONT node and its source.
 * @return True for nonempty representable same-type copies.
 */
bool ggml_allspark_supports_cont(const ggml_tensor * dst);

/**
 * @brief Enqueues a logical copy with the requested output shape.
 * @param ctx Backend context owning the stream.
 * @param dst A supported CONT node.
 * @return True on successful submission.
 */
bool ggml_allspark_cont(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks the GGML diagonal embedding metadata.
 * @param dst The DIAG node and its source.
 * @return True for representable supported input and output layouts.
 */
bool ggml_allspark_supports_diag(const ggml_tensor * dst);

/**
 * @brief Enqueues a batched main diagonal embedding.
 * @param ctx Backend context owning the stream.
 * @param dst A supported DIAG node.
 * @return True on successful submission.
 */
bool ggml_allspark_diag(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks the GGML lower triangular solve metadata.
 * @param dst The SOLVE_TRI node and its sources.
 * @return True for representable F32 inputs and output.
 */
bool ggml_allspark_supports_solve_tri(const ggml_tensor * dst);

/**
 * @brief Enqueues a left lower triangular solve.
 * @param ctx Backend context owning the stream.
 * @param dst A supported SOLVE_TRI node.
 * @return True on successful submission.
 */
bool ggml_allspark_solve_tri(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
 * @brief Checks the scalar scale node for supported floating-point metadata.
 * @param dst The scale node and its input.
 * @return True if its layout and type can be represented.
 */
bool ggml_allspark_supports_scale(const ggml_tensor * dst);

/**
 * @brief Submits scale and bias with floating-point scalar device inputs.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported scale node.
 * @return True if all operations were submitted successfully.
 */
bool ggml_allspark_scale(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks whether a FILL node matches the Fill contract.
 * @param dst The fill output and its source tensor.
 * @return True for supported nonempty F32 and F16 tensors.
 */
bool ggml_allspark_supports_fill(const ggml_tensor * dst);

/**
 * @brief Enqueues a constant fill, including in-place views, on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported FILL output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_fill(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks an indexer node against ACLIB's input and layout contract.
 * @param dst The score output and four input tensors.
 * @return True when the node can be represented by the ACLIB operator.
 */
bool ggml_allspark_supports_lightning_indexer(const ggml_tensor * dst);

/**
 * @brief Enqueues indexer scores with native or packed key tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The supported score output and four input tensors.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_lightning_indexer(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
 * @brief Checks SET destination and input metadata.
 * @param dst The SET output and its sources.
 * @return True when the requested rows are valid and nonoverlapping.
 */
bool ggml_allspark_supports_set(const ggml_tensor * dst);

/**
 * @brief Enqueues SET using a staged input and row copies.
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
 * @brief Submits a triangular extraction using the selected diagonal.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst TRI node and its input.
 * @return True when submission and copyback were queued.
 */
bool ggml_allspark_tri(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits per-batch group normalization, including in-place views.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst GROUP_NORM node and its input.
 * @return True when the operation was queued.
 */
bool ggml_allspark_group_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits a row reduction with a retained last axis.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SUM_ROWS node with an F32 source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sum_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks an F32 row mean, including an empty reduction axis.
 * @param dst Mean output and source.
 * @return True for representable source and output metadata.
 */
bool ggml_allspark_supports_mean(const ggml_tensor * dst);

/**
 * @brief Submits a row mean or fills NaNs for an empty reduction axis.
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Supported mean output and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_mean(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
 * @brief Checks contiguous F32 reflection padding and disjoint output storage.
 *
 * @param dst Padding output and source.
 * @return True when the shapes and padding are representable.
 */
bool ggml_allspark_supports_pad_reflect_1d(const ggml_tensor * dst);

/**
 * @brief Submits all rows in one non-in-place reflection padding operation.
 *
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Supported padding node and source.
 * @return True if all rows were queued.
 */
bool ggml_allspark_pad_reflect_1d(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
 * @brief Submits elementwise square, including in-place views.
 * @param ctx Backend context owning the stream.
 * @param dst Supported square node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sqr(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits elementwise sine, including in-place views.
 * @param ctx Backend context owning the stream.
 * @param dst Supported sine node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sin(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits leaky ReLU on disjoint tensors or an exact in-place view.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported activation node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_leaky_relu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits CEIL, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_ceil(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits TRUNC, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_trunc(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits EXPM1, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_expm1(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Queues RELU on disjoint tensors or an exact in-place view.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_relu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Queues HARDSIGMOID on disjoint tensors or an exact in-place view.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_hardsigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits F32 row layer normalization without affine inputs.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits F32 or BF16 row RMS normalization without weights.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_rms_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Queues row-wise F32 L2 normalization with optional in-place writeback.
 *
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Supported L2 normalization node with a nonnegative epsilon.
 * @return True when all work was queued.
 */
bool ggml_allspark_l2_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits an ADD operation (dst = src0 + src1) to the backend stream.
 *
 * Q8_0, Q4_0 and Q4_1 require a same-shape F32 right input and a separate
 * dense F32, F16 or BF16 output. For floating-point inputs an exact alias of src0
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
 * @brief Submits negation for floating-point tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_neg(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits sign for floating-point tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sgn(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Submits a sigmoid node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/**
 * @brief Checks unary in-place metadata for a nonempty representable view.
 * @param dst Unary node and its source.
 * @return True when the view can be described to ACLIB.
 */
bool ggml_allspark_supports_unary_inplace(const ggml_tensor * dst);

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

/** @brief Submits TANH using the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_tanh(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits ELU with unit attributes.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_elu(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits HARDSWISH, staging in-place writes.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_hardswish(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits exact GELU using the erf mode.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_gelu_erf(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits FLOOR using the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_floor(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

/** @brief Submits ROUND with ties to even through the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_round(ggml_backend_allspark_context & ctx, ggml_tensor * dst);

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
    const bool check_storage = dst->op == GGML_OP_ADD;
    for (size_t i = 0; check_storage && i < tensors.size(); ++i) {
        if (!ggml_allspark_tensor_storage(tensors[i], ctx.device, plan.span_bytes[i]) ||
            (uintptr_t) tensors[i]->data % plan.element_sizes[i]) {
            GGML_LOG_ERROR("AllSpark: invalid storage for %s operand of %s on device %d\n",
                           i == 2 ? "output" : (i == 0 ? "src0" : "src1"), dst->name, ctx.device);
            return false;
        }
    }
    const bool sub_inplace = dst->op == GGML_OP_SUB && dst->data == dst->src[0]->data &&
        ggml_are_same_stride(dst, dst->src[0]) &&
        (!ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[1]->data, plan.span_bytes[1]) ||
         (dst->data == dst->src[1]->data && ggml_are_same_shape(dst, dst->src[1]) &&
          ggml_are_same_stride(dst, dst->src[1])));
    const bool mul_inplace = dst->op == GGML_OP_MUL && dst->data == dst->src[0]->data &&
        ggml_are_same_stride(dst, dst->src[0]) &&
        (!ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[1]->data, plan.span_bytes[1]) ||
         (dst->data == dst->src[1]->data && ggml_are_same_shape(dst, dst->src[1]) &&
          ggml_are_same_stride(dst, dst->src[1]) && dst->type == dst->src[1]->type));
    const bool div_inplace = dst->op == GGML_OP_DIV && dst->data == dst->src[0]->data &&
        ggml_are_same_stride(dst, dst->src[0]) &&
        (!ggml_allspark_ranges_overlap(dst->data, plan.span_bytes[2], dst->src[1]->data, plan.span_bytes[1]) ||
         (dst->data == dst->src[1]->data && ggml_are_same_shape(dst, dst->src[1]) &&
          ggml_are_same_stride(dst, dst->src[1]) && dst->type == dst->src[1]->type));
    if (dst->op != GGML_OP_ADD && !sub_inplace && !mul_inplace && !div_inplace &&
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
