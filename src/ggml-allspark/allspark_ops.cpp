#include "allspark_ops.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <limits>
#include <unordered_set>

/**
 * @brief Enqueues an ACLIB operator and retains its descriptors and workspace.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Graph node used for diagnostics.
 * @param pending Operator and descriptors transferred to the backend.
 * @return True if submission succeeds.
 */
static bool ggml_allspark_submit_aclib(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        std::unique_ptr<ggml_allspark_inflight_op> pending);

/**
 * @brief Checks nonempty tensor dimensions and element strides for ACLIB.
 * @param tensor Tensor metadata without requiring allocated storage.
 * @return True if the descriptor is representable.
 */
static bool ggml_allspark_descriptor_supported(const ggml_tensor * tensor) {
    if (!tensor || ggml_allspark_dtype(tensor->type) == allspark::aclib::DataType::kDefault) return false;
    const size_t size = ggml_type_size(tensor->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->ne[axis] <= 0 || tensor->nb[axis] % size || tensor->nb[axis] / size > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Binds the requested innermost ggml axes in ACLIB axis order.
 * @param tensor Tensor whose storage remains owned by the graph.
 * @param rank Number of ggml axes to include.
 * @return Descriptor sharing the tensor storage until stream completion.
 */
static std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_bind_ranked(const ggml_tensor * tensor, int rank) {
    ggml_allspark_tensor_layout layout;
    const size_t size = ggml_type_size(tensor->type);
    for (int axis = rank - 1; axis >= 0; --axis) layout.append(tensor->ne[axis], tensor->nb[axis] / size);
    return ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(tensor->type), tensor->data, layout);
}

/**
 * @brief Checks ADD_ID types, shapes and row strides.
 * @param dst Indexed addition node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_add_id(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) return false;
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const auto * ids = dst->src[2];
    return dst->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
        ids->type == GGML_TYPE_I32 && ggml_allspark_descriptor_supported(dst) &&
        ggml_allspark_descriptor_supported(a) && ggml_allspark_descriptor_supported(b) &&
        ggml_allspark_descriptor_supported(ids) && ggml_is_contiguous(dst) &&
        a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) && ggml_are_same_shape(a, dst) &&
        a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
        a->ne[0] == b->ne[0] && a->ne[1] == ids->ne[0] && a->ne[2] == ids->ne[1];
}

/**
 * @brief Enqueues indexed row addition.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported ADD_ID node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_add_id(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_ranked(dst->src[0], 3), ggml_allspark_bind_ranked(dst->src[1], 2),
                       ggml_allspark_bind_ranked(dst->src[2], 2)};
    pending->outputs = {ggml_allspark_bind_ranked(dst, 3)};
    pending->op = std::make_unique<allspark::aclib::AddIdOp>(pending->inputs, pending->outputs, allspark::aclib::AddIdAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks IM2COL types, contiguous layouts and attributes.
 * @param dst Window extraction node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_im2col(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1]) return false;
    const auto * kernel = dst->src[0];
    const auto * input = dst->src[1];
    const bool is_2d = ggml_get_op_params_i32(dst, 6) != 0;
    return (kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_F32) && input->type == GGML_TYPE_F32 &&
        (dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_F32) && ggml_allspark_descriptor_supported(kernel) &&
        ggml_allspark_descriptor_supported(input) && ggml_allspark_descriptor_supported(dst) &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(input) && ggml_is_contiguous(dst) &&
        ggml_get_op_params_i32(dst, 0) > 0 && ggml_get_op_params_i32(dst, 4) > 0 &&
        ggml_get_op_params_i32(dst, 2) >= 0 && ggml_get_op_params_i32(dst, 3) >= 0 &&
        (!is_2d || (ggml_get_op_params_i32(dst, 1) > 0 && ggml_get_op_params_i32(dst, 5) > 0)) &&
        (is_2d ? kernel->ne[2] == input->ne[2] : kernel->ne[1] == input->ne[1] && input->ne[3] == 1);
}

/**
 * @brief Enqueues a one- or two-dimensional window extraction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported IM2COL node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_im2col(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_ranked(dst->src[0], 4), ggml_allspark_bind_ranked(dst->src[1], 4)};
    pending->outputs = {ggml_allspark_bind_ranked(dst, 4)};
    Im2colAttrs attrs(ggml_get_op_params_i32(dst, 0), ggml_get_op_params_i32(dst, 1),
        ggml_get_op_params_i32(dst, 2), ggml_get_op_params_i32(dst, 3), ggml_get_op_params_i32(dst, 4),
        ggml_get_op_params_i32(dst, 5), ggml_get_op_params_i32(dst, 6) != 0, ggml_allspark_dtype(dst->type));
    pending->op = std::make_unique<Im2colOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks the gated DSV4_HC_PRE path and its descriptors.
 * @param dst Reduction node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_dsv4_hc_pre(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !ggml_get_op_params_i32(dst, 1)) return false;
    const auto * input = dst->src[0];
    const auto * gate = dst->src[1];
    return dst->type == GGML_TYPE_F32 && input->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
        ggml_allspark_descriptor_supported(input) && ggml_allspark_descriptor_supported(gate) &&
        ggml_allspark_descriptor_supported(dst) && ggml_is_contiguous(dst) && ggml_are_same_shape(input, gate) &&
        input->ne[3] == 1 && dst->ne[0] == input->ne[0] && dst->ne[1] == input->ne[2] &&
        dst->ne[2] == 1 && dst->ne[3] == 1;
}

/**
 * @brief Enqueues the gated DSV4_HC_PRE reduction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported DSV4_HC_PRE node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_dsv4_hc_pre(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_ranked(dst->src[0], 3), ggml_allspark_bind_ranked(dst->src[1], 3)};
    pending->outputs = {ggml_allspark_bind_ranked(dst, 2)};
    pending->op = std::make_unique<Dsv4HcPreGatedOp>(pending->inputs, pending->outputs,
        Dsv4HcPreGatedAttrs{ggml_get_op_params_f32(dst, 0)}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks DSV4_HC_POST types and tensor descriptors.
 * @param dst Residual mixing node and its inputs.
 * @return True if the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_dsv4_hc_post(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2] || dst->type != GGML_TYPE_F32 ||
        !ggml_allspark_descriptor_supported(dst) || !ggml_is_contiguous(dst)) return false;
    for (int index = 0; index < 4; ++index) {
        const auto * input = dst->src[index];
        if (input && (input->type != GGML_TYPE_F32 || !ggml_allspark_descriptor_supported(input))) return false;
    }
    const auto * x = dst->src[0];
    const auto * residual = dst->src[1];
    const auto * post = dst->src[2];
    const auto * comb = dst->src[3];
    return ggml_are_same_shape(dst, residual) && residual->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->ne[0] == residual->ne[0] && x->ne[1] == residual->ne[2] && post->ne[0] == residual->ne[1] &&
        post->ne[1] == residual->ne[2] && post->ne[2] == 1 && post->ne[3] == 1 &&
        (!comb || (comb->ne[0] == residual->ne[1] && comb->ne[1] == residual->ne[1] &&
                   comb->ne[2] == residual->ne[2] && comb->ne[3] == 1));
}

/**
 * @brief Enqueues DSV4_HC_POST with an optional mixing matrix.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported DSV4_HC_POST node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_dsv4_hc_post(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_ranked(dst->src[0], 2), ggml_allspark_bind_ranked(dst->src[1], 3),
                       ggml_allspark_bind_ranked(dst->src[2], 2)};
    if (dst->src[3]) pending->inputs.push_back(ggml_allspark_bind_ranked(dst->src[3], 3));
    pending->outputs = {ggml_allspark_bind_ranked(dst, 3)};
    pending->op = std::make_unique<Dsv4HcPostOp>(pending->inputs, pending->outputs, Dsv4HcPostAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks GELU_QUICK tensor types and row-contiguous input layouts.
 * @param dst Unary node with independent or in-place output.
 * @return True when ACLIB can represent the node.
 */
bool ggml_allspark_supports_gelu_quick(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_are_same_shape(dst, dst->src[0]) || (!dst->view_src && !ggml_is_contiguous(dst)) ||
        (dst->view_src && !ggml_are_same_stride(dst, dst->src[0]))) return false;
    const size_t size = ggml_type_size(dst->type);
    if (dst->ne[0] > 1 && dst->src[0]->nb[0] != size) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->nb[axis] % size || dst->src[0]->nb[axis] % size ||
            dst->nb[axis] / size > INT64_MAX || dst->src[0]->nb[axis] / size > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues GELU_QUICK with its matching storage variant.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported unary node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_gelu_quick(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto * src = dst->src[0];
    const size_t size = ggml_type_size(dst->type);
    ggml_allspark_tensor_layout input, output;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / size);
        output.append(dst->ne[axis], dst->nb[axis] / size);
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    const auto dtype = ggml_allspark_dtype(dst->type);
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    if (dst->view_src) {
        pending->op = std::make_unique<allspark::aclib::GeluQuickOp_>(pending->inputs, pending->outputs, allspark::aclib::GeluQuickAttrs{}, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::GeluQuickOp>(pending->inputs, pending->outputs, allspark::aclib::GeluQuickAttrs{}, ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks POOL_1D metadata for ACLIB submission.
 * @param dst Pooling node and input.
 * @return True when the descriptors and parameters are representable.
 */
bool ggml_allspark_supports_pool_1d(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 ||
        (dst->src[0]->type != GGML_TYPE_F32 && dst->src[0]->type != GGML_TYPE_F16)) return false;
    const auto * src = dst->src[0];
    const int op = ggml_get_op_params_i32(dst, 0);
    if (op != GGML_OP_POOL_AVG && op != GGML_OP_POOL_MAX) return false;
    if (ggml_get_op_params_i32(dst, 1) <= 0 || ggml_get_op_params_i32(dst, 2) <= 0 ||
        ggml_get_op_params_i32(dst, 3) < 0 || dst->ne[0] <= 0) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->nb[axis] % ggml_type_size(src->type) || dst->nb[axis] % sizeof(float) ||
            (axis && (src->ne[axis] <= 0 || src->ne[axis] != dst->ne[axis]))) return false;
    }
    return true;
}

/**
 * @brief Checks POOL_2D metadata for ACLIB submission.
 * @param dst Pooling node and input.
 * @return True when the descriptors and parameters are representable.
 */
bool ggml_allspark_supports_pool_2d(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 ||
        (dst->src[0]->type != GGML_TYPE_F32 && dst->src[0]->type != GGML_TYPE_F16)) return false;
    const auto * src = dst->src[0];
    const int op = ggml_get_op_params_i32(dst, 0);
    if (op != GGML_OP_POOL_AVG && op != GGML_OP_POOL_MAX) return false;
    for (int index = 1; index <= 4; ++index) if (ggml_get_op_params_i32(dst, index) <= 0) return false;
    if (ggml_get_op_params_i32(dst, 5) < 0 || ggml_get_op_params_i32(dst, 6) < 0) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] <= 0 || dst->ne[axis] <= 0 ||
            src->nb[axis] % ggml_type_size(src->type) || dst->nb[axis] % sizeof(float) ||
            (axis >= 2 && src->ne[axis] != dst->ne[axis])) return false;
    }
    return true;
}

/**
 * @brief Submits a supported one-dimensional pooling node.
 * @param ctx Backend context owning stream and temporary allocations.
 * @param dst Pooling node and input.
 * @return True when the operation is submitted successfully.
 */
bool ggml_allspark_pool_1d(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    if (!ggml_allspark_supports_pool_1d(dst)) return false;
    const auto * src = dst->src[0];
    const int op = ggml_get_op_params_i32(dst, 0);
    const int64_t kernel = ggml_get_op_params_i32(dst, 1);
    const int64_t stride = ggml_get_op_params_i32(dst, 2);
    const int64_t pad = ggml_get_op_params_i32(dst, 3);
    const size_t unit = ggml_type_size(src->type);
    const auto dtype = ggml_allspark_dtype(src->type);

    const bool windows = src->ne[0] == 0 || (op == GGML_OP_POOL_AVG && 2*pad > kernel);
    const int64_t count = windows ? dst->ne[0] : 1;
    for (int64_t index = 0; index < count; ++index) {
        const int64_t begin = windows ? std::max<int64_t>(0, index*stride - pad) : 0;
        const int64_t end = windows ? std::max(begin, std::min(src->ne[0], index*stride - pad + kernel)) : src->ne[0];
        ggml_allspark_tensor_layout input, output;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            if (end > begin) input.append(axis == 0 ? end - begin : src->ne[axis], src->nb[axis] / unit);
            output.append(axis == 0 && windows ? 1 : dst->ne[axis], dst->nb[axis] / sizeof(float));
        }
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        if (end > begin) pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, static_cast<char *>(src->data) + begin*src->nb[0], input)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, static_cast<char *>(dst->data) + index*dst->nb[0], output)};
        if (end == begin) {
            pending->scalars = {Scalar(op == GGML_OP_POOL_AVG ? 0.0 : -double(std::numeric_limits<float>::max()))};
            pending->op = std::make_unique<FillOp>(pending->scalars, pending->outputs, FillAttrs{}, ctx.aclib);
        } else if (op == GGML_OP_POOL_AVG) {
            AvgPool1dAttrs attrs({windows ? end - begin : kernel}, {windows ? 1 : stride}, {windows ? 0 : pad, windows ? 0 : pad}, false, false, DataType::kFloat32);
            pending->op = std::make_unique<AvgPool1dOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        } else {
            MaxPool1dAttrs attrs({kernel}, {stride}, {pad, pad}, {1}, false, false, -double(std::numeric_limits<float>::max()), DataType::kFloat32);
            pending->op = std::make_unique<MaxPool1dOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        }
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    }
    if (op == GGML_OP_POOL_MAX) {
        ggml_allspark_tensor_layout output;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) output.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
        auto clamp = std::make_unique<ggml_allspark_inflight_op>();
        clamp->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output)};
        clamp->outputs = clamp->inputs;
        clamp->op = std::make_unique<ClampMinOp_>(clamp->inputs, clamp->outputs, ClampMinAttrs(-double(std::numeric_limits<float>::max())), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(clamp))) return false;
    }
    return true;
}

/**
 * @brief Submits a supported two-dimensional pooling node.
 * @param ctx Backend context owning stream and temporary allocations.
 * @param dst Pooling node and input.
 * @return True when the operation is submitted successfully.
 */
bool ggml_allspark_pool_2d(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    if (!ggml_allspark_supports_pool_2d(dst)) return false;
    const auto * src = dst->src[0];
    const int op = ggml_get_op_params_i32(dst, 0);
    const int64_t k0 = ggml_get_op_params_i32(dst, 1), k1 = ggml_get_op_params_i32(dst, 2);
    const int64_t s0 = ggml_get_op_params_i32(dst, 3), s1 = ggml_get_op_params_i32(dst, 4);
    const int64_t p0 = ggml_get_op_params_i32(dst, 5), p1 = ggml_get_op_params_i32(dst, 6);
    const size_t unit = ggml_type_size(src->type);
    const auto dtype = ggml_allspark_dtype(src->type);
    const bool padded = op == GGML_OP_POOL_AVG && (2*p0 > k0 || 2*p1 > k1);
    ggml_allspark_tensor_layout input, output;
    int64_t dense_stride = 1;
    std::array<int64_t, GGML_MAX_DIMS> dense{};
    std::array<int64_t, GGML_MAX_DIMS> shape{};
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        shape[axis] = src->ne[axis] + (axis == 0 ? 2*p0 : axis == 1 ? 2*p1 : 0);
        if (shape[axis] <= 0 || dense_stride > INT64_MAX / shape[axis]) return false;
        dense[axis] = dense_stride;
        dense_stride *= shape[axis];
    }
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / unit);
        output.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
    }
    ggml_allspark_pool_alloc temporary(ctx);
    void * source = src->data;
    if (padded) {
        if (uint64_t(dense_stride) > SIZE_MAX / unit || !temporary.alloc(size_t(dense_stride)*unit, GGML_ALLSPARK_ALIGNMENT)) return false;
        ggml_allspark_tensor_layout expanded;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) expanded.append(shape[axis], dense[axis]);
        auto pad = std::make_unique<ggml_allspark_inflight_op>();
        pad->inputs = {ggml_allspark_bind_aclib_tensor(dtype, source, input)};
        pad->outputs = {ggml_allspark_bind_aclib_tensor(dtype, temporary.data(), expanded)};
        pad->op = std::make_unique<PadOp>(pad->inputs, pad->outputs, PadAttrs({p0, p0, p1, p1}, "constant", 0.0), ctx.aclib);
        temporary.defer_release();
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pad))) return false;
        source = temporary.data();
        input = expanded;
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, source, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output)};
    if (op == GGML_OP_POOL_AVG) {
        AvgPool2dAttrs attrs({k1, k0}, {s1, s0}, {padded ? 0 : p1, padded ? 0 : p1, padded ? 0 : p0, padded ? 0 : p0}, false, true, std::nullopt, DataType::kFloat32);
        pending->op = std::make_unique<AvgPool2dOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    } else {
        MaxPool2dAttrs attrs({k1, k0}, {s1, s0}, {p1, p1, p0, p0}, {1, 1}, false, false, -double(std::numeric_limits<float>::max()), DataType::kFloat32);
        pending->op = std::make_unique<MaxPool2dOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    }
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (op == GGML_OP_POOL_MAX) {
        auto clamp = std::make_unique<ggml_allspark_inflight_op>();
        clamp->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output)};
        clamp->outputs = clamp->inputs;
        clamp->op = std::make_unique<ClampMinOp_>(clamp->inputs, clamp->outputs, ClampMinAttrs(-double(std::numeric_limits<float>::max())), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(clamp))) return false;
    }
    temporary.allow_release();
    return true;
}

/**
 * @brief Submits an elementwise unary operation with optional row decomposition.
 * In-place descriptors preserve strides; row decomposition handles strided inputs
 * for operators whose non-in-place interface requires contiguous tensors.
 * @tparam Op Out-of-place ACLIB operator.
 * @tparam InplaceOp In-place ACLIB operator.
 * @tparam Attrs ACLIB attributes.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Supported unary destination and input.
 * @param attrs Attributes for the chosen operator.
 * @param rows Whether out-of-place inputs require contiguous pieces.
 * @param stage_inplace Whether to implement in-place writes using a temporary.
 * @param whole_contiguous Submit contiguous tensors together and stage overlapping output.
 * @return True when all pieces were queued.
 */
template <class Op, class InplaceOp, class Attrs>
static bool ggml_allspark_unary_submit(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        const Attrs & attrs, bool rows, bool stage_inplace = false, bool whole_contiguous = false) {
    const ggml_tensor * src = dst->src[0];
    const size_t unit = ggml_type_size(dst->type);
    const auto dtype = ggml_allspark_dtype(dst->type);
    if (whole_contiguous) {
        const bool overlap = ggml_allspark_ranges_overlap(src->data, ggml_nbytes(src), dst->data, ggml_nbytes(dst));
        const bool whole = ggml_is_contiguous(src) && ggml_is_contiguous(dst);
        ggml_allspark_pool_alloc temporary(ctx);
        if (overlap) {
            if (!temporary.alloc(ggml_nelements(dst) * unit, GGML_ALLSPARK_ALIGNMENT)) return false;
            temporary.defer_release();
        }
        if (whole) {
            ggml_allspark_tensor_layout layout;
            for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) layout.append(src->ne[axis], src->nb[axis] / unit);
            auto pending = std::make_unique<ggml_allspark_inflight_op>();
            pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, layout)};
            pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, overlap ? temporary.data() : dst->data, layout)};
            pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        } else {
            const int64_t width = src->nb[0] == unit ? src->ne[0] : 1;
            ggml_allspark_tensor_layout layout;
            layout.append(width, 1);
            for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                        for (int64_t i0 = 0; i0 < src->ne[0]; i0 += width) {
                            const size_t dense = (i0 + src->ne[0] * (i1 + src->ne[1] * (i2 + src->ne[2] * i3))) * unit;
                            auto * input = static_cast<char *>(src->data) + i0*src->nb[0] + i1*src->nb[1] + i2*src->nb[2] + i3*src->nb[3];
                            auto * output = static_cast<char *>(dst->data) + i0*dst->nb[0] + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
                            auto pending = std::make_unique<ggml_allspark_inflight_op>();
                            pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, input, layout)};
                            pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, overlap ? static_cast<char *>(temporary.data()) + dense : output, layout)};
                            pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
                            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
                        }
                    }
                }
            }
        }
        if (overlap) {
            const size_t width = dst->nb[0] == unit ? dst->ne[0] : 1;
            for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                        for (int64_t i0 = 0; i0 < dst->ne[0]; i0 += width) {
                            const size_t dense = (i0 + dst->ne[0] * (i1 + dst->ne[1] * (i2 + dst->ne[2] * i3))) * unit;
                            auto * output = static_cast<char *>(dst->data) + i0*dst->nb[0] + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
                            if (!ggml_allspark_check(ctx.memcpy_async(output, static_cast<char *>(temporary.data()) + dense, width * unit,
                                    rtMemcpyDeviceToDevice, ctx.stream), "unary output copyback", ctx.device)) return false;
                        }
                    }
                }
            }
            temporary.allow_release();
        }
        return true;
    }
    if ((dst->view_src && !stage_inplace) || !rows) {
        ggml_allspark_tensor_layout input, output;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input.append(src->ne[axis], src->nb[axis] / unit);
            output.append(dst->ne[axis], dst->nb[axis] / unit);
        }
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
        if (dst->view_src) {
            pending->op = std::make_unique<InplaceOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        } else {
            pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        }
        return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
    }
    const int64_t width = src->nb[0] == unit ? src->ne[0] : 1;
    ggml_allspark_tensor_layout layout;
    layout.append(width, 1);
    ggml_allspark_pool_alloc temporary(ctx);
    if (dst->view_src && stage_inplace) {
        if (!temporary.alloc(width * unit, GGML_ALLSPARK_ALIGNMENT)) return false;
        temporary.defer_release();
    }
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < src->ne[0]; i0 += width) {
                    auto * input = static_cast<char *>(src->data) + i0*src->nb[0] + i1*src->nb[1] + i2*src->nb[2] + i3*src->nb[3];
                    auto * output = static_cast<char *>(dst->data) + i0*dst->nb[0] + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
                    auto pending = std::make_unique<ggml_allspark_inflight_op>();
                    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, input, layout)};
                    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->view_src && stage_inplace ? temporary.data() : output, layout)};
                    pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
                    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
                    if (dst->view_src && stage_inplace &&
                        !ggml_allspark_check(ctx.memcpy_async(output, temporary.data(), width * unit,
                            rtMemcpyDeviceToDevice, ctx.stream), "unary output copyback", ctx.device)) return false;
                }
            }
        }
    }
    temporary.allow_release();
    return true;
}

/** @brief Checks STEP metadata for representable nonempty floating tensors.
 * @param dst The unary node and source.
 * @return True if descriptors can be submitted.
 */
bool ggml_allspark_supports_step(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_are_same_shape(dst, dst->src[0])) return false;
    const size_t unit = ggml_type_size(dst->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->nb[axis] % unit || dst->src[0]->nb[axis] % unit ||
            dst->nb[axis] / unit > INT64_MAX || dst->src[0]->nb[axis] / unit > INT64_MAX) return false;
    }
    return true;
}

/** @brief Submits STEP using its out-of-place or in-place ACLIB class.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported unary node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_step(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::StepOp, allspark::aclib::StepOp_>(ctx, dst, allspark::aclib::StepAttrs{}, false);
}

/** @brief Submits TANH using the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_tanh(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::TanhOp, allspark::aclib::TanhOp_>(ctx, dst, allspark::aclib::TanhAttrs{}, false);
}

/** @brief Submits ELU with unit attributes.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_elu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::EluOp, allspark::aclib::EluOp_>(ctx, dst, allspark::aclib::EluAttrs{1.0, 1.0, 1.0}, true, false, true);
}

/** @brief Submits HARDSWISH, preserving in-place strides.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_hardswish(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto * src = dst->src[0];
    const bool inplace = dst->view_src && dst->data == src->data && ggml_are_same_stride(dst, src);
    return ggml_allspark_unary_submit<allspark::aclib::HardswishOp, allspark::aclib::HardswishOp_>(
            ctx, dst, allspark::aclib::HardswishAttrs{}, true, false, !inplace);
}

/** @brief Submits exact GELU using the erf mode.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_gelu_erf(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::GeluOp, allspark::aclib::GeluOp_>(ctx, dst, allspark::aclib::GeluAttrs{"none"}, true, false, true);
}

/** @brief Submits FLOOR using the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_floor(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::FloorOp, allspark::aclib::FloorOp_>(ctx, dst, allspark::aclib::FloorAttrs{}, false);
}

/** @brief Submits ROUND with ties to even through the matching ACLIB variant.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_round(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_unary_submit<allspark::aclib::RoundOp, allspark::aclib::RoundOp_>(ctx, dst, allspark::aclib::RoundAttrs{}, false);
}

/**
 * @brief Checks ACC metadata for F32 accumulation into a subview.
 * @param dst The accumulation node and its two inputs.
 * @return True when the ACLIB descriptors are representable.
 */
bool ggml_allspark_supports_acc(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || dst->type != GGML_TYPE_F32 ||
        dst->src[0]->type != GGML_TYPE_F32 || dst->src[1]->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(dst, dst->src[0]) || ggml_is_empty(dst) ||
        !ggml_is_contiguous(dst->src[0]) || dst->src[1]->nb[0] != sizeof(float) ||
        ggml_nelements(dst->src[1]) > ggml_nelements(dst->src[0])) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->src[1]->nb[axis] % sizeof(float) || dst->src[1]->nb[axis] / sizeof(float) > INT64_MAX) return false;
        if (axis < 4 && (ggml_get_op_params_i32(dst, axis) < 0 || ggml_get_op_params_i32(dst, axis) % sizeof(float))) return false;
    }
    const auto * patch = dst->src[1];
    if (!ggml_is_empty(patch)) {
        const uint64_t row = uint64_t(patch->ne[0]) * sizeof(float);
        uint64_t last = ggml_get_op_params_i32(dst, 3);
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
            const uint64_t stride = ggml_get_op_params_i32(dst, axis - 1);
            if (uint64_t(patch->ne[axis] - 1) > (UINT64_MAX - last) / (stride ? stride : 1)) return false;
            last += uint64_t(patch->ne[axis] - 1) * stride;
        }
        if (last > ggml_nbytes(dst) || row > ggml_nbytes(dst) - last) return false;
        std::vector<uint64_t> offsets;
        try {
            for (int64_t i3 = 0; i3 < patch->ne[3]; ++i3)
                for (int64_t i2 = 0; i2 < patch->ne[2]; ++i2)
                    for (int64_t i1 = 0; i1 < patch->ne[1]; ++i1)
                        offsets.push_back(uint64_t(i1) * ggml_get_op_params_i32(dst, 0) +
                                          uint64_t(i2) * ggml_get_op_params_i32(dst, 1) +
                                          uint64_t(i3) * ggml_get_op_params_i32(dst, 2));
            std::sort(offsets.begin(), offsets.end());
        } catch (const std::bad_alloc &) { return false; }
        for (size_t index = 1; index < offsets.size(); ++index)
            if (offsets[index] - offsets[index - 1] < row) return false;
        const auto * base = dst->src[0];
        const auto * base_root = base->view_src ? base->view_src : base;
        const auto * patch_root = patch->view_src ? patch->view_src : patch;
        if (ggml_get_op_params_i32(dst, 4) && base_root == patch_root) {
            const uint64_t target_offset = base->view_offs + uint64_t(ggml_get_op_params_i32(dst, 3));
            const uint64_t patch_offset = patch->view_offs;
            bool identical = target_offset == patch_offset;
            for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                const size_t stride = axis == 0 ? sizeof(float) : size_t(ggml_get_op_params_i32(dst, axis - 1));
                identical = identical && patch->nb[axis] == stride;
            }
            if (!identical) {
                std::vector<uint64_t> patch_rows;
                try {
                    for (int64_t i3 = 0; i3 < patch->ne[3]; ++i3)
                        for (int64_t i2 = 0; i2 < patch->ne[2]; ++i2)
                            for (int64_t i1 = 0; i1 < patch->ne[1]; ++i1)
                                patch_rows.push_back(patch_offset + uint64_t(i1) * patch->nb[1] +
                                    uint64_t(i2) * patch->nb[2] + uint64_t(i3) * patch->nb[3]);
                    std::sort(patch_rows.begin(), patch_rows.end());
                } catch (const std::bad_alloc &) { return false; }
                size_t target_index = 0, patch_index = 0;
                while (target_index < offsets.size() && patch_index < patch_rows.size()) {
                    const uint64_t target_start = target_offset + offsets[target_index];
                    const uint64_t patch_start = patch_rows[patch_index];
                    if (target_start < patch_start + row && patch_start < target_start + row) return false;
                    if (target_start < patch_start) ++target_index;
                    else ++patch_index;
                }
            }
        }
    }
    return true;
}

/**
 * @brief Enqueues the optional base copy and in-place subview addition.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported ACC node.
 * @return True if all operations were submitted.
 */
bool ggml_allspark_acc(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    const auto * base = dst->src[0];
    const auto * patch = dst->src[1];
    ggml_allspark_tensor_layout full, input, target;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        full.append(base->ne[axis], base->nb[axis] / sizeof(float));
        input.append(patch->ne[axis], patch->nb[axis] / sizeof(float));
        target.append(patch->ne[axis], axis == 0 ? 1 : ggml_get_op_params_i32(dst, axis - 1) / sizeof(float));
    }
    if (!ggml_get_op_params_i32(dst, 4)) {
        auto copy = std::make_unique<ggml_allspark_inflight_op>();
        copy->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, base->data, full)};
        copy->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, full)};
        copy->op = std::make_unique<CopyOp>(copy->inputs, copy->outputs, CopyAttrs{}, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(copy))) return false;
    }
    if (ggml_is_empty(patch)) return true;
    auto add = std::make_unique<ggml_allspark_inflight_op>();
    auto self = ggml_allspark_bind_aclib_tensor(DataType::kFloat32,
        static_cast<char *>(dst->data) + ggml_get_op_params_i32(dst, 3), target);
    add->inputs = {self, ggml_allspark_bind_aclib_tensor(DataType::kFloat32, patch->data, input)};
    add->outputs = {self};
    add->op = std::make_unique<AddOp_>(add->inputs, add->outputs, AddAttrs{1.0}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(add));
}

/**
 * @brief Checks COS metadata for a floating-point input and matching output.
 * @param dst COS node, including its input and optional in-place view.
 * @return True if the descriptors can be submitted.
 */
bool ggml_allspark_supports_cos(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_are_same_shape(dst, dst->src[0]) || (!dst->view_src && !ggml_is_contiguous(dst))) return false;
    const size_t size = ggml_type_size(dst->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->nb[axis] % size || dst->src[0]->nb[axis] % size ||
            dst->nb[axis] / size > INT64_MAX || dst->src[0]->nb[axis] / size > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues COS with the matching out-of-place or in-place ACLIB class.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported COS node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_cos(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto * src = dst->src[0];
    const size_t size = ggml_type_size(dst->type);
    ggml_allspark_tensor_layout input, output;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / size);
        output.append(dst->ne[axis], dst->nb[axis] / size);
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    const auto dtype = ggml_allspark_dtype(dst->type);
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    if (dst->view_src) {
        pending->op = std::make_unique<allspark::aclib::CosOp_>(pending->inputs, pending->outputs, allspark::aclib::CosAttrs{}, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::CosOp>(pending->inputs, pending->outputs, allspark::aclib::CosAttrs{}, ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks ROLL metadata for a nonempty F32 tensor.
 * @param dst ROLL node and its input.
 * @return True if the descriptors can be submitted.
 */
bool ggml_allspark_supports_roll(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->type != GGML_TYPE_F32 ||
        dst->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(dst, dst->src[0]) ||
        !ggml_is_contiguous(dst)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->src[0]->nb[axis] % sizeof(float) ||
            dst->src[0]->nb[axis] / sizeof(float) > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues a four-axis ROLL using reversed ggml shifts.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported ROLL node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_roll(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto * src = dst->src[0];
    ggml_allspark_tensor_layout input, output;
    std::vector<int64_t> shifts;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / sizeof(float));
        output.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
        shifts.push_back(ggml_get_op_params_i32(dst, axis));
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::RollOp>(pending->inputs, pending->outputs,
        allspark::aclib::RollAttrs(shifts, std::vector<int64_t>{0, 1, 2, 3}), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks a row-wise cumulative sum node for ACLIB submission.
 * @param dst The F32 cumulative sum node.
 * @return True for nonempty row-contiguous input and output.
 */
bool ggml_allspark_supports_cumsum(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32 ||
        dst->view_src || dst->src[0]->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->ne[axis] != dst->src[0]->ne[axis]) return false;
    }
    return true;
}

/**
 * @brief Enqueues a cumulative sum along the innermost axis.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported cumulative sum node.
 * @return True if all scans and required copybacks were submitted.
 */
bool ggml_allspark_cumsum(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto * src = dst->src[0];
    const bool overlap = ggml_allspark_ranges_overlap(src->data, ggml_nbytes(src), dst->data, ggml_nbytes(dst));
    ggml_allspark_pool_alloc temporary(ctx);
    if (overlap) {
        if (!temporary.alloc(ggml_nelements(dst) * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
        temporary.defer_release();
    }
    ggml_allspark_tensor_layout layout;
    if (ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) layout.append(src->ne[axis], src->nb[axis] / sizeof(float));
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, src->data, layout)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, overlap ? temporary.data() : dst->data, layout)};
        pending->op = std::make_unique<allspark::aclib::CumsumOp>(pending->inputs, pending->outputs,
            allspark::aclib::CumsumAttrs(-1), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        if (overlap && !ggml_allspark_check(ctx.memcpy_async(dst->data, temporary.data(), ggml_nelements(dst) * sizeof(float),
                rtMemcpyDeviceToDevice, ctx.stream), "cumsum output copyback", ctx.device)) return false;
        temporary.allow_release();
        return true;
    }
    layout.append(src->ne[0], 1);
    for (int64_t index3 = 0; index3 < src->ne[3]; ++index3) {
        for (int64_t index2 = 0; index2 < src->ne[2]; ++index2) {
            for (int64_t index1 = 0; index1 < src->ne[1]; ++index1) {
                auto pending = std::make_unique<ggml_allspark_inflight_op>();
                auto * input = static_cast<char *>(src->data) + index1*src->nb[1] + index2*src->nb[2] + index3*src->nb[3];
                auto * output = static_cast<char *>(dst->data) + index1*dst->nb[1] + index2*dst->nb[2] + index3*dst->nb[3];
                pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, input, layout)};
                const size_t dense = src->ne[0] * (index1 + src->ne[1] * (index2 + src->ne[2] * index3)) * sizeof(float);
                pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32,
                    overlap ? static_cast<char *>(temporary.data()) + dense : output, layout)};
                pending->op = std::make_unique<allspark::aclib::CumsumOp>(pending->inputs, pending->outputs,
                    allspark::aclib::CumsumAttrs(-1), ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
            }
        }
    }
    if (overlap) {
        for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                    const size_t dense = dst->ne[0] * (i1 + dst->ne[1] * (i2 + dst->ne[2] * i3)) * sizeof(float);
                    auto * output = static_cast<char *>(dst->data) + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
                    if (!ggml_allspark_check(ctx.memcpy_async(output, static_cast<char *>(temporary.data()) + dense,
                            dst->ne[0] * sizeof(float), rtMemcpyDeviceToDevice, ctx.stream), "cumsum output copyback", ctx.device)) return false;
                }
            }
        }
        temporary.allow_release();
    }
    return true;
}

/**
 * @brief Checks a continuous F32 softmax node and optional mask.
 * @param dst The softmax node and input.
 * @return True when the node can be represented by ACLIB.
 */
bool ggml_allspark_supports_soft_max(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[2] ||
        dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32 ||
        !std::isfinite(ggml_get_op_params_f32(dst, 0)) || !std::isfinite(ggml_get_op_params_f32(dst, 1)) ||
        !ggml_is_contiguous(dst->src[0]) || !ggml_is_contiguous(dst)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->ne[axis] != dst->src[0]->ne[axis]) return false;
    }
    const auto * mask = dst->src[1];
    if (ggml_get_op_params_f32(dst, 1) > 0 && !mask) return false;
    if (mask && ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) ||
        !ggml_is_contiguous(mask) || mask->ne[0] != dst->ne[0] || mask->ne[1] < dst->ne[1] ||
        mask->ne[2] <= 0 || mask->ne[3] <= 0 || dst->ne[2] % mask->ne[2] || dst->ne[3] % mask->ne[3])) return false;
    return true;
}

/**
 * @brief Enqueues F32 softmax with optional mask and in-place output.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported softmax node.
 * @return True if the operation was submitted.
 */
bool ggml_allspark_soft_max(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_tensor_layout layout;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) layout.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, dst->src[0]->data, layout)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, dst->data, layout)};
    const auto * mask = dst->src[1];
    if (mask) {
        ggml_allspark_tensor_layout mask_layout;
        const size_t unit = ggml_type_size(mask->type);
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) mask_layout.append(mask->ne[axis], mask->nb[axis] / unit);
        pending->inputs.push_back(ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(mask->type), mask->data, mask_layout));
    }
    const float scale = ggml_get_op_params_f32(dst, 0);
    const float max_bias = ggml_get_op_params_f32(dst, 1);
    const bool inplace = dst->view_src || dst->data == dst->src[0]->data;
    if (inplace && !mask && scale == 1.0f && max_bias == 0.0f) {
        pending->op = std::make_unique<allspark::aclib::SoftMaxInplaceOp>(pending->inputs, pending->outputs,
            allspark::aclib::SoftMaxInplaceAttrs{}, ctx.aclib);
    } else if (inplace) {
        pending->op = std::make_unique<allspark::aclib::SoftMaxExtInplaceOp>(pending->inputs, pending->outputs,
            allspark::aclib::SoftMaxExtInplaceAttrs{scale, max_bias}, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::SoftMaxExtOp>(pending->inputs, pending->outputs,
            allspark::aclib::SoftMaxExtAttrs{scale, max_bias}, ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}


/**
 * @brief Checks a packed or split SwiGLU node.
 * @param dst The GLU node and its inputs.
 * @return True for representable packed tensors or split rows.
 */
bool ggml_allspark_supports_swiglu(const ggml_tensor * dst) {
    if (!dst || ggml_get_glu_op(dst) != GGML_GLU_OP_SWIGLU || !dst->src[0]) return false;
    if (dst->src[1]) return ggml_allspark_supports_glu(dst, false);
    const auto * src = dst->src[0];
    if (src->ne[0] % 2) return ggml_allspark_supports_glu(dst, false);
    if (dst->type != src->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_is_contiguous(dst) || src->ne[0] <= 0 || src->ne[0] % 2 || dst->ne[0] != src->ne[0] / 2) return false;
    const size_t unit = ggml_type_size(dst->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || (axis && dst->ne[axis] != src->ne[axis]) ||
            src->nb[axis] % unit || src->nb[axis] / unit > INT64_MAX ||
            dst->nb[axis] % unit || dst->nb[axis] / unit > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Checks a GLU node for representable floating point rows.
 * @param dst The GLU node and its inputs.
 * @param split_packed Whether packed input uses two descriptors.
 * @return True if the node can be submitted.
 */
bool ggml_allspark_supports_glu(const ggml_tensor * dst, bool split_packed) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_is_contiguous(dst)) return false;
    const auto * src = dst->src[0];
    const auto * other = dst->src[1];
    const size_t unit = ggml_type_size(dst->type);
    if (src->ne[0] != 1 && src->nb[0] != unit) return false;
    if (src->nb[1] % unit || src->nb[1] / unit > INT64_MAX ||
        dst->nb[1] % unit || dst->nb[1] / unit > INT64_MAX) return false;
    if (other && (other->type != dst->type || !ggml_are_same_shape(src, other) ||
        (other->ne[0] != 1 && other->nb[0] != unit))) return false;
    if (other && (other->nb[1] % unit || other->nb[1] / unit > INT64_MAX)) return false;
    if (dst->ne[0] <= 0) return false;
    if (other && dst->ne[0] != src->ne[0]) return false;
    if (!other && dst->ne[0] != src->ne[0] / 2) return false;
    if ((other || split_packed) && dst->ne[0] > 65536) return false;
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->ne[axis] != src->ne[axis]) return false;
    }
    return true;
}

/** @brief Submits row-contiguous GLU inputs using the selected activation.
 * Rows are submitted independently when higher-axis strides differ.
 * @param ctx Backend context owning descriptors until stream completion.
 * @param dst A supported GLU node.
 * @param attrs ACLIB activation attributes.
 * @param split_packed Whether packed input must be submitted as two views.
 * @return True if all rows were queued.
 */
static bool ggml_allspark_glu_submit(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        const allspark::aclib::ActAndMulAttrs & attrs, bool split_packed) {
    const auto * src = dst->src[0];
    const auto * other = dst->src[1];
    const auto dtype = ggml_allspark_dtype(dst->type);
    const size_t unit = ggml_type_size(dst->type);
    int64_t batch_rows = src->ne[1];
    if (other || split_packed) {
        const size_t gate_stride = src->nb[1] / unit;
        const size_t up_stride = (other ? other->nb[1] : src->nb[1]) / unit;
        const size_t out_stride = dst->nb[1] / unit;
        for (size_t stride : {gate_stride, up_stride, out_stride}) {
            if (stride < size_t(dst->ne[0])) {
                batch_rows = 1;
            } else {
                batch_rows = std::min(batch_rows, int64_t((INT32_MAX / unit - size_t(dst->ne[0])) / stride + 1));
            }
        }
    }
    ggml_allspark_tensor_layout packed, gate_row, up_row, output_row;
    packed.append(batch_rows, src->nb[1] / unit);
    packed.append(2 * dst->ne[0], 1);
    gate_row.append(batch_rows, src->nb[1] / unit);
    gate_row.append(dst->ne[0], 1);
    up_row.append(batch_rows, (other ? other->nb[1] : src->nb[1]) / unit);
    up_row.append(dst->ne[0], 1);
    output_row.append(batch_rows, dst->nb[1] / unit);
    output_row.append(dst->ne[0], 1);
    for (int64_t index3 = 0; index3 < src->ne[3]; ++index3) {
        for (int64_t index2 = 0; index2 < src->ne[2]; ++index2) {
            for (int64_t index1 = 0; index1 < src->ne[1]; index1 += batch_rows) {
                const int64_t rows = std::min(batch_rows, src->ne[1] - index1);
                packed.shape[0] = gate_row.shape[0] = up_row.shape[0] = output_row.shape[0] = rows;
                packed.strides[0] = rows == 1 ? 2 * dst->ne[0] : src->nb[1] / unit;
                gate_row.strides[0] = rows == 1 ? dst->ne[0] : src->nb[1] / unit;
                up_row.strides[0] = rows == 1 ? dst->ne[0] : (other ? other->nb[1] : src->nb[1]) / unit;
                output_row.strides[0] = rows == 1 ? dst->ne[0] : dst->nb[1] / unit;
                auto * gate = static_cast<char *>(src->data) + index1*src->nb[1] + index2*src->nb[2] + index3*src->nb[3];
                auto * output = static_cast<char *>(dst->data) + index1*dst->nb[1] + index2*dst->nb[2] + index3*dst->nb[3];
                auto pending = std::make_unique<ggml_allspark_inflight_op>();
                if (other || split_packed) {
                    auto * up = other ? static_cast<char *>(other->data) + index1*other->nb[1] + index2*other->nb[2] + index3*other->nb[3]
                                      : gate + dst->ne[0]*ggml_type_size(dst->type);
                    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, up, up_row), ggml_allspark_bind_aclib_tensor(dtype, gate, gate_row)};
                } else {
                    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, gate, packed)};
                }
                pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, output, output_row)};
                pending->op = std::make_unique<allspark::aclib::ActAndMulOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
            }
        }
    }
    return true;
}

/** @brief Enqueues a packed tensor or split SwiGLU rows.
 * Packed output overlapping its input is staged until submission completes.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    const auto attrs = allspark::aclib::ActAndMulAttrs{std::nullopt, "silu", ggml_get_op_params_i32(dst, 1) != 0};
    if (dst->src[1]) return ggml_allspark_glu_submit(ctx, dst, attrs, false);
    const auto * src = dst->src[0];
    const size_t unit = ggml_type_size(dst->type);
    const uintptr_t src_address = reinterpret_cast<uintptr_t>(src->data);
    const uintptr_t dst_address = reinterpret_cast<uintptr_t>(dst->data);
    const bool overlap = src_address <= dst_address ? dst_address - src_address < ggml_nbytes(src) :
                                                      src_address - dst_address < ggml_nbytes(dst);
    ggml_allspark_pool_alloc temporary(ctx);
    if (overlap) {
        if (!temporary.alloc(ggml_nbytes(dst), GGML_ALLSPARK_ALIGNMENT)) return false;
        temporary.defer_release();
    }
    bool mergeable = true;
    size_t row_stride = src->nb[1];
    for (int axis = 2; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis - 1] > 1 && row_stride > SIZE_MAX / size_t(src->ne[axis - 1])) {
            mergeable = false;
            break;
        }
        row_stride *= size_t(src->ne[axis - 1]);
        if (src->ne[axis] > 1 && src->nb[axis] != row_stride) mergeable = false;
    }
    if (src->ne[0] % 2 || (!mergeable && src->nb[0] == unit)) {
        ggml_tensor staged = *dst;
        if (overlap) staged.data = temporary.data();
        if (!ggml_allspark_glu_submit(ctx, &staged, attrs, false)) return false;
    } else {
        ggml_allspark_tensor_layout input, output;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input.append(src->ne[axis], src->nb[axis] / unit);
            output.append(dst->ne[axis], dst->nb[axis] / unit);
        }
        const auto dtype = ggml_allspark_dtype(dst->type);
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, overlap ? temporary.data() : dst->data, output)};
        pending->op = std::make_unique<allspark::aclib::ActAndMulOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    }
    if (overlap && !ggml_allspark_check(ctx.memcpy_async(dst->data, temporary.data(), ggml_nbytes(dst),
            rtMemcpyDeviceToDevice, ctx.stream), "swiglu output copyback", ctx.device)) return false;
    temporary.allow_release();
    return true;
}

/** @brief Submits SwiGLU OAI rows with alpha and limit.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu_oai(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_glu_submit(ctx, dst, allspark::aclib::ActAndMulAttrs{ggml_get_op_params_f32(dst, 3), "swiglu_oai", false, ggml_get_op_params_f32(dst, 2)}, true);
}

/** @brief Submits clamped SwiGLU rows with limit.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_swiglu_clamp(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_glu_submit(ctx, dst, allspark::aclib::ActAndMulAttrs{ggml_get_op_params_f32(dst, 3), "swiglu"}, false);
}

/** @brief Checks elementwise inputs for row-wise ACLIB submission.
 * @param dst The node and its one or two inputs.
 * @param input_divisor Ratio between input and output row widths.
 * @return True if its type, shape and row strides are representable.
 */
bool ggml_allspark_supports_elementwise_rows(const ggml_tensor * dst, int64_t input_divisor) {
    if (!dst || !dst->src[0] || dst->src[2] || input_divisor <= 0 || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        !ggml_is_contiguous(dst)) return false;
    const auto * input = dst->src[0];
    const auto * other = dst->src[1];
    const size_t unit = ggml_type_size(dst->type);
    if ((input->ne[0] != 1 && input->nb[0] != unit) || input->nb[1] % unit || input->nb[1] / unit > INT64_MAX ||
        dst->ne[0] <= 0 || dst->ne[0] != input->ne[0] / input_divisor) return false;
    if (other && (other->type != input->type || !ggml_are_same_shape(input, other) ||
        (other->ne[0] != 1 && other->nb[0] != unit) || other->nb[1] % unit || other->nb[1] / unit > INT64_MAX)) return false;
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->ne[axis] != input->ne[axis]) return false;
    }
    return true;
}

/** @brief Submits elementwise row slices with an ACLIB operator and attributes.
 * Inputs and output remain owned by the backend until stream completion.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported elementwise node.
 * @param attrs Attributes for the selected ACLIB operator.
 * @return True if every slice was submitted.
 */
template <typename Op, typename Attrs>
static bool ggml_allspark_submit_elementwise_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const Attrs & attrs) {
    const auto * input = dst->src[0];
    const auto * other = dst->src[1];
    const size_t unit = ggml_type_size(dst->type);
    const auto dtype = ggml_allspark_dtype(dst->type);
    const bool single_row = input->nb[1] / unit < size_t(input->ne[0]) ||
        (other && other->nb[1] / unit < size_t(other->ne[0]));
    for (int64_t index3 = 0; index3 < input->ne[3]; ++index3) {
        for (int64_t index2 = 0; index2 < input->ne[2]; ++index2) {
            for (int64_t index1 = 0; index1 < input->ne[1]; index1 += single_row ? 1 : input->ne[1]) {
                const int64_t rows = single_row ? 1 : input->ne[1];
                ggml_allspark_tensor_layout input_layout, output_layout, other_layout;
                input_layout.append(rows, rows == 1 ? input->ne[0] : input->nb[1] / unit);
                input_layout.append(input->ne[0], 1);
                output_layout.append(rows, rows == 1 ? dst->ne[0] : dst->nb[1] / unit);
                output_layout.append(dst->ne[0], 1);
                auto * input_data = static_cast<char *>(input->data) + index1 * input->nb[1] + index2 * input->nb[2] + index3 * input->nb[3];
                auto * output_data = static_cast<char *>(dst->data) + index1 * dst->nb[1] + index2 * dst->nb[2] + index3 * dst->nb[3];
                auto pending = std::make_unique<ggml_allspark_inflight_op>();
                pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, input_data, input_layout)};
                if (other) {
                    other_layout.append(rows, rows == 1 ? other->ne[0] : other->nb[1] / unit);
                    other_layout.append(other->ne[0], 1);
                    auto * other_data = static_cast<char *>(other->data) + index1 * other->nb[1] + index2 * other->nb[2] + index3 * other->nb[3];
                    pending->inputs.push_back(ggml_allspark_bind_aclib_tensor(dtype, other_data, other_layout));
                }
                pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, output_data, output_layout)};
                pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
            }
        }
    }
    return true;
}

/** @brief Submits ReGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_reglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_submit_elementwise_rows<allspark::aclib::RegluOp>(ctx, dst, allspark::aclib::RegluAttrs(ggml_get_op_params_i32(dst, 1) != 0));
}

/** @brief Submits GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_submit_elementwise_rows<allspark::aclib::GegluOp>(ctx, dst, allspark::aclib::GegluAttrs(ggml_get_op_params_i32(dst, 1) != 0));
}

/** @brief Submits erf GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu_erf(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_submit_elementwise_rows<allspark::aclib::GegluErfOp>(ctx, dst, allspark::aclib::GegluErfAttrs(ggml_get_op_params_i32(dst, 1) != 0));
}

/** @brief Submits quick GeGLU rows to ACLIB.
 * @param ctx Backend owning the stream and descriptors.
 * @param dst A supported GLU node.
 * @return True if all rows were submitted.
 */
bool ggml_allspark_geglu_quick(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_submit_elementwise_rows<allspark::aclib::GegluQuickOp>(ctx, dst, allspark::aclib::GegluQuickAttrs(ggml_get_op_params_i32(dst, 1) != 0));
}

/**
 * @brief Checks a TOP_K node for the release-note contract.
 * @param dst The index output and F32 input.
 * @return True if the metadata is representable.
 */
bool ggml_allspark_supports_top_k(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_I32 || dst->src[0]->type != GGML_TYPE_F32) return false;
    const auto * src = dst->src[0];
    if (src->ne[0] <= 0 || src->ne[0] - 1 > INT32_MAX || dst->ne[0] < 0 || dst->ne[0] > src->ne[0] ||
        src->nb[1] % sizeof(float) != 0 || src->nb[1] / sizeof(float) > INT64_MAX || !ggml_is_contiguous(dst)) return false;
    int64_t rows = 1;
    for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] <= 0 || dst->ne[axis] != src->ne[axis] || src->ne[axis] > INT64_MAX / rows) return false;
        rows *= src->ne[axis];
    }
    return src->ne[0] <= INT64_MAX / rows && (dst->ne[0] == 0 || dst->ne[0] <= INT64_MAX / rows / int64_t(sizeof(float)));
}

/**
 * @brief Enqueues row-wise top-k indices and discards the values output.
 * @param ctx Backend context owning the stream and pool.
 * @param dst The supported TOP_K node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_top_k(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_top_k(dst)) return false;
    if (dst->ne[0] == 0) return true;
    const auto * src = dst->src[0];
    ggml_allspark_pool_alloc values(ctx);
    if (!values.alloc(ggml_nbytes(dst), GGML_ALLSPARK_ALIGNMENT)) return false;
    ggml_allspark_tensor_layout input, output;
    input.append(ggml_nrows(src), src->nb[1] / sizeof(float));
    input.append(src->ne[0], 1);
    output.append(ggml_nrows(dst), dst->ne[0]);
    output.append(dst->ne[0], 1);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, values.data(), output),
                        ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kInt32, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::TopkOp>(pending->inputs, pending->outputs,
        allspark::aclib::TopkAttrs(dst->ne[0], -1, true, false), ctx.aclib);
    values.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    values.allow_release();
    return true;
}

/**
 * @brief Checks a row-wise ARGSORT node for the release-note contract.
 * @param dst The index output and F32 input.
 * @return True if the metadata is representable.
 */
bool ggml_allspark_supports_argsort(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_I32 || dst->src[0]->type != GGML_TYPE_F32 ||
        (ggml_get_op_params_i32(dst, 0) != GGML_SORT_ORDER_DESC &&
         ggml_get_op_params_i32(dst, 0) != GGML_SORT_ORDER_ASC)) return false;
    const auto * src = dst->src[0];
    if (src->ne[0] <= 0 || src->ne[0] > INT32_MAX || src->nb[0] != sizeof(float) ||
        !ggml_is_contiguous(dst)) return false;
    int64_t rows = 1;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] <= 0 || dst->ne[axis] != src->ne[axis]) return false;
        if (axis > 0) {
            if (src->ne[axis] > INT64_MAX / rows) return false;
            rows *= src->ne[axis];
        }
    }
    return src->ne[0] <= INT64_MAX / rows / int64_t(sizeof(float));
}

/**
 * @brief Enqueues a full row-wise index sort in the requested direction.
 * @param ctx Backend context owning the stream and pool.
 * @param dst The supported ARGSORT node.
 * @return True if submission succeeds.
 */
bool ggml_allspark_argsort(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_argsort(dst)) return false;
    const auto * src = dst->src[0];
    ggml_allspark_tensor_layout input, output;
    input.append(src->ne[0], 1);
    output.append(dst->ne[0], 1);
    const bool descending = ggml_get_op_params_i32(dst, 0) == GGML_SORT_ORDER_DESC;
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                auto * src_row = static_cast<char *>(src->data) + i1*src->nb[1] + i2*src->nb[2] + i3*src->nb[3];
                auto * dst_row = static_cast<char *>(dst->data) + i1*dst->nb[1] + i2*dst->nb[2] + i3*dst->nb[3];
                auto pending = std::make_unique<ggml_allspark_inflight_op>();
                pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, src_row, input)};
                pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kInt32, dst_row, output)};
                pending->op = std::make_unique<allspark::aclib::ArgsortOp>(pending->inputs, pending->outputs,
                    allspark::aclib::ArgsortAttrs(-1, descending, false), ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
            }
        }
    }
    return true;
}

/**
 * @brief Checks a resampling node for representable ACLIB metadata.
 * @param dst The UPSCALE output and F32 input.
 * @return True when the requested mode and shapes are supported.
 */
bool ggml_allspark_supports_upscale(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst)) return false;
    const int32_t flags = ggml_get_op_params_i32(dst, 0);
    const int32_t mode = flags & 0xff;
    if (mode >= GGML_SCALE_MODE_COUNT || (flags & ~(0xff | GGML_SCALE_FLAG_ALIGN_CORNERS | GGML_SCALE_FLAG_ANTIALIAS)) ||
        ((flags & GGML_SCALE_FLAG_ANTIALIAS) && mode != GGML_SCALE_MODE_BILINEAR)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->src[0]->ne[axis] <= 0 || dst->src[0]->nb[axis] % sizeof(float) != 0 ||
            dst->src[0]->nb[axis] / sizeof(float) > INT64_MAX) return false;
        const int64_t input_size = dst->src[0]->ne[axis];
        const int64_t output_size = dst->ne[axis];
        if (input_size != output_size && (axis >= 2 || mode == GGML_SCALE_MODE_NEAREST)) {
            float scale = float(output_size) / float(input_size);
            if ((flags & GGML_SCALE_FLAG_ALIGN_CORNERS) && axis < 2 && input_size > 1 && output_size > 1) {
                scale = float(output_size - 1) / float(input_size - 1);
            }
            if (double(float(output_size - 1) / scale) >= double(input_size)) return false;
        }
    }
    std::array<int64_t, GGML_MAX_DIMS> shape{};
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) shape[axis] = dst->src[0]->ne[axis];
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (shape[axis] != dst->ne[axis] && (axis >= 2 || mode == GGML_SCALE_MODE_NEAREST)) {
            if (uint64_t(dst->ne[axis]) > SIZE_MAX / sizeof(int64_t)) return false;
            shape[axis] = dst->ne[axis];
            int64_t elements = 1;
            for (const auto extent : shape) {
                if (extent > INT64_MAX / elements / int64_t(sizeof(float))) return false;
                elements *= extent;
            }
        }
    }
    return true;
}

/**
 * @brief Enqueues index selection and spatial interpolation for UPSCALE.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The supported UPSCALE node.
 * @return True if all operations were submitted successfully.
 */
bool ggml_allspark_upscale(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_upscale(dst)) return false;
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const int32_t flags = ggml_get_op_params_i32(dst, 0);
    const int32_t mode = flags & 0xff;
    const bool aligned = flags & GGML_SCALE_FLAG_ALIGN_CORNERS;
    if (mode == GGML_SCALE_MODE_BILINEAR && aligned && (flags & GGML_SCALE_FLAG_ANTIALIAS)) {
        const int64_t in_w = src->ne[0], in_h = src->ne[1], out_w = dst->ne[0], out_h = dst->ne[1];
        if (uint64_t(in_w) > SIZE_MAX / size_t(out_w) / sizeof(float) ||
            uint64_t(in_h) > SIZE_MAX / size_t(out_h) / sizeof(float) ||
            uint64_t(in_w) > SIZE_MAX / size_t(out_h) / sizeof(float)) return false;
        const auto weights = [](int64_t input, int64_t output) {
            auto result = std::make_shared<std::vector<float>>(size_t(input) * size_t(output), 0.0f);
            const float scale = input > 1 && output > 1 ? float(output - 1) / float(input - 1) : float(output) / float(input);
            const float support = std::max(1.0f, 1.0f / scale);
            for (int64_t index = 0; index < output; ++index) {
                const float center = float(index) / scale;
                const int64_t begin = std::max<int64_t>(center - support, 0);
                const int64_t end = std::min<int64_t>(center + support, input);
                float total = 0.0f;
                for (int64_t source = begin; source < end; ++source) {
                    const float value = std::max(1.0f - std::abs((float(source) - center) / support), 0.0f);
                    (*result)[size_t(index * input + source)] = value;
                    total += value;
                }
                if (total > 0) for (int64_t source = begin; source < end; ++source) (*result)[size_t(index * input + source)] /= total;
            }
            return result;
        };
        auto wx = weights(in_w, out_w), wy = weights(in_h, out_h);
        ggml_allspark_pool_alloc x_weights(ctx), y_weights(ctx), intermediate(ctx);
        if (!x_weights.alloc(wx->size() * sizeof(float), GGML_ALLSPARK_ALIGNMENT) ||
            !y_weights.alloc(wy->size() * sizeof(float), GGML_ALLSPARK_ALIGNMENT) ||
            !intermediate.alloc(size_t(out_h * in_w) * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
        x_weights.defer_release(); y_weights.defer_release(); intermediate.defer_release();
        for (const auto & pair : {std::make_pair(wx, x_weights.data()), std::make_pair(wy, y_weights.data())}) {
            auto upload = std::make_unique<ggml_allspark_inflight_op>();
            upload->host_buffer = pair.first;
            ctx.inflight.push_back(std::move(upload));
            if (!ggml_allspark_check(ctx.memcpy_async(pair.second, pair.first->data(), pair.first->size() * sizeof(float),
                    rtMemcpyHostToDevice, ctx.stream), "UPSCALE weights H2D", ctx.device)) return false;
        }
        ggml_allspark_tensor_layout y_layout, x_layout, input_layout, middle_layout, output_layout;
        y_layout.append(out_h, in_h); y_layout.append(in_h, 1);
        x_layout.append(in_w, 1); x_layout.append(out_w, in_w);
        input_layout.append(in_h, src->nb[1] / sizeof(float)); input_layout.append(in_w, src->nb[0] / sizeof(float));
        middle_layout.append(out_h, in_w); middle_layout.append(in_w, 1);
        output_layout.append(out_h, out_w); output_layout.append(out_w, 1);
        for (int64_t batch3 = 0; batch3 < dst->ne[3]; ++batch3) for (int64_t batch2 = 0; batch2 < dst->ne[2]; ++batch2) {
            const int64_t source2 = int64_t(float(batch2) / (float(dst->ne[2]) / float(src->ne[2])));
            const int64_t source3 = int64_t(float(batch3) / (float(dst->ne[3]) / float(src->ne[3])));
            auto first = std::make_unique<ggml_allspark_inflight_op>();
            first->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, y_weights.data(), y_layout),
                ggml_allspark_bind_aclib_tensor(DataType::kFloat32, (char *) src->data + source2 * src->nb[2] + source3 * src->nb[3], input_layout)};
            first->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, intermediate.data(), middle_layout)};
            first->op = std::make_unique<MmOp>(first->inputs, first->outputs, MmAttrs{}, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(first))) return false;
            auto second = std::make_unique<ggml_allspark_inflight_op>();
            second->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, intermediate.data(), middle_layout),
                ggml_allspark_bind_aclib_tensor(DataType::kFloat32, x_weights.data(), x_layout)};
            second->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32,
                (char *) dst->data + batch2 * dst->nb[2] + batch3 * dst->nb[3], output_layout)};
            second->op = std::make_unique<MmOp>(second->inputs, second->outputs, MmAttrs{}, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(second))) return false;
        }
        x_weights.allow_release(); y_weights.allow_release(); intermediate.allow_release();
        return true;
    }
    std::array<int64_t, GGML_MAX_DIMS> shape{}, strides{};
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        shape[axis] = src->ne[axis];
        strides[axis] = src->nb[axis] / sizeof(float);
    }
    std::vector<int> axes;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] != dst->ne[axis] && (axis >= 2 || mode == GGML_SCALE_MODE_NEAREST)) axes.push_back(axis);
    }
    std::vector<std::unique_ptr<ggml_allspark_pool_alloc>> temporaries;
    void * current = src->data;
    for (size_t step = 0; step < axes.size(); ++step) {
        const int axis = axes[step];
        const int64_t input_size = shape[axis];
        const int64_t output_size = dst->ne[axis];
        float scale = float(output_size) / float(input_size);
        if (aligned && axis < 2 && input_size > 1 && output_size > 1) scale = float(output_size - 1) / float(input_size - 1);
        auto host = std::make_unique<ggml_allspark_inflight_op>();
        host->host_indices.resize(output_size);
        for (int64_t index = 0; index < output_size; ++index) {
            host->host_indices[index] = int64_t(float(index) / scale);
            if (host->host_indices[index] >= input_size) return false;
        }
        auto index_memory = std::make_unique<ggml_allspark_pool_alloc>(ctx);
        if (!index_memory->alloc(size_t(output_size) * sizeof(int64_t), GGML_ALLSPARK_ALIGNMENT)) return false;
        void * indices = index_memory->data();
        index_memory->defer_release();
        temporaries.push_back(std::move(index_memory));
        const void * host_data = host->host_indices.data();
        ctx.inflight.push_back(std::move(host));
        if (!ggml_allspark_check(ctx.memcpy_async(indices, host_data, size_t(output_size) * sizeof(int64_t),
                rtMemcpyHostToDevice, ctx.stream), "UPSCALE index copy", ctx.device)) return false;
        ggml_allspark_tensor_layout input_layout, output_layout, index_layout;
        for (int dim = GGML_MAX_DIMS - 1; dim >= 0; --dim) input_layout.append(shape[dim], strides[dim]);
        shape[axis] = output_size;
        int64_t dense = 1;
        for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
            strides[dim] = dense;
            if (shape[dim] > INT64_MAX / dense) return false;
            dense *= shape[dim];
        }
        for (int dim = GGML_MAX_DIMS - 1; dim >= 0; --dim) output_layout.append(shape[dim], strides[dim]);
        index_layout.append(output_size, 1);
        void * output = dst->data;
        auto temporary = std::make_unique<ggml_allspark_pool_alloc>(ctx);
        if (uint64_t(dense) > SIZE_MAX / sizeof(float) || !temporary->alloc(size_t(dense) * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
        output = temporary->data();
        temporary->defer_release();
        temporaries.push_back(std::move(temporary));
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, current, input_layout),
                           ggml_allspark_bind_aclib_tensor(DataType::kInt64, indices, index_layout)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, output, output_layout)};
        pending->op = std::make_unique<IndexSelectOp>(pending->inputs, pending->outputs, IndexSelectAttrs(3 - axis), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        current = output;
    }
    {
        ggml_allspark_tensor_layout input_layout, output_layout;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input_layout.append(shape[axis], strides[axis]);
            output_layout.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
        }
        InterpolateAttrs attrs;
        attrs.layout = "NCHW";
        attrs.size = std::vector<int64_t>{dst->ne[1], dst->ne[0]};
        attrs.mode = mode == GGML_SCALE_MODE_NEAREST ? "nearest" : mode == GGML_SCALE_MODE_BILINEAR ? "bilinear" : "bicubic";
        if (mode != GGML_SCALE_MODE_NEAREST) attrs.align_corners = aligned;
        attrs.antialias = flags & GGML_SCALE_FLAG_ANTIALIAS;
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, current, input_layout)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output_layout)};
        pending->op = std::make_unique<InterpolateOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    }
    for (auto & temporary : temporaries) temporary->allow_release();
    return true;
}

/**
 * @brief Checks that a tensor has nonempty, element-addressable dimensions.
 * @param tensor Tensor metadata without requiring allocated storage.
 * @param unit Number of bytes per descriptor element.
 * @return True if the dimensions and strides fit the ACLIB descriptor.
 */
static bool ggml_allspark_descriptor_valid(const ggml_tensor * tensor, size_t unit) {
    if (!tensor || !unit) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (tensor->ne[axis] <= 0 || tensor->nb[axis] % unit || tensor->nb[axis] / unit > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Builds an outermost-first descriptor using existing tensor strides.
 * @param tensor Tensor with validated dimensions and strides.
 * @param unit Bytes per descriptor element.
 * @return The non-owning layout metadata.
 */
static ggml_allspark_tensor_layout ggml_allspark_descriptor_layout(const ggml_tensor * tensor, size_t unit) {
    ggml_allspark_tensor_layout layout;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        layout.append(tensor->ne[axis], tensor->nb[axis] / unit);
    }
    return layout;
}

/**
 * @brief Checks whether CONT can be represented by ACLIB.
 * @param dst The CONT node and its source.
 * @return True for nonempty representable same-type copies.
 */
bool ggml_allspark_supports_cont(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type || dst->type < 0 || dst->type >= GGML_TYPE_COUNT) return false;
    const auto * src = dst->src[0];
    const int64_t block = ggml_blck_size(dst->type);
    const size_t bytes = ggml_type_size(dst->type);
    if (!block || !bytes || src->ne[0] % block || dst->ne[0] % block ||
        !ggml_allspark_descriptor_valid(src, block == 1 && ggml_allspark_dtype(dst->type) != allspark::aclib::DataType::kDefault ? bytes : 1) ||
        !ggml_allspark_descriptor_valid(dst, block == 1 && ggml_allspark_dtype(dst->type) != allspark::aclib::DataType::kDefault ? bytes : 1)) return false;
    return ggml_nelements(src) == ggml_nelements(dst) && ggml_is_contiguous(dst);
}

/**
 * @brief Enqueues a logical copy with the requested output shape.
 * @param ctx Backend context owning the stream.
 * @param dst A supported CONT node.
 * @return True on successful submission.
 */
bool ggml_allspark_cont(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_cont(dst)) return false;
    const auto * src = dst->src[0];
    const int64_t block = ggml_blck_size(dst->type);
    const size_t bytes = ggml_type_size(dst->type);
    auto dtype = ggml_allspark_dtype(dst->type);
    const bool raw = block != 1 || dtype == allspark::aclib::DataType::kDefault;
    ggml_allspark_tensor_layout input, output;
    if (raw) {
        dtype = allspark::aclib::DataType::kUint8;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input.append(axis == 0 ? src->ne[axis] / block : src->ne[axis], src->nb[axis]);
            output.append(axis == 0 ? dst->ne[axis] / block : dst->ne[axis], dst->nb[axis]);
        }
        input.append(bytes, 1);
        output.append(bytes, 1);
    } else {
        input = ggml_allspark_descriptor_layout(src, bytes);
        output = ggml_allspark_descriptor_layout(dst, bytes);
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::ContiguousOp>(pending->inputs, pending->outputs,
        allspark::aclib::ContiguousAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks the GGML diagonal embedding metadata.
 * @param dst The DIAG node and its source.
 * @return True for representable supported input and output layouts.
 */
bool ggml_allspark_supports_diag(const ggml_tensor * dst) {
    if (!dst || !dst->src[0]) return false;
    const auto * src = dst->src[0];
    if (src->type != dst->type || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16)) return false;
    const size_t bytes = ggml_type_size(dst->type);
    return ggml_allspark_descriptor_valid(src, bytes) && ggml_allspark_descriptor_valid(dst, bytes) &&
        src->ne[1] == 1 && src->nb[0] == bytes && dst->ne[0] == src->ne[0] && dst->ne[1] == src->ne[0] &&
        dst->ne[2] == src->ne[2] && dst->ne[3] == src->ne[3] && ggml_is_contiguous(dst);
}

/**
 * @brief Enqueues a batched main diagonal embedding.
 * @param ctx Backend context owning the stream.
 * @param dst A supported DIAG node.
 * @return True on successful submission.
 */
bool ggml_allspark_diag(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_diag(dst)) return false;
    const auto * src = dst->src[0];
    const size_t bytes = ggml_type_size(dst->type);
    ggml_allspark_tensor_layout input;
    for (int axis : {3, 2, 0}) input.append(src->ne[axis], src->nb[axis] / bytes);
    const auto output = ggml_allspark_descriptor_layout(dst, bytes);
    const auto dtype = ggml_allspark_dtype(dst->type);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, output)};
    pending->op = std::make_unique<allspark::aclib::DiagEmbedOp>(pending->inputs, pending->outputs,
        allspark::aclib::DiagEmbedAttrs(0, -2, -1), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Checks the GGML lower triangular solve metadata.
 * @param dst The SOLVE_TRI node and its sources.
 * @return True for representable F32 inputs and output.
 */
bool ggml_allspark_supports_solve_tri(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1]) return false;
    const auto * lhs = dst->src[0];
    const auto * rhs = dst->src[1];
    return dst->type == GGML_TYPE_F32 && lhs->type == dst->type && rhs->type == dst->type &&
        ggml_allspark_descriptor_valid(lhs, sizeof(float)) && ggml_allspark_descriptor_valid(rhs, sizeof(float)) &&
        ggml_allspark_descriptor_valid(dst, sizeof(float)) && lhs->ne[0] == lhs->ne[1] &&
        lhs->ne[1] == rhs->ne[1] && lhs->ne[2] == rhs->ne[2] && lhs->ne[3] == rhs->ne[3] &&
        ggml_are_same_shape(dst, rhs);
}

/**
 * @brief Enqueues a left lower triangular solve.
 * @param ctx Backend context owning the stream.
 * @param dst A supported SOLVE_TRI node.
 * @return True on successful submission.
 */
bool ggml_allspark_solve_tri(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_solve_tri(dst)) return false;
    const auto dtype = allspark::aclib::DataType::kFloat32;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    for (int index = 0; index < 2; ++index) {
        auto * src = dst->src[index];
        pending->inputs.push_back(ggml_allspark_bind_aclib_tensor(dtype, src->data,
            ggml_allspark_descriptor_layout(src, sizeof(float))));
    }
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data,
        ggml_allspark_descriptor_layout(dst, sizeof(float)))};
    pending->op = std::make_unique<allspark::aclib::SolveTriangularOp>(pending->inputs, pending->outputs,
        allspark::aclib::SolveTriangularAttrs(false, true, false), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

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
 * @brief Checks GET_ROWS shapes, byte spans and ACLIB element strides.
 *
 * @param dst The GET_ROWS node with a table and I32 row indices.
 * @return True for a supported table and a dense, independent result.
 */
bool ggml_allspark_supports_get_rows(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1]) {
        return false;
    }
    const auto * table = dst->src[0];
    const auto * indices = dst->src[1];
    switch (table->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_I32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }

    if (indices->type != GGML_TYPE_I32 || indices->ne[3] != 1 ||
        indices->ne[1] != table->ne[2] || indices->ne[2] != table->ne[3] ||
        dst->type != (table->type == GGML_TYPE_I32 ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
        dst->ne[0] != table->ne[0] || dst->ne[1] != indices->ne[0] ||
        dst->ne[2] != table->ne[2] || dst->ne[3] != table->ne[3]) {
        return false;
    }

    // An empty selection has no indices to validate or rows to read.
    if (ggml_is_empty(dst)) {
        return ggml_is_empty(indices) || ggml_is_empty(table);
    }

    size_t table_bytes, index_bytes, output_bytes;
    if (!ggml_allspark_nbytes(table, table_bytes) || !table_bytes || table_bytes > INT64_MAX ||
        !ggml_allspark_nbytes(indices, index_bytes) || !index_bytes || index_bytes > INT64_MAX ||
        !ggml_allspark_nbytes(dst, output_bytes) || !output_bytes || output_bytes > INT64_MAX ||
        !ggml_is_contiguous(dst) || table->ne[0] > INT64_MAX / table->ne[1] / (int64_t) sizeof(float)) {
        return false;
    }

    const bool quantized = ggml_is_quantized(table->type);
    if (quantized && (table->ne[0] % 32 != 0 || table->nb[0] != ggml_type_size(table->type))) {
        return false;
    }
    const size_t unit = quantized ? sizeof(ggml_fp16_t) : ggml_type_size(table->type);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (table->nb[i] % unit != 0 || table->nb[i] > INT64_MAX ||
            indices->nb[i] % sizeof(int32_t) != 0 || indices->nb[i] > INT64_MAX) {
            return false;
        }
    }

    if (dst->data) {
        if (table->data && ggml_allspark_ranges_overlap(dst->data, output_bytes, table->data, table_bytes)) {
            return false;
        }
        if (indices->data && ggml_allspark_ranges_overlap(dst->data, output_bytes, indices->data, index_bytes)) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Submits a tensor conversion or a strided byte copy.
 *
 * @param ctx The backend context owning the stream.
 * @param dst The graph node used for diagnostics.
 * @param input Source descriptor retained through execution.
 * @param output Destination descriptor retained through execution.
 * @return True if the cast was submitted.
 */
static bool ggml_allspark_cast(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        const std::shared_ptr<allspark::aclib::Tensor> & input,
        const std::shared_ptr<allspark::aclib::Tensor> & output) {
    using namespace allspark::aclib;
    auto cast = std::make_unique<ggml_allspark_inflight_op>();
    cast->inputs = { input };
    cast->outputs = { output };
    cast->op = std::make_unique<CastOp>(cast->inputs, cast->outputs, CastAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(cast));
}

/**
 * @brief Recovers an attribute whose F32 softplus reproduces a stored value.
 * @param value Stored transformed value.
 * @param bias Bias added after softplus in ggml.
 * @param raw Recovered raw attribute on success.
 * @return True only when the F32 forward transform matches exactly.
 */
static bool ggml_allspark_inverse_softplus(float value, float bias, float & raw) {
    if (std::isnan(value)) {
        raw = std::numeric_limits<float>::quiet_NaN();
        return true;
    }
    if (std::isinf(bias)) {
        raw = 0.0f;
        return value == bias;
    }
    if (std::isnan(bias)) return false;
    if (value == std::numeric_limits<float>::infinity()) {
        raw = value;
        return true;
    }
    const float target = value - bias;
    if (target == 0.0f && value == bias) {
        raw = -std::numeric_limits<float>::infinity();
        return true;
    }
    if (!std::isfinite(value) || !(target > 0.0f)) return false;
    const float center = target > 20.0f ? target : std::log(std::expm1(target));
    if (!std::isfinite(center)) return false;
    float low = center;
    float high = center;
    for (int attempt = 0; attempt < 64; ++attempt) {
        for (float candidate : { low, high }) {
            const float transformed = candidate > 20.0f ? candidate : std::log1p(std::exp(candidate));
            if (bias + transformed == value) {
                raw = candidate;
                return true;
            }
        }
        low = std::nextafter(low, -std::numeric_limits<float>::infinity());
        high = std::nextafter(high, std::numeric_limits<float>::infinity());
    }
    return false;
}

/**
 * @brief Checks XIELU metadata and recoverable raw attributes.
 * @param dst XIELU output and input metadata.
 * @return True when the node can be submitted.
 */
bool ggml_allspark_supports_xielu(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->view_src) return false;
    const ggml_tensor * src = dst->src[0];
    if ((dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        src->type != dst->type || !ggml_are_same_shape(src, dst) || !ggml_is_contiguous(dst)) return false;
    const size_t unit = ggml_type_size(src->type);
    if (src->nb[0] != unit) return false;
    size_t input_span = 0;
    size_t output_span = 0;
    if (!ggml_allspark_nbytes(src, input_span) || !ggml_allspark_nbytes(dst, output_span)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->ne[axis] < 0 || src->nb[axis] % unit || src->nb[axis] / unit > INT64_MAX) return false;
    }
    if (ggml_is_empty(dst)) return true;
    float alpha_n, alpha_p;
    return ggml_allspark_inverse_softplus(ggml_get_op_params_f32(dst, 1), ggml_get_op_params_f32(dst, 3), alpha_n) &&
        ggml_allspark_inverse_softplus(ggml_get_op_params_f32(dst, 2), 0.0f, alpha_p);
}

/**
 * @brief Enqueues XIELU with conversion and bounded tiles as needed.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Supported XIELU output and input.
 * @return True if all work was submitted.
 */
bool ggml_allspark_xielu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_xielu(dst)) return false;
    if (ggml_is_empty(dst)) return true;
    using namespace allspark::aclib;
    const ggml_tensor * src = dst->src[0];
    float alpha_n, alpha_p;
    if (!ggml_allspark_inverse_softplus(ggml_get_op_params_f32(dst, 1), ggml_get_op_params_f32(dst, 3), alpha_n) ||
        !ggml_allspark_inverse_softplus(ggml_get_op_params_f32(dst, 2), 0.0f, alpha_p)) return false;
    const XieluAttrs attrs(alpha_n, alpha_p, ggml_get_op_params_f32(dst, 3), ggml_get_op_params_f32(dst, 4));
    const bool bf16 = src->type == GGML_TYPE_BF16;
    const bool convert = bf16 || !ggml_is_contiguous(src);
    const size_t unit = ggml_type_size(src->type);
    size_t input_span = 0;
    size_t output_span = 0;
    if (!ggml_allspark_nbytes(src, input_span) || !ggml_allspark_nbytes(dst, output_span)) return false;
    const size_t count = output_span / unit;
    if (input_span <= INT32_MAX && output_span <= INT32_MAX && count <= INT32_MAX / sizeof(float)) {
        const int rank = ggml_n_dims(src);
        auto input = ggml_allspark_bind_ranked(src, rank);
        auto output = ggml_allspark_bind_ranked(dst, rank);
        auto compute_input = input;
        auto compute_output = output;
        ggml_allspark_pool_alloc temporary(ctx);
        const size_t compute_unit = bf16 ? sizeof(float) : unit;
        if (convert && !temporary.alloc(count * compute_unit * (bf16 ? 2 : 1), GGML_ALLSPARK_ALIGNMENT)) return false;
        if (convert) {
            temporary.defer_release();
            ggml_allspark_tensor_layout dense;
            for (int axis = rank - 1; axis >= 0; --axis) dense.append(dst->ne[axis], dst->nb[axis] / unit);
            const auto dtype = bf16 ? DataType::kFloat32 : ggml_allspark_dtype(src->type);
            compute_input = ggml_allspark_bind_aclib_tensor(dtype, temporary.data(), dense);
            if (!ggml_allspark_cast(ctx, dst, input, compute_input)) return false;
            if (bf16) {
                compute_output = ggml_allspark_bind_aclib_tensor(dtype,
                        (char *) temporary.data() + count * sizeof(float), dense);
            }
        }
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = { compute_input };
        pending->outputs = { compute_output };
        pending->op = std::make_unique<XieluOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        if (bf16 && !ggml_allspark_cast(ctx, dst, compute_output, output)) return false;
        if (convert) temporary.allow_release();
        return true;
    }
    const size_t tile = std::min<size_t>((size_t) src->ne[0], 1024 * 1024);
    ggml_allspark_pool_alloc temporary(ctx);
    if (convert && !temporary.alloc(tile * (bf16 ? 2 * sizeof(float) : unit), GGML_ALLSPARK_ALIGNMENT)) return false;
    if (convert) temporary.defer_release();
    for (int64_t i3 = 0; i3 < src->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < src->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < src->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < src->ne[0]; i0 += tile) {
                    const size_t count = std::min<size_t>(tile, (size_t) (src->ne[0] - i0));
                    ggml_allspark_tensor_layout layout;
                    layout.append(count, 1);
                    const size_t src_offset = i3 * src->nb[3] + i2 * src->nb[2] + i1 * src->nb[1] + i0 * unit;
                    const size_t dst_offset = i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1] + i0 * unit;
                    auto input = ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(src->type), (char *) src->data + src_offset, layout);
                    auto output = ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(dst->type), (char *) dst->data + dst_offset, layout);
                    auto compute_input = input;
                    auto compute_output = output;
                    if (convert) {
                        const auto dtype = bf16 ? DataType::kFloat32 : ggml_allspark_dtype(src->type);
                        compute_input = ggml_allspark_bind_aclib_tensor(dtype, temporary.data(), layout);
                        if (!ggml_allspark_cast(ctx, dst, input, compute_input)) return false;
                    }
                    if (bf16) {
                        compute_output = ggml_allspark_bind_aclib_tensor(DataType::kFloat32,
                                (char *) temporary.data() + tile * sizeof(float), layout);
                    }
                    auto pending = std::make_unique<ggml_allspark_inflight_op>();
                    pending->inputs = { compute_input };
                    pending->outputs = { compute_output };
                    pending->op = std::make_unique<XieluOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
                    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
                    if (bf16 && !ggml_allspark_cast(ctx, dst, compute_output, output)) return false;
                }
            }
        }
    }
    if (convert) temporary.allow_release();
    return true;
}

/**
 * @brief Checks the same node metadata used for RoPE submission.
 *
 * @param dst Forward RoPE node.
 * @return True if no unsupported layout or parameter is known.
 */
bool ggml_allspark_supports_rope(const ggml_tensor * dst) {
    ggml_allspark_rope_plan plan;
    return ggml_allspark_prepare_rope(dst, plan);
}

/**
 * @brief Builds one F32 cosine and sine plane shared across heads and batches.
 *
 * @param dst RoPE node containing the YaRN parameters.
 * @param plan Validated pairing mode, window and section lengths.
 * @param positions One or four consecutive planes of token positions.
 * @param factors Optional frequency divisors for the rotated pairs.
 * @param table Cosines followed by sines, in token-major order.
 */
static void ggml_allspark_rope_coefficients(const ggml_tensor * dst, const ggml_allspark_rope_plan & plan,
        const int32_t * positions, const float * factors, float * table) {
    const int64_t tokens = dst->ne[2];
    const bool vision = plan.mode == GGML_ROPE_TYPE_VISION;
    const int pairs = vision ? dst->ne[0] / 2 : plan.rotary_dim / 2;
    const int axes = (plan.mode == GGML_ROPE_TYPE_IMROPE || plan.mode == GGML_ROPE_TYPE_MROPE || vision) ? 4 : 1;
    float params[6];
    memcpy(params, dst->op_params + 5, sizeof(params));
    const auto & [base, scale, ext, attn, beta_fast, beta_slow] = params;
    float gain = attn;
    const float step = powf(base, -2.0f / plan.rotary_dim);
    float corr[2] = {};
    if (ext != 0.0f) {
        ggml_rope_yarn_corr_dims(plan.rotary_dim, ggml_get_op_params_i32(dst, 4), base,
                beta_fast, beta_slow, ggml_rope_get_truncate(dst), corr);
        gain *= 1.0f + 0.1f * logf(1.0f / scale);
    }

    for (int64_t t = 0; t < tokens; ++t) {
        float theta[4];
        for (int axis = 0; axis < axes; ++axis) {
            theta[axis] = (float) positions[axis * tokens + t];
        }
        for (int j = 0; j < pairs; ++j) {
            int axis = 0;
            if (axes == 4) {
                const int sector = j % plan.period;
                if (vision) {
                    if (sector == 0) theta[0] = (float) positions[t];
                    else if (sector == plan.sections[0]) theta[1] = (float) positions[tokens + t];
                    else if (sector == plan.sections[0] + plan.sections[1]) theta[2] = (float) positions[2 * tokens + t];
                    else if (sector == plan.sections[0] + plan.sections[1] + plan.sections[2]) theta[3] = (float) positions[3 * tokens + t];
                }
                if (plan.mode == GGML_ROPE_TYPE_IMROPE) {
                    axis = sector % 3;
                    if (sector >= 3 * plan.sections[axis]) axis = 3;
                } else if (sector >= plan.sections[0] + plan.sections[1] + plan.sections[2]) {
                    axis = 3;
                } else if (sector >= plan.sections[0] + plan.sections[1]) {
                    axis = 2;
                } else if (sector >= plan.sections[0]) {
                    axis = 1;
                }
            }
            const float angle = theta[axis] / (factors ? factors[j] : 1.0f);
            float scaled = scale * angle;
            if (ext != 0.0f) {
                const float ramp = (j - corr[0]) / std::max(0.001f, corr[1] - corr[0]);
                const float mix = (1.0f - std::clamp(ramp, 0.0f, 1.0f)) * ext;
                scaled = scaled * (1.0f - mix) + angle * mix;
            }
            table[t * pairs + j] = cosf(scaled) * gain;
            table[(tokens + t) * pairs + j] = sinf(scaled) * gain;
            // Only coordinate selection repeats. All frequencies keep advancing.
            for (int i = 0; i < axes; ++i) {
                theta[i] *= step;
            }
        }
    }
}

/**
 * @brief Reads dynamic positions and factors in stream order and uploads RoPE tables.
 *
 * @param ctx Backend retaining transfers even on partial submission failure.
 * @param dst Forward node with device-resident inputs.
 * @param plan Validated metadata and byte spans.
 * @param device Pool allocation for both coefficient planes.
 * @return True once the upload has been queued.
 */
static bool ggml_allspark_rope_upload(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        const ggml_allspark_rope_plan & plan, void * device) {
    struct host_inputs {
        std::vector<int32_t> positions;
        std::vector<float> factors;
    };
    auto inputs = std::make_shared<host_inputs>();
    inputs->positions.resize(dst->src[1]->ne[0]);
    if (dst->src[2]) {
        inputs->factors.resize(plan.mode == GGML_ROPE_TYPE_VISION ? dst->ne[0] / 2 : plan.rotary_dim / 2);
    }

    auto read = std::make_unique<ggml_allspark_inflight_op>();
    read->host_buffer = inputs;
    ctx.inflight.push_back(std::move(read));
    if (!ggml_allspark_check(ctx.memcpy_async(inputs->positions.data(), dst->src[1]->data, plan.spans[1],
                rtMemcpyDeviceToHost, ctx.stream), "RoPE positions D2H", ctx.device) ||
        (dst->src[2] && !ggml_allspark_check(ctx.memcpy_async(inputs->factors.data(), dst->src[2]->data,
                inputs->factors.size() * sizeof(float), rtMemcpyDeviceToHost, ctx.stream), "RoPE factors D2H", ctx.device)) ||
        !ggml_allspark_wait(ctx)) {
        return false;
    }

    auto table = std::make_shared<std::vector<float>>(dst->ne[2] *
            (plan.mode == GGML_ROPE_TYPE_VISION ? dst->ne[0] : plan.rotary_dim));
    ggml_allspark_rope_coefficients(dst, plan, inputs->positions.data(),
            dst->src[2] ? inputs->factors.data() : nullptr, table->data());
    auto upload = std::make_unique<ggml_allspark_inflight_op>();
    upload->host_buffer = table;
    ctx.inflight.push_back(std::move(upload));
    return ggml_allspark_check(ctx.memcpy_async(device, table->data(), table->size() * sizeof(float),
            rtMemcpyHostToDevice, ctx.stream), "RoPE coefficients H2D", ctx.device);
}

/**
 * @brief Writes a packed rotation back while preserving untouched channels.
 *
 * @param ctx Stream owning the packed result.
 * @param dst Destination with disjoint, possibly padded rows.
 * @param plan Rotation window in channels.
 * @param result Dense device rows in the original storage type.
 * @return True if all device copies were submitted.
 */
static bool ggml_allspark_rope_store(ggml_backend_allspark_context & ctx, ggml_tensor * dst,
        const ggml_allspark_rope_plan & plan, const void * result) {
    const auto * x = dst->src[0];
    const size_t bytes = ggml_type_size(dst->type);
    const size_t start = plan.offset * bytes;
    const size_t width = plan.width * bytes;
    const size_t row = dst->ne[0] * bytes;
    const auto copy = [&](void * to, const void * from, size_t size) {
        if (plan.mode == GGML_ROPE_TYPE_MROPE || plan.mode == GGML_ROPE_TYPE_VISION) {
            ggml_allspark_tensor_layout layout;
            layout.append(size / bytes, 1);
            auto pending = std::make_unique<ggml_allspark_inflight_op>();
            pending->inputs = {ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(dst->type), const_cast<void *>(from), layout)};
            pending->outputs = {ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(dst->type), to, layout)};
            pending->op = std::make_unique<allspark::aclib::CopyOp>(pending->inputs, pending->outputs, allspark::aclib::CopyAttrs{}, ctx.aclib);
            return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
        }
        return ggml_allspark_check(ctx.memcpy_async(to, from, size, rtMemcpyDeviceToDevice, ctx.stream),
                                   "RoPE result D2D", ctx.device);
    };
    const bool dense = ggml_is_contiguous(dst);
    if (dense && width == row) {
        return copy(dst->data, result, plan.spans[3]);
    }
    const bool preserve = width != row && x->data != dst->data;
    const bool bulk = preserve && dense && ggml_is_contiguous(x);
    if (bulk && !copy(dst->data, x->data, plan.spans[3])) {
        return false;
    }
    const char * packed = static_cast<const char *>(result);
    for (int64_t b = 0; b < dst->ne[3]; ++b) {
        for (int64_t t = 0; t < dst->ne[2]; ++t) {
            for (int64_t h = 0; h < dst->ne[1]; ++h) {
                char * out = static_cast<char *>(dst->data) + b * dst->nb[3] + t * dst->nb[2] + h * dst->nb[1];
                if (preserve && !bulk) {
                    const char * in = static_cast<const char *>(x->data) + b * x->nb[3] + t * x->nb[2] + h * x->nb[1];
                    if (!copy(out, in, row)) {
                        return false;
                    }
                }
                if (!copy(out + start, packed, width)) {
                    return false;
                }
                packed += width;
            }
        }
    }
    return true;
}

/**
 * @brief Submits a single F32 RoPE rotation for all batches and heads.
 *
 * @param ctx Stream and temporary pool for casts, packing and rotation.
 * @param dst Output node. Exact input aliases use independent ACLIB storage.
 * @return True after all operations have been queued on the same stream.
 */
bool ggml_allspark_rope(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    ggml_allspark_rope_plan plan;
    if (!ggml_allspark_prepare_rope(dst, plan) || !ggml_allspark_tensor_storage(dst, ctx.device, plan.spans[3])) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (dst->src[i] && !ggml_allspark_tensor_storage(dst->src[i], ctx.device, plan.spans[i])) {
            return false;
        }
    }

    const auto * x = dst->src[0];
    const int64_t heads = x->ne[1], tokens = x->ne[2];
    const size_t bytes = ggml_type_size(x->type);
    const size_t count = ggml_nrows(x) * plan.width;
    const size_t table_bytes = tokens * (plan.mode == GGML_ROPE_TYPE_VISION ? x->ne[0] : plan.rotary_dim) * sizeof(float);
    const auto dtype = ggml_allspark_dtype(x->type);
    const bool convert = dst->type != GGML_TYPE_F32;
    const bool window = plan.width != x->ne[0];
    const bool pack = window || (heads > 1 && x->nb[1] != bytes * x->ne[0]) || (convert && !ggml_is_contiguous(x));
    const bool scatter = window || !ggml_is_contiguous(dst) || (!convert && x->data == dst->data);

    ggml_allspark_pool_alloc table(ctx), packed(ctx), expanded(ctx), rotated(ctx);
    if (!table.alloc(table_bytes, GGML_ALLSPARK_ALIGNMENT) ||
        ((pack || (convert && scatter)) && !packed.alloc(count * bytes, GGML_ALLSPARK_ALIGNMENT)) ||
        (convert && !expanded.alloc(count * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) ||
        ((convert || scatter) && !rotated.alloc(count * sizeof(float), GGML_ALLSPARK_ALIGNMENT))) {
        return false;
    }
    table.defer_release();
    packed.defer_release();
    expanded.defer_release();
    rotated.defer_release();
    if (!ggml_allspark_rope_upload(ctx, dst, plan, table.data())) {
        return false;
    }

    auto layout = plan.dense;
    void * input = x->data;
    if (pack) {
        auto view = ggml_allspark_descriptor_layout(x, bytes);
        view.shape[3] = plan.width;
        auto * start = static_cast<char *>(x->data) + plan.offset * bytes;
        auto op = std::make_unique<ggml_allspark_inflight_op>();
        op->inputs = { ggml_allspark_bind_aclib_tensor(dtype, start, view) };
        op->outputs = { ggml_allspark_bind_aclib_tensor(dtype, packed.data(), layout) };
        op->op = std::make_unique<ContiguousOp>(op->inputs, op->outputs, ContiguousAttrs{}, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(op))) {
            return false;
        }
        input = packed.data();
    } else if (!convert) {
        layout.strides[0] = x->nb[3] / bytes;
        layout.strides[1] = x->nb[2] / bytes;
    }

    auto source = ggml_allspark_bind_aclib_tensor(dtype, input, layout);
    if (convert) {
        auto fp32 = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, expanded.data(), plan.dense);
        if (!ggml_allspark_cast(ctx, dst, source, fp32)) {
            return false;
        }
        source = fp32;
    }

    auto rope = std::make_unique<ggml_allspark_inflight_op>();
    auto * sine = static_cast<char *>(table.data()) + table_bytes / 2;
    rope->inputs = { source, ggml_allspark_bind_aclib_tensor(DataType::kFloat32, table.data(), plan.coefficients),
                             ggml_allspark_bind_aclib_tensor(DataType::kFloat32, sine, plan.coefficients) };
    void * result = rotated.data() ? rotated.data() : dst->data;
    auto output = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, result, plan.dense);
    rope->outputs = { output };
    rope->op = std::make_unique<RopeOp>(rope->inputs, rope->outputs,
            RopeAttrs(plan.mode == GGML_ROPE_TYPE_NORMAL, heads,
                      plan.mode == GGML_ROPE_TYPE_VISION ? x->ne[0] : plan.rotary_dim), ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(rope))) {
        return false;
    }

    if (convert) {
        result = scatter ? packed.data() : dst->data;
        if (!ggml_allspark_cast(ctx, dst, output, ggml_allspark_bind_aclib_tensor(dtype, result, plan.dense))) {
            return false;
        }
    }
    if (scatter && !ggml_allspark_rope_store(ctx, dst, plan, result)) {
        return false;
    }
    rotated.allow_release();
    expanded.allow_release();
    packed.allow_release();
    table.allow_release();
    return true;
}

/**
 * @brief Decodes Q8_0 and Q4 blocks to F32. The caller adds the Q4_1 minimum.
 *
 * Contiguous rows share one block grid. Padded rows reuse the same scratch
 * buffers in stream order without decoding the gaps.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst Node providing the quantized source layout.
 * @param data First block in this batch, including any view offset.
 * @param output Caller-owned dense F32 storage, Q4 still interleaved.
 * @param groups Blocks per input row.
 * @param rows Number of rows to decode.
 * @return True if all conversions were submitted.
 */
static bool ggml_allspark_decode_blocks(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        char * data, void * output, int64_t groups, int64_t rows) {
    using namespace allspark::aclib;
    const auto * table = dst->src[0];
    const bool affine = table->type == GGML_TYPE_Q4_1;
    const bool q4 = affine || table->type == GGML_TYPE_Q4_0;
    const size_t block_bytes = table->nb[0];
    const int64_t rows_per_call = table->nb[1] == groups * block_bytes ? rows : 1;
    const int64_t blocks = rows_per_call * groups;

    ggml_allspark_tensor_layout values_layout, scales_layout, decoded_layout;
    values_layout.append(blocks, block_bytes);
    values_layout.append(q4 ? 16 : 32, 1);
    scales_layout.append(blocks, block_bytes / sizeof(ggml_fp16_t));
    decoded_layout.append(blocks, 32);
    decoded_layout.append(32, 1);

    ggml_allspark_pool_alloc packed(ctx), zeros(ctx);
    std::shared_ptr<Tensor> zero_points, packed_bytes;
    ggml_allspark_tensor_layout packed_layout;
    if (q4) {
        if (!packed.alloc(blocks * 16, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        packed_layout.append(blocks, 16);
        packed_layout.append(16, 1);
        packed_bytes = ggml_allspark_bind_aclib_tensor(DataType::kUint8, packed.data(), packed_layout);
    }
    if (table->type == GGML_TYPE_Q4_0) {
        if (!zeros.alloc(blocks * sizeof(int32_t), GGML_ALLSPARK_ALIGNMENT)) return false;
        ggml_allspark_tensor_layout zero_layout;
        zero_layout.append(blocks, 1);
        zero_points = ggml_allspark_bind_aclib_tensor(DataType::kInt32, zeros.data(), zero_layout);
        auto fill = std::make_unique<ggml_allspark_inflight_op>();
        fill->scalars = { Scalar(int64_t(8)) };
        fill->outputs = { zero_points };
        fill->op = std::make_unique<FullOp>(fill->scalars, fill->outputs, FullAttrs{}, ctx.aclib);
        zeros.defer_release();
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(fill))) {
            return false;
        }
    }
    packed.defer_release();

    for (int64_t row = 0; row < rows; row += rows_per_call) {
        char * block = data + row * table->nb[1];
        auto values = ggml_allspark_bind_aclib_tensor(q4 ? DataType::kUint8 : DataType::kInt8,
                block + (affine ? 2 : 1) * sizeof(ggml_fp16_t), values_layout);
        if (q4) {
            // UINT4_X2 requires dense storage without the interleaved F16 scales.
            if (!ggml_allspark_cast(ctx, dst, values, packed_bytes)) {
                return false;
            }
            values = ggml_allspark_bind_aclib_tensor(DataType::kUint4_x2, packed.data(), packed_layout);
        }

        auto decode = std::make_unique<ggml_allspark_inflight_op>();
        decode->inputs = { values, ggml_allspark_bind_aclib_tensor(DataType::kFloat16, block, scales_layout) };
        if (zero_points) {
            decode->inputs.push_back(zero_points);
        }
        decode->outputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32,
                (float *) output + row * groups * 32, decoded_layout) };
        decode->op = std::make_unique<DequantizeOp>(decode->inputs, decode->outputs,
                DequantizeAttrs{ DataType::kFloat32, {{ 1, 32 }} }, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(decode))) {
            return false;
        }
    }
    packed.allow_release();
    zeros.allow_release();
    return true;
}

static bool ggml_allspark_decode_range(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        float * output, int64_t first, int64_t total, char * packed = nullptr);

// IndexSelect requires valid indices. Check all batches before submitting any writes.
static bool ggml_allspark_valid_row_indices(ggml_backend_allspark_context & ctx, const ggml_tensor * ids, int64_t rows) {
    const size_t bytes = ggml_nbytes(ids);
    auto values = std::make_shared<std::vector<int32_t>>(bytes / sizeof(int32_t));
    auto read = std::make_unique<ggml_allspark_inflight_op>();
    read->host_buffer = values;
    ctx.inflight.push_back(std::move(read));
    if (!ggml_allspark_check(ctx.memcpy_async(values->data(), ids->data, bytes, rtMemcpyDeviceToHost, ctx.stream),
                             "GET_ROWS indices D2H", ctx.device) || !ggml_allspark_wait(ctx)) {
        return false;
    }
    for (int64_t i2 = 0; i2 < ids->ne[2]; ++i2) {
        for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
            const size_t offset = i2 * ids->nb[2] + i1 * ids->nb[1];
            for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                const int32_t row = (*values)[(offset + i0 * ids->nb[0]) / sizeof(int32_t)];
                if (row < 0 || row >= rows) {
                    GGML_LOG_ERROR("AllSpark: GET_ROWS index %d outside [0, %" PRId64 ")\n", row, rows);
                    return false;
                }
            }
        }
    }
    return true;
}

/**
 * @brief Selects rows along ACLIB axis zero for each pair of batch indices.
 *
 * Select packed Q4_0 and Q8_0 rows before decoding. F8 and Q4_1 still
 * convert before selection. Batches reuse scratch on one stream.
 *
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The GET_ROWS node with allocated device storage.
 * @return True on successful submission. Earlier work may remain queued on
 * failure.
 */
bool ggml_allspark_get_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    if (!ggml_allspark_supports_get_rows(dst)) {
        return false;
    }
    if (ggml_is_empty(dst)) return true;
    const auto * table = dst->src[0];
    const auto * indices = dst->src[1];
    const ggml_tensor * tensors[] = { table, indices, dst };
    for (const ggml_tensor * tensor : tensors) {
        if (!ggml_allspark_tensor_storage(tensor, ctx.device, ggml_nbytes(tensor))) {
            return false;
        }
    }

    const int64_t width = table->ne[0];
    const int64_t rows = table->ne[1];
    if (!ggml_allspark_valid_row_indices(ctx, indices, rows)) {
        return false;
    }
    const int64_t selected = indices->ne[0];
    const size_t element_size = ggml_type_size(table->type);
    const bool packed = table->type == GGML_TYPE_Q4_0 || table->type == GGML_TYPE_Q8_0;
    const bool convert_input = table->type == GGML_TYPE_Q4_1 || table->type == GGML_TYPE_F8_E4M3;
    const bool convert_output = table->type == GGML_TYPE_F16 || table->type == GGML_TYPE_BF16;
    // IndexSelect copies opaque 16-bit lanes, including the block scales, without casting.
    const auto dtype = packed ? DataType::kFloat16 :
                       convert_input ? DataType::kFloat32 : ggml_allspark_dtype(table->type);
    const size_t row_bytes = ggml_row_size(table->type, width);
    const int64_t columns = packed ? row_bytes / sizeof(ggml_fp16_t) : width;
    const size_t unit = packed ? sizeof(ggml_fp16_t) : element_size;

    ggml_allspark_tensor_layout input_layout, index_layout, output_layout;
    index_layout.append(selected, indices->nb[0] / sizeof(int32_t));
    input_layout.append(rows, convert_input ? width : table->nb[1] / unit);
    input_layout.append(columns, packed || convert_input ? 1 : table->nb[0] / unit);
    output_layout.append(selected, columns);
    output_layout.append(columns, 1);

    ggml_allspark_pool_alloc scratch(ctx);
    if ((convert_input && !scratch.alloc(rows * width * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) ||
        ((packed || convert_output) && !scratch.alloc(selected * row_bytes, GGML_ALLSPARK_ALIGNMENT))) {
        return false;
    }
    scratch.defer_release();
    for (int64_t i3 = 0; i3 < table->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < table->ne[2]; ++i2) {
            char * data = (char *) table->data + i3 * table->nb[3] + i2 * table->nb[2];
            char * ids = (char *) indices->data + i3 * indices->nb[2] + i2 * indices->nb[1];
            char * output = (char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2];
            auto input = ggml_allspark_bind_aclib_tensor(dtype, convert_input ? scratch.data() : data, input_layout);
            if (table->type == GGML_TYPE_Q4_1) {
                const int64_t blocks = (width / 32) * rows;
                const int64_t first = (i3 * table->ne[2] + i2) * blocks;
                if (!ggml_allspark_decode_range(ctx, dst, (float *) scratch.data(), first, blocks)) {
                    return false;
                }
            } else if (table->type == GGML_TYPE_F8_E4M3) {
                ggml_allspark_tensor_layout layout;
                layout.append(rows, table->nb[1]);
                layout.append(width, table->nb[0]);
                auto source = ggml_allspark_bind_aclib_tensor(DataType::kFloat8_e4m3fn, data, layout);
                if (!ggml_allspark_cast(ctx, dst, source, input)) {
                    return false;
                }
            }

            auto result = ggml_allspark_bind_aclib_tensor(dtype, (packed || convert_output) ? scratch.data() : output, output_layout);
            auto select = std::make_unique<ggml_allspark_inflight_op>();
            select->inputs = { input, ggml_allspark_bind_aclib_tensor(DataType::kInt32, ids, index_layout) };
            select->outputs = { result };
            select->op = std::make_unique<IndexSelectOp>(select->inputs, select->outputs,
                    IndexSelectAttrs{ 0 }, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(select))) {
                return false;
            }
            if (packed) {
                if (!ggml_allspark_decode_range(ctx, dst, (float *) output, 0, selected * (width / 32),
                        (char *) scratch.data())) {
                    return false;
                }
            } else if (convert_output) {
                auto converted = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, output, output_layout);
                if (!ggml_allspark_cast(ctx, dst, result, converted)) {
                    return false;
                }
            }
        }
    }
    scratch.allow_release();
    return true;
}

/**
 * @brief Checks that long sequences of small submissions retain bounded state.
 *
 * @param ctx Stream and its in-flight descriptors.
 * @return True if more work can be enqueued without reclaiming live borrows.
 */
static bool ggml_allspark_batch_ready(ggml_backend_allspark_context & ctx) {
    return ctx.inflight.size() < 1024 || ggml_allspark_wait(ctx);
}

/**
 * @brief Checks copy support before graph allocation.
 * @param dst CPY node.
 * @return True when the same plan can be used at submission.
 */
bool ggml_allspark_supports_cpy(const ggml_tensor * dst) {
    ggml_allspark_cpy_plan plan;
    return ggml_allspark_prepare_cpy(dst, plan);
}

/**
 * @brief Locates a storage unit and counts adjacent units in logical order.
 *
 * @param t View with byte strides.
 * @param index Linear element or block index.
 * @param run Remaining contiguous units starting at the index.
 * @return Device address including the view offset exactly once.
 */
static char * ggml_allspark_copy_run(const ggml_tensor * t, int64_t index, int64_t & run) {
    const size_t bytes = ggml_type_size(t->type);
    int64_t dense = 1;
    size_t offset = 0;
    int64_t rest = index;
    bool contiguous = true;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t n = i == 0 ? t->ne[0] / ggml_blck_size(t->type) : t->ne[i];
        offset += (rest % n) * t->nb[i];
        rest /= n;
        contiguous = contiguous && (n == 1 || t->nb[i] == dense * bytes);
        if (contiguous) {
            dense *= n;
        }
    }
    run = dense - index % dense;
    return (char *) t->data + offset;
}

/**
 * @brief Restores each Q4_1 block minimum while writing the two halves in ggml order.
 *
 * @param ctx Stream and temporary pool owner.
 * @param dst CPY, GET_ROWS or ADD node providing the block stride.
 * @param data First block in the current run.
 * @param blocks Number of contiguous blocks.
 * @param input Interleaved F32 data viewed as low and high halves.
 * @param output Separate dense F32 destination.
 * @return True if the broadcast addition was submitted.
 */
static bool ggml_allspark_restore_q4_1(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        char * data, int64_t blocks, const std::shared_ptr<allspark::aclib::Tensor> & input,
        const std::shared_ptr<allspark::aclib::Tensor> & output) {
    using namespace allspark::aclib;
    ggml_allspark_tensor_layout bias;
    bias.append(blocks, dst->src[0]->nb[0] / sizeof(ggml_fp16_t));
    bias.append(1, 1);
    bias.append(1, 1);
    auto add = std::make_unique<ggml_allspark_inflight_op>();
    add->inputs = { input, ggml_allspark_bind_aclib_tensor(DataType::kFloat16, data + sizeof(ggml_fp16_t), bias) };
    add->outputs = { output };
    add->op = std::make_unique<AddOp>(add->inputs, add->outputs, AddAttrs(1.0), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(add));
}

/**
 * @brief Decodes bounded groups of blocks and restores half-row order for Q4_0 and Q4_1.
 *
 * @param ctx Stream owning temporary buffers.
 * @param dst CPY or GET_ROWS node with a block-quantized source.
 * @param output Dense F32 destination.
 * @param first First logical block to decode.
 * @param total Number of blocks to decode.
 * @param packed Optional dense selection of blocks in destination row order.
 * @return True once all blocks have been submitted.
 */
static bool ggml_allspark_decode_range(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        float * output, int64_t first, int64_t total, char * packed) {
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const bool q4 = src->type == GGML_TYPE_Q4_0 || src->type == GGML_TYPE_Q4_1;
    // Limit decoded scratch to 4 MiB per chunk.
    const int64_t limit = std::min<int64_t>(total, 4 * 1024 * 1024 / (32 * sizeof(float)));
    ggml_allspark_pool_alloc scratch(ctx);
    if (q4 && !scratch.alloc(limit * 32 * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) {
        return false;
    }
    scratch.defer_release();
    for (int64_t i = 0; i < total;) {
        int64_t run = total - i;
        char * data = packed ? packed + i * src->nb[0] : ggml_allspark_copy_run(src, first + i, run);
        const int64_t blocks = std::min({ run, limit, total - i });
        float * out = output + i * 32;
        if (!ggml_allspark_batch_ready(ctx) ||
            !ggml_allspark_decode_blocks(ctx, dst, data, q4 ? scratch.data() : out, blocks, 1)) {
            return false;
        }
        if (q4) {
            ggml_allspark_tensor_layout interleaved, dense;
            interleaved.append(blocks, 32);
            interleaved.append(2, 1);
            interleaved.append(16, 2);
            dense.append(blocks, 32);
            dense.append(2, 16);
            dense.append(16, 1);
            auto input = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, scratch.data(), interleaved);
            auto result = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, out, dense);
            if (src->type == GGML_TYPE_Q4_1) {
                if (!ggml_allspark_restore_q4_1(ctx, dst, data, blocks, input, result)) return false;
            } else if (!ggml_allspark_cast(ctx, dst, input, result)) {
                return false;
            }
        }
        i += blocks;
    }
    scratch.allow_release();
    return true;
}

/**
 * @brief Selects the storage type used by CPY without changing other operators.
 * @param type Logical ggml type.
 * @param raw Treat stored bytes as opaque.
 * @return ACLIB scalar or byte type for the validated path.
 */
static allspark::aclib::DataType ggml_allspark_cpy_dtype(ggml_type type, bool raw) {
    using namespace allspark::aclib;
    if (raw) {
        return DataType::kUint8;
    }
    return type == GGML_TYPE_F8_E4M3 ? DataType::kFloat8_e4m3fn : ggml_allspark_dtype(type);
}

/**
 * @brief Submits a single strided read into a dense destination.
 *
 * @param ctx Backend stream and pool.
 * @param dst CPY node.
 * @param plan Validated conversion and storage counts.
 * @param out Non-overlapping destination in logical order.
 * @return True if all casts were enqueued.
 */
static bool ggml_allspark_cpy_dense(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        const ggml_allspark_cpy_plan & plan, void * out) {
    using namespace allspark::aclib;
    if (plan.decode) {
        return ggml_allspark_decode_range(ctx, dst, (float *) out, 0, ggml_nelements(dst->src[0]) / 32);
    }
    const auto * src = dst->src[0];
    ggml_allspark_tensor_layout input, packed;
    const size_t unit = plan.raw ? 1 : ggml_type_size(src->type);
    int64_t stride = plan.count * (plan.raw ? plan.bytes : 1);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        const int64_t dim = axis == 0 ? src->ne[0] / ggml_blck_size(src->type) : src->ne[axis];
        stride /= dim;
        input.append(dim, src->nb[axis] / unit);
        packed.append(dim, stride);
    }
    if (plan.raw) {
        input.append(plan.bytes, 1);
        packed.append(plan.bytes, 1);
    }
    const auto in_type = ggml_allspark_cpy_dtype(src->type, plan.raw);
    const auto out_type = ggml_allspark_cpy_dtype(dst->type, plan.raw);
    auto source = ggml_allspark_bind_aclib_tensor(in_type, src->data, input);
    ggml_allspark_pool_alloc clamped(ctx);
    if (plan.clamp) {
        if (!clamped.alloc(plan.count * unit, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        auto clamp = std::make_unique<ggml_allspark_inflight_op>();
        clamp->inputs = { source };
        source = ggml_allspark_bind_aclib_tensor(in_type, clamped.data(), packed);
        clamp->outputs = { source };
        clamp->op = std::make_unique<ClampOp>(clamp->inputs, clamp->outputs, ClampAttrs{ -448, 448 }, ctx.aclib);
        clamped.defer_release();
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(clamp))) {
            return false;
        }
    }
    if (!ggml_allspark_cast(ctx, dst, source, ggml_allspark_bind_aclib_tensor(out_type, out, packed))) {
        return false;
    }
    clamped.allow_release();
    return true;
}

/**
 * @brief Copies in logical order while preserving gaps in the target view.
 *
 * @param ctx Backend stream and pool.
 * @param dst CPY node bound to its final destination.
 * @return True after all reads and writes have been submitted.
 */
bool ggml_allspark_cpy(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    ggml_allspark_cpy_plan plan;
    if (!ggml_allspark_prepare_cpy(dst, plan)) return false;
    if (ggml_is_empty(dst)) return true;
    if (!dst->data || !dst->src[0]->data) return false;
    const auto * src = dst->src[0];
    if (plan.raw && src->data == dst->data && ggml_are_same_shape(src, dst) && ggml_are_same_stride(src, dst)) {
        return true;
    }
    if (!plan.overlap && ggml_is_contiguous(dst)) {
        return ggml_allspark_cpy_dense(ctx, dst, plan, dst->data);
    }

    // Snapshot aliased reads and finish multi-step conversions before scattering.
    ggml_allspark_pool_alloc temp(ctx);
    if (plan.overlap || plan.decode || plan.clamp) {
        if (!temp.alloc(plan.count * plan.bytes, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        temp.defer_release();
        if (!ggml_allspark_cpy_dense(ctx, dst, plan, temp.data())) {
            return false;
        }
    }
    const bool raw = plan.raw || temp.data();
    const auto in_type = ggml_allspark_cpy_dtype(src->type, raw);
    const auto out_type = ggml_allspark_cpy_dtype(dst->type, raw);
    for (int64_t i = 0; i < plan.count;) {
        int64_t in_run = plan.count - i, out_run;
        char * in = temp.data() ? (char *) temp.data() + i * plan.bytes : ggml_allspark_copy_run(src, i, in_run);
        char * out = ggml_allspark_copy_run(dst, i, out_run);
        const int64_t units = std::min(in_run, out_run);
        ggml_allspark_tensor_layout layout;
        layout.append(raw ? units * plan.bytes : units, 1);
        if (!ggml_allspark_batch_ready(ctx) || !ggml_allspark_cast(ctx, dst,
                ggml_allspark_bind_aclib_tensor(in_type, in, layout),
                ggml_allspark_bind_aclib_tensor(out_type, out, layout))) {
            return false;
        }
        i += units;
    }
    temp.allow_release();
    return true;
}

/**
 * @brief Checks the same matrix plan used for execution.
 * @param dst Matrix product.
 * @return True for supported floating-point and block-quantized matrix pairs.
 */
bool ggml_allspark_supports_mul_mat(const ggml_tensor * dst) {
    ggml_allspark_mm_plan plan;
    return ggml_allspark_prepare_mm(dst, plan);
}

/**
 * @brief Binds a matrix tile or expands it to F32 on the backend stream.
 *
 * @param ctx Stream retaining the cast descriptors.
 * @param dst Matrix product for diagnostics.
 * @param src Source matrix metadata.
 * @param data First element of the tile.
 * @param rows Number of rows in this tile.
 * @param expanded Optional dense F32 tile storage.
 * @param rounded Optional BF16 staging for the CPU BF16 dot type.
 * @return True if all required casts were submitted.
 */
static bool ggml_allspark_mm_cast(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        const ggml_tensor * src, void * data, int64_t rows, void * expanded, void * rounded) {
    using namespace allspark::aclib;
    if (!expanded) {
        return true;
    }
    ggml_allspark_tensor_layout input, dense;
    input.append(rows, src->nb[1] / ggml_type_size(src->type));
    input.append(src->ne[0], 1);
    dense.append(rows, src->ne[0]);
    dense.append(src->ne[0], 1);
    auto tile = ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(src->type), data, input);
    if (rounded) {
        auto bf16 = ggml_allspark_bind_aclib_tensor(DataType::kBfloat16, rounded, dense);
        if (!ggml_allspark_cast(ctx, dst, tile, bf16)) {
            return false;
        }
        tile = bf16;
    }
    return ggml_allspark_cast(ctx, dst, tile, ggml_allspark_bind_aclib_tensor(DataType::kFloat32, expanded, dense));
}

/**
 * @brief Checks outer-product types, batches and matrix descriptors.
 * @param dst Outer-product node and its inputs.
 * @return True when the specified ACLIB paths can represent the node.
 */
bool ggml_allspark_supports_out_prod(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || dst->type != GGML_TYPE_F32 ||
        dst->src[1]->type != GGML_TYPE_F32) return false;
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    if (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_F16 &&
        a->type != GGML_TYPE_Q8_0 && a->type != GGML_TYPE_Q4_0) return false;
    if (a->ne[0] <= 0 || b->ne[0] <= 0 || a->ne[1] != b->ne[1] || a->ne[1] < 0 ||
        a->ne[2] <= 0 || a->ne[3] <= 0 || b->ne[2] <= 0 || b->ne[3] <= 0 ||
        b->ne[2] % a->ne[2] || b->ne[3] % a->ne[3] || a->nb[0] != ggml_type_size(a->type)) return false;
    if (a->type != GGML_TYPE_F32 && (a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3])) return false;
    if (ggml_is_quantized(a->type) && a->ne[0] % 32) return false;
    if (!ggml_is_quantized(a->type) && a->nb[1] % ggml_type_size(a->type)) return false;
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (b->nb[axis] % sizeof(float) || b->nb[axis] / sizeof(float) > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Enqueues batchwise matrix products and required input conversions.
 * @param ctx Backend context owning the stream and pool.
 * @param dst A supported outer-product node.
 * @return True if all operations were submitted.
 */
bool ggml_allspark_out_prod(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const int64_t m = a->ne[0], n = b->ne[0], k = a->ne[1];
    const bool quantized = ggml_is_quantized(a->type);
    ggml_allspark_pool_alloc converted(ctx);
    if (k > 0 && a->type != GGML_TYPE_F32 &&
        !converted.alloc(size_t(m) * size_t(k) * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
    if (converted.data()) converted.defer_release();
    for (int64_t i3 = 0; i3 < b->ne[3]; ++i3) for (int64_t i2 = 0; i2 < b->ne[2]; ++i2) {
        const int64_t a2 = i2 / (b->ne[2] / a->ne[2]);
        const int64_t a3 = i3 / (b->ne[3] / a->ne[3]);
        char * a_data = a->data ? static_cast<char *>(a->data) + a2 * a->nb[2] + a3 * a->nb[3] : nullptr;
        char * b_data = b->data ? static_cast<char *>(b->data) + i2 * b->nb[2] + i3 * b->nb[3] : nullptr;
        char * out_data = static_cast<char *>(dst->data) + i2 * dst->nb[2] + i3 * dst->nb[3];
        if (k == 0) {
            if (!a_data) a_data = out_data;
            if (!b_data) b_data = out_data;
        }
        if (k > 0 && a->type == GGML_TYPE_F16 && !ggml_allspark_mm_cast(ctx, dst, a, a_data, k, converted.data(), nullptr)) return false;
        if (k > 0 && quantized && !ggml_allspark_decode_blocks(ctx, dst, a_data, converted.data(), m / 32, k)) return false;
        ggml_allspark_tensor_layout lhs;
        lhs.append(n, b->nb[0] / sizeof(float));
        lhs.append(k, b->nb[1] / sizeof(float));
        const int64_t pieces = a->type == GGML_TYPE_Q4_0 && k > 0 ? m / 16 : 1;
        for (int64_t piece = 0; piece < pieces; ++piece) {
            if (!ggml_allspark_batch_ready(ctx)) return false;
            const bool q4 = pieces > 1;
            const int64_t width = q4 ? 16 : m;
            ggml_allspark_tensor_layout rhs, output;
            rhs.append(k, converted.data() ? m : a->nb[1] / sizeof(float));
            rhs.append(width, q4 ? 2 : 1);
            output.append(n, m);
            output.append(width, 1);
            char * right = converted.data() ? static_cast<char *>(converted.data()) : a_data;
            if (q4) right += ((piece / 2) * 32 + piece % 2) * sizeof(float);
            auto mm = std::make_unique<ggml_allspark_inflight_op>();
            mm->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, b_data, lhs),
                          ggml_allspark_bind_aclib_tensor(DataType::kFloat32, right, rhs)};
            mm->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, out_data + piece * 16 * sizeof(float), output)};
            mm->op = std::make_unique<MmOp>(mm->inputs, mm->outputs, MmAttrs{}, ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(mm))) return false;
        }
    }
    converted.allow_release();
    return true;
}

/**
 * @brief Uploads the IQ4_NL codebook once per backend, indexed by packed byte.
 * @param ctx Backend owning the device allocation until stream teardown.
 * @return True when the table is ready for lookup.
 */
static bool ggml_allspark_init_iq4_nl_table(ggml_backend_allspark_context & ctx) {
    if (ctx.iq4_nl_table) return true;
    float pairs[256][2];
    for (int i = 0; i < 256; ++i) {
        pairs[i][0] = kvalues_iq4nl[i & 15];
        pairs[i][1] = kvalues_iq4nl[i >> 4];
    }
    void * table = nullptr;
    if (!ggml_allspark_check(rtMalloc(&table, sizeof(pairs)), "rtMalloc IQ4_NL table", ctx.device)) return false;
    if (!ggml_allspark_check(rtMemcpy(table, pairs, sizeof(pairs), rtMemcpyHostToDevice), "rtMemcpy IQ4_NL table", ctx.device)) {
        ggml_allspark_check(rtFree(table), "rtFree IQ4_NL table", ctx.device);
        return false;
    }
    ctx.iq4_nl_table = table;
    return true;
}

/**
 * @brief Expands strided IQ4_NL blocks into dense F32 rows on the device.
 * @param ctx Backend owning the stream and table.
 * @param dst Product with IQ4_NL weights in src[0].
 * @param data First block of the weight tile, including any view offset.
 * @param output Dense tile reused by all matching activation batches.
 * @param rows Number of weight rows in this tile.
 * @return True if all lookup and scale operations were enqueued.
 */
static bool ggml_allspark_decode_iq4_nl(ggml_backend_allspark_context & ctx, const ggml_tensor * dst,
        char * data, void * output, int64_t rows) {
    using namespace allspark::aclib;
    const auto * a = dst->src[0];
    const int64_t groups = a->ne[0] / QK4_NL;
    const int64_t blocks = rows * groups;
    ggml_allspark_pool_alloc indices(ctx), pairs(ctx), scales(ctx);
    if (!ggml_allspark_init_iq4_nl_table(ctx) ||
        !indices.alloc(blocks * 16 * sizeof(int32_t), GGML_ALLSPARK_ALIGNMENT) ||
        !pairs.alloc(blocks * 32 * sizeof(float), GGML_ALLSPARK_ALIGNMENT) ||
        !scales.alloc(blocks * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;

    ggml_allspark_tensor_layout bytes, dense, table, ids, values, factors, scale, halves, broadcast, decoded;
    bytes.append(rows, a->nb[1]);
    bytes.append(groups, sizeof(block_iq4_nl));
    bytes.append(16, 1);
    dense.append(rows, groups * 16);
    dense.append(groups, 16);
    dense.append(16, 1);
    indices.defer_release();
    if (!ggml_allspark_cast(ctx, dst,
            ggml_allspark_bind_aclib_tensor(DataType::kUint8, data + offsetof(block_iq4_nl, qs), bytes),
            ggml_allspark_bind_aclib_tensor(DataType::kInt32, indices.data(), dense))) return false;

    table.append(256, 2);
    table.append(2, 1);
    ids.append(blocks * 16, 1);
    values.append(blocks * 16, 2);
    values.append(2, 1);
    auto lookup = std::make_unique<ggml_allspark_inflight_op>();
    lookup->inputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, ctx.iq4_nl_table, table),
                       ggml_allspark_bind_aclib_tensor(DataType::kInt32, indices.data(), ids) };
    lookup->outputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, pairs.data(), values) };
    lookup->op = std::make_unique<IndexSelectOp>(lookup->inputs, lookup->outputs, IndexSelectAttrs{0}, ctx.aclib);
    pairs.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(lookup))) return false;

    factors.append(rows, a->nb[1] / sizeof(ggml_fp16_t));
    factors.append(groups, sizeof(block_iq4_nl) / sizeof(ggml_fp16_t));
    scale.append(rows, groups);
    scale.append(groups, 1);
    scales.defer_release();
    if (!ggml_allspark_cast(ctx, dst,
            ggml_allspark_bind_aclib_tensor(DataType::kFloat16, data, factors),
            ggml_allspark_bind_aclib_tensor(DataType::kFloat32, scales.data(), scale))) return false;

    // Each block stores 16 low nibbles followed logically by 16 high nibbles.
    halves.append(blocks, 32);
    halves.append(2, 1);
    halves.append(16, 2);
    broadcast.append(blocks, 1);
    broadcast.append(1, 1);
    broadcast.append(1, 1);
    decoded.append(blocks, 32);
    decoded.append(2, 16);
    decoded.append(16, 1);
    auto mul = std::make_unique<ggml_allspark_inflight_op>();
    mul->inputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, pairs.data(), halves),
                    ggml_allspark_bind_aclib_tensor(DataType::kFloat32, scales.data(), broadcast) };
    mul->outputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, output, decoded) };
    mul->op = std::make_unique<MulOp>(mul->inputs, mul->outputs, MulAttrs{}, ctx.aclib);
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(mul))) return false;
    indices.allow_release();
    pairs.allow_release();
    scales.allow_release();
    return true;
}

/**
 * @brief Reuses each expanded weight tile across its entire batch group.
 *
 * @param ctx Backend stream and pool.
 * @param dst Contiguous F32 output.
 * @return True once the final tile has been submitted.
 */
bool ggml_allspark_mul_mat(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    ggml_allspark_mm_plan plan{};
    if (!ggml_allspark_prepare_mm(dst, plan) || !dst->data) {
        return false;
    }
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const int64_t k = a->ne[0];
    const auto scale_result = [&]() {
        if (!dst->src[2]) return true;
        const auto * scale = dst->src[2];
        ggml_allspark_tensor_layout scale_layout;
        scale_layout.append(scale->ne[0], scale->nb[0] / sizeof(float));
        auto result = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data,
                ggml_allspark_descriptor_layout(dst, sizeof(float)));
        auto multiply = std::make_unique<ggml_allspark_inflight_op>();
        multiply->inputs = {result, ggml_allspark_bind_aclib_tensor(DataType::kFloat32, scale->data, scale_layout)};
        multiply->outputs = {result};
        multiply->op = std::make_unique<MulOp_>(multiply->inputs, multiply->outputs, MulAttrs{}, ctx.aclib);
        return ggml_allspark_submit_aclib(ctx, dst, std::move(multiply));
    };
    if (k == 0) {
        auto fill = std::make_unique<ggml_allspark_inflight_op>();
        fill->scalars = { Scalar(0.0f) };
        fill->outputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data,
                ggml_allspark_descriptor_layout(dst, sizeof(float))) };
        fill->op = std::make_unique<FullOp>(fill->scalars, fill->outputs, FullAttrs{}, ctx.aclib);
        return ggml_allspark_submit_aclib(ctx, dst, std::move(fill)) && scale_result();
    }

    ggml_allspark_pool_alloc weight(ctx), activation(ctx), rounded(ctx);
    if (!a->data || !b->data ||
        (a->type != GGML_TYPE_F32 && !weight.alloc(plan.tile_m * k * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) ||
        ((b->type != GGML_TYPE_F32 || plan.round_bf16) &&
         !activation.alloc(plan.tile_n * k * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) ||
        (plan.round_bf16 && !rounded.alloc(plan.tile_n * k * sizeof(ggml_bf16_t), GGML_ALLSPARK_ALIGNMENT))) {
        return false;
    }
    weight.defer_release();
    activation.defer_release();
    rounded.defer_release();
    for (int64_t batch = 0; batch < a->ne[2] * a->ne[3]; ++batch) {
        const int64_t a2 = batch % a->ne[2], a3 = batch / a->ne[2];
        for (int64_t m = 0; m < a->ne[1]; m += plan.tile_m) {
            const int64_t nm = std::min(plan.tile_m, a->ne[1] - m);
            char * wa = (char *) a->data + a3 * a->nb[3] + a2 * a->nb[2] + m * a->nb[1];
            if (a->type == GGML_TYPE_IQ4_NL) {
                if (!ggml_allspark_decode_iq4_nl(ctx, dst, wa, weight.data(), nm)) return false;
            } else if (a->type == GGML_TYPE_Q8_0) {
                if (!ggml_allspark_decode_blocks(ctx, dst, wa, weight.data(), k / 32, nm)) return false;
            } else if (!ggml_allspark_mm_cast(ctx, dst, a, wa, nm, weight.data(), nullptr)) {
                return false;
            }
            ggml_allspark_tensor_layout rhs;
            rhs.append(k, 1);
            rhs.append(nm, weight.data() ? k : a->nb[1] / sizeof(float));
            auto w = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, weight.data() ? weight.data() : wa, rhs);
            for (int64_t r = 0; r < plan.r2 * plan.r3; ++r) {
                const int64_t i2 = a2 * plan.r2 + r % plan.r2;
                const int64_t i3 = a3 * plan.r3 + r / plan.r2;
                for (int64_t n = 0; n < b->ne[1]; n += plan.tile_n) {
                    const int64_t nn = std::min(plan.tile_n, b->ne[1] - n);
                    char * xb = (char *) b->data + i3 * b->nb[3] + i2 * b->nb[2] + n * b->nb[1];
                    ggml_tensor activation_node = *dst;
                    activation_node.src[0] = dst->src[1];
                    if (!ggml_allspark_batch_ready(ctx) || (b->type == GGML_TYPE_Q8_0 ?
                        !ggml_allspark_decode_blocks(ctx, &activation_node, xb, activation.data(), k / 32, nn) :
                        !ggml_allspark_mm_cast(ctx, dst, b, xb, nn, activation.data(), rounded.data()))) {
                        return false;
                    }
                    ggml_allspark_tensor_layout lhs, output;
                    lhs.append(nn, activation.data() ? k : b->nb[1] / sizeof(float));
                    lhs.append(k, 1);
                    output.append(nn, dst->ne[0]);
                    output.append(nm, 1);
                    char * y = (char *) dst->data + i3 * dst->nb[3] + i2 * dst->nb[2] +
                               n * dst->nb[1] + m * sizeof(float);
                    auto mm = std::make_unique<ggml_allspark_inflight_op>();
                    mm->inputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32,
                            activation.data() ? activation.data() : xb, lhs), w };
                    mm->outputs = { ggml_allspark_bind_aclib_tensor(DataType::kFloat32, y, output) };
                    mm->op = std::make_unique<MmOp>(mm->inputs, mm->outputs, MmAttrs{}, ctx.aclib);
                    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(mm))) {
                        return false;
                    }
                }
            }
        }
    }
    weight.allow_release();
    activation.allow_release();
    rounded.allow_release();
    return scale_result();
}

/**
 * @brief Checks SET_ROWS scalar tensor metadata for ACLIB submission.
 * @param dst The output node and its update, index and destination sources.
 * @return True when the scalar path can be represented.
 */
bool ggml_allspark_supports_set_rows(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) return false;
    const auto * update = dst->src[0];
    const auto * indices = dst->src[1];
    const auto * target = dst->src[2];
    if (ggml_is_empty(target) || (indices->type != GGML_TYPE_I32 && indices->type != GGML_TYPE_I64) ||
        (update->type != GGML_TYPE_F32 && update->type != GGML_TYPE_F16 && update->type != GGML_TYPE_BF16) ||
        (update->type == GGML_TYPE_BF16 && target->type == GGML_TYPE_F8_E4M3) ||
        (target->type != GGML_TYPE_F32 && target->type != GGML_TYPE_F16 && target->type != GGML_TYPE_BF16 && target->type != GGML_TYPE_F8_E4M3) ||
        dst->type != target->type || update->ne[0] != target->ne[0] || update->ne[1] != indices->ne[0] ||
        update->ne[2] != target->ne[2] || update->ne[3] != target->ne[3] || indices->ne[3] != 1 ||
        indices->ne[1] <= 0 || indices->ne[2] <= 0 || update->ne[2] % indices->ne[1] || update->ne[3] % indices->ne[2]) return false;
    size_t span;
    if (!ggml_is_empty(indices) && !ggml_allspark_storage_layout(indices, false, span)) return false;
    return update->nb[0] == ggml_type_size(update->type) && target->nb[0] == ggml_type_size(target->type) &&
        update->nb[1] % ggml_type_size(update->type) == 0 && target->nb[1] % ggml_type_size(target->type) == 0 &&
        indices->nb[0] % ggml_type_size(indices->type) == 0;
}

/**
 * @brief Enqueues in-place row updates and needed conversions.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The SET_ROWS node and its sources.
 * @return True when all operations are submitted.
 */
bool ggml_allspark_set_rows(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_set_rows(dst)) return false;
    using namespace allspark::aclib;
    const auto * update = dst->src[0];
    const auto * indices = dst->src[1];
    const auto * target = dst->src[2];
    const int64_t width = target->ne[0], count = indices->ne[0];
    if (!count) return true;

    // Check every index plane before modifying any batch of the in-place target.
    auto values = std::make_shared<std::vector<uint8_t>>(ggml_nbytes(indices));
    auto read = std::make_unique<ggml_allspark_inflight_op>();
    read->host_buffer = values;
    ctx.inflight.push_back(std::move(read));
    if (!ggml_allspark_check(ctx.memcpy_async(values->data(), indices->data, values->size(),
            rtMemcpyDeviceToHost, ctx.stream), "SET_ROWS indices D2H", ctx.device) || !ggml_allspark_wait(ctx)) {
        return false;
    }
    const auto row_at = [&](size_t offset, int64_t i) -> int64_t {
        const auto * ptr = values->data() + offset + i * indices->nb[0];
        if (indices->type == GGML_TYPE_I32) {
            int32_t row;
            memcpy(&row, ptr, sizeof(row));
            return row;
        }
        int64_t row;
        memcpy(&row, ptr, sizeof(row));
        return row;
    };
    std::vector<bool> duplicates(indices->ne[1] * indices->ne[2]);
    std::unordered_set<int64_t> seen;
    for (int64_t z = 0; z < indices->ne[2]; ++z) {
        for (int64_t y = 0; y < indices->ne[1]; ++y) {
            const size_t offset = z * indices->nb[2] + y * indices->nb[1];
            seen.clear();
            for (int64_t i = 0; i < count; ++i) {
                const int64_t row = row_at(offset, i);
                if (row < 0 || row >= target->ne[1]) {
                    GGML_LOG_ERROR("AllSpark: SET_ROWS index %" PRId64 " outside [0, %" PRId64 ")\n", row, target->ne[1]);
                    return false;
                }
                if (!seen.insert(row).second) {
                    duplicates[z * indices->ne[1] + y] = true;
                }
            }
        }
    }

    for (int64_t batch3 = 0; batch3 < target->ne[3]; ++batch3) {
        for (int64_t batch2 = 0; batch2 < target->ne[2]; ++batch2) {
            const int64_t y = batch2 % indices->ne[1];
            const int64_t z = batch3 % indices->ne[2];
            const size_t offset = z * indices->nb[2] + y * indices->nb[1];
            auto * src = (char *) update->data + batch2 * update->nb[2] + batch3 * update->nb[3];
            auto * out = (char *) target->data + batch2 * target->nb[2] + batch3 * target->nb[3];
            ggml_allspark_pool_alloc clamped(ctx), converted(ctx);
            ggml_allspark_tensor_layout target_layout, update_layout, index_layout, dense;
            target_layout.append(target->ne[1], target->nb[1] / ggml_type_size(target->type)); target_layout.append(width, 1);
            update_layout.append(count, update->nb[1] / ggml_type_size(update->type)); update_layout.append(width, 1);
            index_layout.append(count, indices->nb[0] / ggml_type_size(indices->type)); index_layout.append(width, 0);
            dense.append(count, width); dense.append(width, 1);
            auto input = ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(update->type), src, update_layout);
            if (target->type == GGML_TYPE_F8_E4M3) {
                if (!clamped.alloc(size_t(count * width) * ggml_type_size(update->type), GGML_ALLSPARK_ALIGNMENT)) return false;
                clamped.defer_release();
                auto clamp = std::make_unique<ggml_allspark_inflight_op>();
                clamp->inputs = {input};
                clamp->outputs = {ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(update->type), clamped.data(), dense)};
                clamp->op = std::make_unique<ClampOp>(clamp->inputs, clamp->outputs, ClampAttrs{-448.0, 448.0}, ctx.aclib);
                input = clamp->outputs[0];
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(clamp))) return false;
            }
            if (target->type != update->type) {
                if (!converted.alloc(size_t(count * width) * ggml_type_size(target->type), GGML_ALLSPARK_ALIGNMENT)) return false;
                converted.defer_release();
                auto cast = std::make_unique<ggml_allspark_inflight_op>();
                cast->inputs = {input};
                cast->outputs = {ggml_allspark_bind_aclib_tensor(target->type == GGML_TYPE_F8_E4M3 ? DataType::kFloat8_e4m3fn : ggml_allspark_dtype(target->type), converted.data(), dense)};
                cast->op = std::make_unique<CastOp>(cast->inputs, cast->outputs, CastAttrs{}, ctx.aclib);
                input = cast->outputs[0];
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(cast))) return false;
            }
            if (duplicates[z * indices->ne[1] + y]) {
                // Serialize conflicting writes on the stream in ggml source order.
                const size_t bytes = width * ggml_type_size(target->type);
                const size_t stride = converted.data() ? bytes : update->nb[1];
                const auto * rows = converted.data() ? (const char *) converted.data() : src;
                for (int64_t i = 0; i < count; ++i) {
                    auto * dest = out + row_at(offset, i) * target->nb[1];
                    if (!ggml_allspark_check(ctx.memcpy_async(dest, rows + i * stride, bytes,
                            rtMemcpyDeviceToDevice, ctx.stream), "SET_ROWS row D2D", ctx.device)) return false;
                }
            } else {
                const auto type = target->type == GGML_TYPE_F8_E4M3 ? DataType::kFloat8_e4m3fn : ggml_allspark_dtype(target->type);
                auto output = ggml_allspark_bind_aclib_tensor(type, out, target_layout);
                auto scatter = std::make_unique<ggml_allspark_inflight_op>();
                scatter->inputs = {output, ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(indices->type),
                    (char *) indices->data + offset, index_layout), input};
                scatter->outputs = {output};
                scatter->op = std::make_unique<ScatterOp_>(scatter->inputs, scatter->outputs, ScatterAttrs{0}, ctx.aclib);
                if (!ggml_allspark_submit_aclib(ctx, dst, std::move(scatter))) return false;
            }
            clamped.allow_release(); converted.allow_release();
        }
    }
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
 * @brief Checks whether a FILL node matches the Fill contract.
 * @param dst The fill output and its source tensor.
 * @return True for supported nonempty F32 and F16 tensors.
 */
bool ggml_allspark_supports_fill(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != dst->src[0]->type ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) ||
        !ggml_are_same_shape(dst, dst->src[0]) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(dst->src[0])) return false;
    return true;
}

/**
 * @brief Enqueues a constant fill, including in-place views, on the backend stream.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported FILL output and its source tensor.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_fill(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_fill(dst)) return false;
    if (ggml_is_empty(dst)) return true;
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
    pending->scalars = {allspark::aclib::Scalar(double(value))};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, layout)};
    pending->op = std::make_unique<allspark::aclib::FillOp>(pending->scalars, pending->outputs,
        allspark::aclib::FillAttrs{}, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Maps a supported indexer key type to its ACLIB format.
 * @param type The ggml key type.
 * @return The format name, or nullptr for an unsupported type.
 */
static const char * ggml_allspark_indexer_format(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16: case GGML_TYPE_F8_E4M3: return "native";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q5_0: return "q5_0";
        case GGML_TYPE_Q5_1: return "q5_1";
        case GGML_TYPE_Q4_0: return "q4_0";
        case GGML_TYPE_Q4_1: return "q4_1";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        default: return nullptr;
    }
}

/**
 * @brief Checks an indexer node against ACLIB's input and layout contract.
 * @param dst The score output and four input tensors.
 * @return True when the node can be represented by the ACLIB operator.
 */
bool ggml_allspark_supports_lightning_indexer(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_LIGHTNING_INDEXER || dst->view_src || dst->src[4] ||
        !dst->src[0] || !dst->src[1] || !dst->src[2] || !dst->src[3]) return false;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * w = dst->src[2];
    const auto * mask = dst->src[3];
    size_t output_span;
    if (q->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 ||
        dst->type != GGML_TYPE_F32 || !ggml_allspark_indexer_format(k->type) ||
        !ggml_allspark_storage_layout(dst, true, output_span) || !ggml_is_contiguous(dst)) return false;
    for (const auto * input : { q, k, w, mask }) {
        size_t span;
        if (input->nb[0] != ggml_type_size(input->type) || !ggml_allspark_storage_layout(input, false, span) ||
            (dst->data && input->data && ggml_allspark_ranges_overlap(dst->data, output_span, input->data, span))) {
            return false;
        }
    }
    return q->ne[0] == k->ne[0] && k->ne[1] == 1 && q->ne[1] == w->ne[0] &&
        q->ne[2] == w->ne[1] && w->ne[2] == 1 && q->ne[3] == k->ne[3] &&
        q->ne[3] == w->ne[3] && mask->ne[0] == k->ne[2] && mask->ne[1] == q->ne[2] &&
        mask->ne[2] == 1 && q->ne[3] % mask->ne[3] == 0 && dst->ne[0] == k->ne[2] &&
        dst->ne[1] == q->ne[2] && dst->ne[2] == 1 && dst->ne[3] == q->ne[3];
}

/**
 * @brief Enqueues indexer scores with native or packed key tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst The supported score output and four input tensors.
 * @return True if submission succeeded, false otherwise.
 */
bool ggml_allspark_lightning_indexer(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_lightning_indexer(dst)) return false;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    for (int index = 0; index < 5; ++index) {
        auto * tensor = index == 4 ? dst : dst->src[index];
        if (!ggml_allspark_tensor_storage(tensor, ctx.device, ggml_nbytes(tensor))) return false;
        const bool packed = ggml_is_quantized(tensor->type);
        const size_t unit = packed ? 1 : ggml_type_size(tensor->type);
        auto dtype = packed ? allspark::aclib::DataType::kUint8 : ggml_allspark_dtype(tensor->type);
        if (tensor->type == GGML_TYPE_F8_E4M3) dtype = allspark::aclib::DataType::kFloat8_e4m3fn;
        ggml_allspark_tensor_layout layout;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            const int64_t extent = axis == 0 && packed ? ggml_row_size(tensor->type, tensor->ne[0]) : tensor->ne[axis];
            layout.append(extent, axis == 0 ? 1 : tensor->nb[axis] / unit);
        }
        auto bound = ggml_allspark_bind_aclib_tensor(dtype, tensor->data, layout);
        if (index == 4) pending->outputs.push_back(bound); else pending->inputs.push_back(bound);
    }
    pending->op = std::make_unique<allspark::aclib::GgmlLightningIndexerOp>(pending->inputs, pending->outputs,
        allspark::aclib::GgmlLightningIndexerAttrs(ggml_allspark_indexer_format(dst->src[1]->type)), ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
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
        dst->ne[1] <= 0 || dst->ne[2] != src->ne[2] || dst->ne[3] != 1 ||
        src->nb[0] != sizeof(float) || src->nb[1] % sizeof(float) || src->nb[1] / sizeof(float) > INT64_MAX ||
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
 * @brief Checks SET destination and input metadata.
 * @param dst The SET output and its sources.
 * @return True when the requested rows are valid and nonoverlapping.
 */
bool ggml_allspark_supports_set(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || !dst->src[1] ||
        (ggml_get_op_params_i32(dst, 4) != 0 && ggml_get_op_params_i32(dst, 4) != 1) || dst->type != dst->src[0]->type ||
        dst->type != dst->src[1]->type || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_I32) ||
        !ggml_are_same_shape(dst, dst->src[0]) || !ggml_is_contiguous(dst->src[0]) ||
        ggml_is_empty(dst->src[0]) ||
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
    if (ggml_is_empty(src)) return uint64_t(offset) <= ggml_nbytes(dst->src[0]);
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
 * @brief Enqueues SET using a staged input and row copies.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported SET node.
 * @return True if all copies were submitted, false otherwise.
 */
bool ggml_allspark_set(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_set(dst)) return false;
    const auto * src = dst->src[1];
    const auto dtype = ggml_allspark_dtype(dst->type);
    if (ggml_get_op_params_i32(dst, 4) == 0) {
        ggml_allspark_tensor_layout layout;
        layout.append(ggml_nelements(dst), 1);
        auto copy = std::make_unique<ggml_allspark_inflight_op>();
        copy->inputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->src[0]->data, layout)};
        copy->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, layout)};
        copy->op = std::make_unique<allspark::aclib::CopyOp>(copy->inputs, copy->outputs, allspark::aclib::CopyAttrs{}, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(copy))) return false;
    }
    if (ggml_is_empty(src)) return true;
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
 * @brief Checks the scalar scale node for supported floating-point metadata.
 * @param dst The scale node and its input.
 * @return True if its layout and type can be represented.
 */
bool ggml_allspark_supports_scale(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || ggml_is_empty(dst) || ggml_is_empty(dst->src[0])) return false;
    const auto * src = dst->src[0];
    if ((src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_BF16) ||
        src->type != dst->type || !ggml_are_same_shape(src, dst)) return false;
    const size_t size = ggml_type_size(src->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (src->nb[axis] % size || dst->nb[axis] % size) return false;
    }
    return true;
}

/**
 * @brief Submits scale and bias with floating-point scalar device inputs.
 * @param ctx The backend context owning the stream and temporary pool.
 * @param dst The supported scale node.
 * @return True if all operations were submitted successfully.
 */
bool ggml_allspark_scale(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_scale(dst)) return false;
    const auto * src = dst->src[0];
    float values[2];
    memcpy(values, dst->op_params, sizeof(values));
    const bool inplace = dst->view_src != nullptr;
    const bool multiply = values[1] == 0.0f;
    const auto dtype = ggml_allspark_dtype(dst->type);
    ggml_allspark_tensor_layout src_layout, dst_layout, scalar_layout;
    scalar_layout.append(1, 1);
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        src_layout.append(src->ne[axis], src->nb[axis] / ggml_type_size(src->type));
        dst_layout.append(dst->ne[axis], dst->nb[axis] / ggml_type_size(dst->type));
    }
    ggml_allspark_pool_alloc constants(ctx);
    if (!constants.alloc(2 * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
    constants.defer_release();
    auto staging = std::make_unique<ggml_allspark_inflight_op>();
    memcpy(staging->host_data.data(), &values[0], sizeof(float));
    memcpy(staging->host_data.data() + sizeof(float), &values[1], sizeof(float));
    const auto * host = staging->host_data.data();
    ctx.inflight.push_back(std::move(staging));
    if (!ggml_allspark_check(ctx.memcpy_async(constants.data(), host, sizeof(float), rtMemcpyHostToDevice, ctx.stream), "scale scalar H2D", ctx.device) ||
        !ggml_allspark_check(ctx.memcpy_async((char *) constants.data() + sizeof(float), host + sizeof(float), sizeof(float),
            rtMemcpyHostToDevice, ctx.stream), "scale bias H2D", ctx.device)) return false;
    auto source = ggml_allspark_bind_aclib_tensor(dtype, src->data, src_layout);
    auto output = ggml_allspark_bind_aclib_tensor(dtype, dst->data, dst_layout);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    if (inplace && !multiply) {
        pending->inputs = {source,
            ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, constants.data(), scalar_layout),
            ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, (char *) constants.data() + sizeof(float), scalar_layout)};
        pending->outputs = {output};
        pending->op = std::make_unique<allspark::aclib::FmaOp_>(pending->inputs, pending->outputs, allspark::aclib::FmaAttrs{}, ctx.aclib);
    } else if (multiply) {
        pending->inputs = {source, ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, constants.data(), scalar_layout)};
        pending->outputs = {output};
        if (inplace) pending->op = std::make_unique<allspark::aclib::MulOp_>(pending->inputs, pending->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
        else pending->op = std::make_unique<allspark::aclib::MulOp>(pending->inputs, pending->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
    } else {
        pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kFloat32, (char *) constants.data() + sizeof(float), scalar_layout), source};
        pending->outputs = {output};
        pending->op = std::make_unique<allspark::aclib::AddOp>(pending->inputs, pending->outputs, allspark::aclib::AddAttrs(double(values[0])), ctx.aclib);
    }
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    constants.allow_release();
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
    const bool quantized = ggml_is_quantized(dst->type) || dst->type == GGML_TYPE_I64;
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
    const bool quantized = ggml_is_quantized(dst->type) || dst->type == GGML_TYPE_I64;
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
 * @brief Adds whole quantized blocks to F32 rows in bounded stream-ordered batches.
 *
 * @param ctx Stream and scratch pool owner.
 * @param dst Validated non-aliasing ADD output.
 * @return True if all decode, bias and addition operations were queued.
 */
static bool ggml_allspark_add_quantized(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const bool q4 = a->type != GGML_TYPE_Q8_0;
    const bool affine = a->type == GGML_TYPE_Q4_1;
    const int64_t total = ggml_nelements(a) / 32;
    const int64_t limit = std::min<int64_t>(total, 32768);
    const size_t bytes = limit * 32 * sizeof(float);
    ggml_allspark_pool_alloc decoded(ctx), biased(ctx);
    if (!decoded.alloc(bytes, GGML_ALLSPARK_ALIGNMENT) ||
        (affine && !biased.alloc(bytes, GGML_ALLSPARK_ALIGNMENT))) return false;
    decoded.defer_release();
    biased.defer_release();
    for (int64_t i = 0; i < total;) {
        int64_t left_run, right_run;
        char * left = ggml_allspark_copy_run(a, i, left_run);
        char * right = ggml_allspark_copy_run(b, i * 32, right_run);
        const int64_t blocks = std::min({ limit, left_run, right_run / 32 });
        if (!ggml_allspark_batch_ready(ctx) ||
            !ggml_allspark_decode_blocks(ctx, dst, left, decoded.data(), blocks, 1)) return false;

        ggml_allspark_tensor_layout dense, values;
        dense.append(blocks, 32);
        dense.append(2, 16);
        dense.append(16, 1);
        // Read all low nibbles before the high nibbles of each decoded block.
        values.append(blocks, 32);
        values.append(2, q4 ? 1 : 16);
        values.append(16, q4 ? 2 : 1);
        auto input = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, decoded.data(), values);
        if (affine) {
            auto result = ggml_allspark_bind_aclib_tensor(DataType::kFloat32, biased.data(), dense);
            if (!ggml_allspark_restore_q4_1(ctx, dst, left, blocks, input, result)) return false;
            input = result;
        }
        auto add = std::make_unique<ggml_allspark_inflight_op>();
        add->inputs = { input, ggml_allspark_bind_aclib_tensor(DataType::kFloat32, right, dense) };
        auto * output = static_cast<char *>(dst->data) + i * 32 * dst->nb[0];
        add->outputs = { ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(dst->type), output, dense) };
        add->op = std::make_unique<AddOp>(add->inputs, add->outputs, AddAttrs(1.0), ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(add))) return false;
        i += blocks;
    }
    biased.allow_release();
    decoded.allow_release();
    return true;
}

/**
 * @brief Enqueues ACLIB addition directly into the destination tensor.
 *
 * Q8_0, Q4_0 and Q4_1 require a same-shape F32 right input and a separate
 * dense F32, F16 or BF16 output. For floating-point inputs an exact alias of src0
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

    if (ggml_is_quantized(src0->type)) {
        return !overlaps_src0 && !overlaps_src1 && ggml_allspark_add_quantized(ctx, dst);
    }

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
    if (dst->data == dst->src[0]->data && ggml_are_same_stride(dst, dst->src[0])) {
        pending->op = std::make_unique<allspark::aclib::MulOp_>(pending->inputs, pending->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::MulOp>(pending->inputs, pending->outputs, allspark::aclib::MulAttrs{}, ctx.aclib);
    }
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
    if (dst->data == dst->src[0]->data && ggml_are_same_stride(dst, dst->src[0])) {
        pending->op = std::make_unique<allspark::aclib::SubOp_>(pending->inputs, pending->outputs, allspark::aclib::SubAttrs(1.0), ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::SubOp>(pending->inputs, pending->outputs, allspark::aclib::SubAttrs(1.0), ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits true division for the prepared operands.
 *
 * In-place division uses the matching ACLIB interface for an exact alias.
 *
 * @param ctx Backend context owning the stream.
 * @param dst The destination with src0 divided by src1.
 * @param plan Prepared descriptors and dispatch decision.
 * @return True on successful submission.
 */
bool ggml_allspark_div(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const ggml_allspark_binary_plan & plan) {
    auto pending = ggml_allspark_bind_binary(dst, plan);
    if (dst->data == dst->src[0]->data && ggml_are_same_stride(dst, dst->src[0])) {
        pending->op = std::make_unique<allspark::aclib::DivTrueOp_>(pending->inputs, pending->outputs,
            allspark::aclib::DivTrueAttrs{}, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::DivTrueOp>(pending->inputs, pending->outputs,
            allspark::aclib::DivTrueAttrs{}, ctx.aclib);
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
    if (!ggml_allspark_prepare_unary(dst, plan)) {
        return false;
    }
    if (dst->view_src) {
        if (!dst->data || dst->data != dst->src[0]->data) {
            return false;
        }
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = { ggml_allspark_bind_aclib_tensor(plan.dtype, dst->data, plan.layouts[0]) };
        pending->outputs = pending->inputs;
        pending->op = std::make_unique<allspark::aclib::LogOp_>(
                pending->inputs, pending->outputs, allspark::aclib::LogAttrs{}, ctx.aclib);
        return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
    }
    return ggml_allspark_unary_op<allspark::aclib::LogOp>(ctx, dst, plan, allspark::aclib::LogAttrs{});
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
        if (src->ne[axis] < 0 || dst->ne[axis] != src->ne[axis] + left + right || dst->ne[axis] <= 0 ||
            src->nb[axis] % sizeof(float) || src->nb[axis] / sizeof(float) > INT64_MAX) return false;
        if (!circular && !ggml_is_empty(src) && src->ne[axis] + std::min<int64_t>(left, 0) + std::min<int64_t>(right, 0) <= 0) return false;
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
    bool crop = false;
    bool expand = false;
    std::vector<int64_t> positive_pads;
    int64_t expanded[GGML_MAX_DIMS];
    int64_t expanded_stride[GGML_MAX_DIMS];
    int64_t expanded_elements = 1;
    size_t offset = 0;
    if (ggml_get_op_params_i32(dst, 8)) {
        for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
            const int64_t left = ggml_get_op_params_i32(dst, 2 * axis);
            const int64_t right = ggml_get_op_params_i32(dst, 2 * axis + 1);
            crop |= left < 0 || right < 0;
            expand |= left > 0 || right > 0;
            positive_pads.push_back(std::max<int64_t>(left, 0));
            positive_pads.push_back(std::max<int64_t>(right, 0));
            expanded[axis] = src->ne[axis] + positive_pads[2 * axis] + positive_pads[2 * axis + 1];
            expanded_stride[axis] = expanded_elements;
            if (expanded[axis] <= 0 || expanded_elements > INT64_MAX / expanded[axis]) return false;
            expanded_elements *= expanded[axis];
        }
    }
    if (crop) {
        ggml_allspark_pool_alloc temporary(ctx);
        ggml_allspark_tensor_layout input, expanded_layout, cropped, output;
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input.append(src->ne[axis], src->nb[axis] / sizeof(float));
            expanded_layout.append(expanded[axis], expanded_stride[axis]);
            cropped.append(dst->ne[axis], expand ? expanded_stride[axis] : src->nb[axis] / sizeof(float));
            output.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
            offset += size_t(std::max<int64_t>(-int64_t(ggml_get_op_params_i32(dst, 2 * axis)), 0)) *
                (expand ? size_t(expanded_stride[axis]) * sizeof(float) : src->nb[axis]);
        }
        void * source = src->data;
        if (expand) {
            if (uint64_t(expanded_elements) > SIZE_MAX / sizeof(float) ||
                !temporary.alloc(size_t(expanded_elements) * sizeof(float), GGML_ALLSPARK_ALIGNMENT)) return false;
            temporary.defer_release();
            auto pad = std::make_unique<ggml_allspark_inflight_op>();
            pad->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, src->data, input)};
            pad->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, temporary.data(), expanded_layout)};
            pad->op = std::make_unique<PadOp>(pad->inputs, pad->outputs, PadAttrs(positive_pads, "circular", 0.0), ctx.aclib);
            if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pad))) return false;
            source = temporary.data();
        }
        auto copy = std::make_unique<ggml_allspark_inflight_op>();
        copy->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, static_cast<char *>(source) + offset, cropped)};
        copy->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output)};
        copy->op = std::make_unique<CopyOp>(copy->inputs, copy->outputs, CopyAttrs{}, ctx.aclib);
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(copy))) return false;
        temporary.allow_release();
        return true;
    }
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
 * @brief Checks the row widths and storage bounds before flattening the outer axes.
 *
 * @param dst Reflection padding node.
 * @return True for contiguous F32 rows and an independent output.
 */
bool ggml_allspark_supports_pad_reflect_1d(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || dst->view_src ||
        dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const auto * src = dst->src[0];
    const int64_t left = ggml_get_op_params_i32(dst, 0);
    const int64_t right = ggml_get_op_params_i32(dst, 1);
    if (left < 0 || right < 0 || left >= src->ne[0] || right >= src->ne[0] ||
        src->ne[0] > INT64_MAX - left - right || dst->ne[0] != src->ne[0] + left + right ||
        dst->ne[1] != src->ne[1] || dst->ne[2] != src->ne[2] || dst->ne[3] != src->ne[3]) {
        return false;
    }
    size_t in_span, out_span;
    return ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_allspark_storage_layout(src, false, in_span) && ggml_allspark_storage_layout(dst, true, out_span) &&
        (!src->data || !dst->data || !ggml_allspark_ranges_overlap(src->data, in_span, dst->data, out_span));
}

/**
 * @brief Binds all rows as a matrix for one reflect-mode Pad submission.
 *
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Output with unchanged outer dimensions.
 * @return True if the operation was queued.
 */
bool ggml_allspark_pad_reflect_1d(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_pad_reflect_1d(dst)) {
        return false;
    }
    using namespace allspark::aclib;
    const auto * src = dst->src[0];
    const int64_t rows = ggml_nrows(src);
    ggml_allspark_tensor_layout input, output;
    input.append(rows, src->ne[0]);
    input.append(src->ne[0], 1);
    output.append(rows, dst->ne[0]);
    output.append(dst->ne[0], 1);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, src->data, input)};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data, output)};
    const PadAttrs attrs({ggml_get_op_params_i32(dst, 0), ggml_get_op_params_i32(dst, 1)}, "reflect", 0.0);
    pending->op = std::make_unique<PadOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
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
    if (dst->view_src) {
        return ggml_allspark_unary_submit<allspark::aclib::AbsOp, allspark::aclib::AbsOp_>(ctx, dst, allspark::aclib::AbsAttrs{}, false);
    }
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::AbsOp>(ctx, dst, plan, allspark::aclib::AbsAttrs{});
}

/**
 * @brief Submits negation for floating-point tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_neg(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (dst->view_src) {
        return ggml_allspark_unary_submit<allspark::aclib::NegOp, allspark::aclib::NegOp_>(ctx, dst, allspark::aclib::NegAttrs{}, false);
    }
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::NegOp>(ctx, dst, plan, allspark::aclib::NegAttrs{});
}

/**
 * @brief Submits sign for floating-point tensors.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sgn(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (dst->view_src) {
        return ggml_allspark_unary_submit<allspark::aclib::SignOp, allspark::aclib::SignOp_>(ctx, dst, allspark::aclib::SignAttrs{}, false);
    }
    ggml_allspark_unary_plan plan;
    return ggml_allspark_prepare_unary(dst, plan) &&
        ggml_allspark_unary_op<allspark::aclib::SignOp>(ctx, dst, plan, allspark::aclib::SignAttrs{});
}

/**
 * @brief Checks unary in-place metadata for a nonempty representable view.
 * @param dst Unary node and its source.
 * @return True when the view can be described to ACLIB.
 */
bool ggml_allspark_supports_unary_inplace(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->src[1] || !dst->view_src ||
        (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
        dst->type != dst->src[0]->type || !ggml_are_same_shape(dst, dst->src[0]) ||
        !ggml_are_same_stride(dst, dst->src[0])) return false;
    const size_t unit = ggml_type_size(dst->type);
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if (dst->ne[axis] <= 0 || dst->nb[axis] % unit || dst->nb[axis] / unit > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Submits a unary operation directly on its in-place view.
 * @tparam Op The ACLIB in-place operator.
 * @tparam Attrs The corresponding attribute type.
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @param attrs Attributes passed to ACLIB.
 * @return True if the operation was queued.
 * @pre The node has a representable in-place view.
 */
template<class Op, class Attrs>
static bool ggml_allspark_unary_inplace_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const Attrs & attrs) {
    if (!ggml_allspark_supports_unary_inplace(dst)) return false;
    const auto * src = dst->src[0];
    const size_t unit = ggml_type_size(src->type);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(ggml_allspark_dtype(src->type), src->data,
        ggml_allspark_descriptor_layout(src, unit))};
    pending->outputs = pending->inputs;
    pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a sigmoid node with a floating-point input.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Unary destination and source.
 * @return True if the operation was queued.
 */
bool ggml_allspark_sigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (dst->view_src) return ggml_allspark_unary_inplace_op<allspark::aclib::SigmoidOp_>(ctx, dst, allspark::aclib::SigmoidAttrs{});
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
    if (dst->view_src) return ggml_allspark_unary_inplace_op<allspark::aclib::SiluOp_>(ctx, dst, allspark::aclib::SiluAttrs{});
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
    if (dst->view_src) return ggml_allspark_unary_inplace_op<allspark::aclib::SoftplusOp_>(ctx, dst, allspark::aclib::SoftplusAttrs{1.0, 20.0});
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
    if (dst->view_src) return ggml_allspark_unary_inplace_op<allspark::aclib::GeluOp_>(ctx, dst, allspark::aclib::GeluAttrs{"tanh"});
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
    if (dst->view_src) {
        return ggml_allspark_unary_submit<allspark::aclib::ExpOp, allspark::aclib::ExpOp_>(ctx, dst, allspark::aclib::ExpAttrs{}, false);
    }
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
    if (!ggml_allspark_prepare_unary(dst, plan)) return false;
    const auto attrs = allspark::aclib::ClampAttrs(plan.bounds[0], plan.bounds[1]);
    if (dst->view_src) {
        return ggml_allspark_unary_submit<allspark::aclib::ClampOp, allspark::aclib::ClampOp_>(ctx, dst, attrs, true);
    }
    return ggml_allspark_unary_op<allspark::aclib::ClampOp>(ctx, dst, plan, attrs);
}

/**
 * @brief Validates a single-input operation's representable metadata.
 * @param dst The operation node with its input in src0.
 * @return True if the node can be represented by the selected ACLIB interface.
 */
bool ggml_allspark_supports_single(const ggml_tensor * dst) {
    if (dst && dst->src[0] && dst->op == GGML_OP_DUP && ggml_is_quantized(dst->type)) {
        const auto * src = dst->src[0];
        if (dst->type != src->type || !ggml_are_same_shape(dst, src) || ggml_is_empty(dst) ||
            src->ne[0] % ggml_blck_size(src->type) || src->nb[0] != ggml_type_size(src->type)) return false;
        return true;
    }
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
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID: {
                    size_t in_span, out_span;
                    if (dst->src[1] || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
                        !ggml_are_same_shape(dst, src) || !ggml_allspark_storage_layout(src, false, in_span) ||
                        !ggml_allspark_storage_layout(dst, true, out_span)) {
                        return false;
                    }
                    if (dst->view_src) {
                        return ggml_are_same_stride(src, dst) && dst->view_src == (src->view_src ? src->view_src : src) &&
                            dst->view_offs == src->view_offs && (!src->data || !dst->data || src->data == dst->data);
                    }
                    return ggml_is_contiguous(dst) && (!src->data || !dst->data ||
                        !ggml_allspark_ranges_overlap(src->data, in_span, dst->data, out_span));
                }
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_EXPM1:
                    return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                        ggml_are_same_shape(dst, src) && (dst->view_src || ggml_is_contiguous(dst));
                default:
                    return false;
            }
        case GGML_OP_SUM_ROWS:
            return dst->type == GGML_TYPE_F32 && dst->ne[0] == 1 &&
                dst->ne[1] == src->ne[1] && dst->ne[2] == src->ne[2] && dst->ne[3] == src->ne[3];
        case GGML_OP_DUP:
            return ggml_are_same_shape(dst, src);
        case GGML_OP_SQRT: {
            size_t span;
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                ggml_are_same_shape(dst, src) && (!dst->view_src ||
                    (ggml_are_same_stride(dst, src) && (!dst->data || !src->data || dst->data == src->data) &&
                     ggml_allspark_storage_layout(dst, true, span)));
        }
        case GGML_OP_SQR:
        case GGML_OP_SIN:
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                ggml_are_same_shape(dst, src) && src->nb[0] == element_size &&
                (dst->view_src || ggml_is_contiguous(dst));
        case GGML_OP_LEAKY_RELU: {
            size_t in_span, out_span;
            if (dst->src[1] || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_BF16) ||
                !std::isfinite(ggml_get_op_params_f32(dst, 0)) || !ggml_are_same_shape(src, dst) ||
                src->nb[0] != element_size || !ggml_is_contiguous_1(src) ||
                !ggml_allspark_storage_layout(src, true, in_span) || !ggml_allspark_storage_layout(dst, true, out_span)) {
                return false;
            }
            if (dst->view_src) {
                return ggml_are_same_stride(src, dst) && dst->view_src == (src->view_src ? src->view_src : src) &&
                    dst->view_offs == src->view_offs && (!src->data || !dst->data || src->data == dst->data);
            }
            return ggml_is_contiguous(dst) && (!src->data || !dst->data ||
                !ggml_allspark_ranges_overlap(src->data, in_span, dst->data, out_span));
        }
        case GGML_OP_L2_NORM: {
            size_t in_span, out_span;
            if (dst->src[1] || dst->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, dst) ||
                !(ggml_get_op_params_f32(dst, 0) >= 0.0f) ||
                !ggml_allspark_storage_layout(src, false, in_span) || !ggml_allspark_storage_layout(dst, true, out_span)) {
                return false;
            }
            if (dst->view_src) {
                return ggml_are_same_stride(src, dst) && dst->view_src == (src->view_src ? src->view_src : src) &&
                    dst->view_offs == src->view_offs && (!src->data || !dst->data || src->data == dst->data);
            }
            return ggml_is_contiguous(dst) && (!src->data || !dst->data ||
                !ggml_allspark_ranges_overlap(src->data, in_span, dst->data, out_span));
        }
        case GGML_OP_NORM:
            return dst->type == GGML_TYPE_F32 && ggml_are_same_shape(dst, src);
        case GGML_OP_RMS_NORM:
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) && ggml_are_same_shape(dst, src);
        case GGML_OP_TRI:
            return (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16) &&
                ggml_are_same_shape(dst, src) && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
                src->ne[0] == src->ne[1] && dst->op_params[0] >= GGML_TRI_TYPE_UPPER_DIAG &&
                dst->op_params[0] <= GGML_TRI_TYPE_LOWER;
        case GGML_OP_GROUP_NORM:
            return dst->type == GGML_TYPE_F32 && ggml_are_same_shape(dst, src) &&
                src->nb[0] == element_size && dst->op_params[0] > 0 &&
                (dst->view_src != nullptr || ggml_is_contiguous(dst));
        default:
            return false;
    }
}

/**
 * @brief Binds single-input descriptors and submits an ACLIB operation.
 *
 * Results are staged and copied back for arbitrary strides and aliases;
 * disjoint contiguous outputs can optionally be written directly.
 * @tparam Op ACLIB operator type.
 * @tparam Attrs ACLIB attributes type.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst Operation node whose input is src0.
 * @param attrs Attributes passed to the ACLIB constructor.
 * @param direct_if_disjoint Write directly to a contiguous disjoint output when true.
 * @return True when submission and copyback were queued.
 * @pre The node passes ggml_allspark_supports_single.
 */
template <class Op, class Attrs>
static bool ggml_allspark_single_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const Attrs & attrs,
        bool direct_if_disjoint = false) {
    const auto * src = dst->src[0];
    const size_t element_size = ggml_type_size(dst->type);
    const size_t bytes = ggml_nelements(dst) * element_size;
    size_t source_span = 0, output_span = 0;
    if (direct_if_disjoint && (!ggml_allspark_nbytes(src, source_span) || !ggml_allspark_nbytes(dst, output_span))) {
        return false;
    }
    const bool direct = direct_if_disjoint && ggml_is_contiguous(dst) &&
        !ggml_allspark_ranges_overlap(src->data, source_span, dst->data, output_span);
    ggml_allspark_pool_alloc temporary(ctx);
    if (!direct && !temporary.alloc(bytes, GGML_ALLSPARK_ALIGNMENT)) return false;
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
    pending->outputs = { ggml_allspark_bind_aclib_tensor(dtype, direct ? dst->data : temporary.data(), output) };
    pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    if (!direct) temporary.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    if (direct) return true;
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
        ctx, dst, allspark::aclib::SumAttrs(int64_t(-1), true), true);
}

/**
 * @brief Checks an F32 row mean, including an empty reduction axis.
 * @param dst Mean output and source.
 * @return True for representable source and output metadata.
 */
bool ggml_allspark_supports_mean(const ggml_tensor * dst) {
    if (!dst || !dst->src[0] || dst->type != GGML_TYPE_F32 || dst->src[0]->type != GGML_TYPE_F32 ||
        dst->ne[0] != 1 || dst->src[0]->ne[0] < 0 || !ggml_is_contiguous(dst)) return false;
    const auto * src = dst->src[0];
    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
        if ((axis && (src->ne[axis] <= 0 || dst->ne[axis] != src->ne[axis])) ||
            src->nb[axis] % sizeof(float) || src->nb[axis] / sizeof(float) > INT64_MAX) return false;
    }
    return true;
}

/**
 * @brief Submits a row mean or fills NaNs for an empty reduction axis.
 * @param ctx Backend context owning the stream and workspace pool.
 * @param dst Supported mean output and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_mean(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_mean(dst)) return false;
    using namespace allspark::aclib;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->outputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->data,
        ggml_allspark_descriptor_layout(dst, sizeof(float)))};
    if (dst->src[0]->ne[0] == 0) {
        pending->scalars.emplace_back(std::numeric_limits<double>::quiet_NaN());
        pending->op = std::make_unique<FullOp>(pending->scalars, pending->outputs, FullAttrs{}, ctx.aclib);
    } else {
        pending->inputs = {ggml_allspark_bind_aclib_tensor(DataType::kFloat32, dst->src[0]->data,
            ggml_allspark_descriptor_layout(dst->src[0], sizeof(float)))};
        pending->op = std::make_unique<MeanOp>(pending->inputs, pending->outputs,
            MeanAttrs(int64_t(-1), true, DataType::kFloat32), ctx.aclib);
    }
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits a same-type logical tensor copy.
 *
 * @param ctx Backend context owning the stream and pool.
 * @param dst DUP node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_dup(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (ggml_is_quantized(dst->type)) {
        if (!ggml_allspark_supports_single(dst)) return false;
        const auto * src = dst->src[0];
        if (dst->data == src->data && ggml_are_same_stride(dst, src)) return true;
        ggml_allspark_tensor_layout input, output;
        const size_t row_bytes = ggml_row_size(dst->type, dst->ne[0]);
        int64_t dense_stride = row_bytes;
        std::array<int64_t, GGML_MAX_DIMS> dense{};
        dense[0] = 1;
        for (int axis = 1; axis < GGML_MAX_DIMS; ++axis) {
            dense[axis] = dense_stride;
            dense_stride *= dst->ne[axis];
        }
        for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
            input.append(axis == 0 ? ggml_row_size(src->type, src->ne[0]) : src->ne[axis], axis == 0 ? 1 : src->nb[axis]);
            output.append(axis == 0 ? row_bytes : dst->ne[axis], dense[axis]);
        }
        size_t source_span = 0, output_span = 0;
        if (!ggml_allspark_nbytes(src, source_span) || !ggml_allspark_nbytes(dst, output_span)) return false;
        const bool staged = !ggml_is_contiguous(dst) || ggml_allspark_ranges_overlap(src->data, source_span, dst->data, output_span);
        ggml_allspark_pool_alloc temporary(ctx);
        if (staged && !temporary.alloc(dense_stride, GGML_ALLSPARK_ALIGNMENT)) return false;
        auto pending = std::make_unique<ggml_allspark_inflight_op>();
        pending->inputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kUint8, src->data, input)};
        pending->outputs = {ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType::kUint8, staged ? temporary.data() : dst->data, output)};
        pending->op = std::make_unique<allspark::aclib::CopyOp>(pending->inputs, pending->outputs, allspark::aclib::CopyAttrs{}, ctx.aclib);
        temporary.defer_release();
        if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
        if (staged) {
            for (int64_t i3 = 0; i3 < dst->ne[3]; ++i3) {
                for (int64_t i2 = 0; i2 < dst->ne[2]; ++i2) {
                    for (int64_t i1 = 0; i1 < dst->ne[1]; ++i1) {
                        const size_t target = i1 * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3];
                        const size_t source = i1 * dense[1] + i2 * dense[2] + i3 * dense[3];
                        if (!ggml_allspark_check(ctx.memcpy_async((char *) dst->data + target,
                                (char *) temporary.data() + source, row_bytes,
                                rtMemcpyDeviceToDevice, ctx.stream), "dup output copyback", ctx.device)) return false;
                    }
                }
            }
        }
        temporary.allow_release();
        return true;
    }
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::ContiguousOp>(
        ctx, dst, allspark::aclib::ContiguousAttrs{}, true);
}

/**
 * @brief Submits an elementwise square root.
 * @param ctx Backend context owning the stream and pool.
 * @param dst SQRT node and its source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sqrt(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (dst->view_src) {
        return ggml_allspark_supports_single(dst) &&
            ggml_allspark_unary_submit<allspark::aclib::SqrtOp, allspark::aclib::SqrtOp_>(
                ctx, dst, allspark::aclib::SqrtAttrs{}, true);
    }
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::SqrtOp>(
        ctx, dst, allspark::aclib::SqrtAttrs{}, true);
}

/**
 * @brief Submits an elementwise unary operator with its in-place variant.
 * @tparam Op Out-of-place ACLIB operator.
 * @tparam InplaceOp In-place ACLIB operator.
 * @tparam Attrs ACLIB attribute type.
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @param attrs Attributes passed to the selected operator.
 * @return True when queued successfully.
 */
template<class Op, class InplaceOp, class Attrs>
static bool ggml_allspark_direct_unary_op(ggml_backend_allspark_context & ctx, ggml_tensor * dst, const Attrs & attrs) {
    if (!ggml_allspark_supports_single(dst)) return false;
    const auto * src = dst->src[0];
    const size_t unit = ggml_type_size(src->type);
    const auto dtype = ggml_allspark_dtype(src->type);
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = {ggml_allspark_bind_aclib_tensor(dtype, src->data, ggml_allspark_descriptor_layout(src, unit))};
    pending->outputs = {ggml_allspark_bind_aclib_tensor(dtype, dst->data, ggml_allspark_descriptor_layout(dst, unit))};
    if (dst->view_src) pending->op = std::make_unique<InplaceOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    else pending->op = std::make_unique<Op>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    return ggml_allspark_submit_aclib(ctx, dst, std::move(pending));
}

/**
 * @brief Submits elementwise square, including in-place views.
 * @param ctx Backend context owning the stream.
 * @param dst Supported square node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sqr(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::SquareOp, allspark::aclib::SquareOp_>(ctx, dst, allspark::aclib::SquareAttrs{});
}

/**
 * @brief Submits elementwise sine, including in-place views.
 * @param ctx Backend context owning the stream.
 * @param dst Supported sine node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_sin(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::SinOp, allspark::aclib::SinOp_>(ctx, dst, allspark::aclib::SinAttrs{});
}

/**
 * @brief Submits leaky ReLU with a finite slope, including in-place views.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported activation node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_leaky_relu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::LeakyReluOp, allspark::aclib::LeakyReluOp_>(
        ctx, dst, allspark::aclib::LeakyReluAttrs(ggml_get_op_params_f32(dst, 0)));
}

/**
 * @brief Submits CEIL, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_ceil(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::CeilOp, allspark::aclib::CeilOp_>(
        ctx, dst, allspark::aclib::CeilAttrs{});
}

/**
 * @brief Submits TRUNC, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_trunc(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::TruncOp, allspark::aclib::TruncOp_>(
        ctx, dst, allspark::aclib::TruncAttrs{});
}

/**
 * @brief Submits EXPM1, including its in-place variant.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_expm1(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::Expm1Op, allspark::aclib::Expm1Op_>(
        ctx, dst, allspark::aclib::Expm1Attrs{});
}

/**
 * @brief Submits RELU using the matching ACLIB in-place or out-of-place operator.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_relu(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::ReluOp, allspark::aclib::ReluOp_>(
        ctx, dst, allspark::aclib::ReluAttrs{});
}

/**
 * @brief Submits HARDSIGMOID using the matching ACLIB in-place or out-of-place operator.
 *
 * @param ctx Backend context owning the stream.
 * @param dst Supported unary node and source.
 * @return True when queued successfully.
 */
bool ggml_allspark_hardsigmoid(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    return ggml_allspark_direct_unary_op<allspark::aclib::HardsigmoidOp, allspark::aclib::HardsigmoidOp_>(
        ctx, dst, allspark::aclib::HardsigmoidAttrs{});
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
        ctx, dst, allspark::aclib::LayerNormAttrs({dst->ne[0]}, eps, false, false), true);
}

/**
 * @brief Submits F32 or BF16 row RMS normalization without weights.
 * @param ctx Backend context owning the stream and pool.
 * @param dst Normalization node and input.
 * @return True when queued successfully.
 */
bool ggml_allspark_rms_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    float eps;
    memcpy(&eps, dst->op_params, sizeof(eps));
    return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<allspark::aclib::RmsNormOp>(
        ctx, dst, allspark::aclib::RmsNormAttrs({dst->ne[0]}, eps), true);
}

/**
 * @brief Normalizes F32 rows using the node's epsilon as the norm floor.
 *
 * L2NormOp_ requires a contiguous last dimension. For a strided in-place
 * row, finish the reduction into dense storage before writing the view.
 *
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst L2 normalization node and input.
 * @return True when normalization and any writeback were queued.
 */
bool ggml_allspark_l2_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    using namespace allspark::aclib;
    const L2NormAttrs attrs(ggml_get_op_params_f32(dst, 0));
    if (dst->view_src && dst->ne[0] > 1 && dst->nb[0] != sizeof(float)) {
        return ggml_allspark_supports_single(dst) && ggml_allspark_single_op<L2NormOp>(ctx, dst, attrs);
    }
    return ggml_allspark_direct_unary_op<L2NormOp, L2NormOp_>(ctx, dst, attrs);
}

/**
 * @brief Submits a triangular extraction using the selected diagonal.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst TRI node and its input.
 * @return True when submission and copyback were queued.
 */
bool ggml_allspark_tri(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_single(dst)) return false;
    switch ((ggml_tri_type) dst->op_params[0]) {
        case GGML_TRI_TYPE_UPPER_DIAG:
            return ggml_allspark_single_op<allspark::aclib::TriuOp>(ctx, dst, allspark::aclib::TriuAttrs(0), true);
        case GGML_TRI_TYPE_UPPER:
            return ggml_allspark_single_op<allspark::aclib::TriuOp>(ctx, dst, allspark::aclib::TriuAttrs(1), true);
        case GGML_TRI_TYPE_LOWER_DIAG:
            return ggml_allspark_single_op<allspark::aclib::TrilOp>(ctx, dst, allspark::aclib::TrilAttrs(0), true);
        case GGML_TRI_TYPE_LOWER:
            return ggml_allspark_single_op<allspark::aclib::TrilOp>(ctx, dst, allspark::aclib::TrilAttrs(-1), true);
        default: return false;
    }
}

/**
 * @brief Submits per-batch group normalization, including in-place views.
 * @param ctx Backend context owning the stream and temporary pool.
 * @param dst GROUP_NORM node and its input.
 * @return True when the operation was queued.
 */
bool ggml_allspark_group_norm(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    if (!ggml_allspark_supports_single(dst)) return false;
    const ggml_tensor * src = dst->src[0];
    ggml_allspark_tensor_layout input, output, affine;
    for (int axis = GGML_MAX_DIMS - 1; axis >= 0; --axis) {
        input.append(src->ne[axis], src->nb[axis] / sizeof(float));
        output.append(dst->ne[axis], dst->nb[axis] / sizeof(float));
    }
    affine.append(src->ne[2], 1);
    const size_t affine_bytes = size_t(src->ne[2]) * sizeof(float);
    if (affine_bytes > SIZE_MAX / 2) return false;
    ggml_allspark_pool_alloc placeholders(ctx);
    if (!placeholders.alloc(2 * affine_bytes, GGML_ALLSPARK_ALIGNMENT)) return false;
    const auto dtype = allspark::aclib::DataType::kFloat32;
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_bind_aclib_tensor(dtype, src->data, input),
        ggml_allspark_bind_aclib_tensor(dtype, placeholders.data(), affine),
        ggml_allspark_bind_aclib_tensor(dtype, (char *) placeholders.data() + affine_bytes, affine) };
    pending->outputs = { ggml_allspark_bind_aclib_tensor(dtype, dst->data, output) };
    float epsilon;
    memcpy(&epsilon, dst->op_params + 1, sizeof(epsilon));
    const allspark::aclib::GroupNormAttrs attrs(dst->op_params[0], epsilon, false, false);
    if (dst->view_src != nullptr) {
        pending->op = std::make_unique<allspark::aclib::GroupNormOp_>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    } else {
        pending->op = std::make_unique<allspark::aclib::GroupNormOp>(pending->inputs, pending->outputs, attrs, ctx.aclib);
    }
    placeholders.defer_release();
    if (!ggml_allspark_submit_aclib(ctx, dst, std::move(pending))) return false;
    placeholders.allow_release();
    return true;
}
