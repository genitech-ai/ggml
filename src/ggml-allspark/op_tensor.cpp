#include "op_tensor.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

bool ggml_allspark_nbytes(const ggml_tensor * tensor, size_t & size) {
    size = 0;
    if (!tensor || tensor->type < 0 || tensor->type >= GGML_TYPE_COUNT) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] < 0) {
            return false;
        }
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (tensor->ne[i] == 0) {
            return true;
        }
    }
    const size_t type_size = ggml_type_size(tensor->type);
    const size_t block_size = ggml_blck_size(tensor->type);
    if (!type_size || !block_size || tensor->ne[0] % block_size != 0) {
        return false;
    }
    size_t elements = 1;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if ((uint64_t) tensor->ne[i] > SIZE_MAX / elements) {
            return false;
        }
        elements *= (size_t) tensor->ne[i];
    }
    size = block_size == 1 ? type_size : 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        const uint64_t count = i == 0 ? tensor->ne[0] / block_size - (block_size == 1 ? 1 : 0) : tensor->ne[i] - 1;
        if (tensor->nb[i] && count > (SIZE_MAX - size) / tensor->nb[i]) {
            return false;
        }
        size += (size_t) count * tensor->nb[i];
    }
    return true;
}

static allspark::aclib::DataType ggml_allspark_dtype(ggml_type type) {
    using allspark::aclib::DataType;
    switch (type) {
        case GGML_TYPE_F32:  return DataType::kFloat32;
        case GGML_TYPE_F16:  return DataType::kFloat16;
        case GGML_TYPE_BF16: return DataType::kBfloat16;
        default:             return DataType::kDefault;
    }
}

static bool ggml_allspark_valid_tensor(const ggml_tensor * tensor, size_t element_size, size_t & span_bytes) {
    if (!ggml_allspark_nbytes(tensor, span_bytes) || !span_bytes || span_bytes > INT64_MAX) {
        return false;
    }
    // Positive, element-aligned strides, allowing permutations and gaps.
    // Reject overlapping logical elements; the ACE contract for these views is not established.
    std::array<int, GGML_MAX_DIMS> axes = { 0, 1, 2, 3 };
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] % element_size || tensor->nb[i] / element_size > INT64_MAX ||
            tensor->ne[i] <= 0) {
            return false;
        }
    }
    std::sort(axes.begin(), axes.end(), [tensor](int a, int b) { return tensor->nb[a] < tensor->nb[b]; });
    size_t span = element_size;
    for (int axis : axes) {
        if (tensor->ne[axis] > 1) {
            if (tensor->nb[axis] < span) {
                return false;
            }
            span += (tensor->ne[axis] - 1) * tensor->nb[axis];
        }
    }
    return true;
}

bool ggml_allspark_prepare_add(const ggml_tensor * tensor, ggml_allspark_add_plan & plan) {
    if (!tensor || tensor->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * a = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    if (!a || !b || a->type != b->type || a->type != tensor->type) {
        return false;
    }
    plan.dtype = ggml_allspark_dtype(tensor->type);
    if (plan.dtype == allspark::aclib::DataType::kDefault) {
        return false;
    }
    plan.element_size = ggml_type_size(tensor->type);
    const std::array<const ggml_tensor *, 3> tensors = { a, b, tensor };
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!ggml_allspark_valid_tensor(tensors[i], plan.element_size, plan.span_bytes[i])) {
            return false;
        }
    }
    if (!ggml_are_same_shape(a, tensor) || !ggml_can_repeat(b, a) || !ggml_is_contiguous(tensor)) {
        return false;
    }
    const bool same_layout_as_a = ggml_is_contiguous(a) && ggml_are_same_stride(tensor, a);
    if (tensor->view_src && (!same_layout_as_a ||
        tensor->view_src != (a->view_src ? a->view_src : a) ||
        tensor->view_offs != (a->view_src ? a->view_offs : 0))) {
        return false;
    }
    plan.inplace_layout_ok = tensor->type == GGML_TYPE_F32 && same_layout_as_a &&
        ggml_is_contiguous(b) && ggml_are_same_shape(a, b);
    // Split a repeated non-singleton dimension into [repeat, original] in ACE order.
    // All three descriptors use the same axes; the repeated input broadcasts the new axis.
    plan.layouts = {};
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        const int64_t repeats = a->ne[i] / b->ne[i];
        const bool split = repeats > 1 && b->ne[i] > 1;
        for (size_t j = 0; j < tensors.size(); ++j) {
            const int64_t stride = tensors[j]->nb[i] / plan.element_size;
            if (split) {
                if (stride > INT64_MAX / b->ne[i]) {
                    return false;
                }
                plan.layouts[j].append(j == 1 ? 1 : repeats, stride * b->ne[i]);
            }
            plan.layouts[j].append(split ? b->ne[i] : tensors[j]->ne[i], stride);
        }
    }
    plan.node = tensor;
    return true;
}

bool ggml_allspark_supports_add(const ggml_tensor * tensor) {
    ggml_allspark_add_plan plan;
    return ggml_allspark_prepare_add(tensor, plan);
}

bool ggml_allspark_is_metadata(const ggml_tensor * tensor) {
    return tensor && (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE);
}

bool ggml_allspark_valid_metadata(const ggml_tensor * tensor) {
    if (!ggml_allspark_is_metadata(tensor)) {
        return false;
    }
    const ggml_tensor * src = tensor->src[0];
    const ggml_tensor * root = src && src->view_src ? src->view_src : src;
    size_t size, source_size, root_size;
    if (!src || src == tensor || !root || root == tensor || root->view_src ||
        tensor->type != src->type || tensor->view_src != root ||
        !ggml_allspark_nbytes(tensor, size) || !ggml_allspark_nbytes(src, source_size) ||
        !ggml_allspark_nbytes(root, root_size) || tensor->view_offs > root_size ||
        size > root_size - tensor->view_offs) {
        return false;
    }
    const size_t source_offset = src->view_src ? src->view_offs : 0;
    if (tensor->op == GGML_OP_VIEW) {
        size_t offset;
        memcpy(&offset, tensor->op_params, sizeof(offset));
        return src->nb[0] == ggml_type_size(src->type) && offset <= source_size &&
            size <= source_size - offset && offset <= SIZE_MAX - source_offset &&
            tensor->view_offs == source_offset + offset;
    }
    if (tensor->view_offs != source_offset) {
        return false;
    }
    if (tensor->op == GGML_OP_RESHAPE) {
        return ggml_is_contiguous(src) && ggml_is_contiguous(tensor) && size == source_size;
    }
    int32_t axes[GGML_MAX_DIMS] = { 1, 0, 2, 3 };
    if (tensor->op == GGML_OP_PERMUTE) {
        memcpy(axes, tensor->op_params, sizeof(axes));
    }
    unsigned seen = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        const int axis = axes[i];
        if (axis < 0 || axis >= GGML_MAX_DIMS || (seen & (1u << axis)) ||
            tensor->ne[axis] != src->ne[i] || tensor->nb[axis] != src->nb[i]) {
            return false;
        }
        seen |= 1u << axis;
    }
    return true;
}

std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_ace(const ggml_tensor * tensor, void * data) {
    const auto dtype = tensor ? ggml_allspark_dtype(tensor->type) : allspark::aclib::DataType::kDefault;
    if (dtype == allspark::aclib::DataType::kDefault) {
        throw std::invalid_argument("invalid AllSpark tensor layout");
    }
    const size_t element_size = ggml_type_size(tensor->type);
    size_t span_bytes;
    if (!ggml_allspark_valid_tensor(tensor, element_size, span_bytes) || !data || (uintptr_t) data % element_size) {
        throw std::invalid_argument("invalid AllSpark tensor storage");
    }
    ggml_allspark_tensor_layout layout;
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        layout.append(tensor->ne[i], tensor->nb[i] / element_size);
    }
    return ggml_allspark_bind_ace_tensor(dtype, data, layout);
}

std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_bind_ace_tensor(allspark::aclib::DataType dtype, void * data,
        const ggml_allspark_tensor_layout & layout) {
    // Layout and storage have already been validated by the caller.
    GGML_ASSERT(data && layout.rank > 0 && layout.rank <= layout.shape.size());
    return std::make_shared<allspark::aclib::Tensor>(dtype,
        std::vector<int64_t>(layout.shape.begin(), layout.shape.begin() + layout.rank),
        std::shared_ptr<void>(data, [](void *) {}),
        std::vector<int64_t>(layout.strides.begin(), layout.strides.begin() + layout.rank), 0);
}
