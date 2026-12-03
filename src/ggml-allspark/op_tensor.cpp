#include "op_tensor.h"

#include <cstring>
#include <limits>
#include <stdexcept>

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

static bool ggml_allspark_add_tensor(const ggml_tensor * tensor) {
    return tensor && tensor->type == GGML_TYPE_F32 &&
        tensor->ne[0] == 4 && tensor->ne[1] == 2 && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_is_contiguous(tensor);
}

bool ggml_allspark_supports_add(const ggml_tensor * tensor) {
    return tensor && tensor->op == GGML_OP_ADD && !tensor->view_src &&
        ggml_allspark_add_tensor(tensor) && ggml_allspark_add_tensor(tensor->src[0]) &&
        ggml_allspark_add_tensor(tensor->src[1]);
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
    if (!ggml_allspark_add_tensor(tensor) || !data || (uintptr_t) data % alignof(float) != 0) {
        throw std::invalid_argument("invalid AllSpark ADD tensor");
    }
    auto result = std::make_shared<allspark::aclib::Tensor>(
        allspark::aclib::DataType::kFloat32, std::vector<int64_t>{ 2, 4 },
        std::shared_ptr<void>(data, [](void *) {}), std::vector<int64_t>{ 4, 1 }, 0);
    GGML_ASSERT(result->dtype == allspark::aclib::DataType::kFloat32);
    GGML_ASSERT(result->shape == std::vector<int64_t>({ 2, 4 }));
    GGML_ASSERT(result->strides == std::vector<int64_t>({ 4, 1 }) && result->offset == 0);
    return result;
}
