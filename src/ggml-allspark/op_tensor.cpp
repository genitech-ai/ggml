#include "op_tensor.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

/**
 * @brief Computes the byte span of a ggml tensor.
 *
 * Follows the scalar and block-quantized span formulas of ggml_nbytes,
 * including gaps within strided layouts. Checks dimensions and arithmetic for
 * overflow before calculating the span.
 *
 * @param tensor The tensor metadata to inspect.
 * @param size The output storage span in bytes.
 * @return True on success, false if metadata is invalid or size arithmetic
 * overflows.
 */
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
    if (!type_size || !block_size) {
        return false;
    }
    size_t elements = 1;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if ((uint64_t) tensor->ne[i] > SIZE_MAX / elements) {
            return false;
        }
        elements *= (size_t) tensor->ne[i];
    }
    // Match ggml_nbytes, including permuted block-quantized layouts.
    int first_dim = 0;
    if (block_size == 1) {
        size = type_size;
    } else {
        if (tensor->nb[0] && (uint64_t) tensor->ne[0] > SIZE_MAX / tensor->nb[0]) {
            return false;
        }
        size = (size_t) tensor->ne[0] * tensor->nb[0] / block_size;
        first_dim = 1;
    }
    for (int i = first_dim; i < GGML_MAX_DIMS; i++) {
        const uint64_t count = tensor->ne[i] - 1;
        if (tensor->nb[i] && count > (SIZE_MAX - size) / tensor->nb[i]) {
            return false;
        }
        size += (size_t) count * tensor->nb[i];
    }
    return true;
}

/**
 * @brief Maps a supported ggml scalar type to its ACLIB data type.
 *
 * @param type The ggml tensor type.
 * @return The corresponding ACLIB type, or kDefault for an unsupported type.
 */
allspark::aclib::DataType ggml_allspark_dtype(ggml_type type) {
    using allspark::aclib::DataType;
    switch (type) {
        case GGML_TYPE_F32:  return DataType::kFloat32;
        case GGML_TYPE_F16:  return DataType::kFloat16;
        case GGML_TYPE_BF16: return DataType::kBfloat16;
        case GGML_TYPE_I8:   return DataType::kInt8;
        case GGML_TYPE_I16:  return DataType::kInt16;
        case GGML_TYPE_I32:  return DataType::kInt32;
        case GGML_TYPE_I64:  return DataType::kInt64;
        default:             return DataType::kDefault;
    }
}

/**
 * @brief Checks whether a tensor layout can be represented by ACLIB.
 *
 * Validates the byte span and element-aligned strides. When overlap checking
 * is requested, sorting axes allows permutations and gaps but rejects overlap.
 *
 * @param tensor The tensor metadata to inspect.
 * @param element_size The size of one scalar element in bytes.
 * @param span_bytes The output storage span in bytes.
 * @param check_overlap Whether to reject internally overlapping elements.
 * @return True for a valid, nonempty layout, false otherwise.
 */
static bool ggml_allspark_valid_tensor(const ggml_tensor * tensor, size_t element_size, size_t & span_bytes, bool check_overlap) {
    if (!ggml_allspark_nbytes(tensor, span_bytes) || !span_bytes || span_bytes > INT64_MAX) {
        return false;
    }
    // The ACLIB contract for overlapping views is not established.
    std::array<int, GGML_MAX_DIMS> axes = { 0, 1, 2, 3 };
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->nb[i] % element_size || tensor->nb[i] / element_size > INT64_MAX ||
            tensor->ne[i] <= 0) {
            return false;
        }
    }
    if (!check_overlap) {
        return true;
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

/**
 * @brief Checks the scalar types shared by the floating-point kernels.
 *
 * @param type The ggml operand type.
 * @return True for F32, F16 or BF16.
 */
static bool ggml_allspark_is_float(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

/**
 * @brief Validates binary element-wise metadata and computes the operand byte spans.
 *
 * Checks scalar type mappings and ggml repetition rules, including whether a
 * repeated axis can be split without overflowing its element stride.
 *
 * @param tensor The binary destination tensor with its two sources.
 * @param plan The operand types, element sizes and storage spans to fill.
 * @return True if the operand layouts are supported, false otherwise.
 */
static bool ggml_allspark_validate_binary_layout(const ggml_tensor * tensor, ggml_allspark_binary_plan & plan) {
    if (!tensor || !tensor->src[0] || !tensor->src[1]) {
        return false;
    }
    const ggml_tensor * a = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    const bool div = tensor->op == GGML_OP_DIV;
    if (div && (tensor->src[2] || !ggml_allspark_is_float(a->type) || tensor->type != a->type ||
                (b->type != a->type && b->type != GGML_TYPE_F32))) {
        return false;
    }
    const std::array<const ggml_tensor *, 3> tensors = { a, b, tensor };
    for (size_t i = 0; i < tensors.size(); ++i) {
        plan.dtypes[i] = ggml_allspark_dtype(tensors[i]->type);
        if (plan.dtypes[i] == allspark::aclib::DataType::kDefault) {
            return false;
        }
        if (tensor->op == GGML_OP_ADD && !ggml_allspark_is_float(tensors[i]->type)) {
            return false;
        }
        plan.element_sizes[i] = ggml_type_size(tensors[i]->type);
        const bool check_overlap = tensor->op == GGML_OP_ADD || (div && i == 2);
        if (!ggml_allspark_valid_tensor(tensors[i], plan.element_sizes[i], plan.span_bytes[i], check_overlap)) {
            return false;
        }
    }
    if (!ggml_are_same_shape(a, tensor) || !ggml_can_repeat(b, a)) {
        return false;
    }
    // The non-overlapping DIV output bounds both input element counts, but a
    // repeated F32 divisor may have a larger logical size than its byte span.
    if (div && ggml_nelements(b) > INT64_MAX / (int64_t) plan.element_sizes[1]) {
        return false;
    }
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        if (a->ne[i] > b->ne[i] && b->ne[i] > 1) {
            for (size_t j = 0; j < tensors.size(); ++j) {
                const int64_t stride = tensors[j]->nb[i] / plan.element_sizes[j];
                if (stride > INT64_MAX / b->ne[i]) {
                    return false;
                }
            }
        }
    }
    return true;
}

/**
 * @brief Prepares the layouts used to execute a binary element-wise node.
 *
 * After validation, splits repeated non-singleton dimensions into repeat and
 * original axes for ACLIB broadcasting. All strides are in elements.
 *
 * @param tensor The binary destination tensor with its two sources.
 * @param plan The output plan containing layouts, spans and type information.
 * @return True if the layouts were prepared successfully, false otherwise.
 */
bool ggml_allspark_prepare_binary(const ggml_tensor * tensor, ggml_allspark_binary_plan & plan) {
    if (!ggml_allspark_validate_binary_layout(tensor, plan)) {
        return false;
    }
    const ggml_tensor * a = tensor->src[0];
    const ggml_tensor * b = tensor->src[1];
    const std::array<const ggml_tensor *, 3> tensors = { a, b, tensor };
    // All three descriptors use the same axes; the repeated input broadcasts the new axis.
    plan.layouts = {};
    plan.use_div_true = tensor->op == GGML_OP_DIV && a->type == b->type &&
        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(tensor);
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        const int64_t repeats = a->ne[i] / b->ne[i];
        const bool split = repeats > 1 && b->ne[i] > 1;
        if (split) {
            plan.use_div_true = false;
        }
        for (size_t j = 0; j < tensors.size(); ++j) {
            const int64_t stride = tensors[j]->nb[i] / plan.element_sizes[j];
            if (split) {
                plan.layouts[j].append(j == 1 ? 1 : repeats, stride * b->ne[i]);
            }
            plan.layouts[j].append(split ? b->ne[i] : tensors[j]->ne[i], stride);
        }
    }
    return true;
}

/**
 * @brief Prepares a supported unary input and a contiguous result descriptor.
 *
 * Row gaps in the original destination are handled during copyback. A valid
 * non-overlapping output span bounds the dense stride products below.
 *
 * @param tensor The unary destination and its source.
 * @param plan Layouts, byte spans and optional clamp bounds for submission.
 * @return False on unsupported metadata or unordered bounds, including NaN.
 */
bool ggml_allspark_prepare_unary(const ggml_tensor * tensor, ggml_allspark_unary_plan & plan) {
    if (!tensor || !tensor->src[0] || tensor->src[1] || !ggml_allspark_is_float(tensor->type)) {
        return false;
    }
    const ggml_tensor * src = tensor->src[0];
    if (tensor->type != src->type || !ggml_are_same_shape(tensor, src)) {
        return false;
    }
    if (tensor->op == GGML_OP_LOG || (tensor->op == GGML_OP_UNARY && ggml_get_unary_op(tensor) != GGML_UNARY_OP_ABS)) {
        if (tensor->op == GGML_OP_UNARY) switch (ggml_get_unary_op(tensor)) {
            case GGML_UNARY_OP_SIGMOID:
            case GGML_UNARY_OP_SILU:
            case GGML_UNARY_OP_SOFTPLUS:
            case GGML_UNARY_OP_GELU:
            case GGML_UNARY_OP_EXP:
            case GGML_UNARY_OP_NEG:
            case GGML_UNARY_OP_SGN:
                break;
            default:
                return false;
        }
        plan.element_size = ggml_type_size(tensor->type);
        plan.dtype = ggml_allspark_dtype(tensor->type);
        if (!ggml_is_contiguous(tensor) ||
            !ggml_allspark_nbytes(src, plan.span_bytes[0]) ||
            !ggml_allspark_nbytes(tensor, plan.span_bytes[1]) ||
            !plan.span_bytes[0] || !plan.span_bytes[1] ||
            plan.span_bytes[0] > INT64_MAX || plan.span_bytes[1] > INT64_MAX) {
            return false;
        }
        plan.layouts = {};
        const int rank = ggml_n_dims(tensor);
        int64_t stride = ggml_nelements(tensor);
        for (int i = rank - 1; i >= 0; --i) {
            if (src->nb[i] % plan.element_size || src->nb[i] / plan.element_size > INT64_MAX) {
                return false;
            }
            stride /= tensor->ne[i];
            plan.layouts[0].append(src->ne[i], src->nb[i] / plan.element_size);
            plan.layouts[1].append(tensor->ne[i], stride);
        }
        return true;
    }
    if (tensor->op == GGML_OP_CLAMP) {
        memcpy(plan.bounds, tensor->op_params, sizeof(plan.bounds));
        if (!(plan.bounds[0] <= plan.bounds[1])) {
            return false;
        }
    } else if (tensor->op != GGML_OP_UNARY || ggml_get_unary_op(tensor) != GGML_UNARY_OP_ABS) {
        return false;
    }

    plan.element_size = ggml_type_size(tensor->type);
    plan.dtype = ggml_allspark_dtype(tensor->type);
    if (src->nb[0] != plan.element_size || tensor->nb[0] != plan.element_size ||
        !ggml_allspark_valid_tensor(src, plan.element_size, plan.span_bytes[0], true) ||
        !ggml_allspark_valid_tensor(tensor, plan.element_size, plan.span_bytes[1], true)) {
        return false;
    }

    plan.layouts = {};
    const int rank = ggml_n_dims(tensor);
    int64_t stride = ggml_nelements(tensor);
    for (int i = rank - 1; i >= 0; --i) {
        stride /= tensor->ne[i];
        plan.layouts[0].append(src->ne[i], src->nb[i] / plan.element_size);
        plan.layouts[1].append(tensor->ne[i], stride);
    }
    return true;
}

/**
 * @brief Checks whether a tensor is a metadata-only graph node.
 *
 * @param tensor The tensor to inspect.
 * @return True for VIEW, RESHAPE, TRANSPOSE or PERMUTE, false otherwise.
 */
bool ggml_allspark_is_metadata(const ggml_tensor * tensor) {
    return tensor && (tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
        tensor->op == GGML_OP_TRANSPOSE || tensor->op == GGML_OP_PERMUTE);
}

/**
 * @brief Creates a non-owning ACLIB descriptor for a ggml tensor.
 *
 * Validates the type, strides and address, reverses the ggml axis order and
 * converts byte strides to element strides. The resulting descriptor refers
 * directly to existing storage.
 *
 * @param tensor The ggml tensor defining dtype, shape and byte strides.
 * @param data The address of the first logical element, including any view
 * offset.
 * @return The resulting ACLIB tensor descriptor.
 *
 * @throws std::invalid_argument if the dtype, layout or address is invalid.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_aclib(const ggml_tensor * tensor, void * data) {
    const auto dtype = tensor ? ggml_allspark_dtype(tensor->type) : allspark::aclib::DataType::kDefault;
    if (dtype == allspark::aclib::DataType::kDefault) {
        throw std::invalid_argument("invalid AllSpark tensor layout");
    }
    const size_t element_size = ggml_type_size(tensor->type);
    size_t span_bytes;
    if (!ggml_allspark_valid_tensor(tensor, element_size, span_bytes, true) || !data || (uintptr_t) data % element_size) {
        throw std::invalid_argument("invalid AllSpark tensor storage");
    }
    ggml_allspark_tensor_layout layout;
    for (int i = ggml_n_dims(tensor) - 1; i >= 0; --i) {
        layout.append(tensor->ne[i], tensor->nb[i] / element_size);
    }
    return ggml_allspark_bind_aclib_tensor(dtype, data, layout);
}

/**
 * @brief Binds a prepared layout to an existing device address.
 *
 * Constructs the descriptor with a non-owning pointer and zero offset because
 * the address already identifies the first logical element. No data is copied.
 *
 * @param dtype The validated ACLIB data type.
 * @param data The address of the first logical element.
 * @param layout The prepared ACLIB shape and element strides.
 * @return A descriptor referencing the provided storage.
 *
 * @pre The caller has validated the layout and storage and must keep the
 * storage alive through execution.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType dtype, void * data,
        const ggml_allspark_tensor_layout & layout) {
    GGML_ASSERT(data && layout.rank > 0 && layout.rank <= layout.shape.size());
    return std::make_shared<allspark::aclib::Tensor>(dtype,
        std::vector<int64_t>(layout.shape.begin(), layout.shape.begin() + layout.rank),
        std::shared_ptr<void>(data, [](void *) {}),
        std::vector<int64_t>(layout.strides.begin(), layout.strides.begin() + layout.rank), 0);
}
