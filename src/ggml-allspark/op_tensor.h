#pragma once

#include "ggml.h"

#include <op_types.h>
#include <array>
#include <memory>

/**
 * @brief Maps a ggml scalar type to the corresponding ACLIB type.
 * @param type The ggml type.
 * @return The ACLIB type or kDefault when it is not representable.
 */
allspark::aclib::DataType ggml_allspark_dtype(ggml_type type);

/**
 * @brief Describes an ACLIB tensor in outermost-to-innermost axis order.
 *
 * Strides are measured in elements, not bytes. Only the first rank entries are
 * used.
 */
struct ggml_allspark_tensor_layout {
    // A ggml axis can produce two ACLIB axes when expressing repetition.
    std::array<int64_t, GGML_MAX_DIMS * 2> shape{};
    std::array<int64_t, GGML_MAX_DIMS * 2> strides{};
    size_t rank = 0;

    /**
     * @brief Appends one axis to the prepared layout.
     *
     * @param extent The number of elements on the axis.
     * @param stride The stride in elements.
     */
    void append(int64_t extent, int64_t stride) {
        GGML_ASSERT(rank < shape.size());
        shape[rank] = extent;
        strides[rank] = stride;
        ++rank;
    }
};

/**
 * @brief Window and storage bounds shared by RoPE scheduling and dispatch.
 */
struct ggml_allspark_rope_plan {
    int mode;
    int offset;
    int rotary_dim;
    int64_t period = 0;
    std::array<int, GGML_MROPE_SECTIONS> sections{};
    std::array<size_t, 4> spans{}; // X, positions, optional factors, Y
    int64_t width; // channels per head passed to RopeOp
    ggml_allspark_tensor_layout dense;
    ggml_allspark_tensor_layout coefficients;
};

/**
 * @brief Validates RoPE parameters and prepares layouts in element units.
 *
 * @param dst Forward node, possibly without allocated buffers.
 * @param plan Output metadata for one submission.
 * @return True for supported shapes, storage and pairing modes.
 */
bool ggml_allspark_prepare_rope(const ggml_tensor * dst, ggml_allspark_rope_plan & plan);

enum ggml_allspark_binary_route {
    GGML_ALLSPARK_BINARY_DIRECT,
    GGML_ALLSPARK_BINARY_SELF_0,
    GGML_ALLSPARK_BINARY_SELF_1,
    GGML_ALLSPARK_BINARY_STAGED,
};

/**
 * @brief Holds layout information prepared for a binary element-wise operation.
 *
 * Layouts, types, element sizes and spans are ordered as src0, src1, dst.
 * The plan is prepared locally for each operator submission.
 */
struct ggml_allspark_binary_plan {
    std::array<ggml_allspark_tensor_layout, 3> layouts;
    std::array<size_t, 3> span_bytes{};
    std::array<allspark::aclib::DataType, 3> dtypes{};
    std::array<size_t, 3> element_sizes{};
    ggml_allspark_binary_route route = GGML_ALLSPARK_BINARY_DIRECT;
    bool use_div_true = false; // Cleared before staging an overlapping output.
};

/**
 * @brief Describes a unary input and a dense ACLIB output.
 *
 * Byte spans refer to the original tensors, including any gaps between rows.
 */
struct ggml_allspark_unary_plan {
    std::array<ggml_allspark_tensor_layout, 2> layouts;
    std::array<size_t, 2> span_bytes{};
    allspark::aclib::DataType dtype;
    size_t element_size;
    float bounds[2]{}; // CLAMP only
};

/**
 * @brief Describes a logical copy in destination storage units.
 */
struct ggml_allspark_cpy_plan {
    bool raw;
    bool decode;
    bool clamp;
    bool overlap;
    int64_t count;
    size_t bytes;
};

/**
 * @brief Checks CPY storage and selects a copy or conversion path.
 *
 * @param dst Destination node with input metadata.
 * @param plan Output plan, valid only on success.
 * @return True if the operation is supported.
 */
bool ggml_allspark_prepare_cpy(const ggml_tensor * dst, ggml_allspark_cpy_plan & plan);

/**
 * @brief Describes the grouped batches and conversion tiles of a matrix product.
 */
struct ggml_allspark_mm_plan {
    int64_t r2, r3;
    int64_t tile_m, tile_n;
    bool round_bf16;
};

/**
 * @brief Validates matrix inputs and prepares bounded conversion tiles.
 *
 * @param dst Destination node with input metadata.
 * @param plan Output plan, valid only on success.
 * @return True if the operation is supported.
 */
bool ggml_allspark_prepare_mm(const ggml_tensor * dst, ggml_allspark_mm_plan & plan);

/**
 * @brief Computes the byte span of a ggml tensor.
 *
 * The span includes gaps between strided elements and matches ggml_nbytes for
 * valid metadata without arithmetic overflow.
 *
 * @param tensor The tensor metadata; no allocated storage is required.
 * @param size The output byte span, zero for an empty tensor on success.
 * @return True on success, false if metadata is invalid or size arithmetic
 * overflows.
 */
bool ggml_allspark_nbytes(const ggml_tensor * tensor, size_t & size);

/**
 * @brief Validates element strides, byte bounds and view offsets.
 *
 * @param tensor Tensor to validate before binding a descriptor.
 * @param write Require non-overlapping elements.
 * @param span Addressed bytes, including any gaps.
 * @return True for a nonempty, representable layout.
 */
bool ggml_allspark_storage_layout(const ggml_tensor * tensor, bool write, size_t & span);

/**
 * @brief Prepares ACLIB layouts and byte spans for a binary element-wise node.
 *
 * Maps each representable scalar operand type independently.
 * Src1 must repeat to src0, and dst must have the shape of src0.
 *
 * @param tensor The binary destination tensor with its two sources.
 * @param plan The output plan, usable only on success.
 * @return True if the layouts are valid. Storage is checked at submission.
 */
bool ggml_allspark_prepare_binary(const ggml_tensor * tensor, ggml_allspark_binary_plan & plan);

/**
 * @brief Checks the common layout restriction for captured ADD and MUL.
 *
 * @param dst A binary node with both sources present.
 * @return True for dense, equal-shape F32 operands without broadcasting.
 */
bool ggml_allspark_dense_f32_binary(const ggml_tensor * dst);

/**
 * @brief Validates allocated ADD/MUL operands and selects their writeback.
 *
 * @param dst The binary node with its original ordered sources.
 * @param device Expected AllSpark device.
 * @param spans Validated byte spans in src0, src1, dst order.
 * @param route Selected implementation, valid only on success.
 * @return False for invalid storage or unsupported ADD overlap.
 */
bool ggml_allspark_check_binary_storage(const ggml_tensor * dst, int device, const std::array<size_t, 3> & spans,
        ggml_allspark_binary_route & route);

/**
 * @brief Checks ADD/MUL and selects a writeback before the first submission.
 *
 * @param dst Binary node with allocated operands.
 * @param device Expected AllSpark device.
 * @param route Writeback route for the current binding.
 * @return True if its layout and binding permit submission.
 */
bool ggml_allspark_validate_binary_binding(const ggml_tensor * dst, int device, ggml_allspark_binary_route & route);

/**
 * @brief Validates supported unary metadata without requiring device storage.
 *
 * @param tensor The output node with a single input.
 * @param plan Input and dense output descriptors, usable only on success.
 * @return True for supported floating-point layouts and attributes.
 */
bool ggml_allspark_prepare_unary(const ggml_tensor * tensor, ggml_allspark_unary_plan & plan);

/**
 * @brief Checks whether a tensor is a metadata-only graph node.
 *
 * @param tensor The tensor to inspect.
 * @return True for VIEW, RESHAPE, TRANSPOSE or PERMUTE, false otherwise.
 */
bool ggml_allspark_is_metadata(const ggml_tensor * tensor);

/**
 * @brief Selects the same executable nodes for eager dispatch and capture.
 *
 * @param node Graph node in execution order.
 * @return True if the node requires a device operation.
 */
static inline bool ggml_allspark_should_compute(const ggml_tensor * node) {
    return !ggml_is_empty(node) && !ggml_allspark_is_metadata(node) && node->op != GGML_OP_NONE &&
        (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

/**
 * @brief Creates a non-owning ACLIB tensor descriptor from ggml metadata.
 *
 * @param tensor The tensor defining dtype, shape and byte strides.
 * @param data Address of the first logical element, including any view offset.
 * @return A descriptor referencing existing storage without copying data.
 *
 * @throws std::invalid_argument if the dtype, layout or address is invalid.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_aclib(const ggml_tensor * tensor, void * data);

/**
 * @brief Binds a prepared ACLIB layout to an existing data address.
 *
 * @param dtype The validated ACLIB data type.
 * @param data Address of the first logical element of validated storage.
 * @param layout The ACLIB shape and element strides, possibly expanded for
 * broadcasting.
 * @return A non-owning descriptor; the caller keeps storage alive through
 * execution.
 *
 * @pre The layout and storage have already been validated by the caller.
 */
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_bind_aclib_tensor(allspark::aclib::DataType dtype, void * data,
    const ggml_allspark_tensor_layout & layout);
