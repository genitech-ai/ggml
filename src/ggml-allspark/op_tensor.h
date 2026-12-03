#pragma once

#include "ggml.h"

#include <op_types.h>
#include <array>
#include <memory>

struct ggml_allspark_tensor_layout {
    // A ggml axis can produce two ACE axes when expressing repetition.
    std::array<int64_t, GGML_MAX_DIMS * 2> shape{};
    std::array<int64_t, GGML_MAX_DIMS * 2> strides{};
    size_t rank = 0;

    void append(int64_t extent, int64_t stride) {
        GGML_ASSERT(rank < shape.size());
        shape[rank] = extent;
        strides[rank] = stride;
        ++rank;
    }
};

bool ggml_allspark_nbytes(const ggml_tensor * tensor, size_t & size);
bool ggml_allspark_supports_add(const ggml_tensor * tensor);
bool ggml_allspark_add_layouts(const ggml_tensor * tensor, std::array<ggml_allspark_tensor_layout, 3> & layouts);
bool ggml_allspark_is_metadata(const ggml_tensor * tensor);
bool ggml_allspark_valid_metadata(const ggml_tensor * tensor);
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_ace(const ggml_tensor * tensor, void * data);
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_ace(const ggml_tensor * tensor, void * data,
    const ggml_allspark_tensor_layout & layout);
