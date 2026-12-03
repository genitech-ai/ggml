#pragma once

#include "ggml.h"

#include <op_types.h>
#include <memory>

bool ggml_allspark_nbytes(const ggml_tensor * tensor, size_t & size);
bool ggml_allspark_supports_add(const ggml_tensor * tensor);
bool ggml_allspark_is_metadata(const ggml_tensor * tensor);
bool ggml_allspark_valid_metadata(const ggml_tensor * tensor);
std::shared_ptr<allspark::aclib::Tensor> ggml_allspark_to_ace(const ggml_tensor * tensor, void * data);
