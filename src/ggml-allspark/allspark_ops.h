#pragma once

#include "common.h"
#include "op_tensor.h"

bool ggml_allspark_add(ggml_backend_allspark_context & ctx, const ggml_allspark_add_plan & plan);
