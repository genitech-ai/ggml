#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_out_prod(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, bool transpose) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * a = ggml_new_tensor_2d(ctx.get(), type, 32, 4);
    auto * b_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, transpose ? 4 : 5, transpose ? 5 : 4);
    auto * b = transpose ? ggml_transpose(ctx.get(), b_storage) : b_storage;
    auto * out = ggml_out_prod(ctx.get(), a, b);
    ggml_tensor invalid = *out;
    invalid.type = GGML_TYPE_I32;
    if (!ggml_backend_supports_op(device, out) || ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> a_values(128), b_values(20);
    for (size_t index = 0; index < a_values.size(); ++index) a_values[index] = float(int(index % 17) - 8) / 8;
    for (size_t index = 0; index < b_values.size(); ++index) b_values[index] = float(int(index % 9) - 4) / 4;
    std::vector<uint8_t> encoded(ggml_nbytes(a));
    if (type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, a_values.data(), 0, encoded.size());
    } else if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(a_values.size());
        for (size_t index = 0; index < half.size(); ++index) half[index] = ggml_fp32_to_fp16(a_values[index]);
        ggml_backend_tensor_set(a, half.data(), 0, encoded.size());
    } else {
        if (ggml_quantize_chunk(type, a_values.data(), encoded.data(), 0, 4, 32, nullptr) != encoded.size()) return false;
        ggml_backend_tensor_set(a, encoded.data(), 0, encoded.size());
    }
    ggml_backend_tensor_set(b_storage, b_values.data(), 0, b_values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(160), actual(160);
    if (computed) {
        auto * result = ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        norm += double(expected[index]) * expected[index];
    }
    return std::isfinite(error) && error <= 5e-4 * norm;
}

static bool check_empty_reduction(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, 0);
    auto * right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 5, 0);
    auto * output = ggml_out_prod(ctx.get(), left, right);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    std::vector<float> expected(160), actual(160);
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    if (computed) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    return actual == expected;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
        for (bool transpose : {false, true}) {
            if (!check_out_prod(device.get(), cpu.get(), type, transpose)) {
                std::printf("OUT_PROD %s transpose=%d: FAIL\n", ggml_type_name(type), transpose);
                return 1;
            }
        }
    }
    if (!check_empty_reduction(device.get(), cpu.get())) {
        std::puts("OUT_PROD empty reduction: FAIL");
        return 1;
    }
    std::puts("OUT_PROD: PASS");
    return 0;
}
