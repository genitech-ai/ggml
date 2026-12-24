#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static bool test_pool(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, ggml_op_pool mode,
                      int kernel, int stride, int padding, const std::vector<float> & values) {
    ggml_context_ptr context(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_2d(context.get(), type, values.size(), 1);
    auto * output = ggml_pool_1d(context.get(), input, mode, kernel, stride, padding);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), device));
    if (!buffer) return false;
    if (!values.empty() && type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    } else if (!values.empty()) {
        std::vector<ggml_fp16_t> half(values.size());
        ggml_fp32_to_fp16_row(values.data(), half.data(), values.size());
        ggml_backend_tensor_set(input, half.data(), 0, half.size() * sizeof(ggml_fp16_t));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output)), actual(expected.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (std::isnan(expected[index])) { if (!std::isnan(actual[index])) return false; continue; }
        if (!std::isfinite(expected[index])) { if (expected[index] != actual[index]) return false; continue; }
        if (!std::isfinite(actual[index])) {
            std::fprintf(stderr, "POOL_1D mismatch type=%d mode=%d k=%d s=%d p=%d index=%zu CPU=%g device=%g\n",
                         type, mode, kernel, stride, padding, index, expected[index], actual[index]);
            return false;
        }
        const double delta = double(actual[index]) - expected[index];
        error += delta * delta;
        norm += double(expected[index]) * expected[index];
    }
    return norm == 0 ? error == 0 : error / norm <= 1e-7;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr context(ggml_init({1024 * 1024, nullptr, true}));
    auto * invalid = ggml_pool_1d(context.get(), ggml_new_tensor_1d(context.get(), GGML_TYPE_I32, 4), GGML_OP_POOL_AVG, 2, 1, 0);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        if (!test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_AVG, 3, 2, 1, {1, 2, 3, 4, 5}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_AVG, 2, 1, 4, {1, 2, 3}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_AVG, 2, 1, 2, {}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 2, {}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 3, {1, 2, 3}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       {-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), 2, -3})) return 1;
    }
    return 0;
}
