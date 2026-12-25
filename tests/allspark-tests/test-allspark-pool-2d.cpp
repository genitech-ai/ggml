#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

struct max_result {
    float cpu;
    float device;
};

static bool matches(float actual, float expected) {
    if (std::isnan(expected)) return std::isnan(actual);
    return actual == expected && (expected != 0.0f || std::signbit(actual) == std::signbit(expected));
}

static bool test_pool(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, ggml_op_pool mode,
                      int kernel, int stride, int padding, const std::vector<float> & values,
                      const std::vector<max_result> & max_results = {}) {
    ggml_context_ptr context(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_2d(context.get(), type, 3, 2);
    auto * output = ggml_pool_2d(context.get(), input, mode, kernel, kernel, stride, stride, padding, padding);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), device));
    if (!buffer) return false;
    if (type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    } else {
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
    if (!max_results.empty()) {
        if (mode != GGML_OP_POOL_MAX || max_results.size() != actual.size()) return false;
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!matches(expected[i], max_results[i].cpu) || !matches(actual[i], max_results[i].device)) {
                std::fprintf(stderr, "POOL_2D MAX %s index=%zu CPU=%g (expected %g) device=%g (expected %g)\n",
                             ggml_type_name(type), i, expected[i], max_results[i].cpu, actual[i], max_results[i].device);
                return false;
            }
        }
        return true;
    }
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (std::isnan(expected[index])) { if (!std::isnan(actual[index])) return false; continue; }
        if (!std::isfinite(expected[index])) { if (expected[index] != actual[index]) return false; continue; }
        if (!std::isfinite(actual[index])) {
            std::fprintf(stderr, "POOL_2D mismatch type=%d mode=%d k=%d s=%d p=%d index=%zu CPU=%g device=%g\n",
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
    auto * invalid = ggml_pool_2d(context.get(), ggml_new_tensor_2d(context.get(), GGML_TYPE_I32, 3, 2), GGML_OP_POOL_AVG, 2, 2, 1, 1, 0, 0);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float lowest = std::numeric_limits<float>::lowest();
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
        if (!test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_AVG, 2, 1, 1, {1, 2, 3, 4, 5, 6}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_AVG, 2, 1, 3, {1, 2, 3, 4, 5, 6}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 3, {1, 2, 3, 4, 5, 6}) ||
            // ACLIB propagates any NaN. The CPU compares each new sample against the running result.
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       std::vector<float>(6, -inf), {{lowest, lowest}, {lowest, lowest}}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       {-inf, nan, 2, -3, 1, 4}, {{1, nan}, {4, nan}}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       {nan, nan, nan, nan, nan, inf}, {{nan, nan}, {inf, nan}}) ||
            !test_pool(device.get(), cpu.get(), type, GGML_OP_POOL_MAX, 2, 1, 0,
                       {-0.0f, 0.0f, -0.0f, -0.0f, 0.0f, -0.0f}, {{0.0f, -0.0f}, {-0.0f, 0.0f}})) return 1;
        std::printf("POOL_2D %s passed (MAX propagates NaN on device)\n", ggml_type_name(type));
    }
    return 0;
}
