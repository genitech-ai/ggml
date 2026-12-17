#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * output = ggml_swiglu(ctx.get(), input);
    auto * invalid = ggml_swiglu_swapped(ctx.get(), input);
    if (!ggml_backend_supports_op(device.get(), output) || ggml_backend_supports_op(device.get(), invalid)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> input_values = { 1, -2, 3, -4, 5, -6, 7, -8, 2, -1, 4, -3, 6, -5, 8, -7, 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double squared_error = 0;
    double squared_reference = 0;
    float max_reference = 0;
    float max_error = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
            std::fabs(diff) > 1.2e-4 + 1.2e-4 * std::fabs(expected[index])) return 1;
        max_reference = std::fmax(max_reference, std::fabs(expected[index]));
        max_error = std::fmax(max_error, std::fabs(float(diff)));
        squared_error += diff * diff;
        squared_reference += double(expected[index]) * expected[index];
    }
    const float ulp = std::nextafter(max_reference, INFINITY) - max_reference;
    if (max_error > std::fmax(1e-2f, 32 * ulp)) return 1;
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    std::printf("SWIGLU: CPU NMSE=%g limit=1e-7\n", nmse);
    return !std::isfinite(nmse) || nmse > 1e-7 ? 1 : 0;
}
