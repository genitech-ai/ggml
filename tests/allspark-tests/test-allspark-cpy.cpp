#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * destination = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 4);
    auto * output = ggml_cpy(ctx.get(), input, destination);
    if (!ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index) - 12) / 7;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(values.size()), actual(values.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] != expected[index]) return 1;
    }
    ggml_context_ptr cast_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * cast_input = ggml_new_tensor_1d(cast_ctx.get(), GGML_TYPE_F32, 8);
    auto * cast_output = ggml_cast(cast_ctx.get(), cast_input, GGML_TYPE_F8_E4M3);
    if (!ggml_backend_supports_op(device.get(), cast_output)) return 1;
    auto * cast_graph = ggml_new_graph(cast_ctx.get());
    ggml_build_forward_expand(cast_graph, cast_output);
    ggml_backend_buffer_ptr cast_buffer(ggml_backend_alloc_ctx_tensors(cast_ctx.get(), device.get()));
    if (!cast_buffer) return 1;
    const std::vector<float> cast_values = { -INFINITY, -500.0f, -1.0f, -0.0f, 0.0f, 1.0f, 500.0f, INFINITY };
    ggml_backend_tensor_set(cast_input, cast_values.data(), 0, cast_values.size() * sizeof(float));
    auto cast_copy = ggml_backend_graph_copy(cpu.get(), cast_graph);
    if (!cast_copy.buffer) return 1;
    const bool cast_cpu_ok = ggml_backend_graph_compute(cpu.get(), cast_copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<uint8_t> cast_expected(cast_values.size()), cast_actual(cast_values.size());
    if (cast_cpu_ok) ggml_backend_tensor_get(ggml_graph_node(cast_copy.graph, ggml_graph_n_nodes(cast_copy.graph) - 1), cast_expected.data(), 0, cast_expected.size());
    ggml_backend_graph_copy_free(cast_copy);
    if (!cast_cpu_ok || ggml_backend_graph_compute(device.get(), cast_graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(cast_output, cast_actual.data(), 0, cast_actual.size());
    if (cast_actual != cast_expected) return 1;
    std::printf("CPY: exact CPU comparison passed\n");
    return 0;
}
