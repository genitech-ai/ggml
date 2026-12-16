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
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 3);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float));
    auto * output = ggml_sum(ctx.get(), input);
    auto * invalid = ggml_sum(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4));
    if (ggml_backend_supports_op(device.get(), invalid) || !ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> values = { 0, 1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 9, 10, 11, 12, 0 };
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    float expected = 0;
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), &expected, 0, sizeof(expected));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    float actual = 0;
    ggml_backend_tensor_get(output, &actual, 0, sizeof(actual));
    const double diff = double(actual) - expected;
    const double nmse = expected == 0 ? (actual == 0 ? 0 : INFINITY) : diff * diff / (double(expected) * expected);
    std::printf("SUM: CPU NMSE=%g limit=1e-7\n", nmse);
    if (nmse > 1e-7 || !std::isfinite(nmse)) return 1;
    ggml_context_ptr empty_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * empty = ggml_new_tensor_2d(empty_ctx.get(), GGML_TYPE_F32, 0, 2);
    auto * empty_sum = ggml_sum(empty_ctx.get(), empty);
    auto * empty_graph = ggml_new_graph(empty_ctx.get());
    ggml_build_forward_expand(empty_graph, empty_sum);
    if (!ggml_backend_supports_op(device.get(), empty_sum)) return 1;
    ggml_backend_buffer_ptr empty_buffer(ggml_backend_alloc_ctx_tensors(empty_ctx.get(), device.get()));
    if (!empty_buffer) return 1;
    auto empty_copy = ggml_backend_graph_copy(cpu.get(), empty_graph);
    if (!empty_copy.buffer) return 1;
    const bool empty_cpu_ok = ggml_backend_graph_compute(cpu.get(), empty_copy.graph) == GGML_STATUS_SUCCESS;
    float empty_expected = 1;
    if (empty_cpu_ok) ggml_backend_tensor_get(ggml_graph_node(empty_copy.graph, ggml_graph_n_nodes(empty_copy.graph) - 1), &empty_expected, 0, sizeof(empty_expected));
    ggml_backend_graph_copy_free(empty_copy);
    if (!empty_cpu_ok || ggml_backend_graph_compute(device.get(), empty_graph) != GGML_STATUS_SUCCESS) return 1;
    float empty_actual = 1;
    ggml_backend_tensor_get(empty_sum, &empty_actual, 0, sizeof(empty_actual));
    std::printf("SUM empty: CPU=%g device=%g\n", empty_expected, empty_actual);
    return empty_actual == empty_expected ? 0 : 1;
}
