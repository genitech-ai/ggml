#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

static bool test_view(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 5, 2);
    auto * output = ggml_argsort_top_k(ctx.get(), input, 3);
    if (output->nb[1] != 5 * sizeof(int32_t) || !ggml_backend_supports_op(device, output->src[0])) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const std::vector<float> values = {1, 4, 2, 5, 3, 9, 6, 7, 8, 10};
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    auto * cpu_output = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    std::vector<int32_t> expected(6), actual(6);
    if (cpu_ok) {
        for (size_t row = 0; row < 2; ++row) ggml_backend_tensor_get(cpu_output, expected.data() + row * 3, row * cpu_output->nb[1], 3 * sizeof(int32_t));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    for (size_t row = 0; row < 2; ++row) ggml_backend_tensor_get(output, actual.data() + row * 3, row * output->nb[1], 3 * sizeof(int32_t));
    return actual == expected;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 5, 2);
    auto * output = ggml_argsort(ctx.get(), input, GGML_SORT_ORDER_ASC);
    auto * invalid_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 5);
    auto * invalid = ggml_argsort(ctx.get(), invalid_input, GGML_SORT_ORDER_ASC);
    if (!ggml_backend_supports_op(device.get(), output) || ggml_backend_supports_op(device.get(), invalid)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> values = {1, 4, 2, 5, 3, 9, 6, 7, 8, 10};
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<int32_t> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(int32_t));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<int32_t> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(int32_t));
    return actual == expected && test_view(device.get(), cpu.get()) ? 0 : 1;
}
