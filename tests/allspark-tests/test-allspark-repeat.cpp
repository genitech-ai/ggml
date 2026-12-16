#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 3);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float));
    auto * output = ggml_repeat_4d(ctx.get(), input, 8, 6, 1, 1);
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4);
    auto * invalid_out = ggml_repeat_4d(ctx.get(), invalid, 8, 1, 1, 1);
    if (ggml_backend_supports_op(device.get(), invalid_out) || !ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> values = { 0, 1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 9, 10, 11, 12, 0 };
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    const auto comparison = allspark_compare(expected, actual);
    std::printf("REPEAT: CPU NMSE=%g limit=1e-7\n", comparison.error);
    if (!comparison.passed(1e-7)) return 1;
    return 0;
}
