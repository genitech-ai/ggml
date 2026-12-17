#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * lhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 3);
    auto * rhs = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 3);
    auto * output = ggml_solve_tri(ctx.get(), lhs, rhs, true, true, false);
    if (!ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> a = { 2, 0, 0, 1, 3, 0, 1, 2, 4 };
    const std::vector<float> b = { 1, 2, 3, 4, 5, 6 };
    ggml_backend_tensor_set(lhs, a.data(), 0, a.size() * sizeof(float));
    ggml_backend_tensor_set(rhs, b.data(), 0, b.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(b.size()), actual(b.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || std::fabs(actual[index] - expected[index]) > 1.2e-4f * (1.0f + std::fabs(expected[index]))) return 1;
    }
    lhs->type = GGML_TYPE_I32;
    return ggml_backend_supports_op(device.get(), output) ? 1 : 0;
}
