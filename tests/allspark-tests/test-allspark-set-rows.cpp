#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <vector>

static bool check_set_rows(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 5);
    auto * update = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    indices->type = GGML_TYPE_F32;
    const bool rejected = !ggml_backend_supports_op(device, result);
    indices->type = GGML_TYPE_I32;
    if (!rejected) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> original(40, 1), values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4;
    const int32_t rows[] = { 3, 1 };
    ggml_backend_tensor_set(target, original.data(), 0, original.size() * sizeof(float));
    ggml_backend_tensor_set(update, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(indices, rows, 0, sizeof(rows));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(40), actual(40);
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    return actual == expected;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool ok = check_set_rows(device.get(), cpu.get());
    std::printf("SET_ROWS F32: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
