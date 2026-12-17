#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <vector>

static bool check_get_rows(ggml_backend_t device, ggml_backend_t cpu, ggml_type type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * table = ggml_new_tensor_2d(ctx.get(), type, 8, 5);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
    auto * result = ggml_get_rows(ctx.get(), table, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    indices->type = GGML_TYPE_F32;
    const bool rejected = !ggml_backend_supports_op(device, result);
    indices->type = GGML_TYPE_I32;
    if (!rejected) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(40);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4;
    const int32_t rows[] = { 3, 1, 3 };
    if (type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(values.size());
        ggml_fp32_to_fp16_row(values.data(), half.data(), half.size());
        ggml_backend_tensor_set(table, half.data(), 0, half.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(table, values.data(), 0, values.size() * sizeof(float));
    }
    ggml_backend_tensor_set(indices, rows, 0, sizeof(rows));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(24), actual(24);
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
    const bool f32 = check_get_rows(device.get(), cpu.get(), GGML_TYPE_F32);
    const bool f16 = check_get_rows(device.get(), cpu.get(), GGML_TYPE_F16);
    std::printf("GET_ROWS F32: %s, F16: %s\n", f32 ? "PASS" : "FAIL", f16 ? "PASS" : "FAIL");
    return f32 && f16 ? 0 : 1;
}
