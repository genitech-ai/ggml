#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool check_concat(ggml_backend_t device, ggml_backend_t cpu, bool strided, int dim) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, strided ? 8 : 4, 3);
    auto * left = strided ? ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float)) : root;
    auto * right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, dim == 0 ? 2 : 4, dim == 0 ? 3 : 2);
    auto * output = ggml_concat(ctx.get(), left, right, dim);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_I64;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> left_data(ggml_nelements(root)), right_data(ggml_nelements(right));
    for (size_t index = 0; index < left_data.size(); ++index) left_data[index] = float(index);
    for (size_t index = 0; index < right_data.size(); ++index) right_data[index] = float(index + 100);
    ggml_backend_tensor_set(root, left_data.data(), 0, left_data.size() * sizeof(float));
    ggml_backend_tensor_set(right, right_data.data(), 0, right_data.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    return std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
}

static bool check_i64(ggml_backend_t device, ggml_backend_t cpu, int dim) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, 2, 2);
    auto * right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I64, 2, 2);
    auto * output = ggml_concat(ctx.get(), left, right, dim);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const int64_t left_data[] = {INT64_MIN, 2, 3, INT64_MAX};
    const int64_t right_data[] = {5, 6, 7, 8};
    ggml_backend_tensor_set(left, left_data, 0, sizeof(left_data));
    ggml_backend_tensor_set(right, right_data, 0, sizeof(right_data));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    int64_t expected[8] = {}, actual[8] = {};
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected, 0, sizeof(expected));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    return std::memcmp(actual, expected, sizeof(actual)) == 0;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool dense = check_concat(device.get(), cpu.get(), false, 0);
    const bool strided = check_concat(device.get(), cpu.get(), true, 1);
    std::printf("CONCAT dense: %s, strided: %s\n", dense ? "PASS" : "FAIL", strided ? "PASS" : "FAIL");
    return dense && strided && check_i64(device.get(), cpu.get(), 0) && check_i64(device.get(), cpu.get(), 1) ? 0 : 1;
}
