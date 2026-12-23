#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool check_set(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, bool inplace, bool padded) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = ggml_new_tensor_2d(ctx.get(), type, 8, 4);
    auto * patch_storage = ggml_new_tensor_2d(ctx.get(), type, padded ? 6 : 3, 2);
    auto * patch = padded ? ggml_view_2d(ctx.get(), patch_storage, 3, 2, patch_storage->nb[1], 0) : patch_storage;
    auto * output = inplace ? ggml_set_inplace(ctx.get(), input, patch, input->nb[1], input->nb[2], input->nb[3], sizeof(int32_t)) :
        ggml_set(ctx.get(), input, patch, input->nb[1], input->nb[2], input->nb[3], sizeof(int32_t));
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<int32_t> input_data(ggml_nelements(input)), patch_data(ggml_nelements(patch_storage));
    for (size_t index = 0; index < input_data.size(); ++index) input_data[index] = int32_t(index);
    for (size_t index = 0; index < patch_data.size(); ++index) patch_data[index] = int32_t(index + 100);
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(patch_storage, patch_data.data(), 0, patch_data.size() * sizeof(int32_t));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<int32_t> expected(input_data.size());
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(int32_t));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<int32_t> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(int32_t));
    return std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(int32_t)) == 0;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    bool f32 = true, i32 = true;
    for (bool padded : { false, true }) {
        for (bool inplace : { false, true }) {
            f32 = check_set(device.get(), cpu.get(), GGML_TYPE_F32, inplace, padded) && f32;
            i32 = check_set(device.get(), cpu.get(), GGML_TYPE_I32, inplace, padded) && i32;
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * right = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    auto * invalid = ggml_set_1d(ctx.get(), left, right, 1);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    std::printf("SET F32: %s, I32: %s\n", f32 ? "PASS" : "FAIL", i32 ? "PASS" : "FAIL");
    return f32 && i32 ? 0 : 1;
}
