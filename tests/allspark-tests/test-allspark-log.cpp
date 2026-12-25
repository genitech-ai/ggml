#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

static bool test_inplace_layouts(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    bool ok = true;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        const size_t unit = ggml_type_size(type);
        auto * root = ggml_new_tensor_2d(ctx.get(), type, 8, 4);
        auto check = [&](const char * name, ggml_tensor * input, bool expected) {
            auto * output = ggml_log_inplace(ctx.get(), input);
            if (ggml_backend_supports_op(device, output) != expected) {
                std::fprintf(stderr, "Unexpected LOG support for %s %s\n", ggml_type_name(type), name);
                ok = false;
            }
        };
        check("transpose", ggml_transpose(ctx.get(), root), true);
        check("zero row stride", ggml_view_2d(ctx.get(), root, 4, 2, 0, 0), false);
        check("overlapping rows", ggml_view_2d(ctx.get(), root, 4, 2, 3 * unit, unit), false);
        check("overlapping batches", ggml_view_3d(ctx.get(), root, 4, 2, 2, 4 * unit, 7 * unit, 0), false);
        auto * sliced = ggml_view_2d(ctx.get(), root, 4, 2, 6 * unit, 0);
        sliced->nb[0] = 2 * unit;
        check("overlapping slices", sliced, false);
    }
    return ok;
}

static bool test_inplace(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 3);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float));
    auto * output = ggml_log_inplace(ctx.get(), input);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const std::vector<float> values = { 7, 1, 2, 3, 4, 7, 7, 2, 3, 4, 5, 7, 7, 3, 4, 5, 6, 7 };
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(values.size()), actual(values.size());
    auto * cpu_root = ggml_graph_node(copy.graph, -1)->view_src;
    const bool reference_ok = cpu_ok && cpu_root;
    if (reference_ok) ggml_backend_tensor_get(cpu_root, expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!reference_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(root, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t row = 0; row < 3; ++row) {
        if (actual[row * 6] != values[row * 6] || actual[row * 6 + 5] != values[row * 6 + 5]) return false;
    }
    return allspark_compare(expected, actual).passed(1e-7);
}

static bool test_inplace_inner_stride(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 2, root->nb[1], 0);
    input->nb[0] = 2 * sizeof(float);
    auto * output = ggml_log_inplace(ctx.get(), input);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const std::vector<float> storage = {1, 7, 2, 7, 3, 7, 4, 7, 2, 7, 3, 7, 4, 7, 5, 7};
    ggml_backend_tensor_set(root, storage.data(), 0, storage.size() * sizeof(float));
    ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * cpu_input = ggml_new_tensor_2d(cpu_ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * cpu_output = ggml_log_inplace(cpu_ctx.get(), cpu_input);
    auto * cpu_graph = ggml_new_graph(cpu_ctx.get());
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));
    if (!cpu_buffer) return false;
    const float values[] = {1, 2, 3, 4, 2, 3, 4, 5};
    ggml_backend_tensor_set(cpu_input, values, 0, sizeof(values));
    if (ggml_backend_graph_compute(cpu, cpu_graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> expected(8), actual_storage(16), actual(8);
    ggml_backend_tensor_get(cpu_output, expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_tensor_get(root, actual_storage.data(), 0, actual_storage.size() * sizeof(float));
    for (size_t index = 0; index < actual.size(); ++index) {
        actual[index] = actual_storage[index * 2];
        if (actual_storage[index * 2 + 1] != storage[index * 2 + 1]) return false;
    }
    return allspark_compare(expected, actual).passed(1e-7);
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 3);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float));
    auto * output = ggml_log(ctx.get(), input);
    auto * invalid = ggml_log(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4));
    if (ggml_backend_supports_op(device.get(), invalid) || !ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> values = { 1, 0.1f, 0.5f, 1, 2, 1, 1, 3, 4, 5, 10, 1, 1, 0.25f, 0.75f, 1.25f, 1.5f, 1 };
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
    std::printf("LOG: CPU NMSE=%g limit=1e-7\n", comparison.error);
    const bool layouts = test_inplace_layouts(device.get());
    const bool padded = test_inplace(device.get(), cpu.get());
    const bool sliced = test_inplace_inner_stride(device.get(), cpu.get());
    std::printf("LOG inplace: layouts=%s padded=%s inner_stride=%s\n",
                layouts ? "PASS" : "FAIL", padded ? "PASS" : "FAIL", sliced ? "PASS" : "FAIL");
    return comparison.passed(1e-7) && layouts && padded && sliced ? 0 : 1;
}
