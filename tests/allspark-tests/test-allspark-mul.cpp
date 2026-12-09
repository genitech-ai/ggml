#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdio>

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * left;
    ggml_tensor * right;
    ggml_tensor * output;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend, bool inplace = false) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        output = inplace ? ggml_mul_inplace(ctx.get(), left, right) : ggml_mul(ctx.get(), left, right);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu) return 1;
    test_graph actual(backend.get());
    test_graph reference(cpu.get());
    if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) return 1;
    const ggml_type saved = actual.right->type;
    actual.right->type = GGML_TYPE_Q8_0;
    const bool rejects = !ggml_backend_dev_supports_op(device, actual.output);
    actual.right->type = saved;
    if (!rejects) return 1;
    auto * root = ggml_new_tensor_2d(actual.ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * strided = ggml_view_2d(actual.ctx.get(), root, 4, 2, 8 * sizeof(float), 0);
    auto * unsupported = ggml_mul(actual.ctx.get(), strided, actual.right);
    if (ggml_backend_dev_supports_op(device, unsupported)) return 1;
    const std::array<float, 8> left = { 1, 2, 3, 4, -1, -2, -3, -4 };
    const std::array<float, 8> right = { 2, -1, 1, 3, 1, 2, 3, 4 };
    for (auto * graph : { &actual, &reference }) {
        ggml_backend_tensor_set(graph->left, left.data(), 0, sizeof(left));
        ggml_backend_tensor_set(graph->right, right.data(), 0, sizeof(right));
    }
    if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) return 1;
    std::array<float, 8> result{}, expected{};
    ggml_backend_tensor_get(actual.output, result.data(), 0, sizeof(result));
    ggml_backend_tensor_get(reference.output, expected.data(), 0, sizeof(expected));
    if (result != expected) return 1;
    test_graph inplace_actual(backend.get(), true);
    test_graph inplace_reference(cpu.get(), true);
    if (!inplace_actual.buffer || !inplace_reference.buffer ||
        !ggml_backend_dev_supports_op(device, inplace_actual.output)) return 1;
    for (auto * graph : { &inplace_actual, &inplace_reference }) {
        ggml_backend_tensor_set(graph->left, left.data(), 0, sizeof(left));
        ggml_backend_tensor_set(graph->right, right.data(), 0, sizeof(right));
    }
    if (ggml_backend_graph_compute(backend.get(), inplace_actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu.get(), inplace_reference.graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(inplace_actual.output, result.data(), 0, sizeof(result));
    ggml_backend_tensor_get(inplace_reference.output, expected.data(), 0, sizeof(expected));
    if (result != expected) return 1;
    std::puts("mul: CPU comparison, inplace and unsupported dtype passed");
    return 0;
}
