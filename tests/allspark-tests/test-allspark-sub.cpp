#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdio>

static bool run_case(ggml_backend_t backend, std::array<float, 8> & result, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * right = ggml_view_2d(ctx.get(), root, 4, 2, root->nb[1], 0);
    auto * output = inplace ? ggml_sub_inplace(ctx.get(), left, right) : ggml_sub(ctx.get(), left, right);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;
    const std::array<float, 8> a = { 1, -2, 3, 4, 5, 6, -7, 8 };
    const std::array<float, 16> b = { 2, 3, -4, 5, 0, 0, 0, 0, 6, -7, 8, 9, 0, 0, 0, 0 };
    ggml_backend_tensor_set(left, a.data(), 0, sizeof(a));
    ggml_backend_tensor_set(root, b.data(), 0, sizeof(b));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
    return true;
}

int main() {
    auto * dev = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * output = ggml_sub(ctx.get(), left, right);
    if (!ggml_backend_dev_supports_op(dev, output)) return 1;
    output->type = GGML_TYPE_Q4_0;
    if (ggml_backend_dev_supports_op(dev, output)) return 1;
    ggml_backend_ptr device(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    std::array<float, 8> actual{}, expected{};
    if (!device || !cpu) return 1;
    for (bool inplace : { false, true }) {
        if (!run_case(device.get(), actual, inplace) || !run_case(cpu.get(), expected, inplace) || actual != expected) {
            std::fprintf(stderr, "SUB CPU comparison failed\n");
            return 1;
        }
    }
    std::puts("SUB strided device and CPU comparison passed; unsupported dtype rejected");
    return 0;
}
