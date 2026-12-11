#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdio>
#include <vector>

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * root;
    ggml_tensor * output;
    ggml_cgraph * graph;

    test_graph(ggml_backend_t backend, bool circular, bool strided, bool crop) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, strided ? 8 : 4, 2);
        auto * input = strided ? ggml_view_2d(ctx.get(), root, 4, 2, 8 * sizeof(float), 0) : root;
        output = circular ? ggml_pad_ext_circular(ctx.get(), input, 1, 2, 1, 1, 0, 0, 0, 0)
                          : ggml_pad_ext(ctx.get(), input, crop ? -1 : 1, 2, 1, 1, 0, 0, 0, 0);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

static bool compare_case(ggml_backend_t backend, ggml_backend_t cpu, ggml_backend_dev_t device,
                         bool circular, bool strided, bool crop) {
    test_graph actual(backend, circular, strided, crop);
    test_graph reference(cpu, circular, strided, crop);
    if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) return false;
    const std::array<float, 16> storage = { 1, 2, 3, 4, -1, -2, -3, -4, 5, 6, 7, 8, -5, -6, -7, -8 };
    for (auto * graph : { &actual, &reference }) {
        ggml_backend_tensor_set(graph->root, storage.data(), 0, ggml_nbytes(graph->root));
    }
    if (ggml_backend_graph_compute(backend, actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu, reference.graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> result(ggml_nelements(actual.output)), expected(result.size());
    ggml_backend_tensor_get(actual.output, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_tensor_get(reference.output, expected.data(), 0, expected.size() * sizeof(float));
    return result == expected;
}

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu) return 1;
    test_graph invalid(backend.get(), false, false, false);
    if (!invalid.buffer) return 1;
    const ggml_type saved = invalid.output->src[0]->type;
    invalid.output->src[0]->type = GGML_TYPE_Q8_0;
    const bool rejects = !ggml_backend_dev_supports_op(device, invalid.output);
    invalid.output->src[0]->type = saved;
    if (!rejects) return 1;
    if (!compare_case(backend.get(), cpu.get(), device, false, false, false) ||
        !compare_case(backend.get(), cpu.get(), device, false, true, false) ||
        !compare_case(backend.get(), cpu.get(), device, false, false, true) ||
        !compare_case(backend.get(), cpu.get(), device, true, true, false)) return 1;
    std::puts("pad: CPU comparison, strided input, cropping and rejection passed");
    return 0;
}
