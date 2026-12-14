#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdio>

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * input;
    ggml_tensor * output;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend, bool inplace) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        output = inplace ? ggml_unary_inplace(ctx.get(), input, TEST_UNARY_OP) : ggml_unary(ctx.get(), input, TEST_UNARY_OP);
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
    for (bool inplace : { false, true }) {
        test_graph actual(backend.get(), inplace);
        test_graph reference(cpu.get(), inplace);
        if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) return 1;
        const ggml_type saved = actual.input->type;
        actual.input->type = GGML_TYPE_Q8_0;
        const bool rejects = !ggml_backend_dev_supports_op(device, actual.output);
        actual.input->type = saved;
        if (!rejects) return 1;
        const std::array<float, 8> values = { -20.f, -3.f, -1.f, -0.1f, 0.f, 0.1f, 1.f, 20.f };
        for (auto * graph : { &actual, &reference }) {
            ggml_backend_tensor_set(graph->input, values.data(), 0, sizeof(values));
        }
        if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) return 1;
        std::array<float, 8> result{}, expected{};
        ggml_backend_tensor_get(actual.output, result.data(), 0, sizeof(result));
        ggml_backend_tensor_get(reference.output, expected.data(), 0, sizeof(expected));
        if (result != expected) {
            for (size_t index = 0; index < result.size(); ++index) {
                if (result[index] != expected[index]) {
                    std::fprintf(stderr, "inplace=%d index=%zu input=%a actual=%a cpu=%a\n",
                                 inplace, index, values[index], result[index], expected[index]);
                }
            }
            return 1;
        }
    }
    std::puts("unary: CPU comparison, inplace and unsupported dtype passed");
    return 0;
}
