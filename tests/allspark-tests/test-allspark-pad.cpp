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
    ggml_tensor * input;
    ggml_tensor * output;
    ggml_cgraph * graph;

    test_graph(ggml_backend_t backend, bool circular, bool strided) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 6, 3, 2, 1);
        ggml_tensor * source = strided ? ggml_view_4d(ctx.get(), input, 3, 3, 2, 1,
            input->nb[1], input->nb[2], input->nb[3], 0) : input;
        output = circular ? ggml_pad_ext_circular(ctx.get(), source, 4, 2, 1, 2, 1, 0, 0, 1) :
                            ggml_pad_ext(ctx.get(), source, 4, 2, 1, 2, 1, 0, 0, 1);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) { std::fprintf(stderr, "pad: device or CPU backend missing\n"); return 1; }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu) { std::fprintf(stderr, "pad: backend initialization failed\n"); return 1; }
    for (bool circular : { false, true }) {
        for (bool strided : { false, true }) {
            test_graph actual(backend.get(), circular, strided);
            test_graph reference(cpu.get(), circular, strided);
            if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) {
                std::fprintf(stderr, "pad: allocation or supports_op failed (circular=%d strided=%d)\n", circular, strided);
                return 1;
            }
            const ggml_type saved = actual.output->type;
            actual.output->type = GGML_TYPE_Q8_0;
            const bool rejects = !ggml_backend_dev_supports_op(device, actual.output);
            actual.output->type = saved;
            if (!rejects) { std::fprintf(stderr, "pad: invalid dtype accepted\n"); return 1; }
            std::array<float, 36> values{};
            for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index) - 18);
            for (auto * item : { &actual, &reference }) {
                ggml_backend_tensor_set(item->input, values.data(), 0, sizeof(values));
            }
            if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "pad: graph execution failed (circular=%d strided=%d)\n", circular, strided);
                return 1;
            }
            std::vector<float> result(ggml_nelements(actual.output)), expected(result.size());
            ggml_backend_tensor_get(actual.output, result.data(), 0, result.size() * sizeof(float));
            ggml_backend_tensor_get(reference.output, expected.data(), 0, expected.size() * sizeof(float));
            if (result != expected) {
                std::fprintf(stderr, "pad: CPU comparison failed (circular=%d strided=%d)\n", circular, strided);
                for (size_t index = 0; index < result.size(); ++index) {
                    if (result[index] != expected[index]) {
                        std::fprintf(stderr, "pad: first mismatch index=%zu actual=%g expected=%g\n", index, result[index], expected[index]);
                        break;
                    }
                }
                return 1;
            }
        }
    }
    std::puts("pad: CPU comparison, strided input and unsupported dtype passed");
    return 0;
}
