#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cstdint>
#include <cstdio>

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * input;
    ggml_tensor * output;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        output = ggml_dup(ctx.get(), ggml_transpose(ctx.get(), input));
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
    const ggml_type saved = actual.output->src[0]->type;
    actual.output->src[0]->type = GGML_TYPE_Q8_0;
    const bool rejects = !ggml_backend_dev_supports_op(device, actual.output);
    actual.output->src[0]->type = saved;
    if (!rejects) return 1;
    const std::array<uint32_t, 8> values = { 0x3f800000, 0x80000000, 0x7fc12345, 0xff800000,
                                             0x00000001, 0x00000000, 0x7f800000, 0xbf800000 };
    for (auto * item : { &actual, &reference }) ggml_backend_tensor_set(item->input, values.data(), 0, sizeof(values));
    if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) return 1;
    std::array<uint32_t, 8> result{}, expected{};
    ggml_backend_tensor_get(actual.output, result.data(), 0, sizeof(result));
    ggml_backend_tensor_get(reference.output, expected.data(), 0, sizeof(expected));
    if (result != expected) return 1;
    std::puts("dup: CPU comparison and unsupported dtype passed");
    return 0;
}
