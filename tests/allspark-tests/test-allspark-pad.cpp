#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

static bool test_pad(ggml_backend_t device, ggml_backend_t cpu, bool empty, int crop = 0) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, empty ? 0 : 4, 3);
    auto * output = crop ? ggml_pad_ext_circular(ctx.get(), input, -1, crop == 1 ? 2 : 0, 0, 0, 0, 0, 0, 0) :
        ggml_pad(ctx.get(), input, 2, 1, 0, 0);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const std::vector<float> values = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    if (!empty) ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    const auto comparison = allspark_compare(expected, actual);
    std::printf("PAD empty=%d: CPU NMSE=%g limit=1e-7\n", empty, comparison.error);
    return comparison.passed(1e-7);
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * invalid = ggml_pad(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4), 1, 0, 0, 0);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    return test_pad(device.get(), cpu.get(), false) && test_pad(device.get(), cpu.get(), true) &&
        test_pad(device.get(), cpu.get(), false, 1) && test_pad(device.get(), cpu.get(), false, 2) ? 0 : 1;
}
