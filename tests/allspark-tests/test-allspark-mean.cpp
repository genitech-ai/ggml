#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

static bool run(ggml_backend_t device, ggml_backend_t cpu, int width, bool cancellation = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, 3);
    auto * output = ggml_mean(ctx.get(), input);
    if (!ggml_backend_supports_op(device, output)) return false;
    output->type = GGML_TYPE_I8;
    const bool rejected = !ggml_backend_supports_op(device, output);
    output->type = GGML_TYPE_F32;
    if (!rejected) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index + 1);
    if (cancellation) {
        for (size_t index = 0; index < values.size(); index += 3) {
            values[index] = 1e8f;
            values[index + 1] = 1.f;
            values[index + 2] = -1e8f;
        }
    }
    if (!values.empty()) ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    const auto comparison = allspark_compare(actual, expected);
    std::printf("MEAN width=%d CPU NMSE=%g limit=1e-7\n", width, comparison.error);
    return comparison.passed(1e-7);
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    return device && cpu && run(device.get(), cpu.get(), 4) && run(device.get(), cpu.get(), 0) &&
        run(device.get(), cpu.get(), 3, true) ? 0 : 1;
}
