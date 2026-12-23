#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool test_glu(ggml_backend_t device, ggml_backend_t cpu, bool split, float limit) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, split ? 4 : 8, 3);
    auto * up = split ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3) : nullptr;
    auto * output = ggml_swiglu_oai(ctx.get(), gate, up, 1.702f, limit);
    auto * invalid_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * invalid = ggml_swiglu_oai(ctx.get(), invalid_input, nullptr, 1.702f, limit);
    if (!ggml_backend_supports_op(device, output) || ggml_backend_supports_op(device, invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> gate_values(ggml_nelements(gate));
    std::vector<float> up_values(12);
    for (size_t index = 0; index < gate_values.size(); ++index) gate_values[index] = float(int(index % 9) - 4);
    for (size_t index = 0; index < up_values.size(); ++index) up_values[index] = float(int(index % 7) - 3);
    ggml_backend_tensor_set(gate, gate_values.data(), 0, gate_values.size() * sizeof(float));
    if (up) ggml_backend_tensor_set(up, up_values.data(), 0, up_values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) return false;
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        reference += double(expected[index]) * expected[index];
    }
    const double nmse = reference == 0 ? (error == 0 ? 0 : INFINITY) : error / reference;
    std::printf("SWIGLU_oai split=%d limit=%g NMSE=%g\n", int(split), limit, nmse);
    return nmse <= 1e-7;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    for (bool split : {false, true}) {
        for (float limit : {0.0f, 1.0f, 7.0f}) {
            if (!test_glu(device.get(), cpu.get(), split, limit)) return 1;
        }
    }
    return 0;
}
