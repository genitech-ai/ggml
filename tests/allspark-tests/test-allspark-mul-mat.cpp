#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 3, 2, 1);
    auto * right = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 4, 4, 1);
    auto * output = ggml_mul_mat(ctx.get(), left, right);
    if (!ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    std::vector<float> left_values(ggml_nelements(left)), right_values(ggml_nelements(right));
    for (size_t index = 0; index < left_values.size(); ++index) left_values[index] = float(int(index % 13) - 6) / 7;
    for (size_t index = 0; index < right_values.size(); ++index) right_values[index] = float(int(index % 11) - 5) / 6;
    ggml_backend_tensor_set(left, left_values.data(), 0, left_values.size() * sizeof(float));
    ggml_backend_tensor_set(right, right_values.data(), 0, right_values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output)), actual(expected.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        reference += double(expected[index]) * expected[index];
    }
    const double nmse = reference == 0 ? (error == 0 ? 0 : INFINITY) : error / reference;
    std::printf("MUL_MAT: CPU NMSE=%g limit=5e-4\n", nmse);
    return !std::isfinite(nmse) || nmse > 5e-4 ? 1 : 0;
}
