#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_ssm_conv(ggml_backend_t device, ggml_backend_t cpu, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 8, 4, strided ? 4 : 2);
    auto * input = strided ? ggml_view_3d(ctx.get(), root, 8, 4, 2, root->nb[1], 2 * root->nb[2], root->nb[2]) : root;
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 4);
    auto * output = ggml_ssm_conv(ctx.get(), input, weights);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> input_data(ggml_nelements(root)), weight_data(ggml_nelements(weights));
    for (size_t index = 0; index < input_data.size(); ++index) input_data[index] = float(int(index % 13) - 6) / 7;
    for (size_t index = 0; index < weight_data.size(); ++index) weight_data[index] = float(int(index % 7) - 3) / 5;
    ggml_backend_tensor_set(root, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(weights, weight_data.data(), 0, weight_data.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, scale = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - double(expected[index]);
        error += diff * diff;
        scale += double(expected[index]) * double(expected[index]);
    }
    return std::isfinite(error) && (scale == 0 ? error == 0 : error / scale <= 1e-7);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool dense = check_ssm_conv(device.get(), cpu.get(), false);
    const bool strided = check_ssm_conv(device.get(), cpu.get(), true);
    std::printf("SSM_CONV dense: %s, strided: %s\n", dense ? "PASS" : "FAIL", strided ? "PASS" : "FAIL");
    return dense && strided ? 0 : 1;
}
