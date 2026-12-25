#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_case(ggml_backend_t device, ggml_backend_t cpu, bool inplace, bool masked, ggml_type mask_type, float scale, float bias, bool allocator_alias) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 3, 2, 2);
    auto * mask = masked ? ggml_new_tensor_4d(ctx.get(), mask_type, 8, 3, 1, 1) : nullptr;
    auto * output = inplace ? ggml_soft_max_ext_inplace(ctx.get(), input, mask, scale, bias) :
                              ggml_soft_max_ext(ctx.get(), input, mask, scale, bias);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = std::sin(float(index) * 0.31f) * 3.0f;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    if (mask) {
        std::vector<float> mask_values(ggml_nelements(mask));
        for (size_t index = 0; index < mask_values.size(); ++index) mask_values[index] = std::cos(float(index) * 0.13f);
        if (mask_type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half_values(mask_values.size());
            for (size_t index = 0; index < half_values.size(); ++index) half_values[index] = ggml_fp32_to_fp16(mask_values[index]);
            ggml_backend_tensor_set(mask, half_values.data(), 0, half_values.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(mask, mask_values.data(), 0, mask_values.size() * sizeof(float));
        }
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (allocator_alias) output->data = input->data;
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double squared_error = 0;
    double squared_reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double difference = double(actual[index]) - expected[index];
        if (std::abs(difference) > 0.00012 + 0.00012 * std::abs(expected[index])) return false;
        squared_error += difference * difference;
        squared_reference += double(expected[index]) * expected[index];
    }
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    std::printf("SOFT_MAX inplace=%d masked=%d type=%d CPU NMSE=%g limit=1e-6\n", inplace, masked, mask_type, nmse);
    return std::isfinite(nmse) && nmse <= 1e-6;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * output = ggml_soft_max(ctx.get(), input);
    auto * invalid = ggml_soft_max_ext(ctx.get(), input, nullptr, INFINITY, 0.0f);
    if (!ggml_backend_supports_op(device.get(), output) || ggml_backend_supports_op(device.get(), invalid)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> input_values = { 1, -2, 3, -4, 5, -6, 7, -8, 2, -1, 4, -3, 6, -5, 8, -7, 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(input, input_values.data(), 0, input_values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double squared_error = 0;
    double squared_reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        squared_error += diff * diff;
        squared_reference += double(expected[index]) * expected[index];
    }
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    std::printf("SOFT_MAX: CPU NMSE=%g limit=1e-6\n", nmse);
    if (!std::isfinite(nmse) || nmse > 1e-6) return 1;
    for (bool inplace : {false, true}) {
        if (!check_case(device.get(), cpu.get(), inplace, false, GGML_TYPE_F32, 1.0f, 0.0f, false) ||
            !check_case(device.get(), cpu.get(), inplace, true, GGML_TYPE_F16, 0.5f, 8.0f, false) ||
            !check_case(device.get(), cpu.get(), inplace, true, GGML_TYPE_F32, 0.5f, 8.0f, false)) return 1;
    }
    if (!check_case(device.get(), cpu.get(), false, false, GGML_TYPE_F32, 1.0f, 0.0f, true) ||
        !check_case(device.get(), cpu.get(), false, true, GGML_TYPE_F16, 0.5f, 8.0f, true)) return 1;
    return 0;
}
