#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool test_variant(ggml_backend_t device, ggml_backend_t cpu, bool split) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, split ? 4 : 8, 3);
    auto * up = split ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3) : nullptr;
    auto * output = split ? ggml_swiglu_split(ctx.get(), gate, up) : ggml_swiglu_swapped(ctx.get(), gate);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(gate));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index % 9) - 4);
    ggml_backend_tensor_set(gate, values.data(), 0, values.size() * sizeof(float));
    if (up) ggml_backend_tensor_set(up, values.data(), 0, ggml_nbytes(up));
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
    return reference == 0 ? error == 0 : error / reference <= 1e-7;
}

static bool test_packed_layout(ggml_backend_t device, ggml_backend_t cpu, bool padded, bool overlap, bool irregular = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * storage = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, padded ? 24 : 8, 3, irregular ? 4 : 2, 2);
    auto * input = padded ? ggml_view_4d(ctx.get(), storage, 8, 3, 2, 2,
                                         storage->nb[1], storage->nb[2], storage->nb[2] * 2, 0) : storage;
    auto * output = ggml_swiglu(ctx.get(), input);
    if (irregular) {
        input->nb[2] *= 2;
        input->nb[3] = storage->nb[3];
    }
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(storage));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index % 11) - 5);
    ggml_backend_tensor_set(storage, values.data(), 0, values.size() * sizeof(float));
    std::vector<float> expected(ggml_nelements(output));
    if (irregular) {
        ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * cpu_input = ggml_new_tensor_4d(cpu_ctx.get(), GGML_TYPE_F32, 8, 3, 2, 2);
        auto * cpu_output = ggml_swiglu(cpu_ctx.get(), cpu_input);
        auto * cpu_graph = ggml_new_graph(cpu_ctx.get());
        ggml_build_forward_expand(cpu_graph, cpu_output);
        ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));
        if (!cpu_buffer) return false;
        std::vector<float> packed(ggml_nelements(cpu_input));
        size_t index = 0;
        for (int axis3 = 0; axis3 < 2; ++axis3) {
            for (int axis2 = 0; axis2 < 2; ++axis2) {
                for (int axis1 = 0; axis1 < 3; ++axis1) {
                    for (int axis0 = 0; axis0 < 8; ++axis0) {
                        const size_t offset = axis0 * input->nb[0] + axis1 * input->nb[1] +
                                              axis2 * input->nb[2] + axis3 * input->nb[3];
                        packed[index++] = values[offset / sizeof(float)];
                    }
                }
            }
        }
        ggml_backend_tensor_set(cpu_input, packed.data(), 0, packed.size() * sizeof(float));
        if (ggml_backend_graph_compute(cpu, cpu_graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_tensor_get(cpu_output, expected.data(), 0, expected.size() * sizeof(float));
    } else {
        auto copy = ggml_backend_graph_copy(cpu, graph);
        if (!copy.buffer) return false;
        const bool ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
        if (ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
        ggml_backend_graph_copy_free(copy);
        if (!ok) return false;
    }
    if (overlap) output->data = input->data;
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index])) return false;
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        reference += double(expected[index]) * expected[index];
    }
    return reference == 0 ? error == 0 : error / reference <= 1e-7;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * output = ggml_swiglu(ctx.get(), input);
    auto * swapped = ggml_swiglu_swapped(ctx.get(), input);
    auto * gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    auto * up = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    auto * split = ggml_swiglu_split(ctx.get(), gate, up);
    auto * invalid_input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 3);
    auto * invalid = ggml_swiglu(ctx.get(), invalid_input);
    if (!ggml_backend_supports_op(device.get(), output) || !ggml_backend_supports_op(device.get(), swapped) ||
        !ggml_backend_supports_op(device.get(), split) || ggml_backend_supports_op(device.get(), invalid)) return 1;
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
    float max_reference = 0;
    float max_error = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        if (!std::isfinite(actual[index]) || !std::isfinite(expected[index]) ||
            std::fabs(diff) > 1.2e-4 + 1.2e-4 * std::fabs(expected[index])) return 1;
        max_reference = std::fmax(max_reference, std::fabs(expected[index]));
        max_error = std::fmax(max_error, std::fabs(float(diff)));
        squared_error += diff * diff;
        squared_reference += double(expected[index]) * expected[index];
    }
    const float ulp = std::nextafter(max_reference, INFINITY) - max_reference;
    if (max_error > std::fmax(1e-2f, 32 * ulp)) return 1;
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    std::printf("SWIGLU: CPU NMSE=%g limit=1e-7\n", nmse);
    if (!std::isfinite(nmse) || nmse > 1e-7) return 1;
    return test_variant(device.get(), cpu.get(), false) && test_variant(device.get(), cpu.get(), true) &&
           test_packed_layout(device.get(), cpu.get(), false, false) &&
           test_packed_layout(device.get(), cpu.get(), true, false) &&
           test_packed_layout(device.get(), cpu.get(), false, true) &&
           test_packed_layout(device.get(), cpu.get(), true, true) &&
           test_packed_layout(device.get(), cpu.get(), true, false, true) &&
           test_packed_layout(device.get(), cpu.get(), true, true, true) ? 0 : 1;
}
