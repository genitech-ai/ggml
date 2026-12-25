#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_case(ggml_backend_t device, ggml_backend_t cpu, bool split, bool swapped, bool view) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const int64_t width = split ? 8 : 16;
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, view ? 2 * width : width, 4);
    auto * input = view ? ggml_view_2d(ctx.get(), storage, width, 4, storage->nb[1], 0) : storage;
    ggml_tensor * other = nullptr;
    ggml_tensor * other_storage = nullptr;
    if (split) {
        other_storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, view ? 2 * width : width, 4);
        other = view ? ggml_view_2d(ctx.get(), other_storage, width, 4, other_storage->nb[1], 0) : other_storage;
    }
    auto * output = split ? ggml_glu_split(ctx.get(), input, other, GGML_GLU_OP_GEGLU) :
                            ggml_glu(ctx.get(), input, GGML_GLU_OP_GEGLU, swapped);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(storage));
    for (size_t index = 0; index < values.size(); ++index) values[index] = std::sin(float(index) * 0.31f) * 3.0f;
    ggml_backend_tensor_set(storage, values.data(), 0, values.size() * sizeof(float));
    if (other_storage) {
        for (size_t index = 0; index < values.size(); ++index) values[index] = std::cos(float(index) * 0.17f) * 2.0f;
        ggml_backend_tensor_set(other_storage, values.data(), 0, values.size() * sizeof(float));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double squared_error = 0;
    double squared_reference = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const double difference = double(actual[index]) - expected[index];
        if (std::abs(difference) > 0.00012 + 0.00012 * std::abs(expected[index])) {
            std::fprintf(stderr, "GEGLU element %zu: CPU=%g device=%g error=%g limit=%g\n", index,
                expected[index], actual[index], std::abs(difference), 0.00012 + 0.00012 * std::abs(expected[index]));
            return false;
        }
        squared_error += difference * difference;
        squared_reference += double(expected[index]) * expected[index];
    }
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    std::printf("GEGLU split=%d swapped=%d view=%d CPU NMSE=%g limit=1e-7\n", split, swapped, view, nmse);
    return std::isfinite(nmse) && nmse <= 1e-7;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * invalid_input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 16, 4);
    auto * invalid = ggml_glu(ctx.get(), invalid_input, GGML_GLU_OP_GEGLU, false);
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    for (bool view : {false, true}) {
        if (!check_case(device.get(), cpu.get(), false, false, view) ||
            !check_case(device.get(), cpu.get(), false, true, view) ||
            !check_case(device.get(), cpu.get(), true, false, view)) return 1;
    }
    return 0;
}
