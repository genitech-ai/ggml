#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

static bool check_set_rows(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 5);
    auto * update = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    indices->type = GGML_TYPE_F32;
    const bool rejected = !ggml_backend_supports_op(device, result);
    indices->type = GGML_TYPE_I32;
    if (!rejected) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> original(40, 1), values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4;
    const int32_t rows[] = { 3, 1 };
    ggml_backend_tensor_set(target, original.data(), 0, original.size() * sizeof(float));
    ggml_backend_tensor_set(update, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(indices, rows, 0, sizeof(rows));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(40), actual(40);
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    return actual == expected;
}

static bool check_bf16_updates(ggml_backend_t device, ggml_backend_t cpu, ggml_type target_type, ggml_type index_type, bool duplicate = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * target = ggml_new_tensor_2d(ctx.get(), target_type, 8, 5);
    auto * update = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 8, 2);
    auto * indices = ggml_new_tensor_1d(ctx.get(), index_type, 2);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> initial(40, 1.0f), values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 4.0f;
    std::vector<ggml_bf16_t> updates(values.size());
    ggml_fp32_to_bf16_row_ref(values.data(), updates.data(), updates.size());
    std::vector<uint8_t> original(ggml_nbytes(target));
    if (target_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(target, initial.data(), 0, original.size());
    } else {
        ggml_get_type_traits(target_type)->from_float_ref(initial.data(), original.data(), initial.size());
        ggml_backend_tensor_set(target, original.data(), 0, original.size());
    }
    ggml_backend_tensor_set(update, updates.data(), 0, updates.size() * sizeof(ggml_bf16_t));
    const int32_t rows32[] = { 3, duplicate ? 3 : 1 };
    const int64_t rows64[] = { 3, duplicate ? 3 : 1 };
    ggml_backend_tensor_set(indices, index_type == GGML_TYPE_I32 ? (const void *) rows32 : (const void *) rows64, 0, ggml_nbytes(indices));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<uint8_t> expected(original.size()), actual(original.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size());
    ggml_backend_graph_copy_free(reference);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    std::vector<float> expected_values(40), actual_values(40);
    if (target_type == GGML_TYPE_F32) {
        std::memcpy(expected_values.data(), expected.data(), expected.size());
        std::memcpy(actual_values.data(), actual.data(), actual.size());
    } else {
        ggml_get_type_traits(target_type)->to_float(expected.data(), expected_values.data(), expected_values.size());
        ggml_get_type_traits(target_type)->to_float(actual.data(), actual_values.data(), actual_values.size());
    }
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual_values.size(); ++index) {
        const double delta = actual_values[index] - expected_values[index];
        error += delta * delta;
        norm += double(expected_values[index]) * expected_values[index];
    }
    return norm > 0 && error / norm <= 1e-7;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_backend_cpu_set_n_threads(cpu.get(), 1);
    bool ok = check_set_rows(device.get(), cpu.get());
    for (auto target : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (auto index : { GGML_TYPE_I32, GGML_TYPE_I64 }) {
            ok = check_bf16_updates(device.get(), cpu.get(), target, index) && ok;
        }
    }
    ok = check_bf16_updates(device.get(), cpu.get(), GGML_TYPE_BF16, GGML_TYPE_I32, true) && ok;
    std::printf("SET_ROWS F32: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
