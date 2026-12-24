#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <limits>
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

static bool check_bf16_updates(ggml_backend_t device, ggml_backend_t cpu, ggml_type target_type, ggml_type index_type) {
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
    const int32_t rows32[] = { 3, 1 };
    const int64_t rows64[] = { 3, 1 };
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

// The second index plane has a non-adjacent duplicate. Both planes repeat across batches.
template <typename T>
static bool check_index_guards(ggml_backend_t device, ggml_type update_type, ggml_type target_type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const ggml_type index_type = sizeof(T) == 4 ? GGML_TYPE_I32 : GGML_TYPE_I64;
    constexpr int width = 4, height = 5, count = 3, batches = 4;
    auto * target = ggml_new_tensor_3d(ctx.get(), target_type, width, height, batches);
    auto * update = ggml_new_tensor_3d(ctx.get(), update_type, width, count, batches);
    auto * backing = ggml_new_tensor_2d(ctx.get(), index_type, 2, count);
    auto * indices = ggml_transpose(ctx.get(), backing);
    auto * result = ggml_set_rows(ctx.get(), target, update, indices);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;

    std::vector<float> values(ggml_nelements(update));
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(i + 1);
    const auto encode = [](ggml_type type, const std::vector<float> & data) {
        std::vector<uint8_t> bytes(data.size() * ggml_type_size(type));
        if (type == GGML_TYPE_F32) {
            std::memcpy(bytes.data(), data.data(), bytes.size());
        } else {
            ggml_get_type_traits(type)->from_float_ref(data.data(), bytes.data(), data.size());
        }
        return bytes;
    };
    const auto input = encode(update_type, values);
    ggml_backend_tensor_set(update, input.data(), 0, input.size());
    std::vector<float> expected(ggml_nelements(target), -1.0f);
    const auto original = encode(target_type, expected);
    std::vector<uint8_t> actual(original.size());
    ggml_backend_tensor_set(target, original.data(), 0, original.size());
    T rows[] = { 0, 3, 1, 2, 4, 3 };
    // A bad final index must leave even the first valid batch untouched.
    for (T invalid : { T(-1), T(height), std::numeric_limits<T>::max() }) {
        rows[5] = invalid;
        ggml_backend_tensor_set(backing, rows, 0, sizeof(rows));
        if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_FAILED) return false;
        ggml_backend_tensor_get(target, actual.data(), 0, actual.size());
        if (actual != original) return false;
    }
    rows[5] = 3;
    ggml_backend_tensor_set(backing, rows, 0, sizeof(rows));
    for (int b = 0; b < batches; ++b) {
        for (int i = 0; i < count; ++i) {
            const int row = rows[2 * i + b % 2];
            std::memcpy(&expected[(b * height + row) * width], &values[(b * count + i) * width], width * sizeof(float));
        }
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    return actual == encode(target_type, expected);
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
        ok = check_index_guards<int32_t>(device.get(), GGML_TYPE_BF16, target) && ok;
        ok = check_index_guards<int64_t>(device.get(), GGML_TYPE_BF16, target) && ok;
    }
    ok = check_index_guards<int32_t>(device.get(), GGML_TYPE_F32, GGML_TYPE_F32) && ok;
    ok = check_index_guards<int64_t>(device.get(), GGML_TYPE_F16, GGML_TYPE_F16) && ok;
    std::printf("SET_ROWS updates, duplicate indices and bounds: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
