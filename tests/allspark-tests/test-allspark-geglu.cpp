#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static std::vector<float> set_input(ggml_tensor * storage, bool multiplier) {
    std::vector<float> values(ggml_nelements(storage));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = multiplier ? std::cos(float(i) * 0.17f) * 2.0f : std::sin(float(i) * 0.31f) * 3.0f;
    }
    if (storage->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(storage, values.data(), 0, ggml_nbytes(storage));
    } else {
        const auto * traits = ggml_get_type_traits(storage->type);
        std::vector<uint8_t> data(ggml_nbytes(storage));
        traits->from_float_ref(values.data(), data.data(), values.size());
        ggml_backend_tensor_set(storage, data.data(), 0, data.size());
        // The reference must use the rounded inputs seen by the device.
        traits->to_float(data.data(), values.data(), values.size());
    }
    return values;
}

static std::vector<float> read_output(const ggml_tensor * output) {
    std::vector<float> values(ggml_nelements(output));
    if (output->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
    } else {
        std::vector<uint8_t> data(ggml_nbytes(output));
        ggml_backend_tensor_get(output, data.data(), 0, data.size());
        ggml_get_type_traits(output->type)->to_float(data.data(), values.data(), values.size());
    }
    return values;
}

static float geglu_reference(double x, double m, ggml_type type) {
    const double arg = std::sqrt(2.0 / std::acos(-1.0)) * x * (1.0 + 0.044715 * x * x);
    const float result = float(0.5 * x * (1.0 + std::tanh(arg)) * m);
    if (type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(result));
    }
    if (type == GGML_TYPE_BF16) {
        return ggml_bf16_to_fp32(ggml_fp32_to_bf16(result));
    }
    return result;
}

enum input_layout { LAYOUT_CONTIGUOUS, LAYOUT_PADDED, LAYOUT_OFFSET_BATCHED };

static bool check_case(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, bool split, bool swapped,
                       input_layout layout) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    constexpr int64_t features = 8;
    const int64_t width = split ? features : 2 * features;
    const int64_t pitch = layout == LAYOUT_CONTIGUOUS ? width : 2 * width;
    const int64_t other_pitch = layout == LAYOUT_OFFSET_BATCHED ? pitch + 4 : pitch;
    const int64_t batches = layout == LAYOUT_OFFSET_BATCHED ? 2 : 1;
    const size_t offset = layout == LAYOUT_OFFSET_BATCHED ? 1 : 0;
    auto make_input = [&](ggml_tensor * storage) {
        return layout == LAYOUT_CONTIGUOUS ? storage :
            ggml_view_3d(ctx.get(), storage, width, 4, batches, storage->nb[1], storage->nb[2],
                         offset * ggml_type_size(type));
    };
    auto * storage = ggml_new_tensor_3d(ctx.get(), type, pitch, 4, batches);
    auto * input = make_input(storage);
    auto * other = split ? ggml_new_tensor_3d(ctx.get(), type, other_pitch, 4, batches) : nullptr;
    auto * output = split ? ggml_geglu_split(ctx.get(), input, make_input(other)) :
                    swapped ? ggml_geglu_swapped(ctx.get(), input) : ggml_geglu(ctx.get(), input);
    if (!ggml_backend_supports_op(device, output) || !ggml_is_contiguous(output) || output->type != type ||
        output->ne[0] != features || output->ne[1] != 4 || output->ne[2] != batches || output->ne[3] != 1) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    const auto a = set_input(storage, false);
    const auto b = split ? set_input(other, true) : std::vector<float>{};
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> cpu_values;
    if (cpu_ok) {
        cpu_values = read_output(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const auto actual = read_output(output);
    const double tolerance = type == GGML_TYPE_F32 ? 0.00012 : type == GGML_TYPE_F16 ? 0.001 : 0.0078;
    const double max_limit = type == GGML_TYPE_F32 ? 0.01 : 0.1;
    size_t matched = 0;
    double max_error = 0;
    int max_cpu_ulp = 0;
    double squared_error = 0;
    double squared_reference = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const size_t row = i / features;
        const size_t col = i % features;
        const size_t base = offset + row * pitch + col;
        const double x = a[base + (swapped ? features : 0)];
        const double m = split ? b[offset + row * other_pitch + col] : a[base + (swapped ? 0 : features)];
        const double expected = geglu_reference(x, m, type);
        const double error = std::abs(actual[i] - expected);
        if (!std::isfinite(error) || !std::isfinite(cpu_values[i])) {
            return false;
        }
        matched += error <= tolerance * (1.0 + std::abs(expected));
        max_error = std::max(max_error, error);

        // The CPU rounds GELU to FP16 before multiplying. Allow one adjacent FP16 value.
        if (type == GGML_TYPE_F16 && actual[i] != cpu_values[i]) {
            const int distance = int(ggml_fp32_to_fp16(actual[i])) - int(ggml_fp32_to_fp16(cpu_values[i]));
            max_cpu_ulp = std::max(max_cpu_ulp, std::abs(distance));
        }
        const double difference = double(actual[i]) - cpu_values[i];
        squared_error += difference * difference;
        squared_reference += double(cpu_values[i]) * cpu_values[i];
    }
    const double nmse = squared_reference == 0 ? (squared_error == 0 ? 0 : INFINITY) : squared_error / squared_reference;
    const bool cpu_match = type == GGML_TYPE_F16 ? max_cpu_ulp <= 1 : nmse <= 1e-7;
    const bool ok = matched * 100 >= 99 * actual.size() && max_error <= max_limit && cpu_match;
    std::printf("GEGLU %s split=%d swapped=%d layout=%d matched=%zu/%zu max_error=%g CPU NMSE=%g F16 ULP=%d %s\n",
                ggml_type_name(type), split, swapped, layout, matched, actual.size(), max_error, nmse,
                max_cpu_ulp, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) {
        return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * invalid_input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 16, 4);
    if (ggml_backend_supports_op(device.get(), ggml_geglu(ctx.get(), invalid_input))) {
        return 1;
    }
    bool ok = true;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (auto layout : { LAYOUT_CONTIGUOUS, LAYOUT_PADDED, LAYOUT_OFFSET_BATCHED }) {
            ok &= check_case(device.get(), cpu.get(), type, false, false, layout);
            ok &= check_case(device.get(), cpu.get(), type, false, true, layout);
            ok &= check_case(device.get(), cpu.get(), type, true, false, layout);
        }
    }
    return ok ? 0 : 1;
}
