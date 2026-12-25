#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool check_fill(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, float value, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * input = ggml_new_tensor_2d(ctx.get(), type, 17, 3);
    auto * output = inplace ? ggml_fill_inplace(ctx.get(), input, value) : ggml_fill(ctx.get(), input, value);
    if (!ggml_backend_supports_op(device, output)) return false;
    output->type = GGML_TYPE_I32;
    const bool rejects = !ggml_backend_supports_op(device, output);
    output->type = type;
    if (!rejects) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<unsigned char> initial(ggml_nbytes(input), 0);
    ggml_backend_tensor_set(input, initial.data(), 0, initial.size());
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<unsigned char> expected(ggml_nbytes(output));
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size());
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<unsigned char> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    std::vector<float> actual_f32(ggml_nelements(output)), expected_f32(actual_f32.size());
    if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(actual.data()), actual_f32.data(), actual_f32.size());
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(expected.data()), expected_f32.data(), expected_f32.size());
    } else {
        std::memcpy(actual_f32.data(), actual.data(), actual.size());
        std::memcpy(expected_f32.data(), expected.data(), expected.size());
    }
    double error = 0, scale = 0;
    for (size_t index = 0; index < actual_f32.size(); ++index) {
        const double diff = double(actual_f32[index]) - double(expected_f32[index]);
        error += diff * diff;
        scale += double(expected_f32[index]) * double(expected_f32[index]);
    }
    return std::isfinite(error) && (scale == 0 ? error == 0 : error / scale <= 1e-7);
}

/**
 * @brief Checks empty in-place and out-of-place FILL nodes.
 * @param device AllSpark backend.
 * @return True if only shape-compatible empty outputs are accepted.
 */
static bool check_empty_fill(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        auto * src = ggml_new_tensor_2d(ctx.get(), type, 8, 0);
        auto * out = ggml_fill(ctx.get(), src, 1.0f);
        if (!ggml_backend_supports_op(device, out) ||
            !ggml_backend_supports_op(device, ggml_fill_inplace(ctx.get(), src, 1.0f))) return false;
        out->ne[1] = 1;
        if (ggml_backend_supports_op(device, out)) return false;
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu || !check_empty_fill(device.get())) return 1;
    const bool f32 = check_fill(device.get(), cpu.get(), GGML_TYPE_F32, 1.125f, false) &&
                     check_fill(device.get(), cpu.get(), GGML_TYPE_F32, 1.125f, true);
    const bool f16 = check_fill(device.get(), cpu.get(), GGML_TYPE_F16, 1.2345f, false) &&
                     check_fill(device.get(), cpu.get(), GGML_TYPE_F16, 1.2345f, true);
    std::printf("FILL F32: %s, F16: %s\n", f32 ? "PASS" : "FAIL", f16 ? "PASS" : "FAIL");
    return f32 && f16 ? 0 : 1;
}
