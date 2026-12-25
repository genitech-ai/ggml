#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool test_xielu(ggml_backend_t backend, ggml_backend_t cpu, ggml_type type, bool row_gap,
                       float alpha_n = 4.0f, float alpha_p = 20.0f, float beta = 0.5f) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * root = ggml_new_tensor_2d(ctx.get(), type, row_gap ? 64 : 32, 4);
    auto * input = row_gap ? ggml_view_2d(ctx.get(), root, 32, 4, root->nb[1], 0) : root;
    auto * output = ggml_xielu(ctx.get(), input, alpha_n, alpha_p, beta, 1e-7f);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    if (!ggml_backend_supports_op(backend, output)) return false;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(root));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index % 31) - 15) / 16.0f;
    std::vector<unsigned char> encoded(ggml_nbytes(root));
    if (type == GGML_TYPE_F32) {
        std::memcpy(encoded.data(), values.data(), encoded.size());
    } else {
        ggml_get_type_traits(type)->from_float_ref(values.data(), encoded.data(), values.size());
    }
    ggml_backend_tensor_set(root, encoded.data(), 0, encoded.size());
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool success = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS &&
                         ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    std::vector<unsigned char> expected(ggml_nbytes(output)), actual(expected.size());
    if (success) {
        ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    }
    ggml_backend_graph_copy_free(reference);
    if (!success) return false;
    std::vector<float> expected_f(128), actual_f(128);
    if (type == GGML_TYPE_F32) {
        std::memcpy(expected_f.data(), expected.data(), expected.size());
        std::memcpy(actual_f.data(), actual.data(), actual.size());
    } else if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(expected.data()), expected_f.data(), 128);
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(actual.data()), actual_f.data(), 128);
    } else {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(expected.data()), expected_f.data(), 128);
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(actual.data()), actual_f.data(), 128);
    }
    double error = 0.0;
    double scale = 0.0;
    for (size_t index = 0; index < expected_f.size(); ++index) {
        const double delta = double(actual_f[index]) - expected_f[index];
        error += delta * delta;
        scale += double(expected_f[index]) * expected_f[index];
        if (type != GGML_TYPE_BF16) {
            const float tolerance = type == GGML_TYPE_F16 ? 0.001f : 0.00012f;
            if (std::abs(delta) > tolerance * (1.0 + std::abs(expected_f[index]))) return false;
        }
    }
    return scale > 0.0 && error / scale <= 1e-7;
}

int main() {
    auto * dev = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    if (!backend || !cpu) return 1;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool gap : { false, true }) {
            if (!test_xielu(backend.get(), cpu.get(), type, gap)) {
                std::fprintf(stderr, "XIELU %s gap=%d failed\n", ggml_type_name(type), gap);
                return 1;
            }
            std::printf("XIELU %s gap=%d passed\n", ggml_type_name(type), gap);
        }
    }
    if (!test_xielu(backend.get(), cpu.get(), GGML_TYPE_F32, false, -1.0f, 2.0f, -0.25f)) {
        std::fprintf(stderr, "XIELU alternative attributes failed\n");
        return 1;
    }
    std::printf("XIELU alternative attributes passed\n");
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * integer = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 32);
    auto * invalid = ggml_xielu(ctx.get(), integer, 4.0f, 20.0f, 0.5f, 1e-7f);
    if (ggml_backend_supports_op(backend.get(), invalid)) return 1;
    std::printf("XIELU unsupported dtype rejected\n");
    return 0;
}
