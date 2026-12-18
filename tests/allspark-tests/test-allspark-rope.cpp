#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

struct rope_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * input;
    ggml_tensor * positions;
    ggml_tensor * factors;
    ggml_tensor * output;
    ggml_cgraph * graph;

    rope_graph(ggml_backend_t backend, int mode, int offset) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        GGML_ASSERT(ctx);
        input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 12, 3, 4, 2);
        const bool multi = mode == GGML_ROPE_TYPE_IMROPE;
        positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, multi ? 16 : 4);
        factors = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
        if (multi) {
            int sections[4] = { 2, 1, 1, 0 };
            output = ggml_rope_multi(ctx.get(), input, positions, factors, 8, sections, mode,
                                     512, 10000.0f, 0.75f, 0.5f, 1.1f, 32.0f, 1.0f);
        } else {
            output = ggml_rope_ext(ctx.get(), input, positions, factors, 8, mode,
                                   512, 10000.0f, 0.75f, 0.5f, 1.1f, 32.0f, 1.0f);
        }
        if (offset) {
            ggml_rope_set_offset(output, offset);
        }
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

static bool test_rope(ggml_backend_t backend, ggml_backend_t cpu, ggml_backend_dev_t device, int mode, int offset) {
    rope_graph actual(backend, mode, offset);
    rope_graph reference(cpu, mode, offset);
    if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) {
        fprintf(stderr, "ROPE mode=%d offset=%d not supported or allocation failed\n", mode, offset);
        return false;
    }
    std::vector<float> input(ggml_nelements(actual.input));
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = (int(index % 41) - 20) / 7.0f;
    }
    const std::array<int32_t, 16> positions = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const std::array<float, 4> factors = { 0.9f, 1.0f, 1.05f, 1.1f };
    for (rope_graph * item : { &actual, &reference }) {
        ggml_backend_tensor_set(item->input, input.data(), 0, input.size() * sizeof(float));
        ggml_backend_tensor_set(item->positions, positions.data(), 0, ggml_nbytes(item->positions));
        ggml_backend_tensor_set(item->factors, factors.data(), 0, sizeof(factors));
    }
    if (ggml_backend_graph_compute(cpu, reference.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(backend, actual.graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> result(input.size()), expected(input.size());
    ggml_backend_tensor_get(actual.output, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_tensor_get(reference.output, expected.data(), 0, expected.size() * sizeof(float));
    for (size_t index = 0; index < result.size(); ++index) {
        if (!std::isfinite(result[index]) || std::abs(result[index] - expected[index]) > 1e-5f + 1e-5f * std::abs(expected[index])) {
            fprintf(stderr, "ROPE mode=%d offset=%d differs from CPU at %zu\n", mode, offset, index);
            return false;
        }
    }
    return true;
}

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu) return 1;
    bool passed = true;
    rope_graph invalid(backend.get(), GGML_ROPE_TYPE_NORMAL, 0);
    invalid.input->type = GGML_TYPE_I32;
    if (ggml_backend_dev_supports_op(device, invalid.output)) {
        fprintf(stderr, "ROPE accepted an unsupported input type\n");
        passed = false;
    }
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX, GGML_ROPE_TYPE_IMROPE }) {
        for (int offset : { 0, 2 }) {
            passed = test_rope(backend.get(), cpu.get(), device, mode, offset) && passed;
        }
    }
    return passed ? 0 : 1;
}
