#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

static bool test_upscale(ggml_backend_t device, ggml_backend_t cpu, uint32_t mode) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 3, 2, 1);
    auto * output = ggml_interpolate(ctx.get(), input, 7, 5, 3, 2, mode);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 7.0f - 1.0f;
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    if ((mode & 0xff) == GGML_SCALE_MODE_NEAREST) return actual == expected;
    const auto comparison = allspark_compare(expected, actual);
    std::printf("UPSCALE mode=%u: CPU NMSE=%g limit=1e-7\n", mode, comparison.error);
    return comparison.passed(1e-7);
}

static bool test_aligned_antialias(ggml_backend_t device, ggml_backend_t cpu, int64_t size) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 4, 1, 1);
    auto * output = ggml_interpolate(ctx.get(), input, size, size, 1, 1,
        GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS | GGML_SCALE_FLAG_ANTIALIAS);
    if (!ggml_backend_supports_op(device, output)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(16);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index + 1);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(size * size), actual(size * size);
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(reference);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    return allspark_compare(expected, actual).passed(1e-7);
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    auto * invalid = ggml_interpolate(ctx.get(), input, 7, 5, 1, 1, GGML_SCALE_MODE_NEAREST);
    invalid->op_params[0] |= GGML_SCALE_FLAG_ANTIALIAS;
    if (ggml_backend_supports_op(device.get(), invalid)) return 1;
    for (int64_t size : { 2, 5 }) if (!test_aligned_antialias(device.get(), cpu.get(), size)) return 1;
    for (uint32_t mode : {uint32_t(GGML_SCALE_MODE_NEAREST),
                          uint32_t(GGML_SCALE_MODE_NEAREST | GGML_SCALE_FLAG_ALIGN_CORNERS),
                          uint32_t(GGML_SCALE_MODE_BILINEAR),
                          uint32_t(GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS),
                          uint32_t(GGML_SCALE_MODE_BICUBIC)}) {
        if (!test_upscale(device.get(), cpu.get(), mode)) return 1;
    }
    return 0;
}
