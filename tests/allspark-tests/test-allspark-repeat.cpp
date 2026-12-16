#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>
#include <vector>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 6, 3);
    auto * input = ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float));
    auto * output = ggml_repeat_4d(ctx.get(), input, 8, 6, 1, 1);
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4);
    auto * invalid_out = ggml_repeat_4d(ctx.get(), invalid, 8, 1, 1, 1);
    if (ggml_backend_supports_op(device.get(), invalid_out) || !ggml_backend_supports_op(device.get(), output)) return 1;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    const std::vector<float> values = { 0, 1, 2, 3, 4, 0, 0, 5, 6, 7, 8, 0, 0, 9, 10, 11, 12, 0 };
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    const bool cpu_ok = ggml_backend_graph_compute(cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    const auto comparison = allspark_compare(expected, actual);
    std::printf("REPEAT: CPU NMSE=%g limit=1e-7\n", comparison.error);
    if (!comparison.passed(1e-7)) return 1;
    return 0;
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool run(ggml_backend_t backend, std::vector<float> & output, bool check_support) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    ggml_tensor * result = ggml_repeat(ctx, input, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3));
    if (check_support) {
        if (!ggml_backend_supports_op(backend, result)) { ggml_free(ctx); return false; }
        result->type = GGML_TYPE_I8;
        const bool rejected = !ggml_backend_supports_op(backend, result);
        result->type = GGML_TYPE_F32;
        if (!rejected) { ggml_free(ctx); return false; }
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    const float values[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f };
    ggml_backend_tensor_set(input, values, 0, sizeof(values));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(ggml_nelements(result));
    if (ok) ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t device = ggml_backend_init_by_name("allspark:0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) return 1;
    std::vector<float> actual, expected;
    bool ok = run(device, actual, true) && run(cpu, expected, false) && actual.size() == expected.size();
    double error = 0, norm = 0;
    if (ok) for (size_t index = 0; index < actual.size(); ++index) {
        const double delta = actual[index] - expected[index];
        error += delta * delta;
        norm += double(expected[index]) * expected[index];
    }
    ok = ok && std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
    std::printf("AllSpark repeat CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
