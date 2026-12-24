#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, std::vector<float> & output, bool check_support, bool inplace, bool transpose) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    ggml_tensor * operand = transpose ? ggml_transpose(ctx, input) : input;
    ggml_tensor * result = inplace ? ggml_sqrt_inplace(ctx, operand) : ggml_sqrt(ctx, operand);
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
    if (ok) ggml_backend_tensor_get(inplace ? input : result, output.data(), 0, output.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t device = ggml_backend_init_by_name("allspark:0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) return 1;
    bool ok = true;
    for (const bool inplace : { false, true }) for (const bool transpose : { false, true }) {
        if (transpose && !inplace) continue;
        std::vector<float> actual, expected;
        bool match = run(device, actual, true, inplace, transpose) && run(cpu, expected, false, inplace, false) && actual.size() == expected.size();
        double error = 0, norm = 0;
        if (match) for (size_t index = 0; index < actual.size(); ++index) {
            const double delta = actual[index] - expected[index];
            error += delta * delta;
            norm += double(expected[index]) * expected[index];
        }
        ok = ok && match && norm > 0 && error / norm <= 1e-7;
    }
    std::printf("AllSpark sqrt CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
