#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, std::vector<float> & output, bool check_support, bool strided, bool inplace) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    ggml_tensor * source = strided ? ggml_view_2d(ctx, input, 4, 2, input->nb[1] * 2, 0) : input;
    ggml_tensor * result = inplace ? ggml_sqrt_inplace(ctx, source) : ggml_sqrt(ctx, source);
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
    if (ok) for (int64_t row = 0; row < result->ne[1]; ++row) {
        ggml_backend_tensor_get(result, output.data() + row * result->ne[0], row * result->nb[1], result->ne[0] * sizeof(float));
    }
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
    for (bool strided : { false, true }) for (bool inplace : { false, true }) {
        std::vector<float> actual, expected;
        bool passed = run(device, actual, true, strided, inplace) && run(cpu, expected, false, strided, inplace) && actual.size() == expected.size();
        double error = 0, norm = 0;
        if (passed) for (size_t index = 0; index < actual.size(); ++index) {
            const double delta = actual[index] - expected[index];
            error += delta * delta;
            norm += double(expected[index]) * expected[index];
        }
        ok = ok && passed && norm > 0 && error / norm <= 1e-7;
    }
    std::printf("AllSpark sqrt CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
