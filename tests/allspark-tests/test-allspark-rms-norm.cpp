#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, std::vector<float> & output, bool check_support, ggml_type type, bool inplace) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, type, 4, 3);
    ggml_tensor * result = inplace ? ggml_rms_norm_inplace(ctx, input, 1e-6f) : ggml_rms_norm(ctx, input, 1e-6f);
    if (check_support) {
        if (!ggml_backend_supports_op(backend, result)) { ggml_free(ctx); return false; }
        result->type = GGML_TYPE_I8;
        const bool rejected = !ggml_backend_supports_op(backend, result);
        result->type = type;
        if (!rejected) { ggml_free(ctx); return false; }
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    const float values[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f };
    std::vector<ggml_bf16_t> bf16(12);
    if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row_ref(values, bf16.data(), bf16.size());
        ggml_backend_tensor_set(input, bf16.data(), 0, bf16.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(input, values, 0, sizeof(values));
    }
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(ggml_nelements(result));
    if (ok && type == GGML_TYPE_BF16) {
        ggml_backend_tensor_get(result, bf16.data(), 0, bf16.size() * sizeof(ggml_bf16_t));
        ggml_bf16_to_fp32_row(bf16.data(), output.data(), output.size());
    } else if (ok) {
        ggml_backend_tensor_get(result, output.data(), 0, output.size() * sizeof(float));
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
    std::vector<float> actual, expected;
    bool ok = true;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_BF16 }) for (bool inplace : { false, true }) {
        bool passed = run(device, actual, true, type, inplace) && run(cpu, expected, false, type, inplace) && actual.size() == expected.size();
        double error = 0, norm = 0;
        if (passed) for (size_t index = 0; index < actual.size(); ++index) {
            const double delta = actual[index] - expected[index];
            error += delta * delta;
            norm += double(expected[index]) * expected[index];
        }
        passed = passed && norm > 0 && error / norm <= (type == GGML_TYPE_BF16 ? 1e-5 : 1e-7);
        std::printf("AllSpark rms_norm %s inplace=%d CPU comparison: %s\n", ggml_type_name(type), inplace, passed ? "PASS" : "FAIL");
        ok = ok && passed;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
