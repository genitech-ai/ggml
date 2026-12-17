#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, ggml_tri_type type, std::vector<float> & output, bool check_support) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 5, 5, 2, 2);
    ggml_tensor * result = ggml_tri(ctx, input, type);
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
    std::vector<float> values(ggml_nelements(input));
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(int(index % 23) - 11);
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(values.size());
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
    bool ok = true;
    for (int type = GGML_TRI_TYPE_UPPER_DIAG; type <= GGML_TRI_TYPE_LOWER; ++type) {
        std::vector<float> actual, expected;
        ok = run(device, (ggml_tri_type) type, actual, true) && run(cpu, (ggml_tri_type) type, expected, false) && actual == expected && ok;
    }
    std::printf("AllSpark TRI CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
