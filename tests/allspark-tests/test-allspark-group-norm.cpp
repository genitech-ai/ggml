#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, bool inplace, bool strided, int scenario,
                std::vector<float> & output, bool check_support) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, strided ? 6 : 4, 3, 5, 2);
    ggml_tensor * input = strided ? ggml_view_4d(ctx, storage, 4, 3, 5, 2,
        storage->nb[1], storage->nb[2], storage->nb[3], sizeof(float)) : storage;
    const float epsilon = scenario == 1 ? 0.f : 1e-5f;
    ggml_tensor * result = inplace ? ggml_group_norm_inplace(ctx, input, 2, epsilon) : ggml_group_norm(ctx, input, 2, epsilon);
    if (check_support) {
        if (!ggml_backend_supports_op(backend, result)) { ggml_free(ctx); return false; }
        result->op_params[0] = 0;
        const bool rejected = !ggml_backend_supports_op(backend, result);
        result->op_params[0] = 2;
        if (!rejected) { ggml_free(ctx); return false; }
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    std::vector<float> values(ggml_nelements(storage));
    for (size_t index = 0; index < values.size(); ++index) values[index] = scenario == 1 ? 2.f : float(int(index % 23) - 11) / 3;
    if (scenario == 2) values[strided ? 1 : 0] = INFINITY;
    ggml_backend_tensor_set(storage, values.data(), 0, values.size() * sizeof(float));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(ggml_nelements(input));
    if (ok && inplace && strided) {
        ggml_backend_tensor_get(storage, values.data(), 0, values.size() * sizeof(float));
        for (int batch = 0; batch < 2; ++batch) for (int channel = 0; channel < 5; ++channel) {
            for (int row = 0; row < 3; ++row) for (int column = 0; column < 4; ++column) {
                output[column + 4 * (row + 3 * (channel + 5 * batch))] = values[1 + column + 6 * (row + 3 * (channel + 5 * batch))];
            }
        }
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
    bool ok = true;
    for (bool inplace : { false, true }) for (bool strided : { false, true }) for (int scenario = 0; scenario < 3; ++scenario) {
        std::vector<float> actual, expected;
        bool passed = run(device, inplace, strided, scenario, actual, true) && run(cpu, inplace, strided, scenario, expected, false) && actual.size() == expected.size();
        if (passed) for (size_t index = 0; index < actual.size(); ++index) {
            passed = passed && (std::isnan(expected[index]) ? std::isnan(actual[index]) :
                std::isfinite(actual[index]) && std::fabs(actual[index] - expected[index]) <= 1e-5f + 1e-5f * std::fabs(expected[index]));
        }
        ok = passed && ok;
    }
    std::printf("AllSpark GROUP_NORM CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
