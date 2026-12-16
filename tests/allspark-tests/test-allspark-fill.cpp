#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

static bool run(ggml_backend_t backend, ggml_backend_t device, std::vector<int32_t> & output) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * src;
    ggml_tensor * dst;
    src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2); dst = ggml_fill(ctx, src, 3.125f);
    auto * unsupported = ggml_fill_inplace(ctx, src, 2.0f); bool rejected = !ggml_backend_supports_op(device, unsupported);
    if (!rejected || !ggml_backend_supports_op(device, dst)) { ggml_free(ctx); return false; }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    if (src) {
        const float values[] = { 1, 7, 3, 2, 8, 5, 6, 4, 8, 4, 2, 5, 7, 1, 3, 6 };
        ggml_backend_tensor_set(src, values, 0, sizeof(values));
    }
    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(ggml_nbytes(dst) / sizeof(int32_t));
    if (ok) ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_t device = ggml_backend_init_by_name("allspark:0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) return 1;
    std::vector<int32_t> actual, reference;
    bool ok = run(device, device, actual) && run(cpu, device, reference);
    if (ok) {
        double squared_error = 0.0, squared_reference = 0.0;
        for (size_t index = 0; index < actual.size(); ++index) {
            float value, expected;
            std::memcpy(&value, &actual[index], sizeof(value));
            std::memcpy(&expected, &reference[index], sizeof(expected));
            squared_error += double(value - expected) * (value - expected);
            squared_reference += double(expected) * expected;
        }
        ok = squared_reference == 0.0 ? squared_error == 0.0 : squared_error / squared_reference <= 1e-7;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    std::printf("fill CPU comparison and unsupported path: %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
