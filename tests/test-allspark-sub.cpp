#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstdio>
#include <cstdlib>

static bool run(ggml_backend_t backend, float * result, bool strided, bool inplace) {
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor * left = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2);
    ggml_tensor * right_root = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, strided ? 2 : 8, strided ? 8 : 1);
    ggml_tensor * right = strided ? ggml_transpose(ctx, right_root) : right_root;
    ggml_tensor * output = inplace ? ggml_sub_inplace(ctx, left, right) : ggml_sub(ctx, left, right);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    float values[16], factors[16];
    for (int index = 0; index < 16; ++index) values[index] = float(index - 7);
    for (int index = 0; index < 16; ++index) factors[index] = float(index - 3);
    ggml_backend_tensor_set(left, values, 0, sizeof(values));
    ggml_backend_tensor_set(right_root, factors, 0, ggml_nbytes(right_root));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_tensor_get(output, result, 0, 16 * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_dev_t device = ggml_backend_dev_by_name("allspark:0");
    ggml_backend_dev_t cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) return EXIT_FAILURE;
    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
    ggml_tensor * source = ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, 32);
    bool rejected = !ggml_backend_dev_supports_op(device, ggml_sub(ctx, source, source));
    ggml_tensor * dense = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2);
    ggml_tensor * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 8);
    rejected = rejected && ggml_backend_dev_supports_op(device, ggml_sub(ctx, dense, ggml_transpose(ctx, storage)));
    ggml_free(ctx);
    ggml_backend_t backend = ggml_backend_dev_init(device, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_device, nullptr);
    if (!backend || !cpu) return EXIT_FAILURE;
    float actual[16], expected[16];
    bool ok = rejected && run(cpu, expected, false, false) && run(backend, actual, false, false);
    for (int index = 0; ok && index < 16; ++index) ok = actual[index] == expected[index];
    ok = ok && run(cpu, expected, true, true) && run(backend, actual, true, true);
    for (int index = 0; ok && index < 16; ++index) ok = actual[index] == expected[index];
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    std::printf("AllSpark SUB CPU comparison and rejection: %s\n", ok ? "passed" : "failed");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
