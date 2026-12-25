#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static bool run_quantized(ggml_backend_t device, ggml_backend_t cpu, bool inplace, bool overlap = false) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * root = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, 64, 2);
    ggml_tensor * input = ggml_view_2d(ctx, root, 32, 2, root->nb[1], 0);
    ggml_tensor * output = inplace ? ggml_dup_inplace(ctx, input) : ggml_dup(ctx, input);
    if (overlap) {
        output->view_src = root;
        output->view_offs = ggml_row_size(root->type, 32);
    }
    if (!ggml_backend_supports_op(device, output)) { ggml_free(ctx); return false; }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, device);
    if (!buffer) { ggml_free(ctx); return false; }
    std::vector<unsigned char> bytes(ggml_nbytes(root));
    for (size_t index = 0; index < bytes.size(); ++index) bytes[index] = static_cast<unsigned char>(index);
    ggml_backend_tensor_set(root, bytes.data(), 0, bytes.size());
    auto copy = ggml_backend_graph_copy(cpu, graph);
    bool ok = copy.buffer && ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<unsigned char> expected(ggml_nbytes(output)), actual(expected.size());
    if (ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, expected.size());
    if (copy.buffer) ggml_backend_graph_copy_free(copy);
    ok = ok && ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    ok = ok && actual == expected;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool run(ggml_backend_t backend, std::vector<float> & output, bool check_support) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    ggml_tensor * result = ggml_dup(ctx, input);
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
    ok = ok && std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0 &&
        run_quantized(device, cpu, false) && run_quantized(device, cpu, true) &&
        run_quantized(device, cpu, false, true);
    std::printf("AllSpark dup CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
