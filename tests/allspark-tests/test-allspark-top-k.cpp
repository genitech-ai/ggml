#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, ggml_backend_t device, std::vector<int32_t> & output, bool row_gap) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * src;
    ggml_tensor * dst;
    ggml_tensor * root = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row_gap ? 10 : 8, 2);
    src = row_gap ? ggml_view_2d(ctx, root, 8, 2, root->nb[1], 0) : root;
    dst = ggml_top_k(ctx, src, 3);
    auto saved = dst->type; dst->type = GGML_TYPE_F16; bool rejected = !ggml_backend_supports_op(device, dst); dst->type = saved;
    if (!rejected || !ggml_backend_supports_op(device, dst)) { ggml_free(ctx); return false; }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    if (src) {
        const float dense[] = { 1, 7, 3, 2, 8, 5, 6, 4, 8, 4, 2, 5, 7, 1, 3, 6 };
        const float padded[] = { 1, 7, 3, 2, 8, 5, 6, 4, 0, 0, 8, 4, 2, 5, 7, 1, 3, 6, 0, 0 };
        ggml_backend_tensor_set(root, row_gap ? padded : dense, 0, row_gap ? sizeof(padded) : sizeof(dense));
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
    bool ok = true;
    for (bool row_gap : { false, true }) {
        ok = run(device, device, actual, row_gap) && run(cpu, device, reference, row_gap);
        if (!ok) break;
        for (size_t row = 0; row < 2; ++row) { std::sort(actual.begin() + row*3, actual.begin() + row*3+3); std::sort(reference.begin() + row*3, reference.begin() + row*3+3); }
        ok = actual == reference;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    std::printf("top-k CPU comparison and unsupported path: %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
