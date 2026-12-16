#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <vector>

static bool run(ggml_backend_t backend, ggml_backend_t device, std::vector<int32_t> & output,
                ggml_sort_order order, bool view) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * src;
    ggml_tensor * dst;
    src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2);
    dst = view ? ggml_argsort_top_k(ctx, src, 3) : ggml_argsort(ctx, src, order);
    ggml_tensor * sorted = view ? dst->view_src : dst;
    auto saved = sorted->type; sorted->type = GGML_TYPE_F16; bool rejected = !ggml_backend_supports_op(device, sorted); sorted->type = saved;
    if (!rejected || !ggml_backend_supports_op(device, sorted) ||
        (view && (dst->nb[1] != 8 * sizeof(int32_t) || ggml_is_contiguous(dst)))) { ggml_free(ctx); return false; }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    if (src) {
        const float values[] = { 1, 7, 3, 2, 8, 5, 6, 4, 8, 4, 2, 5, 7, 1, 3, 6 };
        ggml_backend_tensor_set(src, values, 0, sizeof(values));
    }
    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    output.resize(view ? 6 : 16);
    if (ok && view) {
        for (size_t row = 0; row < 2; ++row) ggml_backend_tensor_get(dst, output.data() + row * 3, row * dst->nb[1], 3 * sizeof(int32_t));
    } else if (ok) {
        ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
    }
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
    for (int mode = 0; mode < 3 && ok; ++mode) {
        const bool view = mode == 2;
        const ggml_sort_order order = mode == 0 ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC;
        ok = run(device, device, actual, order, view) && run(cpu, device, reference, order, view) && actual == reference;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    std::printf("argsort CPU comparison and unsupported path: %s\n", ok ? "passed" : "failed");
    return ok ? 0 : 1;
}
