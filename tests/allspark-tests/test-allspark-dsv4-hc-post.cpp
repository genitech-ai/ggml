#include "test-allspark-elementwise.h"

static bool check_post(const test_backends & backends, bool strided, bool mixing) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * root = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, strided ? 11 : 8, 3, 2);
    auto * residual = strided ? ggml_view_3d(ctx.get(), root, 8, 3, 2, root->nb[1], root->nb[2], 0) : root;
    auto * post = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 2);
    auto * comb = mixing ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 3, 3, 2) : nullptr;
    auto * dst = ggml_dsv4_hc_post(ctx.get(), x, residual, post, comb);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(x, {-1.f, 0.25f, 2.f, 0.5f});
    set_values(root, {0.5f, 1.f, -0.5f});
    set_values(post, {0.1f, 0.5f, 1.f});
    if (comb) set_values(comb, {0.1f, 0.25f, 1.f});
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    for (size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index]) || std::abs(actual[index] - expected[index]) > 0.00012f * (1.f + std::abs(expected[index]))) return false;
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (bool strided : {false, true}) for (bool mixing : {false, true}) {
        if (!check_post(backends, strided, mixing)) return 1;
    }
    return 0;
}
