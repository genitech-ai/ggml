#include "test-allspark-elementwise.h"

static bool check_add_id(const test_backends & backends, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a_root = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, strided ? 11 : 8, 3, 2);
    auto * a = strided ? ggml_view_3d(ctx.get(), a_root, 8, 3, 2, a_root->nb[1], a_root->nb[2], 0) : a_root;
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    auto * ids_root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, strided ? 4 : 3, 2);
    auto * ids = strided ? ggml_view_2d(ctx.get(), ids_root, 3, 2, ids_root->nb[1], 0) : ids_root;
    auto * dst = ggml_add_id(ctx.get(), a, b, ids);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(a_root, {-1.f, 0.25f, 2.f, 0.5f});
    set_values(b, {0.25f, -0.5f, 1.0f});
    const std::vector<int32_t> indices = strided ? std::vector<int32_t>{-1, 2, 2, 0, 3, -1, 1, 0}
                                                  : std::vector<int32_t>{-1, 2, 2, 3, -1, 1};
    ggml_backend_tensor_set(ids_root, indices.data(), 0, indices.size() * sizeof(int32_t));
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
    return backends.device && backends.cpu && check_add_id(backends, false) && check_add_id(backends, true) ? 0 : 1;
}
