#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = padded_input(ctx.get(), GGML_TYPE_F32, 17, 3);
    auto * dst = ggml_repeat_4d(ctx.get(), input, 34, 6, 1, 1);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return 1;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return 1;
    set_values(input, { -2.f, -1.f, 0.f, 1.f, 2.f });
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return 1;
    bool ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1));
    ggml_backend_graph_copy_free(copy);
    ok = ok && ggml_backend_graph_compute(backends.device.get(), graph) == GGML_STATUS_SUCCESS;
    auto actual = read_values(dst);
    ok = ok && allspark_compare(actual, expected).passed();
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_Q8_0, 32);
    return ok && !ggml_backend_supports_op(backends.device.get(), ggml_repeat_4d(ctx.get(), invalid, 64, 1, 1, 1)) ? 0 : 1;
}
