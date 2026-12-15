#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
            if (!check_elementwise<allspark::aclib::ContiguousOp>(backends, "dup", ctx.get(), ggml_dup(ctx.get(), input),
                    { -3.5f, -1.f, 0.f, 1.f, 4.f })) return 1;
        }
    }
    {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
        auto * dst = ggml_dup(ctx.get(), input);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, dst);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
        if (!buffer) return 1;
        const uint32_t bits[] = { 0x80000000u, 0x7fc12345u, 0x00000001u, 0x7f800000u };
        ggml_backend_tensor_set(input, bits, 0, sizeof(bits));
        auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
        if (!copy.buffer) return 1;
        bool ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
        const auto expected = read_storage(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1));
        ggml_backend_graph_copy_free(copy);
        ok = ok && ggml_backend_graph_compute(backends.device.get(), graph) == GGML_STATUS_SUCCESS;
        if (!ok || read_storage(dst) != expected) return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_Q8_0, 32);
    return ggml_backend_supports_op(backends.device.get(), ggml_dup(ctx.get(), input)) ? 1 : 0;
}
