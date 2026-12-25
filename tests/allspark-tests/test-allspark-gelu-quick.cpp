#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (const bool inplace : {false, true}) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * input = padded_input(ctx.get(), type, 17, 3);
            auto * output = inplace ? ggml_gelu_quick_inplace(ctx.get(), input) : ggml_gelu_quick(ctx.get(), input);
            auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
            if (ggml_backend_supports_op(backends.device.get(), ggml_gelu_quick(ctx.get(), invalid))) return 1;
            if (inplace) {
                ggml_tensor invalid_stride = *output;
                invalid_stride.nb[1] += ggml_type_size(type);
                if (ggml_backend_supports_op(backends.device.get(), &invalid_stride)) return 1;
            }
            const std::vector<float> values = {-6.5f, -3.14f, -1.f, 0.f, 1.f, 3.14f, 6.5f};
            if (!ggml_backend_supports_op(backends.device.get(), output)) return 1;
            auto * graph = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph, output);
            ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
            if (!buffer) return 1;
            set_values(input, values);
            auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
            if (!copy.buffer) return 1;
            const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
            auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
            ggml_backend_graph_copy_free(copy);
            if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
            auto actual = read_values(output);
            const float tolerance = type == GGML_TYPE_F32 ? 0.00012f : type == GGML_TYPE_F16 ? 0.001f : 0.0078f;
            for (size_t index = 0; index < actual.size(); ++index) {
                if (!std::isfinite(actual[index]) || std::abs(actual[index] - expected[index]) > tolerance * (1.f + std::abs(expected[index]))) return 1;
            }
        }
    }
    return 0;
}
