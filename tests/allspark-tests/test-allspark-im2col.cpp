#include "test-allspark-elementwise.h"

static bool check_im2col(const test_backends & backends, bool is_2d, ggml_type kernel_type, ggml_type output_type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * kernel = is_2d ? ggml_new_tensor_4d(ctx.get(), kernel_type, 3, 2, 2, 1)
                          : ggml_new_tensor_4d(ctx.get(), kernel_type, 3, 2, 1, 1);
    auto * input = is_2d ? ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 5, 2, 1)
                         : ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 8, 2, 2, 1);
    auto * dst = ggml_im2col(ctx.get(), kernel, input, 1, is_2d ? 1 : 0, 1, is_2d ? 1 : 0, 1, is_2d ? 1 : 0, is_2d, output_type);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_tensor invalid = *dst;
    invalid.type = GGML_TYPE_I32;
    if (ggml_backend_supports_op(backends.device.get(), &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(input, {-1.25f, 0.f, 0.25f, 2.f, 3.5f});
    set_values(kernel, {0.5f});
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] != expected[index]) return false;
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (bool is_2d : {false, true}) {
        for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (ggml_type output_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                if (!check_im2col(backends, is_2d, kernel_type, output_type)) return 1;
            }
        }
    }
    return 0;
}
