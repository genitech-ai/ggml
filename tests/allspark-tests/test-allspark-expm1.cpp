#include "test-allspark-elementwise.h"

template <class Op>
static bool check_expm1(const test_backends & backends, ggml_context * ctx, ggml_tensor * dst,
        const std::vector<float> & values) {
    auto * src = dst->src[0];
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backends.device.get()));
    if (!buffer) return false;
    set_values(src, values);
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool computed = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto * ref = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    auto expected = computed ? read_values(ref) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!computed) return false;
    auto * storage = dst->view_src;
    auto guards = storage ? read_storage(storage) : std::vector<uint8_t>{};
    auto & state = *static_cast<ggml_backend_allspark_context *>(backends.device->context);
    const bool queued = ggml_backend_graph_compute_async(backends.device.get(), graph) == GGML_STATUS_SUCCESS;
    const auto & ops = submitted_ops(state);
    const bool dispatched = ops.size() == 1 &&
        std::holds_alternative<std::unique_ptr<Op>>(ops.front()->op);
    ggml_backend_synchronize(backends.device.get());
    if (!queued || !dispatched || !state.inflight.empty()) return false;
    if (storage) {
        const auto bytes = read_storage(storage);
        for (int64_t index = 0; index < ggml_nelements(dst); ++index) {
            const size_t pos = dst->view_offs + element_offset(dst, index);
            memcpy(guards.data() + pos, bytes.data() + pos, ggml_type_size(dst->type));
        }
        if (bytes != guards) return false;
    }
    auto actual = read_values(dst);
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] == 0 && expected[index] == 0) actual[index] = expected[index];
    }
    const auto result = allspark_compare(actual, expected);
    if (!result.passed()) {
        fprintf(stderr, "EXPM1 mismatch at %zu: %g vs %g, NMSE=%g\n",
                result.index, result.actual, result.expected, result.error);
        return false;
    }
    printf("EXPM1 NMSE=%g limit=%g\n", result.error, default_max_nmse_err);
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    const std::vector<float> values = { -3.5f, -1.9f, -0.0f, 0.0f, 1e-8f, 0.5f, 1.9f };
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            for (bool inplace : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_expm1_inplace(ctx.get(), input) : ggml_expm1(ctx.get(), input);
                const bool ok = inplace ? check_expm1<allspark::aclib::Expm1Op_>(backends, ctx.get(), output, values) :
                    check_expm1<allspark::aclib::Expm1Op>(backends, ctx.get(), output, values);
                if (!ok) return 1;
            }
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * output = ggml_expm1(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4));
    output->type = GGML_TYPE_I8;
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
