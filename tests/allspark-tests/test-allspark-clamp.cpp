#include "test-allspark-elementwise.h"

using allspark::aclib::ClampOp;

template <class Op>
static bool check_clamp(const test_backends & backends, const char * name, ggml_context * ctx,
        ggml_tensor * dst, const std::vector<float> & values) {
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backends.device.get()));
    if (!buffer) return false;
    set_values(dst->src[0], values);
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
    const bool dispatched = state.inflight.size() == 1 &&
        std::holds_alternative<std::unique_ptr<Op>>(state.inflight.front()->op);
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
    const auto result = allspark_compare(actual, expected);
    if (!result.passed()) {
        fprintf(stderr, "%s: mismatch at %zu, actual=%g expected=%g\n", name, result.index, result.actual, result.expected);
    }
    return result.passed();
}

static bool test_clamp(const test_backends & backends, ggml_type type) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values = { nan, -inf, inf, -2, -1, -0.5f, -0.f, 0, 0.5f, 1, 2,
                                        -0.3001f, -0.2999f, 0.6999f, 0.7001f, 65504.f, 65536.f };
    const float bounds[][2] = {
        { -1, 1 }, { -0.3f, 0.7f }, { -inf, inf }, { -inf, 1 }, { -1, inf },
        { 0, 1 }, { -1, -0.f }, { 2, 2 }, { -65504.f, 65504.f }, { -1, 100000.f },
    };
    for (const auto & pair : bounds) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * x = ggml_new_tensor_1d(ctx.get(), type, values.size());
        auto * dst = ggml_clamp(ctx.get(), x, pair[0], pair[1]);
        printf("  bounds=[%g,%g]\n", pair[0], pair[1]);
        if (!check_clamp<ClampOp>(backends, "Clamp bounds", ctx.get(), dst, values)) {
            return false;
        }
    }
    for (bool padded : { false, true }) {
        for (bool inplace : { false, true }) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * x = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
            auto * dst = inplace ? ggml_clamp_inplace(ctx.get(), x, -1, 1) : ggml_clamp(ctx.get(), x, -1, 1);
            const bool ok = inplace ? check_clamp<allspark::aclib::ClampOp_>(backends, "Clamp inplace", ctx.get(), dst, values)
                                    : check_clamp<ClampOp>(backends, "Clamp", ctx.get(), dst, values);
            if (!ok) {
                return false;
            }
        }
    }
    for (float value : { nan, 0.f }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * x = ggml_new_tensor_1d(ctx.get(), type, 8);
        if (!check_clamp<ClampOp>(backends, "Clamp uniform", ctx.get(), ggml_clamp(ctx.get(), x, -1, 1), { value })) {
            return false;
        }
    }
    return true;
}

static bool test_invalid_clamp(ggml_backend_t backend) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * integer = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backend, ggml_clamp(ctx.get(), x, nan, 1)) ||
        ggml_backend_supports_op(backend, ggml_clamp(ctx.get(), x, 0, nan)) ||
        ggml_backend_supports_op(backend, ggml_clamp(ctx.get(), x, 1, -1)) ||
        ggml_backend_supports_op(backend, ggml_clamp(ctx.get(), integer, 0, 1))) {
        return false;
    }
    // The CPU upper bound must not be accepted as the result of clamping a NaN.
    auto * dst = ggml_clamp(ctx.get(), x, -1, 1);
    std::vector<float> expected = { 1, 0.5f };
    allspark_clamp_reference(dst, { nan, 0.5f }, expected);
    for (auto actual : { std::vector<float>{ 1, 0.5f }, { nan, nan }, { nan, 1 } }) {
        auto ref = expected;
        if (allspark_compare(actual, ref).passed()) {
            return false;
        }
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu || !test_invalid_clamp(backends.device.get())) {
        return 1;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!test_clamp(backends, type)) {
            return 1;
        }
    }
    return 0;
}
