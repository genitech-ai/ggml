#include "test-allspark-elementwise.h"

using allspark::aclib::AbsOp;

static bool test_abs(const test_backends & backends, ggml_type type) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values = { -3.5f, 3.5f, -0.f, 0, -inf, inf, nan };
    for (bool padded : { false, true }) {
        for (bool inplace : { false, true }) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * x = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_4d(ctx.get(), type, 5, 7, 11, 13);
            auto * dst = inplace ? ggml_abs_inplace(ctx.get(), x) : ggml_abs(ctx.get(), x);
            if (dst->op != GGML_OP_UNARY || ggml_get_unary_op(dst) != GGML_UNARY_OP_ABS ||
                !(inplace ? check_elementwise<allspark::aclib::AbsOp_>(backends, "Abs inplace", ctx.get(), dst, values)
                          : check_elementwise<AbsOp>(backends, "Abs", ctx.get(), dst, values))) {
                return false;
            }
        }
    }
    const float max = type == GGML_TYPE_F16 ? 65504.f : type == GGML_TYPE_BF16 ? 0x1.fep127f : 0x1.fffffep127f;
    const float min = type == GGML_TYPE_F16 ? 0x1p-14f : 0x1p-126f;
    const float tiny = type == GGML_TYPE_F16 ? 0x1p-24f : type == GGML_TYPE_BF16 ? 0x1p-133f : 0x1p-149f;
    for (const auto & input : { std::vector<float>{ nan, inf, -inf }, { -0.f, 0.f },
                                { max, -max }, { min, -min }, { tiny, -tiny } }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * x = ggml_new_tensor_1d(ctx.get(), type, input.size());
        if (!check_elementwise<AbsOp>(backends, "Abs edge", ctx.get(), ggml_abs(ctx.get(), x), input)) {
            return false;
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = padded_input(ctx.get(), type, 17, 3);
    return check_elementwise<AbsOp>(backends, "Abs partial overlap", ctx.get(), ggml_abs(ctx.get(), x),
                                    values, {}, x->view_src, 2 * ggml_type_size(type));
}

static bool test_abs_support(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * invalid = ggml_abs(ctx.get(), x);
    invalid->nb[1] = 0;
    auto * integer = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backend, ggml_abs(ctx.get(), integer)) ||
        ggml_backend_supports_op(backend, invalid)) {
        return false;
    }

    auto * empty = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 0);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, ggml_abs(ctx.get(), empty));
    auto & state = *static_cast<ggml_backend_allspark_context *>(backend->context);
    return ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS && state.inflight.empty();
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu || !test_abs_support(backends.device.get())) {
        return 1;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!test_abs(backends, type)) {
            return 1;
        }
    }
    std::vector<float> actual = { -0.f }, expected = { 0.f };
    return allspark_compare(actual, expected).passed() ? 1 : 0;
}
