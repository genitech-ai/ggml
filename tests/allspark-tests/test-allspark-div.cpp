#include "test-allspark-elementwise.h"

#include <array>

using allspark::aclib::DivTrueOp;
using allspark::aclib::DivTrueOp_;

enum class layout { dense, strided_rhs, padded, inplace, padded_inplace, alias_rhs, partial };

using shape = std::array<int64_t, 4>;

template <class Op>
static bool run_div(const test_backends & backends, const char * name, ggml_type type,
        const shape & ne, const shape & ne_b, const std::vector<float> & a, const std::vector<float> & b,
        layout mode = layout::dense, ggml_type type_b = GGML_TYPE_COUNT) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const bool padded = mode == layout::padded || mode == layout::padded_inplace || mode == layout::partial;
    auto * x = padded ? padded_input(ctx.get(), type, ne[0], ne[1]) : ggml_new_tensor(ctx.get(), type, 4, ne.data());
    auto * y = mode == layout::strided_rhs ?
        ggml_transpose(ctx.get(), ggml_new_tensor_2d(ctx.get(), type, ne_b[1], ne_b[0])) :
        ggml_new_tensor(ctx.get(), type_b == GGML_TYPE_COUNT ? type : type_b, 4, ne_b.data());
    const bool inplace = mode == layout::inplace || mode == layout::padded_inplace;
    auto * dst = inplace ? ggml_div_inplace(ctx.get(), x, y) : ggml_div(ctx.get(), x, y);
    auto * alias = mode == layout::alias_rhs ? y : mode == layout::partial ? x->view_src : nullptr;
    const size_t offset = mode == layout::partial ? 2 * ggml_type_size(type) : 0;
    return check_elementwise<Op>(backends, name, ctx.get(), dst, a, b, alias, offset);
}

static bool test_div(const test_backends & backends, ggml_type type) {
    const shape ne = { 17, 3, 1, 1 };
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> a = { 1, 1, -1, -1, 0, -0.f, inf, nan, 1, 1, -1, 3, 2, -7 };
    const std::vector<float> b = { 0, -0.f, 0, -0.f, 0, -0.f, inf, 1, nan, inf, inf, 2, 3, 5 };
    if (!run_div<DivTrueOp>(backends, "DivTrue dense", type, ne, ne, a, b) ||
        !run_div<DivTrueOp>(backends, "Div strided divisor", type, ne, ne, a, b, layout::strided_rhs) ||
        !run_div<DivTrueOp>(backends, "Div padded dividend", type, ne, ne, a, b, layout::padded) ||
        !run_div<DivTrueOp_>(backends, "Div inplace", type, ne, ne, a, b, layout::inplace) ||
        !run_div<DivTrueOp_>(backends, "Div padded inplace", type, ne, ne, a, b, layout::padded_inplace) ||
        !run_div<DivTrueOp>(backends, "Div alias divisor", type, ne, ne, a, b, layout::alias_rhs) ||
        !run_div<DivTrueOp>(backends, "Div partial overlap", type, ne, ne, a, b, layout::partial)) {
        return false;
    }
    for (int width : { 1, 128 }) {
        if (!run_div<DivTrueOp>(backends, "DivTrue broadcast", type, { 128, 32, 1, 1 }, { width, 1, 1, 1 },
                                { 3, 2, -5 }, { 2, 3, -7 })) {
            return false;
        }
    }
    if (!run_div<DivTrueOp>(backends, "Div repeat", type, { 6, 1, 1, 1 }, { 2, 1, 1, 1 },
                        { 10, 20, 30, 40, 50, 60 }, { 2, 5 }) ||
        !run_div<DivTrueOp>(backends, "Div repeat 4D", type, { 64, 8, 4, 2 }, { 16, 1, 2, 1 },
                        { 1, 2, 3, 4, 5 }, { 2, -3, 7, 11, 5 })) {
        return false;
    }
    return type == GGML_TYPE_F32 || run_div<DivTrueOp>(backends, "Div mixed", type, ne, ne,
        { 1, 0.6f, -1 }, { 1.0034f, 0.9998f, 0.7f, 0.6f, 1.1f }, layout::dense, GGML_TYPE_F32);
}

static bool test_invalid_div(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * b = ggml_dup_tensor(ctx.get(), a);
    auto * dst = ggml_div(ctx.get(), a, b);
    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32, GGML_TYPE_Q8_0 }) {
        b->type = type;
        if (ggml_backend_supports_op(backend, dst)) {
            return false;
        }
    }
    b->type = a->type;
    b->ne[0] = 3;
    if (ggml_backend_supports_op(backend, dst)) {
        return false;
    }
    b->ne[0] = 8;
    auto invalid = *dst;
    invalid.type = GGML_TYPE_F16;
    if (ggml_backend_supports_op(backend, &invalid)) {
        return false;
    }
    invalid = *dst;
    invalid.ne[1] = 1;
    dst->nb[1] = sizeof(float);
    return !ggml_backend_supports_op(backend, &invalid) && !ggml_backend_supports_op(backend, dst);
}

static bool test_nmse() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float max = std::numeric_limits<float>::max();
    auto compare = [](std::vector<float> actual, std::vector<float> expected) {
        return allspark_compare(actual, expected).passed();
    };
    return compare({ nan, inf, 1 }, { nan, inf, 1.0001f }) &&
           !compare({ nan, 100 }, { nan, 1 }) && !compare({ inf, 100 }, { inf, 1 }) &&
           !compare({ -inf }, { inf }) && !compare({ nan }, { inf }) && !compare({ max }, { inf }) &&
           !compare({ 0 }, { 1 }) && !compare({ max, 1 }, { max, 2 }) &&
           !compare({ 1 }, { 1.001f });
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu || !test_invalid_div(backends.device.get())) {
        return 1;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!test_div(backends, type)) {
            return 1;
        }
    }
    return test_nmse() ? 0 : 1;
}
