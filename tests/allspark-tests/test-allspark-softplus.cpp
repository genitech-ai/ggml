#include "test-allspark-elementwise.h"

static bool test_softplus(const test_backends & backends, ggml_type type) {
    const std::vector<float> values = { -3.f, -1.f, 0.f, 1.f, 3.f, 20.f, 21.f };
    for (bool padded : { false, true }) {
        for (bool inplace : { false, true }) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
            auto * dst = inplace ? ggml_unary_inplace(ctx.get(), input, GGML_UNARY_OP_SOFTPLUS) : ggml_unary(ctx.get(), input, GGML_UNARY_OP_SOFTPLUS);
            if (!check_elementwise<allspark::aclib::SoftplusOp>(backends, "Softplus", ctx.get(), dst, values)) {
                return false;
            }
        }
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) {
        return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backends.device.get(), ggml_unary(ctx.get(), input, GGML_UNARY_OP_SOFTPLUS))) {
        return 1;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!test_softplus(backends, type)) {
            return 1;
        }
    }
    return 0;
}
