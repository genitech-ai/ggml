#include "test-allspark-elementwise.h"

static bool test_softplus(const test_backends & backends, ggml_type type, bool padded) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
    auto * output = ggml_unary(ctx.get(), input, GGML_UNARY_OP_SOFTPLUS);
    return check_elementwise<allspark::aclib::SoftplusOp>(backends, "softplus", ctx.get(), output,
        { -4.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.0f, 4.0f, 20.0f, 21.0f });
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) {
        return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * integer = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backends.device.get(), ggml_unary(ctx.get(), integer, GGML_UNARY_OP_SOFTPLUS))) {
        return 1;
    }
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            if (!test_softplus(backends, type, padded)) {
                return 1;
            }
        }
    }
    return 0;
}
