#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
            if (!check_elementwise<allspark::aclib::SignOp>(backends, "Sign", ctx.get(), ggml_sgn(ctx.get(), input),
                    { -3.5f, -0.f, 0.f, 1.f, 3.5f, -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN() })) return 1;
            ggml_context_ptr inplace_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * view = padded ? padded_input(inplace_ctx.get(), type, 17, 3) : ggml_new_tensor_2d(inplace_ctx.get(), type, 17, 3);
            if (!check_elementwise<allspark::aclib::SignOp_>(backends, "Sign inplace", inplace_ctx.get(), ggml_sgn_inplace(inplace_ctx.get(), view),
                    { -3.5f, -0.f, 0.f, 1.f, 3.5f, -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN() })) return 1;
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * integer = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    return ggml_backend_supports_op(backends.device.get(), ggml_sgn(ctx.get(), integer)) ? 1 : 0;
}
