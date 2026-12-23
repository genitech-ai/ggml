#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = padded_input(ctx.get(), GGML_TYPE_F32, 17, 3);
    auto * output = ggml_exp(ctx.get(), input);
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backends.device.get(), ggml_exp(ctx.get(), invalid))) return 1;
    if (!check_elementwise<allspark::aclib::ExpOp>(backends, "Exp", ctx.get(), output,
        { -10.f, -1.f, 0.f, 1.f, 10.f })) return 1;
    ggml_context_ptr inplace_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * view = padded_input(inplace_ctx.get(), GGML_TYPE_F32, 17, 3);
    return check_elementwise<allspark::aclib::ExpOp_>(backends, "Exp inplace", inplace_ctx.get(),
        ggml_exp_inplace(inplace_ctx.get(), view), { -10.f, -1.f, 0.f, 1.f, 10.f }) ? 0 : 1;
}
