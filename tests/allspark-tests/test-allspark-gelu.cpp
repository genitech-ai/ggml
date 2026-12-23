#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * output = ggml_gelu(ctx.get(), input);
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backends.device.get(), ggml_gelu(ctx.get(), invalid))) return 1;
    if (!check_elementwise<allspark::aclib::GeluOp>(backends, "Gelu", ctx.get(), output,
        { -5.f, -1.f, 0.f, 1.f, 5.f })) return 1;
    ggml_context_ptr view_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * view = padded_input(view_ctx.get(), GGML_TYPE_F32, 17, 3);
    auto * inplace = ggml_gelu_inplace(view_ctx.get(), view);
    return check_elementwise<allspark::aclib::GeluOp_>(backends, "Gelu_", view_ctx.get(), inplace,
        { -5.f, -1.f, 0.f, 1.f, 5.f }) ? 0 : 1;
}
