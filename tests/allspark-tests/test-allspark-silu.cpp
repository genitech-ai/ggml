#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * output = ggml_silu(ctx.get(), input);
    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    if (ggml_backend_supports_op(backends.device.get(), ggml_silu(ctx.get(), invalid))) return 1;
    return check_elementwise<allspark::aclib::SiluOp>(backends, "Silu", ctx.get(), output,
        { -10.f, -1.f, 0.f, 1.f, 10.f }) ? 0 : 1;
}
