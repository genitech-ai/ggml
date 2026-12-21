#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (const bool inplace : {false, true}) {
            ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
            auto * input = padded_input(ctx.get(), type, 17, 3);
            auto * output = inplace ? ggml_cos_inplace(ctx.get(), input) : ggml_cos(ctx.get(), input);
            auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
            if (ggml_backend_supports_op(backends.device.get(), ggml_cos(ctx.get(), invalid))) return 1;
            const std::vector<float> values = {-6.5f, -3.14f, -1.f, 0.f, 1.f, 3.14f, 6.5f};
            const bool ok = inplace
                ? check_elementwise<allspark::aclib::CosOp_>(backends, "Cos_", ctx.get(), output, values)
                : check_elementwise<allspark::aclib::CosOp>(backends, "Cos", ctx.get(), output, values);
            if (!ok) return 1;
        }
    }
    return 0;
}
