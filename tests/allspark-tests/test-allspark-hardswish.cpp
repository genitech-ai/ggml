#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        for (const bool inplace : {false, true}) {
            for (const bool padded : {false, true}) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 1) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_unary_inplace(ctx.get(), input, GGML_UNARY_OP_HARDSWISH)
                                        : ggml_unary(ctx.get(), input, GGML_UNARY_OP_HARDSWISH);
                auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
                if (ggml_backend_supports_op(backends.device.get(), ggml_unary(ctx.get(), invalid, GGML_UNARY_OP_HARDSWISH))) return 1;
                const std::vector<float> values = {-6.5f, -3.f, -1.f, 0.f, 1.f, 3.f, 6.5f};
                const bool ok = inplace
                    ? check_elementwise<allspark::aclib::HardswishOp_>(backends, "Hardswish-inplace", ctx.get(), output, values)
                    : check_elementwise<allspark::aclib::HardswishOp>(backends, "Hardswish", ctx.get(), output, values);
                if (!ok) return 1;
            }
        }
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * root = ggml_new_tensor_1d(ctx.get(), type, 52);
        auto * input = ggml_view_1d(ctx.get(), root, 51, 0);
        auto * output = ggml_unary(ctx.get(), input, GGML_UNARY_OP_HARDSWISH);
        if (!check_elementwise<allspark::aclib::HardswishOp>(backends, "Hardswish-overlap", ctx.get(), output,
                {-6.5f, -3.f, -1.f, 0.f, 1.f, 3.f, 6.5f}, {}, root, ggml_type_size(type))) return 1;
    }
    return 0;
}
