#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    const std::vector<float> values = { -3.5f, -2.5f, -1.9f, -0.0f, 0.0f, 0.5f, 1.9f, 2.5f, 3.5f };
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            for (bool inplace : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_round_inplace(ctx.get(), input) : ggml_round(ctx.get(), input);
                const bool ok = inplace ? check_elementwise<allspark::aclib::RoundOp_>(backends, "ROUND inplace", ctx.get(), output, values) :
                    check_elementwise<allspark::aclib::RoundOp>(backends, "ROUND", ctx.get(), output, values);
                if (!ok) return 1;
            }
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * output = ggml_round(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4));
    output->type = GGML_TYPE_I8;
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
