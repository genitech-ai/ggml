#include "test-allspark-elementwise.h"

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    const std::vector<float> non_ties = { -2.75f, -1.25f, 0.25f, 1.75f };
    const std::vector<float> values = { -3.5f, -2.5f, -1.9f, -0.0f, 0.0f, 0.5f, 1.9f, 2.5f, 3.5f };
    const std::vector<float> ties_even = { -4, -2, -2, -0.0f, 0, 0, 2, 2, 4 };
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            for (bool inplace : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_round_inplace(ctx.get(), input) : ggml_round(ctx.get(), input);
                const bool ok = inplace ? check_elementwise<allspark::aclib::RoundOp_>(backends, "ROUND inplace", ctx.get(), output, non_ties) :
                    check_elementwise<allspark::aclib::RoundOp>(backends, "ROUND", ctx.get(), output, non_ties);
                if (!ok || !check_unary_values(backends.device.get(), GGML_UNARY_OP_ROUND, type, inplace, padded,
                                               values, ties_even)) return 1;
            }
        }
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * output = ggml_round(ctx.get(), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4));
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * overlap = ggml_view_2d(ctx.get(), base, 4, 2, 2 * sizeof(float), 0);
    if (ggml_backend_supports_op(backends.device.get(), ggml_round_inplace(ctx.get(), overlap))) return 1;
    auto * strided = ggml_round(ctx.get(), ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 4));
    strided->src[0] = ggml_transpose(ctx.get(), base);
    if (ggml_backend_supports_op(backends.device.get(), strided)) return 1;
    output->type = GGML_TYPE_I8;
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
