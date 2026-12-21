#include "test-allspark-elementwise.h"

#include <limits>

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) {
        return 1;
    }
    const std::vector<float> values = { -3.5f, -1.f, 0.f, 0.5f, 2.f };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> special = { nan, -0.f, +0.f, -inf, inf, -3.5f, -1.f, 0.5f, 2.f };
    // CPU returns +0 for NaN and -0. ACLIB preserves both inputs.
    const std::vector<float> cpu = { +0.f, +0.f, +0.f, +0.f, inf, 0.f, 0.f, 0.5f, 2.f };
    const std::vector<float> aclib = { nan, -0.f, +0.f, +0.f, inf, 0.f, 0.f, 0.5f, 2.f };

    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            for (bool inplace : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_relu_inplace(ctx.get(), input)
                                        : ggml_relu(ctx.get(), input);
                const bool ok = inplace
                    ? check_elementwise<allspark::aclib::ReluOp_>(backends, "RELU inplace", ctx.get(), output, values)
                    : check_elementwise<allspark::aclib::ReluOp>(backends, "RELU", ctx.get(), output, values);
                if (!ok || !check_unary_values(backends.cpu.get(), GGML_UNARY_OP_RELU, type, inplace, padded, special, cpu) ||
                    !check_unary_values(backends.device.get(), GGML_UNARY_OP_RELU, type, inplace, padded, special, aclib)) {
                    return 1;
                }
            }
        }
    }

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * alias = ggml_unary_inplace(ctx.get(), input, GGML_UNARY_OP_RELU);
    alias->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(backends.device.get(), alias)) {
        return 1;
    }
    auto * output = ggml_relu(ctx.get(), input);
    output->type = GGML_TYPE_I8;
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
