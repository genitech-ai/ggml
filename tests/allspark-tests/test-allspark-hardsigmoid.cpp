#include "test-allspark-elementwise.h"

#include <limits>

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) {
        return 1;
    }
    const std::vector<float> values = { -4.f, -3.f, -1.f, 0.f, 1.f, 3.f, 4.f };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> special = { nan, -0.f, +0.f, -inf, inf, -3.f, 3.f };
    // CPU fmaxf selects +0 for NaN. ACLIB propagates NaN.
    const std::vector<float> cpu = { +0.f, 0.5f, 0.5f, 0.f, 1.f, 0.f, 1.f };
    const std::vector<float> aclib = { nan, 0.5f, 0.5f, 0.f, 1.f, 0.f, 1.f };

    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool padded : { false, true }) {
            for (bool inplace : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = inplace ? ggml_unary_inplace(ctx.get(), input, GGML_UNARY_OP_HARDSIGMOID)
                                        : ggml_hardsigmoid(ctx.get(), input);
                const bool ok = inplace
                    ? check_elementwise<allspark::aclib::HardsigmoidOp_>(backends, "HARDSIGMOID inplace", ctx.get(), output, values)
                    : check_elementwise<allspark::aclib::HardsigmoidOp>(backends, "HARDSIGMOID", ctx.get(), output, values);
                if (!ok || !check_unary_values(backends.cpu.get(), GGML_UNARY_OP_HARDSIGMOID, type, inplace, padded, special, cpu) ||
                    !check_unary_values(backends.device.get(), GGML_UNARY_OP_HARDSIGMOID, type, inplace, padded, special, aclib)) {
                    return 1;
                }
            }
        }
    }

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * alias = ggml_unary_inplace(ctx.get(), input, GGML_UNARY_OP_HARDSIGMOID);
    alias->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(backends.device.get(), alias)) {
        return 1;
    }
    auto * output = ggml_hardsigmoid(ctx.get(), input);
    output->type = GGML_TYPE_I8;
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
