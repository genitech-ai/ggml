#include "test-allspark-elementwise.h"

#include <cmath>
#include <limits>

static bool check_special(const test_backends & backends, ggml_type type, float slope, bool inplace) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> values = { nan, -0.f, +0.f, -2.f, -inf, inf };

    for (auto backend : { backends.cpu.get(), backends.device.get() }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * input = ggml_new_tensor_1d(ctx.get(), type, values.size());
        auto * output = ggml_leaky_relu(ctx.get(), input, slope, inplace);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) {
            return false;
        }
        set_values(input, values);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }

        // CPU sums two branches. ACLIB multiplies NaN and both zeros by the slope,
        // propagating NaN and preserving the sign of a zero product.
        const bool cpu = backend == backends.cpu.get();
        auto actual = read_values(output);
        std::vector<float> expected = { nan, -0.f * slope, +0.f * slope, -2.f * slope, -inf * slope, inf };
        if (cpu) {
            expected[0] = expected[1] = expected[2] = +0.f;
            expected[3] += +0.f;
        }
        const auto result = allspark_compare(actual, expected);
        if (!result.passed()) {
            std::fprintf(stderr, "%s %s slope=%g inplace=%d at %zu: got %g, expected %g\n",
                    ggml_backend_name(backend), ggml_type_name(type), slope, inplace,
                    result.index, result.actual, result.expected);
            return false;
        }
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) {
        return 1;
    }
    const std::vector<float> values = { -3.5f, -1.f, 0.f, 0.5f, 2.f };
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool inplace : { false, true }) {
            for (bool padded : { false, true }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * output = ggml_leaky_relu(ctx.get(), input, 0.25f, inplace);
                const bool ok = inplace
                    ? check_elementwise<allspark::aclib::LeakyReluOp_>(backends, "LEAKY_RELU inplace", ctx.get(), output, values)
                    : check_elementwise<allspark::aclib::LeakyReluOp>(backends, "LEAKY_RELU", ctx.get(), output, values);
                if (!ok) {
                    return 1;
                }
            }
            for (float slope : { 0.25f, -0.25f, 0.f }) {
                if (!check_special(backends, type, slope, inplace)) {
                    return 1;
                }
            }
        }
    }

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    const float inf = std::numeric_limits<float>::infinity();
    for (float slope : { inf, -inf, std::numeric_limits<float>::quiet_NaN() }) {
        if (ggml_backend_supports_op(backends.device.get(), ggml_leaky_relu(ctx.get(), input, slope, false))) {
            return 1;
        }
    }
    auto * output = ggml_leaky_relu(ctx.get(), input, 0.25f, true);
    output->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(backends.device.get(), output)) {
        return 1;
    }
    input->nb[1] = output->nb[1] = sizeof(float);
    return ggml_backend_supports_op(backends.device.get(), output) ? 1 : 0;
}
