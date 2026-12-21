#include "test-allspark-elementwise.h"

#include <limits>

enum class layout { dense, padded, transposed };

static ggml_tensor * make_input(ggml_context * ctx, layout kind, int64_t cols, int64_t rows) {
    if (kind == layout::transposed) {
        return ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rows, cols));
    }
    return kind == layout::padded ? padded_input(ctx, GGML_TYPE_F32, cols, rows)
                                  : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
}

static bool check_norm(const test_backends & backends, layout kind, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = make_input(ctx.get(), kind, 17, 3);
    auto * output = inplace ? ggml_l2_norm_inplace(ctx.get(), input, 1e-6f) : ggml_l2_norm(ctx.get(), input, 1e-6f);
    std::vector<float> values(ggml_nelements(input));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i % 11) - 5) / 4;
    }
    if (inplace && kind != layout::transposed) {
        return check_elementwise<allspark::aclib::L2NormOp_>(backends, "L2Norm_", ctx.get(), output, values);
    }
    return check_elementwise<allspark::aclib::L2NormOp>(backends, "L2Norm", ctx.get(), output, values);
}

static bool check_special(const test_backends & backends, layout kind, bool inplace, float eps) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> values = { nan, 2.f, +0.f, -0.f, -inf, -2.f, inf, 2.f, 0.5f, 0.f };
    for (auto backend : { backends.cpu.get(), backends.device.get() }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * input = make_input(ctx.get(), kind, 2, 5);
        auto * output = inplace ? ggml_l2_norm_inplace(ctx.get(), input, eps) : ggml_l2_norm(ctx.get(), input, eps);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer || !ggml_backend_supports_op(backend, output)) {
            return false;
        }
        set_values(input, values);
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }

        // CPU fmaxf selects eps for a NaN norm. ACLIB propagates NaN across that row.
        const bool cpu = backend == backends.cpu.get();
        const float second = cpu ? (eps == 1.f ? 2.f : inf) : nan;
        // For denorm_min the CPU reciprocal overflows, while ACLIB divides directly.
        const bool zero_is_nan = eps == 0.f || (cpu && eps == std::numeric_limits<float>::denorm_min());
        std::vector<float> expected = {
            nan, second,
            zero_is_nan ? nan : +0.f, zero_is_nan ? nan : -0.f,
            nan, -0.f,
            nan, +0.f,
            eps == 1.f ? 0.5f : 1.f, +0.f,
        };
        auto actual = read_values(output);
        const auto result = allspark_compare(actual, expected);
        if (!result.passed(0.0)) {
            std::fprintf(stderr, "L2_NORM %s eps=%g layout=%d inplace=%d at %zu: got %g, expected %g\n",
                    ggml_backend_name(backend), eps, int(kind), inplace, result.index, result.actual, result.expected);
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
    for (auto kind : { layout::dense, layout::padded, layout::transposed }) {
        for (bool inplace : { false, true }) {
            if (!check_norm(backends, kind, inplace)) {
                return 1;
            }
            for (float eps : { 1.f, 0.f, std::numeric_limits<float>::denorm_min() }) {
                if (!check_special(backends, kind, inplace, eps)) {
                    return 1;
                }
            }
        }
    }

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    for (float eps : { -1.f, std::numeric_limits<float>::quiet_NaN() }) {
        if (ggml_backend_supports_op(backends.device.get(), ggml_l2_norm(ctx.get(), input, eps))) {
            return 1;
        }
    }
    auto * output = ggml_l2_norm_inplace(ctx.get(), input, 1.f);
    output->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(backends.device.get(), output)) {
        return 1;
    }
    auto * invalid = ggml_l2_norm(ctx.get(), input, 1.f);
    invalid->type = GGML_TYPE_I32;
    return ggml_backend_supports_op(backends.device.get(), invalid) ? 1 : 0;
}
