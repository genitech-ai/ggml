#include "test-allspark-elementwise.h"

#include <cmath>

struct im2col_case {
    bool is_2d;
    int64_t kernel[4];
    int64_t input[4];
    int s0, s1, p0, p1, d0, d1;
};

static void set_contiguous_strides(ggml_tensor & t) {
    t.nb[0] = ggml_type_size(t.type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
}

static bool check_rejections(ggml_backend_t device, const ggml_tensor * dst, bool is_2d) {
    auto rejects = [&](const char * reason, auto change) {
        ggml_tensor kernel = *dst->src[0], input = *dst->src[1], node = *dst;
        node.src[0] = &kernel;
        node.src[1] = &input;
        change(node);
        if (ggml_backend_supports_op(device, &node)) {
            std::fprintf(stderr, "IM2COL %dD unexpectedly accepted %s\n", is_2d ? 2 : 1, reason);
            return false;
        }
        return true;
    };

    // Keep the other descriptors valid when testing each restriction.
    if (!rejects("I32 output", [](ggml_tensor & t) { t.type = GGML_TYPE_I32; }) ||
        !rejects("BF16 kernel", [](ggml_tensor & t) {
            t.src[0]->type = GGML_TYPE_BF16;
            set_contiguous_strides(*t.src[0]);
        }) ||
        !rejects("F16 input", [](ggml_tensor & t) {
            t.src[1]->type = GGML_TYPE_F16;
            set_contiguous_strides(*t.src[1]);
        }) ||
        !rejects("mismatched channels", [is_2d](ggml_tensor & t) {
            ++t.src[0]->ne[is_2d ? 2 : 1];
            set_contiguous_strides(*t.src[0]);
        }) ||
        !rejects("strided kernel", [](ggml_tensor & t) { t.src[0]->nb[1] *= 2; }) ||
        !rejects("strided input", [](ggml_tensor & t) { t.src[1]->nb[1] *= 2; }) ||
        !rejects("strided output", [](ggml_tensor & t) { t.nb[1] *= 2; })) {
        return false;
    }

    const char * invalid[] = {"s0=0", "s1=0", "p0=-1", "p1=-1", "d0=0", "d1=0"};
    for (int i = 0; i < 6; ++i) {
        if (!is_2d && (i == 1 || i == 5)) continue;
        if (!rejects(invalid[i], [i](ggml_tensor & t) { t.op_params[i] = (i == 2 || i == 3) ? -1 : 0; })) {
            return false;
        }
    }
    return true;
}

static bool check_im2col(const test_backends & backends, const im2col_case & c,
                         ggml_type kernel_type, ggml_type output_type) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * kernel = ggml_new_tensor(ctx.get(), kernel_type, 4, c.kernel);
    auto * input = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, 4, c.input);
    auto * dst = ggml_im2col(ctx.get(), kernel, input, c.s0, c.s1, c.p0, c.p1, c.d0, c.d1, c.is_2d, output_type);
    if (!ggml_backend_supports_op(backends.device.get(), dst)) return false;
    if (kernel_type == GGML_TYPE_F32 && output_type == GGML_TYPE_F32 &&
        !check_rejections(backends.device.get(), dst, c.is_2d)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backends.device.get()));
    if (!buffer) return false;
    set_values(input, {-1.25f, 0.f, 0.1f, 2.f, 3.5f, -0.333f, 1.2345f});
    set_values(kernel, {0.5f});
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto expected = cpu_ok ? read_values(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1)) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(backends.device.get(), graph) != GGML_STATUS_SUCCESS) return false;
    auto actual = read_values(dst);
    if (actual.size() != expected.size()) return false;
    for (size_t index = 0; index < actual.size(); ++index) {
        // A nonzero p1 shifts the only virtual row of a 1D input out of bounds.
        if (actual[index] != expected[index] ||
            (!c.is_2d && c.p1 != 0 && (actual[index] != 0.0f || std::signbit(actual[index])))) {
            std::fprintf(stderr, "IM2COL %dD %s -> %s p1=%d index=%zu CPU=%g device=%g\n",
                         c.is_2d ? 2 : 1, ggml_type_name(kernel_type), ggml_type_name(output_type),
                         c.p1, index, expected[index], actual[index]);
            return false;
        }
    }
    return true;
}

int main() {
    test_backends backends;
    if (!backends.device || !backends.cpu) return 1;
    const im2col_case cases[] = {
        // is_2d, kernel, input, s0, s1, p0, p1, d0, d1
        {false, {3, 2, 1, 1}, {8, 2, 2, 1}, 1, 0, 1, 0, 1, 0},
        {true,  {3, 2, 2, 1}, {8, 5, 2, 1}, 1, 1, 1, 1, 1, 1},
        {false, {3, 2, 1, 1}, {8, 2, 2, 1}, 2, 0, 2, 2, 2, 0},
        {false, {3, 2, 1, 1}, {8, 2, 2, 1}, 2, 3, 2, 0, 2, 3},
        {true,  {3, 2, 2, 1}, {8, 5, 2, 2}, 2, 1, 1, 2, 1, 2},
    };
    for (const auto & c : cases) {
        for (ggml_type kernel_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
            for (ggml_type output_type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                if (!check_im2col(backends, c, kernel_type, output_type)) return 1;
            }
        }
    }
    // Keep both large kernel shapes but limit the output to a few windows.
    const im2col_case large[] = {
        {true, {32, 33, 1, 2}, {32, 33, 1, 2}, 1, 1, 1, 1, 1, 1},
        {true, {33, 34, 2, 1}, {33, 34, 2, 1}, 1, 1, 1, 1, 1, 1},
    };
    for (const auto & c : large) {
        if (!check_im2col(backends, c, GGML_TYPE_F16, GGML_TYPE_F16)) return 1;
    }
    std::puts("IM2COL: 1D/2D CPU comparison and support checks passed");
    return 0;
}
