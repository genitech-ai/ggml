#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-elementwise.h"

#include <array>
#include <cstdio>

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * left;
    ggml_tensor * right;
    ggml_tensor * output;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend, bool inplace = false) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        output = inplace ? ggml_mul_inplace(ctx.get(), left, right) : ggml_mul(ctx.get(), left, right);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

static void test_overlap(ggml_backend_t backend) {
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    test_graph g(backend);
    const std::array<float, 8> a = { 1, 2, 3, 4, -1, -2, -3, -4 };
    const std::array<float, 8> b = { 2, -1, 1, 3, 1, 2, 3, 4 };
    static decltype(ctx.memcpy_async) memcpy_async;
    static size_t copied;
    memcpy_async = ctx.memcpy_async;
    ctx.memcpy_async = [](void * dst, const void * src, size_t size, rtMemcpyKind kind, rtStream_t stream) {
        if (kind == rtMemcpyDeviceToDevice) {
            copied += size;
        }
        return memcpy_async(dst, src, size, kind, stream);
    };
    const auto check = [&](void * dst, ggml_tensor * rhs, bool staged) {
        copied = 0;
        g.output->src[1] = rhs;
        g.output->data = dst;
        ggml_backend_tensor_set(g.left, a.data(), 0, sizeof(a));
        ggml_backend_tensor_set(g.right, b.data(), 0, ggml_nbytes(g.right));
        const auto before = ctx.pool.stats;
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_SUCCESS);
        const auto & ops = submitted_ops(ctx);
        GGML_ASSERT(ops.size() == 1 && g.output->src[0] == g.left && g.output->src[1] == rhs);
        if (staged) {
            GGML_ASSERT(!ctx.inflight.empty() && ops.front()->outputs[0]->ptr.get() != dst);
            GGML_ASSERT(std::holds_alternative<std::unique_ptr<allspark::aclib::MulOp>>(ops.front()->op));
        } else {
            GGML_ASSERT(std::holds_alternative<std::unique_ptr<allspark::aclib::MulOp_>>(ops.front()->op));
            GGML_ASSERT(ops.front()->inputs[0]->ptr.get() == dst && ops.front()->outputs[0]->ptr.get() == dst);
            GGML_ASSERT(ctx.pool.stats.new_allocations == before.new_allocations &&
                ctx.pool.stats.reuse_hits == before.reuse_hits);
        }
        ggml_backend_synchronize(backend);
        GGML_ASSERT(copied == (staged ? 2 * sizeof(a) : 0));
        std::array<float, 8> result;
        ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
        for (size_t i = 0; i < result.size(); ++i) {
            GGML_ASSERT(result[i] == a[i] * (rhs == g.left ? a[i] : b[i % ggml_nelements(rhs)]));
        }
        if (dst == g.right->data) {
            ggml_backend_tensor_get(g.left, result.data(), 0, sizeof(result));
            GGML_ASSERT(result == a);
        } else {
            ggml_backend_tensor_get(g.right, result.data(), 0, sizeof(result));
            GGML_ASSERT(result == b);
        }
    };
    check(g.left->data, g.right, false);
    check(g.right->data, g.right, false);
    check(g.left->data, g.left, false);
    check((char *) g.left->data + sizeof(float), g.right, true);
    g.right->ne[0] = 1;
    g.right->ne[1] = 1;
    check(g.right->data, g.right, true);
    ctx.memcpy_async = memcpy_async;
}

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu) return 1;
    test_overlap(backend.get());
    test_graph actual(backend.get());
    test_graph reference(cpu.get());
    if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(device, actual.output)) return 1;
    const ggml_type saved = actual.right->type;
    actual.right->type = GGML_TYPE_Q8_0;
    const bool rejects = !ggml_backend_dev_supports_op(device, actual.output);
    actual.right->type = saved;
    if (!rejects) return 1;
    auto * root = ggml_new_tensor_2d(actual.ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * strided = ggml_view_2d(actual.ctx.get(), root, 4, 2, 8 * sizeof(float), 0);
    auto * unsupported = ggml_mul(actual.ctx.get(), strided, actual.right);
    if (ggml_backend_dev_supports_op(device, unsupported)) return 1;
    const std::array<float, 8> left = { 1, 2, 3, 4, -1, -2, -3, -4 };
    const std::array<float, 8> right = { 2, -1, 1, 3, 1, 2, 3, 4 };
    for (auto * graph : { &actual, &reference }) {
        ggml_backend_tensor_set(graph->left, left.data(), 0, sizeof(left));
        ggml_backend_tensor_set(graph->right, right.data(), 0, sizeof(right));
    }
    if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) return 1;
    std::array<float, 8> result{}, expected{};
    ggml_backend_tensor_get(actual.output, result.data(), 0, sizeof(result));
    ggml_backend_tensor_get(reference.output, expected.data(), 0, sizeof(expected));
    if (result != expected) return 1;
    test_graph inplace_actual(backend.get(), true);
    test_graph inplace_reference(cpu.get(), true);
    if (!inplace_actual.buffer || !inplace_reference.buffer ||
        !ggml_backend_dev_supports_op(device, inplace_actual.output)) return 1;
    for (auto * graph : { &inplace_actual, &inplace_reference }) {
        ggml_backend_tensor_set(graph->left, left.data(), 0, sizeof(left));
        ggml_backend_tensor_set(graph->right, right.data(), 0, sizeof(right));
    }
    if (ggml_backend_graph_compute(backend.get(), inplace_actual.graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu.get(), inplace_reference.graph) != GGML_STATUS_SUCCESS) return 1;
    ggml_backend_tensor_get(inplace_actual.output, result.data(), 0, sizeof(result));
    ggml_backend_tensor_get(inplace_reference.output, expected.data(), 0, sizeof(expected));
    if (result != expected) return 1;
    std::puts("mul: CPU comparison, inplace and unsupported dtype passed");
    return 0;
}
