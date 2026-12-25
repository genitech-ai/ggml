#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-allspark/allspark_ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

struct rope_case {
    int mode;
    int offset;
    std::array<int, 4> sections = { 2, 1, 1, 0 };
    bool inplace = false;
    bool padded = false;
    bool basic = false;
    bool truncate = true;
};

struct rope_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * storage;
    ggml_tensor * input;
    ggml_tensor * positions;
    ggml_tensor * factors;
    ggml_tensor * output;
    ggml_cgraph * graph;

    rope_graph(ggml_backend_t backend, ggml_type type, rope_case test, bool reference) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        GGML_ASSERT(ctx);
        storage = ggml_new_tensor_4d(ctx.get(), type, test.padded ? 16 : 12, 3, 4, 2);
        input = test.padded ? ggml_view_4d(ctx.get(), storage, 12, 3, 4, 2,
                storage->nb[1], storage->nb[2], storage->nb[3], 2 * ggml_type_size(type)) : storage;
        const bool multi = test.mode == GGML_ROPE_TYPE_IMROPE;
        positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, multi ? 16 : 4);
        // CPU builds a full head cache. Exercise the minimum valid divisor count on device.
        factors = test.basic ? nullptr : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, reference ? 6 : 4);
        if (test.basic) {
            output = ggml_rope(ctx.get(), input, positions, 12, test.mode);
        } else if (multi) {
            auto build = test.inplace ? ggml_rope_multi_inplace : ggml_rope_multi;
            output = build(ctx.get(), input, positions, factors, 8, test.sections.data(), test.mode,
                           512, 10000.0f, 0.75f, 0.5f, 1.1f, 32.0f, 1.0f);
        } else {
            auto build = test.inplace ? ggml_rope_ext_inplace : ggml_rope_ext;
            output = build(ctx.get(), input, positions, factors, 8, test.mode,
                           512, 10000.0f, 0.75f, 0.5f, 1.1f, 32.0f, 1.0f);
        }
        if (test.padded) {
            // Positions produced earlier on the same stream must be ready before D2H.
            output->src[1] = ggml_cont(ctx.get(), positions);
        }
        ggml_rope_set_offset(output, test.offset);
        ggml_rope_set_truncate(output, test.truncate);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        if (backend) {
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        }
    }
};

static bool test_rope(ggml_backend_t backend, ggml_backend_t cpu, ggml_backend_dev_t device,
                      ggml_type type, const rope_case & test) {
    rope_graph actual(backend, type, test, false);
    rope_graph reference(cpu, type, test, true);
    if (!actual.buffer || !reference.buffer) {
        fprintf(stderr, "ROPE buffer allocation failed\n");
        return false;
    }
    if (!ggml_backend_dev_supports_op(device, actual.output)) {
        fprintf(stderr, "ROPE unexpectedly rejected\n");
        return false;
    }
    const size_t bytes = ggml_type_size(type);
    const float atol = type == GGML_TYPE_F32 ? 1e-5f : type == GGML_TYPE_F16 ? 4e-3f : 3.2e-2f;
    const float rtol = type == GGML_TYPE_F32 ? 1e-5f : type == GGML_TYPE_F16 ? 2e-3f : 1.6e-2f;
    std::vector<uint8_t> original(ggml_nbytes(actual.storage));
    std::vector<uint8_t> storage(original.size());
    std::vector<uint8_t> result(ggml_nbytes(actual.output));
    for (int run = 0; run < 2; ++run) {
        for (int i = 0; i < ggml_nelements(reference.storage); ++i) {
            ggml_set_f32_1d(reference.storage, i, (i % 41 - 20) / 7.0f);
        }
        memcpy(original.data(), reference.storage->data, original.size());
        int32_t positions[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        float factors[] = { 0.9f, 1.0f, 1.05f, 1.1f, 1.0f, 1.0f };
        if (run) {
            positions[0] = -7;
            positions[1] = -7;
            positions[12] = 4095;
            factors[3] = 0.875f;
        }
        ggml_backend_tensor_set(actual.storage, original.data(), 0, original.size());
        ggml_backend_tensor_set(reference.positions, positions, 0, ggml_nbytes(reference.positions));
        ggml_backend_tensor_set_async(backend, actual.positions, positions, 0, ggml_nbytes(actual.positions));
        if (actual.factors) {
            ggml_backend_tensor_set(reference.factors, factors, 0, sizeof(factors));
            ggml_backend_tensor_set_async(backend, actual.factors, factors, 0, ggml_nbytes(actual.factors));
        }
        // Simulate allocator reuse of an input with no remaining consumers.
        const bool reuse = run == 1 && !test.inplace && !test.padded;
        if (reuse) {
            actual.output->data = actual.input->data;
        }
        auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
        const auto status = ggml_backend_graph_compute_async(backend, actual.graph);
        int rotations = 0;
        for (const auto & pending : ctx.inflight) {
            const auto * op = std::get_if<std::unique_ptr<allspark::aclib::RopeOp>>(&pending->op);
            if (op && *op) {
                ++rotations;
            }
        }
        ggml_backend_synchronize(backend);
        if (status != GGML_STATUS_SUCCESS || rotations != 1 || !ctx.inflight.empty() ||
            ggml_backend_graph_compute(cpu, reference.graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "ROPE graph compute failed\n");
            return false;
        }
        ggml_backend_tensor_get(actual.storage, storage.data(), 0, storage.size());
        ggml_backend_tensor_get(actual.output, result.data(), 0, result.size());
        ggml_tensor host = *actual.output;
        host.data = result.data();
        for (int i = 0; i < ggml_nelements(&host); ++i) {
            const float got = ggml_get_f32_1d(&host, i);
            const float expected = ggml_get_f32_1d(reference.output, i);
            const int col = i % 12;
            const size_t in = actual.input->view_offs + (i / 12) * actual.input->nb[1] + col * bytes;
            const size_t out = (i / 12) * host.nb[1] + col * bytes;
            const bool rotated = test.basic || (col >= test.offset && col < test.offset + 8);
            if (!std::isfinite(got) || !std::isfinite(expected) ||
                std::abs(got - expected) > atol + rtol * std::abs(expected) ||
                (!rotated && memcmp(result.data() + out, original.data() + in, bytes))) {
                fprintf(stderr, "ROPE run %d index %d got %g expected %g\n", run, i, got, expected);
                return false;
            }
            if ((test.inplace || reuse) && rotated) {
                memcpy(original.data() + in, result.data() + out, bytes);
            }
        }
        if (storage != original) {
            fprintf(stderr, "ROPE modified input or padding outside the write window\n");
            return false;
        }
    }
    return true;
}

static bool test_support(ggml_backend_dev_t device) {
    rope_graph node(nullptr, GGML_TYPE_F32, { GGML_ROPE_TYPE_IMROPE, 0 }, false);
    auto accepts = [&]() { return ggml_backend_dev_supports_op(device, node.output); };
    if (!accepts()) {
        return false;
    }
    const auto rejects = [&](int index, int value) {
        const int saved = node.output->op_params[index];
        node.output->op_params[index] = value;
        const bool rejected = !accepts();
        node.output->op_params[index] = saved;
        return rejected;
    };
    if (!rejects(1, 7) || !rejects(1, 14) || !rejects(2, GGML_ROPE_TYPE_VISION) ||
        !rejects(11, -1) || !rejects(15, 1) || !rejects(15, 6)) {
        return false;
    }
    node.positions->type = GGML_TYPE_F32;
    if (accepts()) {
        return false;
    }
    node.positions->type = GGML_TYPE_I32;
    node.positions->ne[0] = 4;
    if (accepts()) {
        return false;
    }
    node.positions->ne[0] = 16;
    node.factors->ne[0] = 3;
    if (accepts()) {
        return false;
    }
    node.factors->ne[0] = 4;
    node.output->nb[1] = 0;
    if (accepts()) {
        return false;
    }
    node.output->nb[1] = node.input->nb[1];
    node.input->type = GGML_TYPE_I32;
    if (accepts()) {
        return false;
    }
    node.input->type = GGML_TYPE_F32;
    std::fill_n(node.output->op_params + 11, 4, 0);
    return !accepts();
}

static bool test_failure_cleanup(ggml_backend_t backend) {
    rope_graph node(backend, GGML_TYPE_F32, { GGML_ROPE_TYPE_IMROPE, 2 }, false);
    if (!node.buffer) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto * saved = node.output->data;
    node.output->data = static_cast<char *>(node.input->data) + sizeof(float);
    const bool overlaps = ggml_backend_supports_op(backend, node.output);
    node.output->data = saved;
    if (overlaps) {
        return false;
    }

    fprintf(stderr, "ROPE injecting allocation and transfer errors for cleanup checks\n");
    const auto allocate = ctx.pool.malloc_device;
    ctx.pool.malloc_device = +[](void **, size_t) { return rtErrorMemoryAllocation; };
    const bool allocated = ggml_allspark_rope(ctx, node.output);
    ctx.pool.malloc_device = allocate;
    if (allocated || !ctx.inflight.empty()) {
        ggml_backend_synchronize(backend);
        return false;
    }

    // Fail the second transfer after the positions have already been queued.
    static decltype(ctx.memcpy_async) copy;
    static int calls;
    copy = ctx.memcpy_async;
    calls = 0;
    ctx.memcpy_async = +[](void * to, const void * from, size_t bytes, rtMemcpyKind kind, rtStream_t stream) {
        return ++calls == 2 ? rtErrorInvalidValue : copy(to, from, bytes, kind, stream);
    };
    const bool submitted = ggml_allspark_rope(ctx, node.output);
    ctx.memcpy_async = copy;
    const bool retained = !ctx.inflight.empty() && ctx.inflight.front()->host_buffer;
    ggml_backend_synchronize(backend);
    if (submitted || calls != 2 || !retained || !ctx.inflight.empty()) {
        return false;
    }
    for (const auto & block : ctx.pool.blocks) {
        if (block->used) {
            return false;
        }
    }
    return true;
}

static bool test_multi_f32(ggml_backend_t device, ggml_backend_t cpu, int mode, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 16, 2, 2);
    auto * positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    int sections[] = { 2, 1, 1, 0 };
    auto build = inplace ? ggml_rope_multi_inplace : ggml_rope_multi;
    auto * result = build(ctx.get(), input, positions, nullptr, 8, sections, mode,
                          512, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    if (!ggml_backend_supports_op(device, result)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(64);
    for (size_t index = 0; index < values.size(); ++index) values[index] = (int(index) - 31) / 9.0f;
    const int32_t pos[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    ggml_backend_tensor_set(positions, pos, 0, sizeof(pos));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(values.size()), actual(values.size());
    if (cpu_ok) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(reference);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double delta = actual[index] - expected[index];
        error += delta * delta;
        norm += double(expected[index]) * expected[index];
    }
    return norm > 0 && error / norm <= 1e-7;
}

int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!device || !cpu_device) {
        return 1;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    if (!backend || !cpu || !test_support(device)) {
        fprintf(stderr, "ROPE initialization or metadata checks failed\n");
        return 1;
    }
    if (!test_failure_cleanup(backend.get())) {
        fprintf(stderr, "ROPE failure cleanup checks failed\n");
        return 1;
    }
    for (int mode : { GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_VISION }) for (bool inplace : { false, true }) {
        if (!test_multi_f32(backend.get(), cpu.get(), mode, inplace)) {
            fprintf(stderr, "ROPE multi mode=%d inplace=%d failed\n", mode, inplace);
            return 1;
        }
    }
    const rope_case cases[] = {
        { GGML_ROPE_TYPE_NORMAL, 0 },
        { GGML_ROPE_TYPE_NORMAL, 2 },
        { GGML_ROPE_TYPE_NEOX, 0 },
        { GGML_ROPE_TYPE_NEOX, 2 },
        { GGML_ROPE_TYPE_IMROPE, 0 },
        { GGML_ROPE_TYPE_IMROPE, 2 },
        { GGML_ROPE_TYPE_IMROPE, 2, { 1, 2, 1, 0 }, true, true },
        { GGML_ROPE_TYPE_IMROPE, 4, { 1, 1, 0, 0 }, false, true },
        { GGML_ROPE_TYPE_IMROPE, 0, { 0, 1, 1, 2 }, true, false, false, false },
        { GGML_ROPE_TYPE_NORMAL, 0, {}, false, false, true },
        { GGML_ROPE_TYPE_NEOX, 0, {}, false, true, true },
    };
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (const auto & test : cases) {
            if (!test_rope(backend.get(), cpu.get(), device, type, test)) {
                fprintf(stderr, "ROPE %s mode=%d offset=%d inplace=%d padded=%d\n", ggml_type_name(type),
                        test.mode, test.offset, test.inplace, test.padded);
                return 1;
            }
        }
        printf("ROPE %s: %zu cases passed twice\n", ggml_type_name(type), sizeof(cases) / sizeof(cases[0]));
    }
    return 0;
}
