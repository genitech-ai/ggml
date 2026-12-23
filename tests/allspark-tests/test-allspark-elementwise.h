#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"
#include "test-allspark-compare.h"

#include <cstdio>

// These tests inspect one submission before synchronizing its stream.
static inline const auto & submitted_ops(const ggml_backend_allspark_context & ctx) {
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache && !ctx.graph_cache->lru.empty() && ctx.graph_cache->lru.front().resources->pending) {
        return ctx.graph_cache->lru.front().resources->ops;
    }
#endif
    return ctx.inflight;
}

struct test_backends {
    ggml_backend_ptr device{ggml_backend_init_by_name("allspark:0", nullptr)};
    ggml_backend_ptr cpu{ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)};
};

static size_t element_offset(const ggml_tensor * t, int64_t index) {
    int64_t i0, i1, i2, i3;
    ggml_unravel_index(t, index, &i0, &i1, &i2, &i3);
    return i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
}

static std::vector<uint8_t> read_storage(const ggml_tensor * t) {
    std::vector<uint8_t> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    return bytes;
}

static std::vector<float> read_values(const ggml_tensor * t) {
    const auto bytes = read_storage(t);
    std::vector<float> values(ggml_nelements(t));
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        const uint8_t * ptr = bytes.data() + element_offset(t, i);
        if (t->type == GGML_TYPE_F32) {
            memcpy(&values[i], ptr, sizeof(float));
        } else if (t->type == GGML_TYPE_F16) {
            ggml_fp16_t value;
            memcpy(&value, ptr, sizeof(value));
            values[i] = ggml_fp16_to_fp32(value);
        } else {
            ggml_bf16_t value;
            memcpy(&value, ptr, sizeof(value));
            values[i] = ggml_bf16_to_fp32(value);
        }
    }
    return values;
}

static void set_values(ggml_tensor * t, const std::vector<float> & values) {
    GGML_ASSERT(!values.empty());
    ggml_tensor * root = t->view_src ? t->view_src : t;
    std::vector<uint8_t> bytes(ggml_nbytes(root), 0xa5);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        uint8_t * ptr = bytes.data() + t->view_offs + element_offset(t, i);
        const float value = values[i % values.size()];
        if (t->type == GGML_TYPE_F32) {
            memcpy(ptr, &value, sizeof(value));
        } else if (t->type == GGML_TYPE_F16) {
            const auto half = ggml_fp32_to_fp16(value);
            memcpy(ptr, &half, sizeof(half));
        } else {
            const auto half = ggml_fp32_to_bf16(value);
            memcpy(ptr, &half, sizeof(half));
        }
    }
    ggml_backend_tensor_set(root, bytes.data(), 0, bytes.size());
}

static ggml_tensor * padded_input(ggml_context * ctx, ggml_type type, int64_t cols, int64_t rows) {
    auto * root = ggml_new_tensor_2d(ctx, type, cols + 3, rows);
    return ggml_view_2d(ctx, root, cols, rows, root->nb[1], ggml_type_size(type));
}

// Check backend-specific values exactly, including NaNs and the sign of zero.
static inline bool check_unary_values(ggml_backend_t backend, ggml_unary_op op, ggml_type type,
        bool inplace, bool padded, const std::vector<float> & values, const std::vector<float> & reference) {
    GGML_ASSERT(!values.empty() && values.size() == reference.size());
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = padded ? padded_input(ctx.get(), type, 17, 3) : ggml_new_tensor_2d(ctx.get(), type, 17, 3);
    auto * output = inplace ? ggml_unary_inplace(ctx.get(), input, op) : ggml_unary(ctx.get(), input, op);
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
    auto actual = read_values(output);
    std::vector<float> expected(actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = reference[i % reference.size()];
    }
    const auto result = allspark_compare(actual, expected);
    if (!result.passed(0.0)) {
        std::fprintf(stderr, "%s %s %s inplace=%d padded=%d at %zu: got %g, expected %g\n",
                ggml_backend_name(backend), ggml_op_desc(output), ggml_type_name(type), inplace, padded,
                result.index, result.actual, result.expected);
        return false;
    }
    return true;
}

// Copy the graph before execution so the CPU sees the same rounded inputs,
// even when the device output overlaps a source.
template <class Op>
static bool check_elementwise(const test_backends & backends, const char * name, ggml_context * ctx,
        ggml_tensor * dst, const std::vector<float> & a, const std::vector<float> & b = {},
        ggml_tensor * alias = nullptr, size_t offset = 0) {
    ggml_backend_t backend = backends.device.get();
    ggml_tensor * src = dst->src[0];
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, dst);
    printf("AllSpark %s: %s %s layout=%s inplace=%d\n", ggml_op_desc(dst), name, ggml_type_name(dst->type),
           ggml_is_contiguous(src) && (!dst->src[1] || ggml_is_contiguous(dst->src[1])) ? "dense" : "strided",
           dst->view_src != nullptr);
    if (!ggml_backend_supports_op(backend, dst) || !ggml_are_same_shape(src, dst) || src->type != dst->type) {
        return false;
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer) {
        return false;
    }
    set_values(src, a);
    if (dst->src[1]) {
        set_values(dst->src[1], b);
    }
    auto copy = ggml_backend_graph_copy(backends.cpu.get(), graph);
    if (!copy.buffer) {
        return false;
    }
    const bool computed = ggml_backend_graph_compute(backends.cpu.get(), copy.graph) == GGML_STATUS_SUCCESS;
    auto * ref = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    auto expected = computed ? read_values(ref) : std::vector<float>{};
    ggml_backend_graph_copy_free(copy);
    if (!computed) {
        return false;
    }
    if (dst->op == GGML_OP_CLAMP) {
        allspark_clamp_reference(dst, read_values(src), expected);
    }

    // The alias is device-only. Keep the reference free of partial writes.
    if (alias) {
        GGML_ASSERT(offset + ggml_nbytes(dst) <= ggml_nbytes(alias));
        dst->data = (char *) alias->data + offset;
    }
    auto * storage = alias ? alias : dst->view_src;
    auto guards = storage ? read_storage(storage) : std::vector<uint8_t>{};
    auto & state = *static_cast<ggml_backend_allspark_context *>(backend->context);
    const bool queued = ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS;
    const auto & ops = submitted_ops(state);
    const bool dispatched = ops.size() == 1 &&
        std::holds_alternative<std::unique_ptr<Op>>(ops.front()->op);
    ggml_backend_synchronize(backend);
    if (!queued || !dispatched || !state.inflight.empty()) {
        fprintf(stderr, "%s: unexpected ACLIB dispatch or incomplete submission\n", name);
        return false;
    }
    if (storage) {
        const auto bytes = read_storage(storage);
        for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
            const size_t pos = (alias ? offset : dst->view_offs) + element_offset(dst, i);
            memcpy(guards.data() + pos, bytes.data() + pos, ggml_type_size(dst->type));
        }
        if (bytes != guards) {
            fprintf(stderr, "%s: modified data outside the output view\n", name);
            return false;
        }
    }
    auto actual = read_values(dst);
    const auto result = allspark_compare(actual, expected);
    if (result.finite == 0 && result.passed()) {
        printf("  finite=0 NMSE=n/a (all special values matched)\n");
    } else {
        printf("  finite=%zu NMSE=%g limit=%g\n", result.finite, result.error, default_max_nmse_err);
    }
    if (!result.passed()) {
        fprintf(stderr, "%s: mismatch at %zu, actual=%g expected=%g\n",
                name, result.index, result.actual, result.expected);
        return false;
    }
    return true;
}
