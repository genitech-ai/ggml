#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Compares a copy against the CPU, including gaps inside the output view.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param ctx Context owning the graph.
 * @param result Allocated copy or cast node.
 * @return True when every byte agrees, allowing either sign of decoded zero.
 */
static bool compare_copy(ggml_backend_t device, ggml_backend_t cpu, ggml_context * ctx, ggml_tensor * result) {
    if (!ggml_backend_supports_op(device, result)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    auto * reference = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
    // Graph copying can drop the ggml_cast self-reference used by the CPU block decoder.
    if (result->src[1] == result && !reference->src[1]) {
        reference->src[1] = reference;
    }
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<uint8_t> expected(ggml_nbytes(result)), actual(expected.size());
    if (cpu_ok) {
        ggml_backend_tensor_get(reference, expected.data(), 0, expected.size());
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    if (ggml_is_quantized(result->src[0]->type) && result->type == GGML_TYPE_F32) {
        for (size_t i = 0; i < actual.size(); i += sizeof(float)) {
            float x, y;
            std::memcpy(&x, actual.data() + i, sizeof(x));
            std::memcpy(&y, expected.data() + i, sizeof(y));
            if (x != y) {
                std::fprintf(stderr, "CPY decode mismatch at byte %zu: %g vs %g\n", i, x, y);
                return false;
            }
        }
        return true;
    }
    return actual == expected;
}

/**
 * @brief Exercises saturation, ties, signed zeros and integer truncation.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param type Destination scalar type.
 * @return True for an exact CPU match.
 */
static bool check_cast(ggml_backend_t device, ggml_backend_t cpu, ggml_type type) {
    std::vector<float> values = { -500, -448, -1.75f, -0.0f, 0.0f, 1.0625f, 1.1875f, 448, 500 };
    if (type == GGML_TYPE_F8_E4M3) {
        values.insert(values.end(), { -INFINITY, INFINITY, NAN, 1.0f / 512 });
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * src = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, values.size());
    auto * result = ggml_cast(ctx.get(), src, type);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    ggml_backend_tensor_set(src, values.data(), 0, ggml_nbytes(src));
    return compare_copy(device, cpu, ctx.get(), result);
}

/**
 * @brief Verifies raw block copies and decoding from offset, padded rows.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param type Quantized source format.
 * @param raw Copy complete blocks instead of decoding them.
 * @param padded Use padded source and destination views.
 * @return True if all blocks and padding agree with the CPU.
 */
static bool check_blocks(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, bool raw, bool padded) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * data = ggml_new_tensor_3d(ctx.get(), type, padded ? 96 : 64, 3, 2);
    auto * src = padded ? ggml_view_3d(ctx.get(), data, 64, 3, 2, data->nb[1], data->nb[2], data->nb[0]) : data;
    auto * target = ggml_new_tensor_2d(ctx.get(), raw ? type : GGML_TYPE_F32, padded ? 128 : 96, 4);
    auto * view = padded ? ggml_view_2d(ctx.get(), target, 96, 4, target->nb[1], 0) : target;
    auto * result = ggml_cpy(ctx.get(), src, view);
    auto * cast = raw ? nullptr : ggml_cast(ctx.get(), src, GGML_TYPE_F32);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    std::vector<float> values(ggml_nelements(data));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int(i * 13 % 37) - 18) * float(1 + i / 32) / 8;
    }
    std::vector<uint8_t> encoded(ggml_nbytes(data)), sentinel(ggml_nbytes(target), 0x55);
    ggml_get_type_traits(type)->from_float_ref(values.data(), encoded.data(), values.size());
    ggml_backend_tensor_set(data, encoded.data(), 0, encoded.size());
    ggml_backend_tensor_set(target, sentinel.data(), 0, sentinel.size());
    if (!compare_copy(device, cpu, ctx.get(), result)) {
        return false;
    }
    return raw || compare_copy(device, cpu, ctx.get(), cast);
}

/**
 * @brief Checks changed row boundaries, padding and overlapping snapshots.
 *
 * @param device AllSpark backend.
 * @param offset Destination offset in floats, zero for an identical view.
 * @param padded Use a separate destination with gaps between rows.
 * @return True if the entire backing tensor matches the expected snapshot.
 */
static bool check_view(ggml_backend_t device, int offset, bool padded) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * data = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
    auto * target = padded ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32) : data;
    auto * src = ggml_view_2d(ctx.get(), data, 8, 3, 8 * sizeof(float), 0);
    auto * dst = padded ? ggml_view_2d(ctx.get(), target, 6, 4, 8 * sizeof(float), sizeof(float))
                        : ggml_view_2d(ctx.get(), target, 8, 3, 8 * sizeof(float), offset * sizeof(float));
    auto * result = ggml_cpy(ctx.get(), src, dst);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, result)) {
        return false;
    }
    std::vector<uint32_t> input(32), actual(32);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 0x7fc00001u + i;
    }
    input[1] = 0x80000000u;
    auto expected = input;
    ggml_backend_tensor_set(data, input.data(), 0, ggml_nbytes(data));
    if (padded) {
        std::fill(expected.begin(), expected.end(), 0x55555555u);
        ggml_backend_tensor_set(target, expected.data(), 0, ggml_nbytes(target));
    }
    for (int i = 0; i < 24; ++i) {
        expected[padded ? 1 + i / 6 * 8 + i % 6 : offset + i] = input[i];
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(target, actual.data(), 0, ggml_nbytes(target));
    return actual == expected;
}

/**
 * @brief Checks conversion at mismatched row boundaries and untouched padding.
 * @param device AllSpark backend.
 * @return True if the full destination, including its gaps, matches.
 */
static bool check_strided_cast(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * data = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 5, 4);
    auto * target = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 4, 6);
    auto * src = ggml_view_2d(ctx.get(), data, 3, 4, data->nb[1], sizeof(float));
    auto * dst = ggml_view_2d(ctx.get(), target, 2, 6, target->nb[1], sizeof(ggml_fp16_t));
    auto * result = ggml_cpy(ctx.get(), src, dst);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, result)) {
        return false;
    }
    std::vector<float> values(20);
    std::vector<ggml_fp16_t> expected(24, ggml_fp32_to_fp16(-1.0f)), actual(expected.size());
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(i) / 7;
    }
    ggml_backend_tensor_set(data, values.data(), 0, ggml_nbytes(data));
    ggml_backend_tensor_set(target, expected.data(), 0, ggml_nbytes(target));
    for (int i = 0; i < 12; ++i) {
        expected[1 + i / 2 * 4 + i % 2] = ggml_fp32_to_fp16(values[1 + i / 3 * 5 + i % 3]);
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(target, actual.data(), 0, ggml_nbytes(target));
    return actual == expected;
}

/**
 * @brief Rejects unsafe writable layouts and unsupported conversions.
 * @param device AllSpark backend.
 * @return True if all invalid copies are rejected.
 */
static bool check_support(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 64, 4);
    auto * dst = ggml_dup_tensor(ctx.get(), src);
    auto * overlap = ggml_view_2d(ctx.get(), dst, 64, 4, 0, 0);
    auto * result = ggml_cpy(ctx.get(), src, dst);
    bool ok = ggml_backend_supports_op(device, result);
    ok &= !ggml_backend_supports_op(device, ggml_cpy(ctx.get(), src, overlap));
    ok &= !ggml_backend_supports_op(device, ggml_cast(ctx.get(), src, GGML_TYPE_Q4_0));
    src->nb[1] = SIZE_MAX;
    return ok && !ggml_backend_supports_op(device, result);
}

/**
 * @brief Schedules zero-row state updates on a preallocated device cache.
 * @param device AllSpark backend owning the cache.
 * @param cpu Fallback backend in the scheduler.
 * @return True if the empty operations leave the entire cache unchanged.
 */
static bool check_empty_state(ggml_backend_t device, ggml_backend_t cpu) {
    constexpr int64_t width = 30720;
    ggml_context_ptr storage(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * state = ggml_new_tensor_2d(storage.get(), GGML_TYPE_F32, width, 1);
    auto * ids = ggml_new_tensor_1d(storage.get(), GGML_TYPE_I32, 1);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(storage.get(), device));
    if (!buffer) return false;
    std::vector<float> before(width, 3.5f), after(width);
    ggml_backend_tensor_set(state, before.data(), 0, ggml_nbytes(state));

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * fill = ggml_fill_inplace(ctx.get(), ggml_view_1d(ctx.get(), state, 0, 0), 0.0f);
    auto * rows = ggml_get_rows(ctx.get(), state, ggml_view_1d(ctx.get(), ids, 0, 0));
    auto * tail = ggml_view_2d(ctx.get(), state, width, 0, state->nb[1], ggml_nbytes(state));
    auto * copy = ggml_cpy(ctx.get(), rows, tail);
    auto * graph = ggml_new_graph(ctx.get());
    for (auto * node : { fill, rows, copy }) {
        if (!ggml_is_empty(node) || !ggml_backend_supports_op(device, node)) return false;
        ggml_build_forward_expand(graph, node);
    }
    ggml_tensor invalid = *copy;
    invalid.src[0] = state;
    if (ggml_backend_supports_op(device, &invalid)) return false;

    ggml_backend_t backends[] = { device, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph) ||
        ggml_backend_sched_get_tensor_backend(sched.get(), rows) != device ||
        ggml_backend_sched_get_tensor_backend(sched.get(), copy) != device ||
        ggml_backend_sched_get_tensor_backend(sched.get(), fill) != device ||
        ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(state, after.data(), 0, ggml_nbytes(state));
    return before == after;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu || !check_empty_state(device.get(), cpu.get()) ||
        !check_support(device.get()) || !check_view(device.get(), 0, false) ||
        !check_view(device.get(), 3, false) || !check_view(device.get(), 0, true) || !check_strided_cast(device.get())) {
        std::fprintf(stderr, "CPY support, overlap or padding check failed\n");
        return 1;
    }
    for (auto type : { GGML_TYPE_F8_E4M3, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32 }) {
        if (!check_cast(device.get(), cpu.get(), type)) {
            std::fprintf(stderr, "CPY cast to %s failed\n", ggml_type_name(type));
            return 1;
        }
    }
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0 }) {
        for (bool raw : { false, true }) {
            for (bool padded : { false, true }) {
                if (!check_blocks(device.get(), cpu.get(), type, raw, padded)) {
                    std::fprintf(stderr, "CPY %s raw=%d padded=%d failed\n", ggml_type_name(type), raw, padded);
                    return 1;
                }
            }
        }
    }
    std::printf("CPY: empty state graph, scalar casts, aliases, padded views and block copies passed\n");
    return 0;
}
