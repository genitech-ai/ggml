#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef GGML_ALLSPARK_USE_GRAPH
/**
 * @brief Compares alternating inputs against two eager executions on the same device.
 *
 * @param backend Graph-enabled stream under test.
 * @param eager Reference stream synchronized before each asynchronous batch.
 * @param ctx Context holding the tensors and graph.
 * @param input Dense input or index tensor with a fixed address across launches.
 * @param output Result of the computation to capture.
 */
static void test_replay(ggml_backend_t backend, ggml_backend_t eager, ggml_context * ctx,
        ggml_tensor * input, ggml_tensor * output) {
    auto & state = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & cache = *state.graph_cache;
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    const size_t bypasses = cache.bypasses;
    const char * name = ggml_op_desc(output);
    std::fprintf(stderr, "AllSpark graph: %s begin\n", name);
    GGML_ASSERT(ggml_backend_supports_op(backend, output));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buffer);

    using bytes = std::vector<uint8_t>;
    const size_t size = ggml_nbytes(output);
    const bytes poison(size, 0xa5);
    auto * other = output->src[1] == input ? output->src[0] : output->src[1];
    if (other && other->data != output->data) {
        if (other->type == GGML_TYPE_I32) {
            const int32_t ids[] = { 3, 1 };
            GGML_ASSERT(ggml_nbytes(other) == sizeof(ids));
            ggml_backend_tensor_set(other, ids, 0, sizeof(ids));
        } else if (other->type == GGML_TYPE_F32) {
            std::vector<float> values(ggml_nelements(other), 0.5f);
            ggml_backend_tensor_set(other, values.data(), 0, ggml_nbytes(other));
        } else {
            std::vector<float> values(ggml_nelements(other));
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = float(int(i * 13 % 37) - 18) * (1 + (i / 32) % 11) / 8;
            }
            bytes encoded(ggml_nbytes(other));
            ggml_get_type_traits(other->type)->from_float_ref(values.data(), encoded.data(), values.size());
            ggml_backend_tensor_set(other, encoded.data(), 0, encoded.size());
        }
    }
    std::array<bytes, 2> data, expected;
    for (size_t k = 0; k < data.size(); ++k) {
        data[k].resize(ggml_nbytes(input));
        if (input->type == GGML_TYPE_I32) {
            std::vector<int32_t> ids(ggml_nelements(input));
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = (i + k) % other->ne[1];
            }
            std::memcpy(data[k].data(), ids.data(), data[k].size());
        } else {
            GGML_ASSERT(input->type == GGML_TYPE_F32);
            std::vector<float> values(ggml_nelements(input));
            for (size_t i = 0; i < values.size(); ++i) {
                const int v = int((i + k * 11) % 23);
                values[i] = output->op == GGML_OP_LOG ? (v + 1) * 0.125f : (v - 10) * 0.125f;
            }
            if (output->op == GGML_OP_SOLVE_TRI) {
                values = { 2, 0, 0, 1, 3, 0, 1, 2, 4 + float(k) };
            }
            std::memcpy(data[k].data(), values.data(), data[k].size());
        }
        ggml_backend_tensor_set(input, data[k].data(), 0, data[k].size());
        ggml_backend_tensor_set(output, poison.data(), 0, size);
        GGML_ASSERT(ggml_backend_graph_compute(eager, graph) == GGML_STATUS_SUCCESS);
        expected[k].resize(size);
        ggml_backend_tensor_get(output, expected[k].data(), 0, size);
    }
    GGML_ASSERT(output->op == GGML_OP_FILL || expected[0] != expected[1]);

    constexpr size_t rounds = 8;
    std::vector<bytes> results(rounds, bytes(size));
    for (size_t i = 0; i < rounds; ++i) {
        ggml_backend_tensor_set_async(backend, input, data[i % 2].data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set_async(backend, output, poison.data(), 0, size);
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get_async(backend, output, results[i].data(), 0, size);
    }
    GGML_ASSERT(state.inflight.empty() && state.inflight_graphs.size() == 1);
    ggml_backend_synchronize(backend);
    for (size_t i = 0; i < rounds; ++i) {
        GGML_ASSERT(results[i] == expected[i % 2]);
    }

    const auto & resources = *cache.lru.front().resources;
    for (const auto * block : resources.blocks) {
        GGML_ASSERT(!block->used && block->graph_refs && block->graph_temporary == (block != resources.workspace));
    }
    const size_t allocations = state.pool.stats.new_allocations;
    // No transfers or host waits between consecutive launches.
    constexpr size_t burst = 128;
    ggml_backend_tensor_set(output, poison.data(), 0, size);
    // The first submission may read indices. A continuous replay must not wait.
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    const auto wait = state.synchronize_stream;
    state.synchronize_stream = [](rtStream_t) { return rtErrorInvalidValue; };
    for (size_t i = 1; i < burst; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
    }
    state.synchronize_stream = wait;
    GGML_ASSERT(state.inflight_graphs.size() == 1 && cache.captures == captures + 1);
    GGML_ASSERT(cache.bypasses == bypasses && cache.hits == hits + rounds + burst - 1);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(output, results.front().data(), 0, size);
    GGML_ASSERT(state.pool.stats.new_allocations == allocations);
    GGML_ASSERT(results.front() == expected.back() && state.inflight_graphs.empty());
    if (output->op == GGML_OP_GET_ROWS || output->op == GGML_OP_SET_ROWS) {
        auto * ids = output->src[1];
        const int32_t invalid = -1;
        const size_t launches = cache.launches;
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set_async(backend, ids, &invalid, 0, sizeof(invalid));
        ggml_backend_tensor_set_async(backend, output, poison.data(), 0, size);
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_FAILED);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(output, results.front().data(), 0, size);
        GGML_ASSERT(results.front() == poison && cache.launches == launches + 1);

        if (output->op == GGML_OP_SET_ROWS) {
            // The second update must win even after a unique-index scatter was cached.
            const int32_t repeated[] = { 1, 1 };
            ggml_backend_tensor_set(ids, repeated, 0, sizeof(repeated));
            GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            GGML_ASSERT(cache.bypasses == bypasses + 1 && cache.launches == launches + 1);
            ggml_backend_tensor_get(output, results.front().data(), 0, size);
            auto ordered = poison;
            for (int64_t i = 0; i < output->ne[2]; ++i) {
                const size_t offset = i * output->nb[2] + output->nb[1];
                std::memcpy(ordered.data() + offset, expected.back().data() + offset, output->nb[1]);
            }
            GGML_ASSERT(results.front() == ordered);
        }
    }
    std::fprintf(stderr, "AllSpark graph: %s passed (%zu checked, %zu consecutive)\n", name, rounds, burst);
}

/**
 * @brief Distinguishes equally sized formats and scalar parameters at fixed addresses.
 *
 * @param backend Graph-enabled backend with room for all three entries.
 */
static void test_matching(ggml_backend_t backend) {
    auto & cache = *static_cast<ggml_backend_allspark_context *>(backend->context)->graph_cache;
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 8);
    auto * y = ggml_clamp(ctx.get(), x, -1.0f, 0.5f);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    const auto check = [&](ggml_type type, float upper) {
        x->type = y->type = type;
        ggml_set_op_params_f32(y, 1, upper);
        const auto encode = [type](float value) {
            return type == GGML_TYPE_F16 ? ggml_fp32_to_fp16(value) : ggml_fp32_to_bf16(value).bits;
        };
        std::array<uint16_t, 8> values;
        values.fill(encode(2.0f));
        ggml_backend_tensor_set(x, values.data(), 0, sizeof(values));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, values.data(), 0, sizeof(values));
        for (auto value : values) {
            GGML_ASSERT(value == encode(upper));
        }
    };
    check(GGML_TYPE_F16, 0.5f);
    check(GGML_TYPE_BF16, 0.5f);
    check(GGML_TYPE_BF16, 1.0f);
    check(GGML_TYPE_F16, 0.5f);
    GGML_ASSERT(cache.captures == captures + 3 && cache.hits == hits + 1);
    std::puts("AllSpark graph: dtype and parameter matching passed");
}

/**
 * @brief Reuses an expired intermediate address in a graph with row-wise tasks.
 *
 * @param backend Graph-enabled backend used for capture and replay.
 */
static void test_mixed_graph(ggml_backend_t backend) {
    auto & cache = *static_cast<ggml_backend_allspark_context *>(backend->context)->graph_cache;
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * y = ggml_dup_tensor(ctx.get(), x);
    auto * diff = ggml_sub(ctx.get(), x, y);
    auto * square = ggml_sqr(ctx.get(), diff);
    auto * output = ggml_elu(ctx.get(), square);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    output->data = diff->data;
    std::array<float, 24> input, result;
    input.fill(1.0f);
    ggml_backend_tensor_set(y, input.data(), 0, sizeof(input));
    for (int i = 0; i < 3; ++i) {
        input.fill(float(i + 2));
        ggml_backend_tensor_set(x, input.data(), 0, sizeof(input));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        for (float v : result) {
            GGML_ASSERT(v == (i + 1)*(i + 1));
        }
    }
    GGML_ASSERT(cache.captures == captures + 1 && cache.hits == hits + 2);
    GGML_ASSERT(cache.lru.front().nodes.size() == 3 && cache.lru.front().resources->ops.size() == 3);
    std::puts("AllSpark graph: mixed operators and intermediate reuse passed");
}


/**
 * @brief Exercises address reuse and the single-axis ROLL fallback.
 *
 * @param backend Graph-enabled backend used for both routes.
 */
static void test_roll_reuse(ggml_backend_t backend) {
    auto & cache = *static_cast<ggml_backend_allspark_context *>(backend->context)->graph_cache;
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    const size_t bypasses = cache.bypasses;
    constexpr int width = 64;
    constexpr int rows = 8;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    ggml_set_input(input);
    auto * output = input;
    auto * graph = ggml_new_graph(ctx.get());
    for (int i = 1; i <= 6; ++i) {
        output = ggml_roll(ctx.get(), output, i, 1, 0, 0);
    }
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc.get(), graph));
    for (auto * node = output; node != input; node = node->src[0]) {
        GGML_ASSERT(node->data != node->src[0]->data);
    }

    std::array<float, width * rows> values, result;
    for (int vertical : { 1, 0, 1 }) {
        int shift = 0;
        for (auto * node = output; node != input; node = node->src[0]) {
            ggml_set_op_params_i32(node, 1, vertical);
            shift += ggml_get_op_params_i32(node, 0);
        }
        for (int i = 0; i < width * rows; ++i) {
            values[i] = float(i + vertical);
        }
        ggml_backend_tensor_set(input, values.data(), 0, sizeof(values));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        for (int i = 0; i < width * rows; ++i) {
            const int row = (i / width + rows - 6 * vertical) % rows;
            const int col = (i % width + width - shift) % width;
            GGML_ASSERT(result[i] == values[row * width + col]);
        }
    }
    GGML_ASSERT(cache.captures == captures + 1 && cache.hits == hits + 1 && cache.bypasses == bypasses + 1);
    std::puts("AllSpark graph: ROLL reuse and single-axis fallback passed");
}


/**
 * @brief Reuses conversion and decode buffers across two in-flight graphs.
 *
 * A one-entry cache evicts the first executable before stream completion.
 * The second graph must preserve both outputs and share the same pool blocks.
 */
static void test_temporary_reuse() {
    ggml_backend_ptr backend(ggml_backend_init_by_name("allspark:0", "graph=on,graph_cache_capacity=1,pool_cache_limit_mib=0"));
    GGML_ASSERT(backend);
    auto & state = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & cache = *state.graph_cache;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * table = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 32, 4);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 32, 2);
    ggml_cgraph * graphs[2];
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 2);
    ggml_tensor * outputs[2];
    for (int i = 0; i < 2; ++i) {
        graphs[i] = ggml_new_graph(ctx.get());
        // The second graph must not synchronize to read fresh indices before eviction.
        auto * input = i == 0 ? ggml_get_rows(ctx.get(), table, ids) :
            ggml_cast(ctx.get(), ggml_view_2d(ctx.get(), table, 32, 2, table->nb[1], 2 * table->nb[1]), GGML_TYPE_F32);
        outputs[i] = ggml_mul_mat(ctx.get(), weights, input);
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    GGML_ASSERT(buffer);
    std::array<float, 128> values;
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(1 + i / 32);
    }
    std::vector<uint8_t> encoded(ggml_nbytes(table));
    ggml_get_type_traits(table->type)->from_float_ref(values.data(), encoded.data(), values.size());
    ggml_backend_tensor_set(table, encoded.data(), 0, encoded.size());
    std::array<ggml_fp16_t, 64> ones;
    ones.fill(ggml_fp32_to_fp16(1.0f));
    ggml_backend_tensor_set(weights, ones.data(), 0, sizeof(ones));
    const int32_t rows[2][2] = { { 0, 1 }, { 2, 3 } };
    ggml_backend_tensor_set(ids, rows[0], 0, sizeof(rows[0]));
    for (auto * graph : graphs) {
        for (int i = 0; i < 4; ++i) {
            GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), graph) == GGML_STATUS_SUCCESS);
        }
    }
    GGML_ASSERT(cache.captures == 2 && cache.hits == 6 && cache.evictions == 1);
    GGML_ASSERT(state.inflight_graphs.size() == 2 && state.pool.blocks.size() >= 3);
    for (const auto & block : state.pool.blocks) {
        GGML_ASSERT(block->graph_refs == 2 && !block->used);
    }
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(state.pool.stats.graph_bytes == state.pool.stats.reserved_bytes);
    for (int i = 0; i < 2; ++i) {
        std::array<float, 4> result;
        ggml_backend_tensor_get(outputs[i], result.data(), 0, sizeof(result));
        for (int j = 0; j < 4; ++j) {
            GGML_ASSERT(result[j] == 32 * (1 + rows[i][j / 2]));
        }
    }
    buffer.reset();
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(cache.lru.empty() && state.pool.blocks.empty() && !state.pool.stats.graph_bytes);
    std::puts("AllSpark graph: batched decode, conversion and in-flight eviction passed");
}

/**
 * @brief Runs direct device paths with a fresh allocation for each graph.
 *
 * @return Zero after all capture and replay checks pass.
 */
int main() {
    ggml_backend_ptr backend(ggml_backend_init_by_name("allspark:0", "graph=on"));
    ggml_backend_ptr eager(ggml_backend_init_by_name("allspark:0", "graph=off"));
    GGML_ASSERT(backend && eager);
    const auto run = [&](auto build) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
        auto * y = build(ctx.get(), x);
        test_replay(backend.get(), eager.get(), ctx.get(), x, y);
    };
    for (auto op : { GGML_UNARY_OP_ABS, GGML_UNARY_OP_NEG, GGML_UNARY_OP_SGN, GGML_UNARY_OP_EXP,
            GGML_UNARY_OP_EXPM1, GGML_UNARY_OP_FLOOR, GGML_UNARY_OP_CEIL, GGML_UNARY_OP_TRUNC,
            GGML_UNARY_OP_ELU, GGML_UNARY_OP_GELU, GGML_UNARY_OP_GELU_ERF, GGML_UNARY_OP_HARDSIGMOID,
            GGML_UNARY_OP_HARDSWISH, GGML_UNARY_OP_RELU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_SILU,
            GGML_UNARY_OP_SOFTPLUS, GGML_UNARY_OP_TANH }) {
        run([op](auto * c, auto * x) { return ggml_unary(c, x, op); });
    }
    run([](auto * c, auto * x) { return ggml_sub(c, x, ggml_dup_tensor(c, x)); });
    run([](auto * c, auto * x) { return ggml_div(c, x, ggml_dup_tensor(c, x)); });
    run(ggml_sqr);
    run(ggml_sin);
    run(ggml_cos);
    run(ggml_log);
    run([](auto * c, auto * x) { return ggml_clamp(c, x, -0.5f, 0.5f); });
    run([](auto * c, auto * x) { return ggml_leaky_relu(c, x, 0.25f, false); });
    run(ggml_swiglu);
    run(ggml_mean);
    run(ggml_sum);
    run([](auto * c, auto * x) { return ggml_argsort(c, x, GGML_SORT_ORDER_DESC); });
    run([](auto * c, auto * x) { return ggml_l2_norm(c, x, 1e-6f); });
    run(ggml_soft_max);
    run([](auto * c, auto * x) { return ggml_cont(c, ggml_transpose(c, x)); });
    run([](auto * c, auto * x) { return ggml_fill(c, x, 2.5f); });
    run([](auto * c, auto * x) { return ggml_pad(c, x, 2, 1, 0, 0); });
    run([](auto * c, auto * x) { return ggml_pad_reflect_1d(c, x, 1, 2); });
    run([](auto * c, auto * x) { return ggml_repeat_4d(c, x, 16, 3, 1, 1); });
    run([](auto * c, auto * x) { return ggml_roll(c, x, 1, -1, 0, 0); });
    run([](auto * c, auto *& x) {
        x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, 3);
        return ggml_solve_tri(c, x, ggml_new_tensor_2d(c, GGML_TYPE_F32, 2, 3), true, true, false);
    });
    run([](auto * c, auto *& x) {
        x = ggml_new_tensor_3d(c, GGML_TYPE_F32, 8, 4, 2);
        return ggml_ssm_conv(c, x, ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, 4));
    });
    run(ggml_cumsum);
    run([](auto * c, auto * x) { return ggml_concat(c, x, ggml_dup_tensor(c, x), 1); });
    run([](auto * c, auto * x) { return ggml_cpy(c, x, ggml_new_tensor_2d(c, GGML_TYPE_F16, 8, 3)); });
    run([](auto * c, auto * x) { return ggml_interpolate(c, x, 13, 5, 2, 1, GGML_SCALE_MODE_NEAREST); });
    run([](auto * c, auto *& x) {
        x = ggml_new_tensor_3d(c, GGML_TYPE_F32, 8, 2, 2);
        return ggml_set_rows(c, ggml_new_tensor_3d(c, GGML_TYPE_F16, 8, 5, 2), x,
                ggml_new_tensor_1d(c, GGML_TYPE_I32, 2));
    });
    run([](auto * c, auto *& x) {
        x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 5, 4);
        return ggml_out_prod(c, ggml_new_tensor_2d(c, GGML_TYPE_Q4_0, 32, 4), x);
    });
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        run([type](auto * c, auto *& x) {
            x = ggml_new_tensor_4d(c, GGML_TYPE_F32, 16, 4, 2, 2);
            return ggml_mul_mat(c, ggml_new_tensor_4d(c, type, 16, 3, 1, 2), x);
        });
    }
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        run([type](auto * c, auto *& x) {
            x = ggml_new_tensor_3d(c, GGML_TYPE_I32, 3, 2, 2);
            return ggml_get_rows(c, ggml_new_tensor_4d(c, type, 64, 5, 2, 2), x);
        });
    }
    test_temporary_reuse();
    test_matching(backend.get());
    test_mixed_graph(backend.get());
    test_roll_reuse(backend.get());
    return 0;
}

#else

/**
 * @brief Verifies that a build without Runtime graph support rejects replay.
 *
 * @return Zero after checking the explicit opt-in on a registered device.
 */
int main() {
    auto * device = ggml_backend_dev_by_name("allspark:0");
    GGML_ASSERT(device);
    GGML_ASSERT(!ggml_backend_dev_init(device, "graph=on"));
    std::puts("AllSpark graph: disabled build rejected graph=on");
    return 0;
}

#endif // GGML_ALLSPARK_USE_GRAPH
