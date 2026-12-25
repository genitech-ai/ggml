#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"

#include <cstdio>
#include <vector>

/**
 * @brief Initializes a table with distinct rows and per-block value ranges.
 *
 * @param table Dense backing tensor, including any padding around the view.
 */
static void init_table(ggml_tensor * table) {
    const int64_t count = ggml_nelements(table);
    if (table->type == GGML_TYPE_I32) {
        std::vector<int32_t> values(count);
        for (int64_t i = 0; i < count; ++i) {
            values[i] = (i % 2 ? -1 : 1) * (16777217 + 2 * i);
        }
        ggml_backend_tensor_set(table, values.data(), 0, ggml_nbytes(table));
        return;
    }

    std::vector<float> values(count);
    for (int64_t i = 0; i < count; ++i) {
        values[i] = float((i * 13) % 37 - 18) * float(1 + (i / 32) % 11) / 8;
    }
    if (table->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(table, values.data(), 0, ggml_nbytes(table));
    } else {
        std::vector<uint8_t> encoded(ggml_nbytes(table));
        ggml_get_type_traits(table->type)->from_float_ref(values.data(), encoded.data(), count);
        ggml_backend_tensor_set(table, encoded.data(), 0, encoded.size());
    }
}

/**
 * @brief Compares a batched row lookup against the native CPU implementation.
 *
 * @param device AllSpark backend under test.
 * @param cpu Reference backend.
 * @param type Table element or block type.
 * @param strided Use offset views with padded rows and interleaved indices.
 * @return True if the output type, shape and all selected values match.
 */
static bool check_get_rows(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, bool strided) {
    constexpr int64_t rows = 5, selected = 6, batches2 = 2, batches3 = 2;
    const int64_t width = ggml_is_quantized(type) ? 64 : 13;
    const int64_t padding = strided ? ggml_blck_size(type) : 0;
    const int64_t step = strided ? 2 : 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * data = ggml_new_tensor_4d(ctx.get(), type, width + padding, rows, batches2, batches3);
    auto * ids = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, step, selected, batches2, batches3);
    auto * table = data;
    ggml_tensor * indices;
    if (strided) {
        table = ggml_view_4d(ctx.get(), data, width, rows, batches2, batches3,
                             data->nb[1], data->nb[2], data->nb[3], ggml_type_size(type));
        auto * lane = ggml_view_4d(ctx.get(), ids, 1, selected, batches2, batches3,
                                   ids->nb[1], ids->nb[2], ids->nb[3], sizeof(int32_t));
        indices = ggml_permute(ctx.get(), lane, 3, 0, 1, 2);
    } else {
        indices = ggml_reshape_3d(ctx.get(), ids, selected, batches2, batches3);
    }
    auto * result = ggml_get_rows(ctx.get(), table, indices);
    if (!ggml_backend_supports_op(device, result) || !ggml_is_contiguous(result) ||
        result->type != (type == GGML_TYPE_I32 ? GGML_TYPE_I32 : GGML_TYPE_F32) ||
        result->ne[0] != width || result->ne[1] != selected ||
        result->ne[2] != batches2 || result->ne[3] != batches3) {
        return false;
    }

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    init_table(data);
    std::vector<int32_t> indices_data(ggml_nelements(ids), -1);
    const int32_t pattern[selected] = { 4, 0, 2, 2, 3, 0 };
    for (int64_t batch = 0; batch < batches2 * batches3; ++batch) {
        for (int64_t i = 0; i < selected; ++i) {
            indices_data[(batch * selected + i) * step + step - 1] = pattern[(i + batch) % selected];
        }
    }
    if (ggml_is_quantized(type) || type == GGML_TYPE_F32) {
        // A bad row in the last batch must not leave earlier batches partially written.
        const int32_t last = indices_data.back();
        std::vector<int32_t> sentinel(ggml_nelements(result), 0x12345678);
        std::vector<int32_t> after(sentinel.size());
        ggml_backend_tensor_set(result, sentinel.data(), 0, ggml_nbytes(result));
        for (int32_t invalid : { -1, int32_t(rows), INT32_MAX }) {
            indices_data.back() = invalid;
            ggml_backend_tensor_set(ids, indices_data.data(), 0, ggml_nbytes(ids));
            if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_FAILED) {
                std::fprintf(stderr, "GET_ROWS did not reject index %d\n", invalid);
                return false;
            }
            ggml_backend_tensor_get(result, after.data(), 0, ggml_nbytes(result));
            if (after != sentinel) {
                std::fprintf(stderr, "GET_ROWS wrote output before rejecting index %d\n", invalid);
                return false;
            }
        }
        indices_data.back() = last;
    }
    ggml_backend_tensor_set(ids, indices_data.data(), 0, ggml_nbytes(ids));

    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<int32_t> expected(ggml_nelements(result)), actual(expected.size());
    if (cpu_ok) {
        auto * reference = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(result));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    for (size_t i = 0; i < actual.size(); ++i) {
        // A zero quantized value can acquire the sign of its block scale.
        if (ggml_is_quantized(type) && (actual[i] & INT32_MAX) == 0 && (expected[i] & INT32_MAX) == 0) {
            continue;
        }
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "GET_ROWS mismatch at %zu: got %08x, expected %08x\n",
                         i, (unsigned) actual[i], (unsigned) expected[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks that the scheduler rejects invalid GET_ROWS layouts and aliases.
 *
 * @param device Backend queried through the scheduler interface.
 * @return True if the valid node is supported and each invalid node is rejected.
 */
static bool check_support(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * table = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, 64, 5, 2, 2);
    auto * indices = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I32, 3, 2, 2);
    auto * result = ggml_get_rows(ctx.get(), table, indices);
    if (!ggml_backend_supports_op(device, result)) {
        return false;
    }

    auto rejects = [&](const char * name, auto change) {
        ggml_tensor input = *table, ids = *indices, node = *result;
        node.src[0] = &input;
        node.src[1] = &ids;
        change(node);
        if (ggml_backend_supports_op(device, &node)) {
            std::fprintf(stderr, "GET_ROWS accepted invalid %s\n", name);
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= rejects("output batch",  [](ggml_tensor & t) { t.ne[3] = 1; });
    ok &= rejects("output stride", [](ggml_tensor & t) { t.nb[1] += sizeof(float); });
    ok &= rejects("output type",   [](ggml_tensor & t) { t.type = GGML_TYPE_I32; });
    ok &= rejects("index type",    [](ggml_tensor & t) { t.src[1]->type = GGML_TYPE_I64; });
    ok &= rejects("index batch",   [](ggml_tensor & t) { t.src[1]->ne[2] = 1; });
    ok &= rejects("index stride",  [](ggml_tensor & t) { t.src[1]->nb[0]++; });
    ok &= rejects("table type",    [](ggml_tensor & t) { t.src[0]->type = GGML_TYPE_Q5_1; });
    ok &= rejects("block stride",  [](ggml_tensor & t) { t.src[0]->nb[0]--; });
    ok &= rejects("block width", [](ggml_tensor & t) {
        t.ne[0] = t.src[0]->ne[0] = 63;
        t.nb[1] = 63 * sizeof(float);
        t.nb[2] = t.ne[1] * t.nb[1];
        t.nb[3] = t.ne[2] * t.nb[2];
    });
    ok &= rejects("empty table",   [](ggml_tensor & t) { t.src[0]->ne[1] = 0; });
    ok &= rejects("table span",    [](ggml_tensor & t) { t.src[0]->nb[2] = SIZE_MAX; });

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, result)) {
        return false;
    }
    ok &= rejects("table alias",   [](ggml_tensor & t) { t.data = t.src[0]->data; });
    ok &= rejects("index overlap", [](ggml_tensor & t) { t.data = (char *) t.src[1]->data + sizeof(int32_t); });
    return ok;
}

/**
 * @brief Selects sparse rows without allocating a decoded copy of the table.
 * @param device AllSpark backend with a fresh temporary pool.
 * @param type Q4_0 or Q8_0.
 * @return True if packed payloads survive selection and scratch stays bounded.
 */
static bool check_sparse_rows(ggml_backend_t device, ggml_type type) {
    constexpr int64_t width = 160, rows = 32769;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * table = ggml_new_tensor_2d(ctx.get(), type, width, rows);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 3);
    auto * out = ggml_get_rows(ctx.get(), table, ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, out)) return false;

    const int32_t indices[] = { rows - 1, 0, rows - 1 };
    ggml_backend_tensor_set(ids, indices, 0, sizeof(indices));
    std::vector<uint16_t> packed(table->nb[1] / sizeof(uint16_t));
    std::vector<float> expected(3 * width), actual(expected.size());
    for (int i = 0; i < 3; ++i) {
        // Include words that would be NaNs if interpreted as floating-point values.
        for (size_t j = 0; j < packed.size(); ++j) {
            packed[j] = j % (table->nb[0] / 2) == 0 ? ggml_fp32_to_fp16(i == 1 ? -0.5f : 0.25f)
                                                    : uint16_t(0x7c01 + j + (i == 1 ? 0x8000 : 0));
        }
        ggml_backend_tensor_set(table, packed.data(), indices[i] * table->nb[1], table->nb[1]);
        ggml_get_type_traits(type)->to_float(packed.data(), expected.data() + i * width, width);
    }
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    const auto & stats = static_cast<ggml_backend_allspark_context *>(device->context)->pool.stats;
    std::printf("GET_ROWS %s sparse peak: %zu bytes\n", ggml_type_name(type), stats.peak_reserved_bytes);
    return actual == expected && stats.peak_reserved_bytes < ggml_nbytes(table);
}

/**
 * @brief Runs GET_ROWS metadata and CPU comparison tests.
 *
 * @return Zero when every case passes.
 */
int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) {
        return 1;
    }
    bool ok = check_support(device.get());
    for (auto type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        ok &= check_sparse_rows(device.get(), type);
    }
    std::printf("GET_ROWS metadata: %s\n", ok ? "PASS" : "FAIL");
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F16, GGML_TYPE_BF16,
                            GGML_TYPE_F8_E4M3, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0 }) {
        for (bool strided : { false, true }) {
            const bool passed = check_get_rows(device.get(), cpu.get(), type, strided);
            std::printf("GET_ROWS %s %s: %s\n", ggml_type_name(type), strided ? "strided" : "dense",
                        passed ? "PASS" : "FAIL");
            ok = ok && passed;
        }
    }
    return ok ? 0 : 1;
}
