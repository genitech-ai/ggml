#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Fills every row and batch with a distinct sequence, including padding.
 * @param tensor Dense operand backing storage.
 */
static void init_matrix(ggml_tensor * tensor) {
    std::vector<float> values(ggml_nelements(tensor));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(int((i * 13 + i / 7) % 53) - 26) / 19;
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    } else {
        std::vector<uint16_t> encoded(values.size());
        ggml_get_type_traits(tensor->type)->from_float_ref(values.data(), encoded.data(), values.size());
        ggml_backend_tensor_set(tensor, encoded.data(), 0, ggml_nbytes(tensor));
    }
}

/**
 * @brief Compares the complete output and checks each batch independently.
 *
 * @param device AllSpark backend.
 * @param cpu Reference backend.
 * @param ta Weight type.
 * @param tb Activation type.
 * @param padded Use offset views with padding and repetition on both axes.
 * @param scale_count Number of F32 scales, or zero to omit scaling.
 * @return True if every batch agrees with the CPU.
 */
static bool check_product(ggml_backend_t device, ggml_backend_t cpu, ggml_type ta, ggml_type tb, bool padded, int scale_count = 0) {
    constexpr int64_t m = 3, n = 4;
    const bool quantized = ggml_is_quantized(ta);
    const int64_t k = quantized ? (padded ? 64 : 32) : (padded ? 17 : 8);
    const int64_t width = padded ? k + (quantized ? 32 : 3) : k;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_4d(ctx.get(), ta, width, m, 2, padded ? 2 : 1);
    auto * b = ggml_new_tensor_4d(ctx.get(), tb, width, n, 4, padded ? 4 : 1);
    auto view = [&](ggml_tensor * t) {
        return padded ? ggml_view_4d(ctx.get(), t, k, t->ne[1], t->ne[2], t->ne[3],
                                     t->nb[1], t->nb[2], t->nb[3], t->nb[0]) : t;
    };
    auto * scale = scale_count ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, scale_count) : nullptr;
    auto * result = scale ? ggml_mul_mat_ext(ctx.get(), view(a), view(b), scale, nullptr) : ggml_mul_mat(ctx.get(), view(a), view(b));
    if (!ggml_prec_set_acc(result, GGML_PREC_F32) || !ggml_backend_supports_op(device, result)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    init_matrix(a);
    init_matrix(b);
    if (scale) {
        std::vector<float> scales(scale_count);
        for (int index = 0; index < scale_count; ++index) scales[index] = 0.5f + index * 0.25f;
        ggml_backend_tensor_set(scale, scales.data(), 0, scales.size() * sizeof(float));
    }
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(result)), actual(expected.size());
    if (cpu_ok) {
        auto * reference = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(result));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    for (size_t start = 0; start < actual.size(); start += m * n) {
        double error = 0, reference = 0;
        for (size_t i = start; i < start + m * n; ++i) {
            const double diff = double(actual[i]) - expected[i];
            error += diff * diff;
            reference += double(expected[i]) * expected[i];
        }
        if (!std::isfinite(error) || error > 5e-4 * reference) {
            std::fprintf(stderr, "MUL_MAT %s x %s batch %zu: error=%g reference=%g\n",
                         ggml_type_name(ta), ggml_type_name(tb), start / (m * n), error, reference);
            return false;
        }
    }
    return true;
}

/**
 * @brief Distinguishes BF16 dot rounding from explicitly preserved F32 input.
 * @param device AllSpark backend.
 * @return True if both precision choices give the requested values.
 */
static bool check_precision(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, 2, 1);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2, 1);
    auto * rounded = ggml_mul_mat(ctx.get(), a, b);
    auto * precise = ggml_mul_mat(ctx.get(), a, b);
    if (!ggml_prec_set_src(precise, GGML_PREC_F32, 1) || !ggml_backend_supports_op(device, precise)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, rounded);
    ggml_build_forward_expand(graph, precise);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) {
        return false;
    }
    const ggml_bf16_t weights[] = { ggml_fp32_to_bf16(1), ggml_fp32_to_bf16(-1) };
    const float values[] = { 1.003f, 1.0f };
    ggml_backend_tensor_set(a, weights, 0, sizeof(weights));
    ggml_backend_tensor_set(b, values, 0, sizeof(values));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    float x, y;
    ggml_backend_tensor_get(rounded, &x, 0, sizeof(x));
    ggml_backend_tensor_get(precise, &y, 0, sizeof(y));
    return x == 0.0f && y == values[0] - values[1];
}

/**
 * @brief Rejects unsupported layouts and dot types before submission.
 * @param device AllSpark backend.
 * @return True if no unsupported node is claimed.
 */
static bool check_support(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto matrix = [&](ggml_type type) { return ggml_new_tensor_2d(ctx.get(), type, 32, 4); };
    auto * a = matrix(GGML_TYPE_F32);
    auto * b = matrix(GGML_TYPE_F32);
    auto * result = ggml_mul_mat(ctx.get(), a, b);
    auto rejects = [&](auto change) {
        ggml_tensor weight = *result->src[0], activation = *result->src[1], node = *result;
        node.src[0] = &weight;
        node.src[1] = &activation;
        change(node);
        return !ggml_backend_supports_op(device, &node);
    };
    bool ok = ggml_backend_supports_op(device, result);
    ok &= rejects([](ggml_tensor & t) { t.nb[1] = 0; });
    ok &= rejects([](ggml_tensor & t) { t.src[0]->nb[0] *= 2; });
    ok &= rejects([](ggml_tensor & t) { t.src[0]->nb[1] = 0; });
    ok &= rejects([](ggml_tensor & t) { t.src[1]->nb[1] = SIZE_MAX; });
    ok &= rejects([](ggml_tensor & t) { t.src[0]->ne[2] = 2; });
    ok &= rejects([](ggml_tensor & t) { t.src[2] = t.src[0]; });
    auto * scale_b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    ok &= rejects([&](ggml_tensor & t) { t.src[3] = scale_b; });
    ok &= rejects([](ggml_tensor & t) { ggml_prec_set_acc(&t, GGML_PREC_Q8); });
    ok &= !ggml_backend_supports_op(device, ggml_mul_mat(ctx.get(), matrix(GGML_TYPE_BF16), matrix(GGML_TYPE_F16)));
    ok &= !ggml_backend_supports_op(device, ggml_mul_mat(ctx.get(), matrix(GGML_TYPE_Q4_0), b));
    ok &= !ggml_backend_supports_op(device, ggml_mul_mat(ctx.get(), matrix(GGML_TYPE_IQ4_NL), matrix(GGML_TYPE_Q8_0)));
    for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        auto * weights = matrix(type);
        result = ggml_mul_mat(ctx.get(), weights, b);
        ok &= ggml_backend_supports_op(device, result);
        ok &= rejects([](ggml_tensor & t) { t.src[0]->nb[1]++; });
        ok &= rejects([](ggml_tensor & t) { t.src[0]->view_offs = 1; });
        ok &= rejects([](ggml_tensor & t) { t.src[0]->ne[0] = t.src[1]->ne[0] = 31; });
        ok &= rejects([&](ggml_tensor & t) { t.src[3] = scale_b; });
        ok &= !ggml_backend_supports_op(device, ggml_mul_mat(ctx.get(), weights, matrix(GGML_TYPE_F16)));
    }
    return ok;
}

/**
 * @brief Verifies an empty contraction using valid non-transposed zero-width views.
 * @param device AllSpark backend.
 * @return True when all nonempty output elements are cleared.
 */
static bool check_zero_k(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * data = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * a = ggml_view_2d(ctx.get(), data, 0, 3, sizeof(float), 0);
    auto * b = ggml_view_2d(ctx.get(), data, 0, 4, sizeof(float), 0);
    auto * result = ggml_mul_mat(ctx.get(), a, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || !ggml_backend_supports_op(device, result)) {
        return false;
    }
    std::vector<float> values(ggml_nelements(result), 1.0f);
    ggml_backend_tensor_set(result, values.data(), 0, ggml_nbytes(result));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
    for (float value : values) {
        if (value != 0.0f) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks packed byte order, signed scales and unrounded F32 activations.
 * @param device AllSpark backend.
 * @param type Weight block format.
 * @return True if every dot product agrees with independently decoded weights.
 */
static bool check_mixed_reference(ggml_backend_t device, ggml_type type) {
    constexpr int k = 32, m = 17, n = k + 1;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    auto * y = ggml_mul_mat(ctx.get(), a, b);
    if (!ggml_prec_set_src(y, GGML_PREC_F32, 1) || !ggml_backend_supports_op(device, y)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;

    std::vector<uint16_t> packed(ggml_nbytes(a) / sizeof(uint16_t));
    const size_t bytes = ggml_type_size(type);
    for (int i = 0; i < m; ++i) {
        auto * block = reinterpret_cast<uint8_t *>(packed.data()) + i * bytes;
        const ggml_fp16_t scale = ggml_fp32_to_fp16(i == 16 ? 0.0f : (i % 2 ? -0.25f : 0.125f));
        std::memcpy(block, &scale, sizeof(scale));
        for (size_t j = 0; j < bytes - sizeof(scale); ++j) {
            block[sizeof(scale) + j] = uint8_t(i * 16 + j);
        }
    }
    // Identity columns expose all decoded values. The last column exercises F32 precision.
    std::vector<float> input(k * n), weights(k * m), output(m * n);
    for (int j = 0; j < k; ++j) {
        input[j * k + j] = 1.0f;
        input[k * k + j] = float(j - 13) / 17.0f;
    }
    ggml_get_type_traits(type)->to_float(packed.data(), weights.data(), weights.size());
    ggml_backend_tensor_set(a, packed.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, input.data(), 0, ggml_nbytes(b));
    if (ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double expected = 0.0;
            for (int j = 0; j < k; ++j) {
                expected += double(weights[row * k + j]) * input[col * k + j];
            }
            const float actual = output[col * m + row];
            const double tolerance = col < k ? 0.0 : 1e-4 + 1e-5 * std::abs(expected);
            if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
                std::fprintf(stderr, "MUL_MAT %s [%d,%d]: %g vs %g\n", ggml_type_name(type), row, col, actual, expected);
                return false;
            }
        }
    }
    return true;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu || !check_support(device.get()) || !check_precision(device.get())) {
        std::fprintf(stderr, "MUL_MAT support or precision check failed\n");
        return 1;
    }
    if (!check_zero_k(device.get())) {
        std::fprintf(stderr, "MUL_MAT empty contraction failed\n");
        return 1;
    }
    if (!check_product(device.get(), cpu.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, true, 3)) {
        std::fprintf(stderr, "MUL_MAT padded multi-block Q8_0 with row scales failed\n");
        return 1;
    }
    for (int scale_count : { 0, 1, 3 }) {
        if (!check_product(device.get(), cpu.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, false, scale_count) ||
            (scale_count && !check_product(device.get(), cpu.get(), GGML_TYPE_F32, GGML_TYPE_F32, false, scale_count))) {
            std::fprintf(stderr, "MUL_MAT Q8 or scale path failed for scale_count=%d\n", scale_count);
            return 1;
        }
    }
    for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL }) {
        if (!check_mixed_reference(device.get(), type) ||
            !check_product(device.get(), cpu.get(), type, GGML_TYPE_F32, false) ||
            !check_product(device.get(), cpu.get(), type, GGML_TYPE_F32, false, 1) ||
            !check_product(device.get(), cpu.get(), type, GGML_TYPE_F32, true, 3)) {
            std::fprintf(stderr, "MUL_MAT %s x F32 failed\n", ggml_type_name(type));
            return 1;
        }
    }
    for (auto ta : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (auto tb : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            if (ta == GGML_TYPE_BF16 && tb == GGML_TYPE_F16) {
                continue;
            }
            if (!check_product(device.get(), cpu.get(), ta, tb, false) ||
                !check_product(device.get(), cpu.get(), ta, tb, true)) {
                std::fprintf(stderr, "MUL_MAT failed for %s x %s\n", ggml_type_name(ta), ggml_type_name(tb));
                return 1;
            }
        }
    }
    std::printf("MUL_MAT: 8 float pairs, Q8_0, Q8_0/IQ4_NL x F32, scales, grouped batches, zero K, precision and support checks passed\n");
    return 0;
}
