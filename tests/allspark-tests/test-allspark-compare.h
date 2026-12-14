#pragma once

#include "ggml.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

// Keep the formula and default threshold in sync with tests/test-backend-ops.cpp.
static constexpr double default_max_nmse_err = 1e-7;

// normalized mean squared error = mse(a, b) / mse(a, 0)
static inline double nmse(const float * a, const float * b, size_t n) {
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < n; i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct allspark_comparison {
    size_t finite = 0;
    size_t index = 0;
    float actual = 0;
    float expected = 0;
    double error = std::numeric_limits<double>::infinity();

    bool passed(double limit = default_max_nmse_err) const {
        return std::isfinite(error) && error <= limit;
    }
};

// ACLIB rounds the bounds before clipping and propagates NaNs. Use the original
// input, never the device result, to identify exceptions to the CPU reference.
static inline void allspark_clamp_reference(const ggml_tensor * dst, const std::vector<float> & input,
        std::vector<float> & reference) {
    GGML_ASSERT(dst->op == GGML_OP_CLAMP && input.size() == reference.size());
    float bounds[2];
    memcpy(bounds, dst->op_params, sizeof(bounds));
    for (float & bound : bounds) {
        if (dst->type == GGML_TYPE_F16) {
            bound = ggml_fp16_to_fp32(ggml_fp32_to_fp16(bound));
        } else if (dst->type == GGML_TYPE_BF16) {
            bound = ggml_bf16_to_fp32(ggml_fp32_to_bf16(bound));
        }
    }
    for (size_t i = 0; i < input.size(); ++i) {
        const float x = input[i];
        if (!std::isfinite(x) || x == 0.0f || reference[i] == 0.0f) {
            reference[i] = x < bounds[0] ? bounds[0] : x > bounds[1] ? bounds[1] : x;
        }
    }
}

// Compact the finite pairs in place only after checking special values at
// their original indices. Keep the first differing pair for diagnostics.
static inline allspark_comparison allspark_compare(std::vector<float> & actual, std::vector<float> & expected) {
    GGML_ASSERT(actual.size() == expected.size());
    allspark_comparison result;
    bool equal = true;
    for (size_t i = 0; i < actual.size(); ++i) {
        const float a = actual[i];
        const float b = expected[i];
        const bool nonfinite = !std::isfinite(a) || !std::isfinite(b);
        if (nonfinite && (a == b || (std::isnan(a) && std::isnan(b)))) {
            continue;
        }
        if (nonfinite || (a == 0 && b == 0 && std::signbit(a) != std::signbit(b))) {
            result.index = i;
            result.actual = a;
            result.expected = b;
            return result;
        }
        if (equal && a != b) {
            result.index = i;
            result.actual = a;
            result.expected = b;
            equal = false;
        }
        actual[result.finite] = a;
        expected[result.finite] = b;
        ++result.finite;
    }
    // Covers all-special, all-zero and identical extreme-value vectors.
    if (equal) {
        result.error = 0.0;
    } else {
        const double error = nmse(actual.data(), expected.data(), result.finite);
        // With unequal inputs, a zero ratio means a float square underflowed
        // or the denominator overflowed. Neither is an exact match.
        if (std::isfinite(error) && error > 0.0) {
            result.error = error;
        }
    }
    return result;
}
