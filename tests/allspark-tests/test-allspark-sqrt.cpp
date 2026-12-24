#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

enum class layout { dense, padded, transposed, sliced };

static bool test_overlap(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        const size_t unit = ggml_type_size(type);
        auto * root = ggml_new_tensor_1d(ctx.get(), type, 32);
        auto * slice = ggml_view_2d(ctx.get(), root, 4, 2, 6 * unit, 0);
        slice->nb[0] = 2 * unit;
        for (auto * view : { ggml_view_2d(ctx.get(), root, 4, 2, 0, 0),
                             ggml_view_2d(ctx.get(), root, 4, 2, 3 * unit, unit),
                             ggml_view_3d(ctx.get(), root, 4, 2, 2, 4 * unit, 7 * unit, 0), slice }) {
            if (ggml_backend_supports_op(device, ggml_sqrt_inplace(ctx.get(), view))) {
                std::fprintf(stderr, "SQRT accepted overlapping %s view\n", ggml_type_name(type));
                return false;
            }
        }
    }
    return true;
}

static bool run(ggml_backend_t backend, std::vector<float> & output, bool is_device, layout kind, bool inplace) {
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    if (!ctx) return false;
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
    ggml_tensor * source = input;
    if (kind == layout::padded) {
        source = ggml_view_2d(ctx, input, 4, 2, input->nb[1] * 2, 0);
    } else if (is_device && kind == layout::transposed) {
        source = ggml_transpose(ctx, input);
    } else if (is_device && kind == layout::sliced) {
        source = ggml_view_2d(ctx, input, 2, 3, input->nb[1], sizeof(float));
        source->nb[0] = 2 * sizeof(float);
    }
    ggml_tensor * result = inplace ? ggml_sqrt_inplace(ctx, source) : ggml_sqrt(ctx, source);
    if (is_device) {
        if (!ggml_backend_supports_op(backend, result)) { ggml_free(ctx); return false; }
        result->type = GGML_TYPE_I8;
        const bool rejected = !ggml_backend_supports_op(backend, result);
        result->type = GGML_TYPE_F32;
        if (!rejected) { ggml_free(ctx); return false; }
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { ggml_free(ctx); return false; }
    const float values[] = { 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f };
    ggml_backend_tensor_set(input, values, 0, sizeof(values));
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    auto * storage = inplace ? input : result;
    output.resize(ggml_nelements(storage));
    if (ok) ggml_backend_tensor_get(storage, output.data(), 0, output.size() * sizeof(float));
    if (ok && inplace && kind == layout::sliced) {
        for (size_t i = 0; i < output.size(); i += 2) {
            if (is_device && output[i] != values[i]) ok = false;
            if (!is_device) output[i] = values[i];
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t device = ggml_backend_init_by_name("allspark:0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!device || !cpu) return 1;
    bool ok = test_overlap(device);
    for (auto kind : { layout::dense, layout::padded, layout::transposed, layout::sliced }) {
        for (bool inplace : { false, true }) {
            // CPU SQRT requires contiguous rows. Compare the same backing storage in physical order.
            const bool dense_reference = kind == layout::transposed || kind == layout::sliced;
            if (dense_reference && !inplace) continue;
            std::vector<float> actual, expected;
            bool passed = run(device, actual, true, kind, inplace) &&
                          run(cpu, expected, false, kind, inplace) &&
                          actual.size() == expected.size();
            double error = 0, norm = 0;
            if (passed) for (size_t index = 0; index < actual.size(); ++index) {
                const double delta = actual[index] - expected[index];
                error += delta * delta;
                norm += double(expected[index]) * expected[index];
            }
            ok = ok && passed && norm > 0 && error / norm <= 1e-7;
        }
    }
    std::printf("AllSpark sqrt CPU comparison: %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(device);
    return ok ? 0 : 1;
}
