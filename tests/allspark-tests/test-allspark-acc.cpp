#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <vector>

static bool check_acc(ggml_backend_t device, ggml_backend_t cpu, bool inplace) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    auto * patch = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 2);
    auto * output = inplace ? ggml_acc_inplace(ctx.get(), base, patch, base->nb[1], base->nb[2], base->nb[3], 4)
                            : ggml_acc(ctx.get(), base, patch, base->nb[1], base->nb[2], base->nb[3], 4);
    ggml_tensor invalid = *output;
    invalid.type = GGML_TYPE_I32;
    if (!ggml_backend_supports_op(device, output) || ggml_backend_supports_op(device, &invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> base_values(ggml_nelements(base)), patch_values(ggml_nelements(patch));
    for (size_t index = 0; index < base_values.size(); ++index) base_values[index] = float(index) / 8;
    for (size_t index = 0; index < patch_values.size(); ++index) patch_values[index] = float(index + 1) / 4;
    ggml_backend_tensor_set(base, base_values.data(), 0, base_values.size() * sizeof(float));
    ggml_backend_tensor_set(patch, patch_values.data(), 0, patch_values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(base_values.size()), actual(base_values.size());
    if (computed) {
        auto * result = ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        norm += double(expected[index]) * expected[index];
    }
    return std::isfinite(error) && error <= 1e-7 * norm;
}

static bool check_overlap(ggml_backend_t device, ggml_backend_t cpu) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    if (!ctx) return false;
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 4);
    auto * same = ggml_view_4d(ctx.get(), base, 3, 2, 1, 1, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    auto * partial = ggml_view_4d(ctx.get(), base, 3, 2, 1, 1, base->nb[1], base->nb[2], base->nb[3], 2 * sizeof(float));
    auto * out = ggml_acc_inplace(ctx.get(), base, same, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    auto * rejected = ggml_acc_inplace(ctx.get(), base, partial, base->nb[1], base->nb[2], base->nb[3], sizeof(float));
    if (!ggml_backend_supports_op(device, out) || ggml_backend_supports_op(device, rejected)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(32);
    for (size_t index = 0; index < values.size(); ++index) values[index] = float(index) / 8;
    ggml_backend_tensor_set(base, values.data(), 0, values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool computed = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(32), actual(32);
    if (computed) ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size() * sizeof(float));
    ggml_backend_graph_copy_free(reference);
    if (!computed || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size() * sizeof(float));
    double error = 0, norm = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        const double diff = double(actual[index]) - expected[index];
        error += diff * diff;
        norm += double(expected[index]) * expected[index];
    }
    return std::isfinite(error) && error <= 1e-7 * norm;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    const bool out_of_place = check_acc(device.get(), cpu.get(), false);
    const bool in_place = check_acc(device.get(), cpu.get(), true);
    const bool overlap = check_overlap(device.get(), cpu.get());
    std::printf("ACC out-of-place: %s, in-place: %s, overlap: %s\n", out_of_place ? "PASS" : "FAIL", in_place ? "PASS" : "FAIL", overlap ? "PASS" : "FAIL");
    return out_of_place && in_place && overlap ? 0 : 1;
}
