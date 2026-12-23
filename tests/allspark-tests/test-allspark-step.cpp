#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static bool test_step(ggml_backend_t device, ggml_backend_t cpu, bool inplace) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3);
    auto * input = ggml_view_2d(ctx.get(), storage, 4, 3, storage->nb[1], 2 * sizeof(float));
    auto * output = inplace ? ggml_step_inplace(ctx.get(), input) : ggml_step(ctx.get(), input);
    auto * invalid_input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 4);
    auto * invalid = ggml_step(ctx.get(), invalid_input);
    if (!ggml_backend_supports_op(device, output) || ggml_backend_supports_op(device, invalid)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> values = { 17, 18, -1, -0.0f, 0, 2, 19, 20, 21, 22, nan, 1, -3, 4, 23, 24, 25, 26, -5, 6, -7, 8, 27, 28 };
    ggml_backend_tensor_set(storage, values.data(), 0, values.size() * sizeof(float));
    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nbytes(output) / sizeof(float));
    if (ok) ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, ggml_nbytes(output));
    ggml_backend_graph_copy_free(copy);
    if (!ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            const size_t index = (row * output->nb[1] + col * output->nb[0]) / sizeof(float);
            if (actual[index] != expected[index]) return false;
        }
    }
    if (inplace) {
        std::vector<float> after(values.size());
        ggml_backend_tensor_get(storage, after.data(), 0, after.size() * sizeof(float));
        for (int row = 0; row < 3; ++row) {
            for (int col : {0, 1, 6, 7}) if (after[row * 8 + col] != values[row * 8 + col]) return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu || !test_step(device.get(), cpu.get(), false) || !test_step(device.get(), cpu.get(), true)) return 1;
    std::puts("STEP CPU comparison passed");
    return 0;
}
