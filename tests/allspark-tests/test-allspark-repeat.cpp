#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

/**
 * @brief Compares contiguous and strided REPEAT results with the CPU backend.
 *
 * @param device AllSpark backend under test.
 * @param cpu Reference backend.
 * @param strided Use an offset view with padding between rows.
 * @return True if the capability checks and bitwise comparison pass.
 */
static bool check_repeat(ggml_backend_t device, ggml_backend_t cpu, bool strided) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;

    auto * root = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, strided ? 6 : 4, 3);
    auto * input = strided ? ggml_view_2d(ctx.get(), root, 4, 3, root->nb[1], sizeof(float)) : root;
    auto * output = strided ? ggml_repeat_4d(ctx.get(), input, 8, 6, 1, 1)
                           : ggml_repeat(ctx.get(), input, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 3));
    if (!ggml_backend_supports_op(device, output)) return false;

    auto * invalid = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 4);
    auto * invalid_out = ggml_repeat_4d(ctx.get(), invalid, 8, 1, 1, 1);
    if (ggml_backend_supports_op(device, invalid_out)) return false;
    ggml_tensor mismatched = *output;
    mismatched.type = GGML_TYPE_I32;
    if (ggml_backend_supports_op(device, &mismatched)) return false;

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> values(ggml_nelements(root));
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(i + 1);
    ggml_backend_tensor_set(root, values.data(), 0, values.size() * sizeof(float));

    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) {
        auto * result = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(result, expected.data(), 0, expected.size() * sizeof(float));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) return false;

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    return std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) == 0;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;

    const bool contiguous = check_repeat(device.get(), cpu.get(), false);
    const bool strided = check_repeat(device.get(), cpu.get(), true);
    std::printf("REPEAT contiguous: %s, strided: %s\n", contiguous ? "PASS" : "FAIL", strided ? "PASS" : "FAIL");
    return contiguous && strided ? 0 : 1;
}
