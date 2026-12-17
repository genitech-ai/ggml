#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu) return 1;
    for (bool vector_gate : { false, true }) {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * query = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 2, 3, 1);
        auto * key = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 2, 3, 1);
        auto * value = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 4, 3, 2);
        auto * gate = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, vector_gate ? 16 : 1, 4, 3, 2);
        auto * beta = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 1, 4, 3, 2);
        auto * state = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 16, 4, 2);
        auto * dst = ggml_gated_delta_net(ctx.get(), query, key, value, gate, beta, state, 2);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, dst);
        if (!ggml_backend_supports_op(device.get(), dst)) return 1;
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
        if (!buffer) return 1;
        for (auto * tensor : { query, key, value, gate, beta, state }) {
            std::vector<float> data(ggml_nelements(tensor));
            for (size_t index = 0; index < data.size(); ++index) {
                data[index] = tensor == gate ? -0.1f : tensor == beta ? 0.5f : float(int(index % 11) - 5) / 50;
            }
            ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
        }
        auto copy = ggml_backend_graph_copy(cpu.get(), graph);
        if (!copy.buffer) return 1;
        if (ggml_backend_graph_compute(cpu.get(), copy.graph) != GGML_STATUS_SUCCESS) return 1;
        std::vector<float> expected(ggml_nelements(dst));
        ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, ggml_nbytes(dst));
        ggml_backend_graph_copy_free(copy);
        if (ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
        std::vector<float> actual(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, actual.data(), 0, ggml_nbytes(dst));
        auto comparison = allspark_compare(actual, expected);
        printf("GATED_DELTA_NET vector_gate=%d NMSE=%g limit=1e-7\n", vector_gate, comparison.error);
        if (!comparison.passed()) return 1;
    }
    return 0;
}
