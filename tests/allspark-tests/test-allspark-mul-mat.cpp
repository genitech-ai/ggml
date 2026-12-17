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
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * left = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 7, 2, 1);
    auto * right = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 16, 5, 4, 1);
    auto * dst = ggml_mul_mat(ctx.get(), left, right);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, dst);
    if (!ggml_backend_supports_op(device.get(), dst)) return 1;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
    if (!buffer) return 1;
    std::vector<float> left_values(ggml_nelements(left));
    std::vector<float> right_values(ggml_nelements(right));
    for (size_t index = 0; index < left_values.size(); ++index) left_values[index] = float(int(index % 13) - 6) / 7;
    for (size_t index = 0; index < right_values.size(); ++index) right_values[index] = float(int(index % 17) - 8) / 9;
    ggml_backend_tensor_set(left, left_values.data(), 0, ggml_nbytes(left));
    ggml_backend_tensor_set(right, right_values.data(), 0, ggml_nbytes(right));
    auto copy = ggml_backend_graph_copy(cpu.get(), graph);
    if (!copy.buffer) return 1;
    if (ggml_backend_graph_compute(cpu.get(), copy.graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_graph_copy_free(copy);
        return 1;
    }
    std::vector<float> expected(ggml_nelements(dst));
    ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected.data(), 0, ggml_nbytes(dst));
    ggml_backend_graph_copy_free(copy);
    if (ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
    std::vector<float> actual(ggml_nelements(dst));
    ggml_backend_tensor_get(dst, actual.data(), 0, ggml_nbytes(dst));
    auto comparison = allspark_compare(actual, expected);
    printf("MUL_MAT F32 batch NMSE=%g limit=0.0005\n", comparison.error);
    if (!comparison.passed(5e-4)) return 1;
    ggml_context_ptr invalid_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * integer = ggml_new_tensor_2d(invalid_ctx.get(), GGML_TYPE_I32, 16, 7);
    auto * floating = ggml_new_tensor_2d(invalid_ctx.get(), GGML_TYPE_F32, 16, 5);
    return ggml_backend_supports_op(device.get(), ggml_mul_mat(invalid_ctx.get(), integer, floating)) ? 1 : 0;
}
