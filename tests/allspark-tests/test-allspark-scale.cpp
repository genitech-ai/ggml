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
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (bool inplace : { false, true }) {
            for (float bias : { 0.0f, 0.1f }) {
                ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
                auto * input = ggml_new_tensor_2d(ctx.get(), type, 17, 3);
                auto * dst = inplace ? ggml_scale_bias_inplace(ctx.get(), input, 1.003f, bias) :
                                       ggml_scale_bias(ctx.get(), input, 1.003f, bias);
                auto * graph = ggml_new_graph(ctx.get());
                ggml_build_forward_expand(graph, dst);
                if (!ggml_backend_supports_op(device.get(), dst)) return 1;
                ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device.get()));
                if (!buffer) return 1;
                std::vector<uint8_t> data(ggml_nbytes(input));
                for (int64_t index = 0; index < ggml_nelements(input); ++index) {
                    float value = float(int(index % 13) - 6) / 7;
                    if (type == GGML_TYPE_F32) memcpy(data.data() + index * sizeof(float), &value, sizeof(value));
                    else if (type == GGML_TYPE_F16) {
                        const auto half = ggml_fp32_to_fp16(value);
                        memcpy(data.data() + index * sizeof(half), &half, sizeof(half));
                    } else {
                        const auto half = ggml_fp32_to_bf16(value);
                        memcpy(data.data() + index * sizeof(half), &half, sizeof(half));
                    }
                }
                ggml_backend_tensor_set(input, data.data(), 0, data.size());
                auto copy = ggml_backend_graph_copy(cpu.get(), graph);
                if (!copy.buffer) return 1;
                if (ggml_backend_graph_compute(cpu.get(), copy.graph) != GGML_STATUS_SUCCESS) return 1;
                std::vector<uint8_t> expected_data(data.size());
                ggml_backend_tensor_get(ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1), expected_data.data(), 0, expected_data.size());
                ggml_backend_graph_copy_free(copy);
                if (ggml_backend_graph_compute(device.get(), graph) != GGML_STATUS_SUCCESS) return 1;
                ggml_backend_tensor_get(dst, data.data(), 0, data.size());
                std::vector<float> expected(ggml_nelements(dst)), actual(expected.size());
                for (size_t index = 0; index < expected.size(); ++index) {
                    if (type == GGML_TYPE_F32) {
                        memcpy(&actual[index], data.data() + index * sizeof(float), sizeof(float));
                        memcpy(&expected[index], expected_data.data() + index * sizeof(float), sizeof(float));
                    } else if (type == GGML_TYPE_F16) {
                        ggml_fp16_t actual_half, expected_half;
                        memcpy(&actual_half, data.data() + index * sizeof(actual_half), sizeof(actual_half));
                        memcpy(&expected_half, expected_data.data() + index * sizeof(expected_half), sizeof(expected_half));
                        actual[index] = ggml_fp16_to_fp32(actual_half);
                        expected[index] = ggml_fp16_to_fp32(expected_half);
                    } else {
                        ggml_bf16_t actual_half, expected_half;
                        memcpy(&actual_half, data.data() + index * sizeof(actual_half), sizeof(actual_half));
                        memcpy(&expected_half, expected_data.data() + index * sizeof(expected_half), sizeof(expected_half));
                        actual[index] = ggml_bf16_to_fp32(actual_half);
                        expected[index] = ggml_bf16_to_fp32(expected_half);
                    }
                }
                auto comparison = allspark_compare(actual, expected);
                printf("SCALE %s inplace=%d bias=%g NMSE=%g\n", ggml_type_name(type), inplace, bias, comparison.error);
                if (!comparison.passed()) return 1;
            }
        }
    }
    ggml_context_ptr invalid_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * integer = ggml_new_tensor_1d(invalid_ctx.get(), GGML_TYPE_I32, 8);
    return ggml_backend_supports_op(device.get(), ggml_scale(invalid_ctx.get(), integer, 2.0f)) ? 1 : 0;
}
