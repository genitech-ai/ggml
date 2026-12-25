#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/allspark_ops.h"
#include "test-allspark-elementwise.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static void print_test(ggml_backend_dev_t dev, const char * test, const char * status) {
    printf("AllSpark ADD: test=%s backend=%s device=%s %s\n", test, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), status);
    fflush(stdout);
}

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * y;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        y = ggml_add(ctx.get(), a, b);
        ggml_set_name(a, "input-a");
        ggml_set_name(b, "input-b");
        ggml_set_name(y, "allspark-add");
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, y);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    }
};

static bool test_overlap(ggml_backend_t backend, size_t count, size_t a_offset, size_t b_offset, size_t y_offset,
        size_t b_count = 0, size_t y_stride = 1) {
    if (b_count == 0) {
        b_count = count;
    }
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, b_count);
    auto * y = ggml_add(ctx.get(), a, b);
    y->nb[0] *= y_stride;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t y_span = (count - 1) * y_stride + 1;
    const size_t total = std::max({ a_offset + count, b_offset + b_count, y_offset + y_span }) + 8;
    auto * whole = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, total);
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, total * sizeof(float)));
    if (!buffer) {
        return false;
    }
    char * base = (char *) ggml_backend_buffer_get_base(buffer.get());
    if (ggml_backend_tensor_alloc(buffer.get(), whole, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), a, base + a_offset * sizeof(float)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), b, base + b_offset * sizeof(float)) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), y, base + y_offset * sizeof(float)) != GGML_STATUS_SUCCESS) {
        return false;
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    const bool overlaps_a = y_offset < a_offset + count && a_offset < y_offset + y_span;
    const bool overlaps_b = y_offset < b_offset + b_count && b_offset < y_offset + y_span;
    const bool exact_a = y_offset == a_offset && y_stride == 1;
    const bool exact_b = y_offset == b_offset && y_stride == 1 && b_count == count;
    const bool inplace = (exact_a && !overlaps_b) || (exact_b && (!overlaps_a || exact_a));
    const bool supported = inplace || (!overlaps_a && !overlaps_b);
    for (int round = 0; round < 2; ++round) {
        std::vector<float> input(total), result(total);
        for (size_t i = 0; i < total; ++i) {
            input[i] = float(int(i % 31) - 15 + round);
        }
        auto expected = input;
        if (supported) {
            for (size_t i = 0; i < count; ++i) {
                expected[y_offset + i * y_stride] = input[a_offset + i] + input[b_offset + i % b_count];
            }
        }
        ggml_backend_tensor_set(whole, input.data(), 0, total * sizeof(float));
        const bool submitted = ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, y);
        bool dispatched = backend_ctx.inflight.size() == size_t(supported);
        if (submitted && dispatched && supported) {
            const auto & task = backend_ctx.inflight.front();
            const bool swap = exact_b && !exact_a;
            dispatched = (inplace ? std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp_>>(task->op) :
                                    std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp>>(task->op)) &&
                task->inputs[0]->ptr.get() == (swap ? b : a)->data &&
                task->inputs[1]->ptr.get() == (swap ? a : b)->data && task->outputs[0]->ptr.get() == y->data &&
                y->src[0] == a && y->src[1] == b;
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(whole, result.data(), 0, total * sizeof(float));
        if (submitted != supported || !dispatched || result != expected) {
            return false;
        }
    }
    return true;
}

static bool test_invalid_add_operands(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * single = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * integer = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 2);
    auto * integer_src0 = ggml_add(ctx.get(), integer, single);
    auto * integer_src1 = ggml_add(ctx.get(), single, integer);
    auto * integer_dst = ggml_add(ctx.get(), single, single);
    integer_dst->type = GGML_TYPE_I32;
    auto * half = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 4, 2);
    auto * mixed = ggml_add(ctx.get(), single, half);
    ggml_allspark_binary_plan plan;
    using allspark::aclib::DataType;
    if (!ggml_allspark_prepare_binary(mixed, plan) ||
        plan.dtypes != std::array<DataType, 3>{ DataType::kFloat32, DataType::kFloat16, DataType::kFloat32 } ||
        plan.element_sizes != std::array<size_t, 3>{ 4, 2, 4 }) {
        return false;
    }

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    for (auto * add : { integer_src0, integer_src1, integer_dst }) {
        if (ggml_backend_supports_op(backend, add) ||
            ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, add)) {
            return false;
        }
    }
    integer_dst->type = GGML_TYPE_COUNT;
    if (ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, integer_dst)) {
        return false;
    }
    return backend_ctx.inflight.empty();
}

static bool test_empty_add(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 0, 4);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 0);
    auto * y = ggml_add(ctx.get(), a, b);
    return !ggml_backend_supports_op(backend, y);
}

enum class input_layout { dense, row_gap, transpose, permute };

static ggml_tensor * make_input(ggml_context * ctx, ggml_type type, const std::vector<int64_t> & shape,
        input_layout layout, ggml_tensor * & root) {
    if (layout == input_layout::row_gap) {
        std::array<int64_t, GGML_MAX_DIMS> ne = { 1, 1, 1, 1 };
        std::copy(shape.begin(), shape.end(), ne.begin());
        root = ggml_new_tensor_4d(ctx, type, 2 * ne[0] + 2, ne[1], ne[2], ne[3]);
        return ggml_view_4d(ctx, root, ne[0], ne[1], ne[2], ne[3],
                           root->nb[1], root->nb[2], root->nb[3], ggml_type_size(type));
    }
    if (layout == input_layout::transpose) {
        root = ggml_new_tensor_2d(ctx, type, shape[1], shape[0]);
        return ggml_transpose(ctx, root);
    }
    if (layout == input_layout::permute) {
        root = ggml_new_tensor_4d(ctx, type, shape[1], shape[2], shape[0], shape[3]);
        return ggml_permute(ctx, root, 1, 2, 0, 3);
    }
    root = ggml_new_tensor(ctx, type, shape.size(), shape.data());
    return root;
}

static void store_value(ggml_type type, uint8_t * addr, float value) {
    if (type == GGML_TYPE_F32) {
        memcpy(addr, &value, sizeof(value));
    } else if (type == GGML_TYPE_F16) {
        const auto converted = ggml_fp32_to_fp16(value);
        memcpy(addr, &converted, sizeof(converted));
    } else {
        const auto converted = ggml_fp32_to_bf16(value);
        memcpy(addr, &converted, sizeof(converted));
    }
}

static bool is_add_test_nan(ggml_type type, const uint8_t * addr) {
    if (type == GGML_TYPE_F32) {
        float value;
        memcpy(&value, addr, sizeof(value));
        return std::isnan(value);
    }
    uint16_t bits;
    memcpy(&bits, addr, sizeof(bits));
    return (bits & 0x7fff) > (type == GGML_TYPE_F16 ? 0x7c00 : 0x7f80);
}

static bool test_add_layout(ggml_backend_t backend, ggml_backend_t cpu,
        ggml_type type,
        const std::vector<int64_t> & a_shape, const std::vector<int64_t> & b_shape,
        input_layout a_layout, input_layout b_layout, bool inplace, int iterations = 1,
        bool edge_values = false, input_layout y_layout = input_layout::dense) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    ggml_tensor * a_root, * b_root;
    auto * a = make_input(ctx.get(), type, a_shape, a_layout, a_root);
    auto * b = make_input(ctx.get(), type, b_shape, b_layout, b_root);
    auto * ca = ggml_new_tensor(cpu_ctx.get(), type, a_shape.size(), a_shape.data());
    auto * cb = ggml_new_tensor(cpu_ctx.get(), type, b_shape.size(), b_shape.data());
    auto * y = a;
    auto * cy = ca;
    ggml_tensor * y_root = nullptr;
    for (int i = 0; i < iterations; ++i) {
        if (inplace) {
            y = ggml_add_inplace(ctx.get(), y, b);
            cy = ggml_add_inplace(cpu_ctx.get(), cy, cb);
        } else {
            if (y_layout == input_layout::dense || i != iterations - 1) {
                y = ggml_add(ctx.get(), y, b);
            } else {
                auto * out = make_input(ctx.get(), type, a_shape, y_layout, y_root);
                out->op = GGML_OP_ADD;
                out->src[0] = y;
                out->src[1] = b;
                y = out;
            }
            cy = ggml_add(cpu_ctx.get(), cy, cb);
        }
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), y)) {
        return false;
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    auto * cpu_graph = ggml_new_graph(cpu_ctx.get());
    ggml_build_forward_expand(cpu_graph, cy);
    ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));
    if (!buffer || !cpu_buffer) {
        return false;
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float half_ulp = type == GGML_TYPE_BF16 ? 0x1p-8f : 0x1p-11f;
    const std::array<float, 16> edge_a = {
        1, 1, 1, 1, 0x1p-24f, 0x1p-133f, -0.0f, -0.0f, 65504, 0x1.fep127f, inf, -inf, nan, 1, inf, 1,
    };
    const std::array<float, 16> edge_b = {
        -0.9999f, half_ulp, half_ulp * 0.99f, half_ulp * 1.01f, 0x1p-24f, 0x1p-133f,
        0.0f, -0.0f, 65504, 0x1.fep127f, 1, inf, 1, nan, -inf, half_ulp,
    };
    std::vector<uint8_t> expected_a, expected_y;
    if (y_root) {
        expected_y.assign(ggml_nbytes(y_root), 0x7f);
        ggml_backend_tensor_set(y_root, expected_y.data(), 0, expected_y.size());
    }
    // Feed identical logical values to ACLIB views and contiguous CPU inputs.
    // CPU ADD in this version itself requires contiguous rows for the first input.
    for (const auto & operands : { std::array<ggml_tensor *, 3>{ a, a_root, ca }, { b, b_root, cb } }) {
        const auto * input = operands[0];
        auto * root = operands[1];
        auto * reference = operands[2];
        const size_t item_size = ggml_type_size(input->type);
        std::vector<uint8_t> storage(ggml_nbytes(root), 0x7f), packed(ggml_nbytes(reference));
        for (int64_t j = 0; j < ggml_nelements(input); ++j) {
            int64_t i0, i1, i2, i3;
            ggml_unravel_index(input, j, &i0, &i1, &i2, &i3);
            const size_t offset = input->view_offs + i0*input->nb[0] + i1*input->nb[1] + i2*input->nb[2] + i3*input->nb[3];
            const float value = edge_values ? (root == a_root ? edge_a : edge_b)[j % edge_a.size()] :
                float((j * (root == a_root ? 3 : 5)) % 23 - 11);
            store_value(input->type, storage.data() + offset, value);
            store_value(input->type, packed.data() + j * item_size, value);
        }
        ggml_backend_tensor_set(root, storage.data(), 0, storage.size());
        if (root == a_root) {
            expected_a = std::move(storage);
        }
        ggml_backend_tensor_set(reference, packed.data(), 0, packed.size());
        const auto descriptor = ggml_allspark_to_aclib(input, input->data);
        if (descriptor->ptr.get() != input->data || descriptor->offset != 0 ||
            descriptor->shape.size() != size_t(ggml_n_dims(input))) {
            return false;
        }
        for (int j = 0; j < ggml_n_dims(input); ++j) {
            const int axis = ggml_n_dims(input) - j - 1;
            if (descriptor->shape[j] != input->ne[axis] || descriptor->strides[j] != int64_t(input->nb[axis] / item_size)) {
                return false;
            }
        }
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const auto & ops = submitted_ops(backend_ctx);
    bool directly_bound = ops.size() == size_t(iterations);
    for (int i = 0; i < iterations && directly_bound; ++i) {
        const auto & add = ops[i];
        const auto * node = ggml_graph_node(graph, ggml_graph_n_nodes(graph) - iterations + i);
        ggml_allspark_binary_plan plan;
        directly_bound = ggml_allspark_prepare_binary(node, plan) &&
            (inplace ? std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp_>>(add->op) :
                       std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp>>(add->op)) &&
            add->inputs.size() == 2 && add->outputs.size() == 1 &&
            add->inputs[0]->ptr.get() == node->src[0]->data && add->inputs[1]->ptr.get() == b->data &&
            add->outputs[0]->ptr.get() == node->data &&
            add->outputs[0]->shape.size() == plan.layouts[2].rank &&
            add->outputs[0]->strides.size() == plan.layouts[2].rank &&
            std::equal(add->outputs[0]->shape.begin(), add->outputs[0]->shape.end(), plan.layouts[2].shape.begin()) &&
            std::equal(add->outputs[0]->strides.begin(), add->outputs[0]->strides.end(), plan.layouts[2].strides.begin());
    }
    ggml_backend_synchronize(backend);
    if (!directly_bound) {
        fprintf(stderr, "AllSpark ADD: expected one ACLIB ADD per node bound to its input and output layouts\n");
        return false;
    }
    if (ggml_backend_graph_compute(cpu, cpu_graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    if (y->type != cy->type || !ggml_are_same_shape(y, cy) ||
        (inplace && (y->data != a->data || !ggml_are_same_stride(y, a)))) {
        return false;
    }
    auto * result = inplace ? a_root : y_root ? y_root : y;
    std::vector<uint8_t> actual(ggml_nbytes(result)), expected(ggml_nbytes(cy));
    ggml_backend_tensor_get(result, actual.data(), 0, actual.size());
    ggml_backend_tensor_get(cy, expected.data(), 0, expected.size());
    const size_t item_size = ggml_type_size(y->type);
    for (int64_t j = 0; j < ggml_nelements(y); ++j) {
        int64_t i0, i1, i2, i3;
        ggml_unravel_index(y, j, &i0, &i1, &i2, &i3);
        const size_t offset = y->view_offs + i0*y->nb[0] + i1*y->nb[1] + i2*y->nb[2] + i3*y->nb[3];
        const auto * expected_value = expected.data() + j * item_size;
        const auto * actual_value = actual.data() + offset;
        const bool equal = is_add_test_nan(y->type, expected_value) ? is_add_test_nan(y->type, actual_value) :
            memcmp(actual_value, expected_value, item_size) == 0;
        if (!equal) {
            fprintf(stderr, "AllSpark ADD: result differs from CPU at element %lld\n", (long long) j);
            return false;
        }
        if (inplace || y_root) {
            auto & expected_storage = inplace ? expected_a : expected_y;
            memcpy(expected_storage.data() + offset, actual_value, item_size);
        }
    }
    if (y_root && actual != expected_y) {
        fprintf(stderr, "AllSpark ADD: modified the output view's surrounding storage\n");
        return false;
    }
    if (!inplace) {
        actual.resize(expected_a.size());
        ggml_backend_tensor_get(a_root, actual.data(), 0, actual.size());
    }
    if (actual != expected_a) {
        const size_t offset = std::mismatch(actual.begin(), actual.end(), expected_a.begin()).first - actual.begin();
        fprintf(stderr, "AllSpark ADD: first input storage mismatch at byte %zu: %02x != %02x\n",
                offset, unsigned(actual[offset]), unsigned(expected_a[offset]));
        return false;
    }
    return true;
}

static bool test_mixed_add_cast(ggml_backend_t device, ggml_backend_t cpu, ggml_type type,
                                ggml_type output_type, bool padded = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), type, padded ? 64 : 32, 2);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, padded ? 64 : 32, 2);
    auto * left = padded ? ggml_view_2d(ctx.get(), a, 32, 2, a->nb[1], ggml_row_size(type, 32)) : a;
    auto * right = padded ? ggml_view_2d(ctx.get(), b, 32, 2, b->nb[1], 32 * sizeof(float)) : b;
    auto * output = ggml_add_cast(ctx.get(), left, right, output_type);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    if (!ggml_backend_supports_op(device, output)) return false;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer) return false;
    std::vector<float> left_values(ggml_nelements(a)), right_values(ggml_nelements(b));
    for (size_t index = 0; index < left_values.size(); ++index) {
        left_values[index] = float(int(index % 13) - 6) * (0.25f + float(index / 32)) + float(index / 32);
        right_values[index] = float(int(index % 7) - 3) * 0.125f;
    }
    std::vector<uint8_t> left_encoded(ggml_nbytes(a));
    ggml_get_type_traits(type)->from_float_ref(left_values.data(), left_encoded.data(), ggml_nelements(a));
    ggml_backend_tensor_set(a, left_encoded.data(), 0, left_encoded.size());
    ggml_backend_tensor_set(b, right_values.data(), 0, right_values.size() * sizeof(float));
    auto reference = ggml_backend_graph_copy(cpu, graph);
    if (!reference.buffer) return false;
    const bool cpu_ok = ggml_backend_graph_compute(cpu, reference.graph) == GGML_STATUS_SUCCESS;
    const bool device_ok = ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS;
    std::vector<uint8_t> expected(ggml_nbytes(output)), actual(expected.size());
    if (cpu_ok && device_ok) {
        ggml_backend_tensor_get(ggml_graph_node(reference.graph, ggml_graph_n_nodes(reference.graph) - 1), expected.data(), 0, expected.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size());
    }
    ggml_backend_graph_copy_free(reference);
    if (!cpu_ok || !device_ok) return false;
    std::vector<float> expected_float(64), actual_float(64);
    if (output_type == GGML_TYPE_F32) {
        std::memcpy(expected_float.data(), expected.data(), expected.size());
        std::memcpy(actual_float.data(), actual.data(), actual.size());
    } else if (output_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(expected.data()), expected_float.data(), 64);
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(actual.data()), actual_float.data(), 64);
    } else {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(expected.data()), expected_float.data(), 64);
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(actual.data()), actual_float.data(), 64);
    }
    double squared_error = 0, squared_reference = 0;
    for (size_t index = 0; index < expected_float.size(); ++index) {
        const double difference = double(actual_float[index]) - expected_float[index];
        squared_error += difference * difference;
        squared_reference += double(expected_float[index]) * expected_float[index];
    }
    return squared_error <= 1e-7 * squared_reference;
}

int main() {
    auto * dev = ggml_backend_dev_by_name("allspark:0");
    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) return 1;
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    if (!backend || !cpu) return 1;
    test_graph actual(backend.get());
    test_graph reference(cpu.get());
    if (!actual.buffer || !reference.buffer || !ggml_backend_dev_supports_op(dev, actual.y)) return 1;

    if (!test_invalid_add_operands(backend.get())) {
        print_test(dev, "invalid-add-operands", "failed");
        return 1;
    }
    print_test(dev, "invalid-add-operands", "passed");
    if (!test_empty_add(backend.get())) {
        print_test(dev, "empty-add", "failed");
        return 1;
    }
    print_test(dev, "empty-add", "passed");
    for (auto type : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        for (auto output_type : { type, GGML_TYPE_F32 }) {
            if (!test_mixed_add_cast(backend.get(), cpu.get(), type, output_type)) {
                print_test(dev, "mixed-add-cast", "failed");
                return 1;
            }
        }
    }
    print_test(dev, "mixed-add-cast", "passed");
    for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1 }) {
        for (auto output_type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            for (bool padded : { false, true }) {
                const bool ok = test_mixed_add_cast(backend.get(), cpu.get(), type, output_type, padded);
                printf("ADD %s + f32 -> %s padded=%d: %s\n", ggml_type_name(type), ggml_type_name(output_type),
                       padded, ok ? "PASS" : "FAIL");
                if (!ok) return 1;
            }
        }
    }
    {
        ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
        auto * left = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_1, 32, 2);
        auto * right = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 32, 2);
        auto * row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 32);
        auto * other = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q5_0, 32, 2);
        if (ggml_backend_supports_op(backend.get(), ggml_add_cast(ctx.get(), left, row, GGML_TYPE_F32)) ||
            ggml_backend_supports_op(backend.get(), ggml_add_cast(ctx.get(), other, right, GGML_TYPE_F32)) ||
            ggml_backend_supports_op(backend.get(), ggml_add(ctx.get(), left, right))) return 1;
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    if (ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, reference.y)) {
        print_test(dev, "reject-cpu-storage", "failed");
        return 1;
    }
    print_test(dev, "reject-cpu-storage", "passed");
    const std::array<float, 8> a_integer = { 1, -2, 3, 0, 10, 20, -5, 7 };
    const std::array<float, 8> b_integer = { 4, 6, -3, 8, -1, 2, 5, -7 };
    const auto run = std::chrono::system_clock::now().time_since_epoch().count();
    printf("run=%lld backend=%s device=%s shape=[2,4] strides=[4,1] dtype=F32\n",
           (long long) run, ggml_backend_name(backend.get()), ggml_backend_dev_description(dev));
    for (int round = 0; round < 3; round++) {
        auto a = a_integer;
        auto b = b_integer;
        std::array<float, 8> expected = { 5, 4, 0, 8, 9, 22, 0, 0 };
        if (round == 1) {
            b.fill(0);
            expected = a;
        } else if (round == 2) {
            a.fill(1.0f);
            b.fill(0x1p-12f);
            expected.fill(1.000244140625f);
        }
        for (auto * graph : { &actual, &reference }) {
            ggml_backend_tensor_set(graph->a, a.data(), 0, sizeof(a));
            ggml_backend_tensor_set(graph->b, b.data(), 0, sizeof(b));
        }
        printf("run=%lld test=add round=%d backend=%s device=%s begin\n", (long long) run, round, ggml_backend_name(backend.get()), ggml_backend_dev_description(dev));
        fflush(stdout);
        if (ggml_backend_graph_compute(backend.get(), actual.graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "AllSpark ADD: test=add round=%d backend=%s graph execution failed\n", round, ggml_backend_name(backend.get()));
            return 1;
        }
        printf("run=%lld test=add round=%d backend=%s passed\n", (long long) run, round, ggml_backend_name(backend.get()));
        printf("run=%lld test=add-reference round=%d backend=%s device=%s begin\n", (long long) run, round, ggml_backend_name(cpu.get()), ggml_backend_dev_description(cpu_dev));
        fflush(stdout);
        if (ggml_backend_graph_compute(cpu.get(), reference.graph) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "AllSpark ADD: test=add-reference round=%d backend=%s graph execution failed\n", round, ggml_backend_name(cpu.get()));
            return 1;
        }
        printf("run=%lld test=add-reference round=%d backend=%s passed\n", (long long) run, round, ggml_backend_name(cpu.get()));
        printf("run=%lld test=compare round=%d backend=%s reference_backend=%s begin\n", (long long) run, round, ggml_backend_name(backend.get()), ggml_backend_name(cpu.get()));
        fflush(stdout);
        std::array<float, 8> output, output_cpu;
        ggml_backend_tensor_get(actual.y, output.data(), 0, sizeof(output));
        ggml_backend_tensor_get(reference.y, output_cpu.data(), 0, sizeof(output_cpu));
        if (output != expected || output != output_cpu) {
            fprintf(stderr, "AllSpark ADD: test=compare round=%d backend=%s reference_backend=%s incorrect result\n", round, ggml_backend_name(backend.get()), ggml_backend_name(cpu.get()));
            return 1;
        }
        printf("run=%lld test=compare round=%d backend=%s reference_backend=%s numerical comparison passed\n", (long long) run, round, ggml_backend_name(backend.get()), ggml_backend_name(cpu.get()));
        fflush(stdout);
    }
    for (size_t count : { 1, 3, 8, 64, 255, 256, 257, 65537 }) {
        const size_t a = 8, b = a + 2 * count + 8;
        for (size_t y : { a, b, a - 1, a + 1, b - 1, b + 1, a + count }) {
            printf("AllSpark ADD: overlap count=%zu a=%zu b=%zu y=%zu\n", count, a, b, y);
            if (!test_overlap(backend.get(), count, a, b, y)) {
                print_test(dev, "overlap", "failed");
                return 1;
            }
        }
        if (!test_overlap(backend.get(), count, a, a, a) ||
            !test_overlap(backend.get(), count, a, a + 1, a) ||
            !test_overlap(backend.get(), count, a, a, a + count) ||
            !test_overlap(backend.get(), count, a, b, a, count, 2) ||
            !test_overlap(backend.get(), count, a, a + 1, a, 1) ||
            !test_overlap(backend.get(), count, a, b, b, 1)) {
            print_test(dev, "overlap-both-inputs", "failed");
            return 1;
        }
    }
    printf("AllSpark ADD: output alias dispatch and rejection passed\n");
    struct layout_case {
        const char * name;
        ggml_type type;
        std::vector<int64_t> a, b;
        input_layout al = input_layout::dense, bl = input_layout::dense;
        bool inplace = false;
    };
    using L = input_layout;
    const layout_case cases[] = {
        { "scalar", GGML_TYPE_F32, {1}, {1} },
        { "rank1", GGML_TYPE_F32, {3}, {3} },
        { "rank2", GGML_TYPE_F32, {8, 2}, {8, 2} },
        { "rank3-singleton", GGML_TYPE_F32, {4, 1, 3}, {4, 1, 3} },
        { "rank4", GGML_TYPE_F32, {3, 2, 2, 2}, {3, 2, 2, 2} },
        { "gap-src0", GGML_TYPE_F32, {4, 3}, {4, 3}, L::row_gap },
        { "transpose-src1", GGML_TYPE_F32, {4, 3}, {4, 3}, L::dense, L::transpose },
        { "transpose-both", GGML_TYPE_F32, {4, 3}, {4, 3}, L::transpose, L::transpose },
        { "permute-4d", GGML_TYPE_F32, {3, 4, 2, 2}, {3, 4, 2, 2}, L::permute, L::permute },
        { "singleton-broadcast", GGML_TYPE_F32, {4, 3}, {4, 1} },
        { "scalar-broadcast", GGML_TYPE_F32, {4, 3}, {1} },
        { "repeat-1d", GGML_TYPE_F32, {6}, {2} },
        { "repeat-2d", GGML_TYPE_F32, {6, 4}, {2, 2} },
        { "repeat-4d", GGML_TYPE_F32, {4, 4, 4, 4}, {2, 2, 2, 2} },
        { "repeat-strided", GGML_TYPE_F32, {6, 4}, {2, 2}, L::row_gap, L::transpose },
        { "f16", GGML_TYPE_F16, {8, 3}, {8, 3} },
        { "bf16", GGML_TYPE_BF16, {8, 3}, {8, 3} },
        { "f16-repeat-strided", GGML_TYPE_F16, {6, 4}, {2, 2}, L::row_gap, L::transpose },
        { "bf16-broadcast-strided", GGML_TYPE_BF16, {4, 3}, {1, 3}, L::transpose, L::row_gap },
        { "explicit-inplace", GGML_TYPE_F32, {8, 3}, {8, 3}, L::dense, L::dense, true },
        { "inplace-f16", GGML_TYPE_F16, {8, 3}, {8, 3}, L::dense, L::dense, true },
        { "inplace-bf16", GGML_TYPE_BF16, {8, 3}, {8, 3}, L::dense, L::dense, true },
    };
    for (const auto & c : cases) {
        print_test(dev, c.name, "begin");
        if (!test_add_layout(backend.get(), cpu.get(), c.type, c.a, c.b, c.al, c.bl, c.inplace)) {
            print_test(dev, c.name, "failed");
            return 1;
        }
        print_test(dev, c.name, "passed");
    }
    printf("AllSpark ADD: %zu layout/dtype cases passed against CPU\n", sizeof(cases) / sizeof(cases[0]));
    for (ggml_type type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        if (!test_add_layout(backend.get(), cpu.get(), type, { 4, 4, 4, 4 }, { 2, 2, 2, 2 },
                L::dense, L::dense, false, 1, false, L::row_gap)) {
            fprintf(stderr, "AllSpark ADD: rank-eight broadcast to strided output failed for %s\n", ggml_type_name(type));
            return 1;
        }
        for (const bool strided : { false, true }) {
            if (!test_add_layout(backend.get(), cpu.get(), type, { 8, 2 }, { 8, 2 },
                    strided ? L::row_gap : L::dense, strided ? L::transpose : L::dense, false, 1, true)) {
                fprintf(stderr, "AllSpark ADD: edge values failed for %s, strided=%d\n", ggml_type_name(type), strided);
                return 1;
            }
        }
        const layout_case inplace_cases[] = {
            { "inplace-row-gap", type, { 8, 3 }, { 8, 3 }, L::row_gap, L::dense, true },
            { "inplace-transposed-rhs", type, { 8, 3 }, { 8, 3 }, L::dense, L::transpose, true },
            { "inplace-transposed-output", type, { 8, 3 }, { 8, 3 }, L::transpose, L::transpose, true },
            { "inplace-scalar-broadcast", type, { 8, 3 }, { 1 }, L::dense, L::dense, true },
            { "inplace-singleton-broadcast", type, { 8, 3 }, { 8, 1 }, L::dense, L::dense, true },
            { "inplace-repeat", type, { 6, 4 }, { 2, 2 }, L::dense, L::dense, true },
            { "inplace-repeat-4d", type, { 4, 4, 4, 4 }, { 2, 2, 2, 2 }, L::row_gap, L::dense, true },
        };
        for (const auto & c : inplace_cases) {
            if (!test_add_layout(backend.get(), cpu.get(), c.type, c.a, c.b, c.al, c.bl, c.inplace, 2)) {
                fprintf(stderr, "AllSpark ADD: %s chain failed for %s\n", c.name, ggml_type_name(type));
                return 1;
            }
        }
        printf("AllSpark ADD: direct output and broadcast cases passed for %s\n", ggml_type_name(type));
    }
    printf("AllSpark ADD: 3/3 numerical comparisons passed; correlate this run with device trace\n");
    return 0;
}
