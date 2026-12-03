#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"
#include "ggml-allspark/op_tensor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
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

static bool test_descriptor(const ggml_tensor * tensor) {
    const auto ace = ggml_allspark_to_ace(tensor, tensor->data);
    return ace->dtype == allspark::aclib::DataType::kFloat32 &&
        ace->shape == std::vector<int64_t>({ 2, 4 }) && ace->strides == std::vector<int64_t>({ 4, 1 }) &&
        ace->offset == 0 && ace->ptr.get() == tensor->data;
}

static bool test_capabilities(ggml_backend_dev_t dev) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * narrow = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 1);
    auto * half = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 4, 2);
    auto * integer = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 2);
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * strided = ggml_view_2d(ctx.get(), storage, 4, 2, 32, 0);
    auto * transposed = ggml_transpose(ctx.get(), a);
    auto * view = ggml_view_2d(ctx.get(), a, 4, 2, 16, 0);
    auto * reshaped = ggml_reshape_1d(ctx.get(), a, 8);
    auto * permuted = ggml_permute(ctx.get(), a, 1, 0, 2, 3);
    if (!ggml_backend_dev_supports_op(dev, a) || !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, b)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, narrow)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, half)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), strided, strided)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add_inplace(ctx.get(), a, b)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), transposed, transposed)) ||
        ggml_backend_dev_supports_op(dev, ggml_add_inplace(ctx.get(), strided, strided)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, a)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), integer, integer)) ||
        ggml_backend_dev_supports_op(dev, ggml_sqr(ctx.get(), a))) {
        return false;
    }
    for (auto * tensor : { transposed, view, reshaped, permuted }) {
        if (!ggml_backend_dev_supports_op(dev, tensor)) {
            return false;
        }
    }
    view->view_offs = 32;
    return !ggml_backend_dev_supports_op(dev, view);
}

static bool test_roundtrip(ggml_backend_dev_t dev, ggml_tensor * tensor, const std::array<float, 8> & input) {
    print_test(dev, "transfer-roundtrip", "begin");
    std::array<float, 8> output;
    ggml_backend_tensor_set(tensor, input.data(), 0, sizeof(input));
    ggml_backend_tensor_get(tensor, output.data(), 0, sizeof(output));
    if (input != output) {
        print_test(dev, "transfer-roundtrip", "failed");
        return false;
    }
    print_test(dev, "transfer-roundtrip", "passed");
    print_test(dev, "transfer-partial-write", "begin");
    const float patch = 17.0f;
    ggml_backend_tensor_set(tensor, &patch, sizeof(float), sizeof(float));
    ggml_backend_tensor_get(tensor, output.data(), 0, sizeof(output));
    auto expected = input;
    expected[1] = patch;
    const bool success = output == expected;
    print_test(dev, "transfer-partial-write", success ? "passed" : "failed");
    return success;
}

static bool test_overlap(ggml_backend_t backend, size_t count, size_t a_offset, size_t b_offset, size_t y_offset) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, count);
    auto * y = ggml_add(ctx.get(), a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t total = std::max({ a_offset, b_offset, y_offset }) + count + 8;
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
    const auto & pool = static_cast<ggml_backend_allspark_context *>(backend->context)->pool;
    size_t blocks = 0;
    for (int round = 0; round < 2; ++round) {
        std::vector<float> input(total), result(total);
        for (size_t i = 0; i < total; ++i) {
            input[i] = float(int(i % 31) - 15 + round);
        }
        auto expected = input;
        for (size_t i = 0; i < count; ++i) {
            expected[y_offset + i] = input[a_offset + i] + input[b_offset + i];
        }
        ggml_backend_tensor_set(whole, input.data(), 0, total * sizeof(float));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(whole, result.data(), 0, total * sizeof(float));
        if (result != expected || (round && blocks != pool.blocks.size())) {
            return false;
        }
        blocks = pool.blocks.size();
    }
    return true;
}

static bool test_stream_pool_reuse(ggml_backend_t backend, bool strided_rhs) {
    const auto & pool = static_cast<ggml_backend_allspark_context *>(backend->context)->pool;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * output = input;
    std::array<ggml_tensor *, 3> addends;
    std::array<ggml_tensor *, 3> roots;
    for (size_t i = 0; i < addends.size(); ++i) {
        roots[i] = strided_rhs ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2) : ggml_dup_tensor(ctx.get(), input);
        addends[i] = strided_rhs ? ggml_view_2d(ctx.get(), roots[i], 4, 2, roots[i]->nb[1], 0) : roots[i];
        output = ggml_add(ctx.get(), output, addends[i]);
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) {
        return false;
    }
    for (auto * node = output; node != input; node = node->src[0]) {
        if (node->data != node->src[0]->data) {
            return false;
        }
    }
    for (int round = 0; round < 2; ++round) {
        std::array<float, 8> expected;
        expected.fill(float(round));
        ggml_backend_tensor_set(input, expected.data(), 0, sizeof(expected));
        for (size_t i = 0; i < addends.size(); ++i) {
            std::array<float, 16> values{};
            for (size_t j = 0; j < expected.size(); ++j) {
                const float value = float((i + 1) * (j + 1));
                values[strided_rhs ? 8 * (j / 4) + j % 4 : j] = value;
                expected[j] += value;
            }
            ggml_backend_tensor_set(roots[i], values.data(), 0, ggml_nbytes(roots[i]));
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        std::array<float, 8> result;
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        size_t output_blocks = 0, workspace_blocks = 0, raw_bytes = 0;
        for (const auto & block : pool.blocks) {
            if (block->used || !block->raw) {
                return false;
            }
            output_blocks += block->alignment == GGML_ALLSPARK_ALIGNMENT;
            workspace_blocks += block->alignment == GGML_ALLSPARK_WORKSPACE_ALIGNMENT;
            raw_bytes += block->capacity + (uintptr_t(block->data) - uintptr_t(block->raw));
        }
        printf("AllSpark ADD: pool strided_rhs=%d round=%d graph_bytes=%zu output_blocks=%zu workspace_blocks=%zu raw_bytes=%zu\n",
               strided_rhs, round, ggml_gallocr_get_buffer_size(alloc.get(), 0), output_blocks, workspace_blocks, raw_bytes);
        const size_t expected_output_blocks = GGML_ALLSPARK_HAS_ADD_INPLACE && !strided_rhs ? 0 : 1;
        if (result != expected || output_blocks != expected_output_blocks || workspace_blocks > 1) {
            return false;
        }
    }
    return true;
}

static bool test_graph_preflight(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * b = ggml_dup_tensor(ctx.get(), a);
    auto * y = ggml_add(ctx.get(), a, b);
    auto * z = ggml_add(ctx.get(), y, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, z);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }

    std::array<float, 8> input, sentinel, result;
    input.fill(2.0f);
    sentinel.fill(42.0f);
    ggml_backend_tensor_set(a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(b, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(y, sentinel.data(), 0, sizeof(sentinel));
    ggml_backend_tensor_set(z, sentinel.data(), 0, sizeof(sentinel));

    // Invalid storage on the second ADD must prevent the first ADD from running.
    void * data = z->data;
    z->data = nullptr;
    const auto status = ggml_backend_graph_compute(backend, graph);
    z->data = data;
    if (status != GGML_STATUS_FAILED) {
        return false;
    }
    for (auto * tensor : { y, z }) {
        ggml_backend_tensor_get(tensor, result.data(), 0, sizeof(result));
        if (result != sentinel) {
            return false;
        }
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::array<float, 8> expected;
    expected.fill(6.0f);
    ggml_backend_tensor_get(z, result.data(), 0, sizeof(result));
    return result == expected;
}

static bool test_graph_rebind(ggml_backend_dev_t dev, const char * backend_params) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, backend_params));
    if (!backend) {
        return false;
    }
    test_graph graph(backend.get());
    if (!graph.buffer || graph.a->buffer != graph.y->buffer) {
        return false;
    }
    const auto & pool = static_cast<ggml_backend_allspark_context *>(backend->context)->pool;
    void * output = graph.y->data;
    void * partial = (char *) graph.a->data + sizeof(float);
    // Reuse the same graph with independent, exactly aliased, and partially overlapping output storage.
    const std::array<void *, 4> addresses = { output, graph.a->data, output, partial };
    const std::array<size_t, 4> expected_blocks = { 0, GGML_ALLSPARK_HAS_ADD_INPLACE ? 0u : 1u,
        GGML_ALLSPARK_HAS_ADD_INPLACE ? 0u : 1u, 1 };
    for (size_t round = 0; round < addresses.size(); ++round) {
        graph.y->data = addresses[round];
        std::array<float, 8> a, b, expected, result;
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = float(i + round);
            b[i] = float(2 * i + 1);
            expected[i] = a[i] + b[i];
        }
        ggml_backend_tensor_set(graph.a, a.data(), 0, sizeof(a));
        ggml_backend_tensor_set(graph.b, b.data(), 0, sizeof(b));
        if (ggml_backend_graph_compute(backend.get(), graph.graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(graph.y, result.data(), 0, sizeof(result));
        size_t output_blocks = 0;
        for (const auto & block : pool.blocks) {
            output_blocks += block->alignment == GGML_ALLSPARK_ALIGNMENT;
        }
        if (result != expected || output_blocks != expected_blocks[round]) {
            return false;
        }
    }
    return true;
}

enum class input_layout { dense, row_gap, transpose, permute };

static ggml_tensor * make_input(ggml_context * ctx, ggml_type type, const std::vector<int64_t> & shape,
        input_layout layout, ggml_tensor * & root) {
    if (layout == input_layout::row_gap) {
        root = ggml_new_tensor_2d(ctx, type, 2 * shape[0] + 2, shape[1]);
        return ggml_view_2d(ctx, root, shape[0], shape[1], root->nb[1], ggml_type_size(type));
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

static bool test_add_layout(ggml_backend_t backend, ggml_backend_t cpu, ggml_type type,
        const std::vector<int64_t> & a_shape, const std::vector<int64_t> & b_shape,
        input_layout a_layout = input_layout::dense, input_layout b_layout = input_layout::dense,
        bool inplace = false) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    ggml_tensor * a_root, * b_root;
    auto * a = make_input(ctx.get(), type, a_shape, a_layout, a_root);
    auto * b = make_input(ctx.get(), type, b_shape, b_layout, b_root);
    auto * y = inplace ? ggml_add_inplace(ctx.get(), a, b) : ggml_add(ctx.get(), a, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), y)) {
        return false;
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    auto * ca = ggml_new_tensor(cpu_ctx.get(), type, a_shape.size(), a_shape.data());
    auto * cb = ggml_new_tensor(cpu_ctx.get(), type, b_shape.size(), b_shape.data());
    auto * cy = ggml_add(cpu_ctx.get(), ca, cb);
    auto * cpu_graph = ggml_new_graph(cpu_ctx.get());
    ggml_build_forward_expand(cpu_graph, cy);
    ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));
    if (!buffer || !cpu_buffer) {
        return false;
    }
    const size_t item_size = ggml_type_size(type);
    // Feed identical logical values to ACE views and contiguous CPU inputs.
    // CPU ADD in this version itself requires contiguous rows for the first input.
    for (const auto & operands : { std::array<ggml_tensor *, 3>{ a, a_root, ca }, { b, b_root, cb } }) {
        const auto * input = operands[0];
        auto * root = operands[1];
        auto * reference = operands[2];
        std::vector<uint8_t> storage(ggml_nbytes(root), 0x7f), packed(ggml_nbytes(reference));
        for (int64_t j = 0; j < ggml_nelements(input); ++j) {
            int64_t i0, i1, i2, i3;
            ggml_unravel_index(input, j, &i0, &i1, &i2, &i3);
            const size_t offset = input->view_offs + i0*input->nb[0] + i1*input->nb[1] + i2*input->nb[2] + i3*input->nb[3];
            const float value = float((j * (root == a_root ? 3 : 5)) % 23 - 11);
            store_value(type, storage.data() + offset, value);
            store_value(type, packed.data() + j * item_size, value);
        }
        ggml_backend_tensor_set(root, storage.data(), 0, storage.size());
        ggml_backend_tensor_set(reference, packed.data(), 0, packed.size());
        const auto descriptor = ggml_allspark_to_ace(input, input->data);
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
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu, cpu_graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<uint8_t> actual(ggml_nbytes(y)), expected(ggml_nbytes(cy));
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size());
    ggml_backend_tensor_get(cy, expected.data(), 0, expected.size());
    return actual == expected;
}

int main(int argc, char ** argv) {
    const char * backend_params = nullptr;
    if (argc == 3 && strcmp(argv[1], "--backend-params") == 0) {
        backend_params = argv[2];
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--backend-params target=N93P]\n", argv[0]);
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("allspark:0");
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) {
        fprintf(stderr, "AllSpark ADD: missing device\n");
        return 1;
    }
    print_test(dev, "capabilities", "begin");
    if (!test_capabilities(dev)) {
        print_test(dev, "capabilities", "failed");
        return 1;
    }
    print_test(dev, "capabilities", "passed");
    print_test(dev, "initialization", "begin");
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, backend_params));
    if (!backend) {
        print_test(dev, "initialization", "failed");
        return 1;
    }
    print_test(dev, "initialization", "passed");
    if (!test_stream_pool_reuse(backend.get(), false) || !test_stream_pool_reuse(backend.get(), true)) {
        print_test(dev, "stream-pool-reuse", "failed");
        return 1;
    }
    print_test(dev, "stream-pool-reuse", "passed");
    if (!test_graph_preflight(backend.get())) {
        print_test(dev, "graph-preflight", "failed");
        return 1;
    }
    print_test(dev, "graph-preflight", "passed");
    if (!test_graph_rebind(dev, backend_params)) {
        print_test(dev, "graph-rebind", "failed");
        return 1;
    }
    print_test(dev, "graph-rebind", "passed");
    print_test(cpu_dev, "initialization", "begin");
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_dev, nullptr));
    if (!cpu) {
        print_test(cpu_dev, "initialization", "failed");
        return 1;
    }
    print_test(cpu_dev, "initialization", "passed");
    print_test(dev, "allocation", "begin");
    test_graph actual(backend.get());
    if (!actual.buffer || ggml_backend_buffer_get_type(actual.buffer.get()) != ggml_backend_dev_buffer_type(dev)) {
        print_test(dev, "allocation", "failed");
        return 1;
    }
    print_test(dev, "allocation", "passed");
    print_test(cpu_dev, "allocation", "begin");
    test_graph reference(cpu.get());
    if (!reference.buffer) {
        print_test(cpu_dev, "allocation", "failed");
        return 1;
    }
    print_test(cpu_dev, "allocation", "passed");
    for (auto * tensor : { actual.a, actual.b, actual.y }) {
        printf("AllSpark ADD: test=descriptor backend=%s device=%s tensor=%s begin\n", ggml_backend_name(backend.get()), ggml_backend_dev_description(dev), ggml_get_name(tensor));
        fflush(stdout);
        if (!test_descriptor(tensor)) {
            print_test(dev, "descriptor", "failed");
            return 1;
        }
        print_test(dev, "descriptor", "passed");
    }
    printf("AllSpark ADD: test=reject-cpu-storage backend=%s device=%s storage_backend=%s expected=GGML_STATUS_FAILED begin\n",
           ggml_backend_name(backend.get()), ggml_backend_dev_description(dev), ggml_backend_name(cpu.get()));
    fflush(stdout);
    std::array<float, 8> sentinel;
    sentinel.fill(42.0f);
    ggml_backend_tensor_set(reference.y, sentinel.data(), 0, sizeof(sentinel));
    if (ggml_backend_graph_compute(backend.get(), reference.graph) != GGML_STATUS_FAILED) {
        print_test(dev, "reject-cpu-storage", "failed: CPU storage was unexpectedly accepted");
        return 1;
    }
    std::array<float, 8> unchanged;
    ggml_backend_tensor_get(reference.y, unchanged.data(), 0, sizeof(unchanged));
    if (unchanged != sentinel) {
        print_test(dev, "reject-cpu-storage", "failed: rejected graph modified its output");
        return 1;
    }
    print_test(dev, "reject-cpu-storage", "passed (expected rejection; output unchanged)");
    const std::array<float, 8> a_integer = { 1, -2, 3, 0, 10, 20, -5, 7 };
    const std::array<float, 8> b_integer = { 4, 6, -3, 8, -1, 2, 5, -7 };
    if (!test_roundtrip(dev, actual.a, a_integer)) {
        fprintf(stderr, "AllSpark ADD: transfer roundtrip failed\n");
        return 1;
    }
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
    for (size_t count : { size_t(3), size_t(8), size_t(64) }) {
        const size_t a = 8, b = a + 2 * count + 8;
        for (size_t y : { a, b, a - 1, a + 1, b - 1, b + 1, a + count }) {
            printf("AllSpark ADD: overlap count=%zu a=%zu b=%zu y=%zu\n", count, a, b, y);
            if (!test_overlap(backend.get(), count, a, b, y)) {
                print_test(dev, "overlap", "failed");
                return 1;
            }
        }
        if (!test_overlap(backend.get(), count, a, a, a) ||
            !test_overlap(backend.get(), count, a, a + 1, a)) {
            print_test(dev, "overlap-both-inputs", "failed");
            return 1;
        }
    }
    printf("AllSpark ADD: full and partial output overlap passed\n");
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
        { "inplace-strided-rhs", GGML_TYPE_F32, {4, 3}, {4, 3}, L::dense, L::transpose, true },
        { "inplace-broadcast", GGML_TYPE_F32, {4, 3}, {4, 1}, L::dense, L::dense, true },
        { "inplace-f16", GGML_TYPE_F16, {8, 3}, {8, 3}, L::dense, L::dense, true },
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
    printf("AllSpark ADD: 3/3 numerical comparisons passed; correlate this run with device trace\n");
    return 0;
}
