#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/common.h"
#include "ggml-allspark/op_tensor.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>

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
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * strided = ggml_view_2d(ctx.get(), storage, 4, 2, 32, 0);
    auto * transposed = ggml_transpose(ctx.get(), a);
    auto * view = ggml_view_2d(ctx.get(), a, 4, 2, 16, 0);
    auto * reshaped = ggml_reshape_1d(ctx.get(), a, 8);
    auto * permuted = ggml_permute(ctx.get(), a, 1, 0, 2, 3);
    if (!ggml_backend_dev_supports_op(dev, a) || !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, b)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, narrow)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, half)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), strided, strided)) ||
        ggml_backend_dev_supports_op(dev, ggml_add_inplace(ctx.get(), a, b)) ||
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), transposed, transposed)) ||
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

static bool test_overlap(ggml_backend_t backend, size_t offset) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * y = ggml_add(ctx.get(), a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(buft, 3 * alignment + 64));
    if (!buffer) {
        return false;
    }
    char * base = (char *) ggml_backend_buffer_get_base(buffer.get());
    if (ggml_backend_tensor_alloc(buffer.get(), a, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), b, base + 2 * alignment + 32) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), y, base + offset) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const std::array<float, 8> input = { 1, -2, 3, 0, 10, 20, -5, 7 };
    std::array<float, 8> output;
    ggml_backend_tensor_set(a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(b, input.data(), 0, sizeof(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(y, output.data(), 0, sizeof(output));
    for (size_t i = 0; i < output.size(); i++) {
        if (output[i] != input[i] + input[i]) {
            return false;
        }
    }
    return true;
}

static bool test_stream_pool_reuse(ggml_backend_t backend) {
    const auto & pool = static_cast<ggml_backend_allspark_context *>(backend->context)->pool;
    GGML_ASSERT(pool.blocks.empty());
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * output = input;
    std::array<ggml_tensor *, 3> addends;
    for (auto & addend : addends) {
        addend = ggml_dup_tensor(ctx.get(), input);
        output = ggml_add(ctx.get(), output, addend);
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
            std::array<float, 8> values;
            for (size_t j = 0; j < values.size(); ++j) {
                values[j] = float((i + 1) * (j + 1));
                expected[j] += values[j];
            }
            ggml_backend_tensor_set(addends[i], values.data(), 0, sizeof(values));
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
        printf("AllSpark ADD: pool round=%d graph_bytes=%zu output_blocks=%zu workspace_blocks=%zu raw_bytes=%zu\n",
               round, ggml_gallocr_get_buffer_size(alloc.get(), 0), output_blocks, workspace_blocks, raw_bytes);
        if (result != expected || output_blocks != 1 || workspace_blocks > 1) {
            return false;
        }
    }
    return true;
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
    if (!test_stream_pool_reuse(backend.get())) {
        print_test(dev, "stream-pool-reuse", "failed");
        return 1;
    }
    print_test(dev, "stream-pool-reuse", "passed");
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
    for (size_t offset : { size_t(0), sizeof(float) }) {
        const char * test = offset == 0 ? "overlap-full" : "overlap-partial";
        print_test(dev, test, "begin");
        if (!test_overlap(backend.get(), offset)) {
            print_test(dev, test, "failed");
            return 1;
        }
        print_test(dev, test, "passed");
    }
    printf("AllSpark ADD: full and partial output overlap passed\n");
    printf("AllSpark ADD: 3/3 numerical comparisons passed; correlate this run with device trace\n");
    return 0;
}
