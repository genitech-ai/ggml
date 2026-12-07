#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/allspark_ops.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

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
    const auto aclib = ggml_allspark_to_aclib(tensor, tensor->data);
    return aclib->dtype == allspark::aclib::DataType::kFloat32 &&
        aclib->shape == std::vector<int64_t>({ 2, 4 }) && aclib->strides == std::vector<int64_t>({ 4, 1 }) &&
        aclib->offset == 0 && aclib->ptr.get() == tensor->data;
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
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, narrow)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, half)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), strided, strided)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add_inplace(ctx.get(), a, b)) ||
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), transposed, transposed)) ||
        ggml_backend_dev_supports_op(dev, ggml_sqr(ctx.get(), a))) {
        return false;
    }
    for (auto * tensor : { transposed, view, reshaped, permuted }) {
        if (!ggml_backend_dev_supports_op(dev, tensor)) {
            return false;
        }
    }
    view->view_offs = 32;
    // Metadata-only nodes are always supported.
    return ggml_backend_dev_supports_op(dev, view);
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

enum class copy_layout { dense, row_gap, transpose, permute };

static bool test_copy_layout(ggml_backend_t backend, ggml_type type, copy_layout layout) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    const int64_t block = ggml_blck_size(type);
    const size_t type_size = ggml_type_size(type);
    const size_t offset = 2 * type_size;
    const size_t row = (layout == copy_layout::dense ? 4 : 6) * type_size;
    const size_t plane = (layout == copy_layout::dense ? 3 : 4) * row;
    auto * src_root = ggml_new_tensor_1d(ctx.get(), type, 256 * block);
    auto * dst_root = ggml_dup_tensor(ctx.get(), src_root);
    auto make_view = [&](ggml_tensor * root) {
        auto * view = ggml_view_3d(ctx.get(), root, 4 * block, 3, 2, row, plane, offset);
        if (layout == copy_layout::transpose) {
            return ggml_transpose(ctx.get(), view);
        }
        if (layout == copy_layout::permute) {
            return ggml_permute(ctx.get(), view, 1, 2, 0, 3);
        }
        return view;
    };
    auto * src = make_view(src_root);
    auto * dst = make_view(dst_root);
    const size_t bytes = ggml_nbytes(src);
    const size_t root_bytes = ggml_nbytes(src_root);
    size_t checked_bytes;
    if (!ggml_allspark_nbytes(src, checked_bytes) || checked_bytes != bytes ||
        bytes == 0 || offset + bytes >= root_bytes) {
        return false;
    }

    // Exercise a copy between distinct allocations on the same device.
    auto buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr src_buffer(ggml_backend_buft_alloc_buffer(buft, root_bytes));
    ggml_backend_buffer_ptr dst_buffer(ggml_backend_buft_alloc_buffer(buft, root_bytes));
    if (!src_buffer || !dst_buffer ||
        ggml_backend_tensor_alloc(src_buffer.get(), src_root, ggml_backend_buffer_get_base(src_buffer.get())) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(dst_buffer.get(), dst_root, ggml_backend_buffer_get_base(dst_buffer.get())) != GGML_STATUS_SUCCESS ||
        ggml_backend_view_init(src) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dst) != GGML_STATUS_SUCCESS) {
        return false;
    }

    std::vector<uint8_t> input(root_bytes), expected(root_bytes, 0xa5), result(root_bytes);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = (uint8_t) (i % 251);
    }
    ggml_backend_tensor_set(src_root, input.data(), 0, root_bytes);
    ggml_backend_tensor_set(dst_root, expected.data(), 0, root_bytes);
    std::copy_n(input.begin() + offset, bytes, expected.begin() + offset);
    // Call the buffer callback explicitly so a successful host fallback cannot mask a failure.
    if (!ggml_backend_buffer_copy_tensor(src, dst)) {
        return false;
    }
    ggml_backend_tensor_get(dst_root, result.data(), 0, root_bytes);
    if (result != expected) {
        return false;
    }
    ggml_backend_tensor_get(src_root, result.data(), 0, root_bytes);
    return result == input;
}

static bool test_copy_boundaries(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, 64);
    constexpr size_t offset = 4 * sizeof(ggml_fp16_t);
    constexpr size_t partial_offset = offset + sizeof(ggml_fp16_t);
    auto * src = ggml_view_2d(ctx.get(), root, 4, 2, 4 * sizeof(ggml_fp16_t), offset);
    auto * alias = ggml_view_2d(ctx.get(), root, 4, 2, 4 * sizeof(ggml_fp16_t), offset);
    auto * partial = ggml_view_2d(ctx.get(), root, 4, 2, 4 * sizeof(ggml_fp16_t), partial_offset);
    constexpr size_t disjoint_offset = 32 * sizeof(ggml_fp16_t);
    auto * disjoint = ggml_view_2d(ctx.get(), root, 4, 2, 4 * sizeof(ggml_fp16_t), disjoint_offset);
    auto * strided = ggml_view_2d(ctx.get(), root, 4, 2, 6 * sizeof(ggml_fp16_t), 0);
    auto * reshaped = ggml_reshape_1d(ctx.get(), src, 8);
    auto * different_type = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I16, 4, 2);
    auto * empty_a = ggml_view_1d(ctx.get(), root, 0, 0);
    auto * empty_b = ggml_view_1d(ctx.get(), root, 0, offset);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    const size_t bytes = ggml_nbytes(root);
    const size_t copy_bytes = ggml_nbytes(src);
    std::vector<uint8_t> input(bytes), result(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        input[i] = (uint8_t) i;
    }
    ggml_backend_tensor_set(root, input.data(), 0, bytes);
    if (!ggml_backend_buffer_copy_tensor(src, alias) || !ggml_backend_buffer_copy_tensor(empty_a, empty_b) ||
        ggml_backend_buffer_copy_tensor(src, partial) || ggml_backend_buffer_copy_tensor(src, strided) ||
        ggml_backend_buffer_copy_tensor(src, reshaped) || ggml_backend_buffer_copy_tensor(src, different_type)) {
        return false;
    }
    // A malformed view address must never reach the runtime copy.
    void * data = alias->data;
    alias->data = (char *) root->data + bytes;
    const bool accepted = ggml_backend_buffer_copy_tensor(src, alias);
    alias->data = data;
    if (accepted) {
        return false;
    }
    const size_t stride = src->nb[1];
    src->nb[1] = alias->nb[1] = SIZE_MAX;
    const bool accepted_overflow = ggml_backend_buffer_copy_tensor(src, alias);
    src->nb[1] = alias->nb[1] = stride;
    if (accepted_overflow) {
        return false;
    }
    // Identical, empty and rejected copies must not modify storage.
    ggml_backend_tensor_get(root, result.data(), 0, bytes);
    if (result != input) {
        return false;
    }
    auto expected = input;
    // A disjoint range in the same allocation still takes the direct copy path.
    if (!ggml_backend_buffer_copy_tensor(src, disjoint)) {
        return false;
    }
    std::copy_n(input.begin() + offset, copy_bytes, expected.begin() + disjoint_offset);
    ggml_backend_tensor_get(root, result.data(), 0, bytes);
    if (result != expected) {
        return false;
    }
    // The public entry point stages partially overlapping copies through host memory.
    std::copy_n(input.begin() + offset, copy_bytes, expected.begin() + partial_offset);
    ggml_backend_tensor_copy(src, partial);
    ggml_backend_tensor_get(root, result.data(), 0, bytes);
    return result == expected;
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

static bool test_pool_selection(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & pool = ctx.pool;
    constexpr size_t mib = 1024 * 1024;
    void * large_data;
    void * small_data;
    {
        ggml_allspark_pool_alloc large(ctx), small(ctx);
        if (!large.alloc(8 * mib, GGML_ALLSPARK_ALIGNMENT) || !small.alloc(mib, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        large_data = large.data();
        small_data = small.data();
    }
    {
        ggml_allspark_pool_alloc small(ctx), large(ctx);
        if (!small.alloc(mib, GGML_ALLSPARK_ALIGNMENT) || small.data() != small_data ||
            !large.alloc(8 * mib, GGML_ALLSPARK_ALIGNMENT) || large.data() != large_data ||
            pool.stats.reuse_hits != 2 || pool.stats.new_allocations != 2) {
            return false;
        }
    }
    {
        ggml_allspark_pool_alloc workspace(ctx);
        if (!workspace.alloc(32, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) ||
            (uintptr_t) workspace.data() % GGML_ALLSPARK_WORKSPACE_ALIGNMENT || pool.stats.new_allocations != 3) {
            return false;
        }
        workspace.defer_release();
    }
    // A deferred block from a failed submission must survive until stream synchronization.
    if (std::count_if(pool.blocks.begin(), pool.blocks.end(), [](const auto & block) { return block->used; }) != 1) {
        return false;
    }
    ggml_backend_synchronize(backend.get());
    if (std::any_of(pool.blocks.begin(), pool.blocks.end(), [](const auto & block) { return block->used; })) {
        return false;
    }
    pool.clear();
    // Match the capacities exactly and verify that the lower alignment wins the tie.
    size_t capacity;
    {
        ggml_allspark_pool_alloc aligned(ctx), unaligned(ctx);
        if (!aligned.alloc(32, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        capacity = pool.blocks.front()->capacity;
        if (!unaligned.alloc(capacity, 1)) {
            return false;
        }
        large_data = aligned.data();
        small_data = unaligned.data();
    }
    ggml_allspark_pool_alloc unaligned(ctx), aligned(ctx);
    return unaligned.alloc(capacity, 1) && unaligned.data() == small_data &&
        aligned.alloc(capacity, GGML_ALLSPARK_ALIGNMENT) && aligned.data() == large_data;
}

struct pool_fault_injection {
    explicit pool_fault_injection(ggml_allspark_pool & pool) : pool(pool), malloc_device(pool.malloc_device), free_device(pool.free_device) {
        GGML_ASSERT(!active);
        active = this;
        pool.malloc_device = test_malloc;
        pool.free_device = test_free;
    }

    ~pool_fault_injection() {
        pool.malloc_device = malloc_device;
        pool.free_device = free_device;
        active = nullptr;
    }

    static rtError_t test_malloc(void ** ptr, size_t size) {
        active->malloc_calls++;
        if (active->failures > 0) {
            active->failures--;
            return active->error;
        }
        if (active->invalid_address) {
            *ptr = (void *) UINTPTR_MAX;
            return rtSuccess;
        }
        return active->malloc_device(ptr, size);
    }

    static rtError_t test_free(void * ptr) {
        active->free_calls++;
        active->last_freed = ptr;
        if ((uintptr_t) ptr == UINTPTR_MAX) {
            return rtSuccess;
        }
        return active->free_device(ptr);
    }

    static pool_fault_injection * active;
    ggml_allspark_pool & pool;
    decltype(&rtMalloc) malloc_device;
    decltype(&rtFree) free_device;
    rtError_t error = rtErrorMemoryAllocation;
    int failures = 0;
    bool invalid_address = false;
    size_t malloc_calls = 0;
    size_t free_calls = 0;
    void * last_freed = nullptr;
};

pool_fault_injection * pool_fault_injection::active = nullptr;

static bool test_pool_oom(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & pool = ctx.pool;
    pool_fault_injection fault(pool);
    ggml_allspark_pool_alloc tmp(ctx);
    if (!tmp.alloc(32, GGML_ALLSPARK_ALIGNMENT)) {
        return false;
    }
    const auto * borrowed = pool.blocks.front().get();
    const size_t borrowed_bytes = borrowed->raw_bytes;
    const void * borrowed_data = tmp.data();
    {
        ggml_allspark_pool_alloc invalid(ctx);
        if (invalid.alloc(SIZE_MAX, GGML_ALLSPARK_ALIGNMENT) || fault.malloc_calls != 1) {
            return false;
        }
    }
    // No cached block is available, so OOM must not cause a retry.
    fault.failures = 1;
    {
        ggml_allspark_pool_alloc workspace(ctx);
        if (workspace.alloc(64, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) || fault.malloc_calls != 2 ||
            pool.stats.oom_retries || pool.stats.reserved_bytes != borrowed_bytes || pool.blocks.size() != 1) {
            return false;
        }
    }
    {
        ggml_allspark_pool_alloc cached(ctx);
        if (!cached.alloc(64, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
    }
    const size_t before = pool.stats.reserved_bytes;
    void * cached_raw = pool.blocks.back()->raw;
    // A non-OOM error must preserve the cache and roll back the attempted allocation.
    fault.error = rtErrorInvalidValue;
    fault.failures = 2;
    for (int i = 0; i < 2; ++i) {
        ggml_allspark_pool_alloc workspace(ctx);
        if (workspace.alloc(64, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) || pool.blocks.size() != 2 ||
            pool.stats.reserved_bytes != before || pool.stats.oom_retries || fault.free_calls) {
            return false;
        }
    }
    // A successful Runtime allocation with an invalid address must be freed before returning.
    fault.invalid_address = true;
    {
        ggml_allspark_pool_alloc workspace(ctx);
        if (workspace.alloc(64, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) || pool.blocks.size() != 2 ||
            pool.stats.reserved_bytes != before || pool.stats.new_allocations != 2 || fault.free_calls != 1) {
            return false;
        }
    }
    fault.invalid_address = false;
    // Workspace OOM while tmp is borrowed must release only the cached block and retry once.
    fault.error = rtErrorMemoryAllocation;
    fault.failures = 1;
    const size_t calls = fault.malloc_calls;
    {
        ggml_allspark_pool_alloc workspace(ctx);
        if (!workspace.alloc(64, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) || fault.malloc_calls != calls + 2 ||
            fault.free_calls != 2 || fault.last_freed != cached_raw || pool.stats.oom_retries != 1 || pool.stats.oom_retry_successes != 1 ||
            pool.stats.trimmed_bytes != before - borrowed_bytes || pool.blocks.size() != 2 ||
            pool.blocks.front().get() != borrowed || !borrowed->used || tmp.data() != borrowed_data) {
            return false;
        }
    }
    // If the retry fails, the current borrow and byte accounting must still be intact.
    cached_raw = pool.blocks.back()->raw;
    fault.failures = 2;
    {
        ggml_allspark_pool_alloc workspace(ctx);
        if (workspace.alloc(4 * 1024 * 1024, GGML_ALLSPARK_WORKSPACE_ALIGNMENT) || fault.malloc_calls != calls + 4 ||
            fault.free_calls != 3 || fault.last_freed != cached_raw || pool.stats.oom_retries != 2 || pool.stats.oom_retry_successes != 1 ||
            pool.blocks.size() != 1 || pool.blocks.front().get() != borrowed || !borrowed->used ||
            tmp.data() != borrowed_data || pool.stats.reserved_bytes != borrowed_bytes) {
            return false;
        }
    }
    return pool.stats.new_allocations == 3;
}

static bool test_graph_pool_recovery(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    auto & pool = ctx.pool;
    test_graph graph(backend.get());
    if (!graph.buffer) {
        return false;
    }
    // Partial aliasing always requires a pooled output, even with ADD in-place support.
    graph.y->data = (char *) graph.a->data + sizeof(float);
    pool_fault_injection fault(pool);
    for (int round = 0; round < 2; ++round) {
        {
            ggml_allspark_pool_alloc cached(ctx);
            if (!cached.alloc(1, 1)) {
                return false;
            }
        }
        std::array<float, 8> a, b, expected, result;
        a.fill(2.0f);
        b.fill(3.0f);
        expected.fill(5.0f);
        ggml_backend_tensor_set(graph.a, a.data(), 0, sizeof(a));
        ggml_backend_tensor_set(graph.b, b.data(), 0, sizeof(b));
        fault.failures = round == 0 ? 2 : 1;
        if (round == 0) {
            const bool submitted = ggml_allspark_binary_op<ggml_allspark_add>(ctx, graph.y);
            ggml_backend_tensor_get(graph.a, result.data(), 0, sizeof(result));
            if (submitted || result != a || !pool.blocks.empty() || pool.stats.reserved_bytes) {
                return false;
            }
        } else {
            if (ggml_backend_graph_compute(backend.get(), graph.graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_tensor_get(graph.y, result.data(), 0, sizeof(result));
            if (result != expected) {
                return false;
            }
        }
    }
    return pool.stats.oom_retries == 2 && pool.stats.oom_retry_successes == 1 &&
        std::none_of(pool.blocks.begin(), pool.blocks.end(), [](const auto & block) { return block->used; });
}

static bool test_pool_budget(ggml_backend_dev_t dev) {
    ggml_backend_ptr limited(ggml_backend_dev_init(dev, "target=GX815P,pool_cache_limit_mib=1"));
    ggml_backend_ptr unlimited(ggml_backend_dev_init(dev, nullptr));
    if (!limited || !unlimited) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(limited->context);
    auto & other = *static_cast<ggml_backend_allspark_context *>(unlimited->context);
    auto & pool = ctx.pool;
    constexpr size_t mib = 1024 * 1024;
    void * small_data;
    {
        ggml_allspark_pool_alloc large(ctx), small(ctx), independent(other);
        if (pool.cache_limit != mib || other.pool.cache_limit != SIZE_MAX ||
            !large.alloc(2 * mib, GGML_ALLSPARK_ALIGNMENT) || !small.alloc(256, GGML_ALLSPARK_ALIGNMENT) ||
            !independent.alloc(2 * mib, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        small_data = small.data();
    }
    const size_t peak = pool.stats.reserved_bytes;
    ggml_backend_synchronize(limited.get());
    if (pool.blocks.size() != 1 || pool.blocks.front()->data != small_data ||
        pool.stats.reserved_bytes != 256 + GGML_ALLSPARK_ALIGNMENT - 1 ||
        pool.stats.peak_reserved_bytes != peak || pool.stats.trimmed_bytes != peak - pool.stats.reserved_bytes ||
        other.pool.blocks.size() != 1 || other.pool.stats.reserved_bytes <= mib) {
        return false;
    }
    ggml_backend_synchronize(unlimited.get());
    // In different graphs, an older smaller block is evicted before a newer larger block.
    ++pool.graph_id;
    {
        ggml_allspark_pool_alloc older(ctx);
        if (!older.alloc(mib / 2, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
    }
    ++pool.graph_id;
    void * newer_data;
    {
        ggml_allspark_pool_alloc newer(ctx);
        if (!newer.alloc(3 * mib / 4, GGML_ALLSPARK_ALIGNMENT)) {
            return false;
        }
        newer_data = newer.data();
    }
    ggml_backend_synchronize(limited.get());
    return pool.blocks.size() == 1 && pool.blocks.front()->data == newer_data && pool.stats.reserved_bytes <= mib;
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
        const auto before = pool.stats;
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
            raw_bytes += block->raw_bytes;
        }
        printf("AllSpark ADD: pool strided_rhs=%d round=%d graph_bytes=%zu output_blocks=%zu workspace_blocks=%zu raw_bytes=%zu\n",
               strided_rhs, round, ggml_gallocr_get_buffer_size(alloc.get(), 0), output_blocks, workspace_blocks, raw_bytes);
        const size_t expected_output_blocks = strided_rhs && pool.cache_limit != 0 ? 1 : 0;
        if (result != expected || output_blocks != expected_output_blocks || workspace_blocks > 1 ||
            raw_bytes != pool.stats.reserved_bytes || raw_bytes > pool.cache_limit ||
            (strided_rhs && pool.stats.reuse_hits - before.reuse_hits < 2) ||
            (round && pool.cache_limit == SIZE_MAX && pool.stats.new_allocations != before.new_allocations)) {
            return false;
        }
    }
    return true;
}

static bool test_invalid_add_operands(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * single = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * integer = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 4, 2);
    auto * storage = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 8, 2);
    auto * strided = ggml_view_2d(ctx.get(), storage, 4, 2, storage->nb[1], 0);
    auto * integer_add = ggml_add(ctx.get(), integer, integer);
    auto * strided_inplace_add = ggml_add_inplace(ctx.get(), strided, single);
    ggml_set_name(integer_add, "integer-add");
    ggml_set_name(strided_inplace_add, "strided-inplace-add");

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    for (auto * add : { integer_add, strided_inplace_add }) {
        if (!ggml_backend_supports_op(backend, add) ||
            ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, add)) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Checks resource lifetime after a failed ADD writeback.
 *
 * Fails the copy after the ADD kernel has been queued. Checks that the
 * temporary output is still borrowed before synchronization and can be
 * reused in a successful graph after synchronization.
 *
 * @param backend The AllSpark backend used to execute the graph.
 * @return True if the failed submission and the subsequent retry behave as expected.
 */
static bool test_add_writeback_failure(ggml_backend_t backend) {
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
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

    // An output alias of src1 forces ADD to submit a separate writeback.
    y->data = b->data;
    ggml_set_name(y, "writeback-failure");
    std::array<float, 8> lhs, rhs, sentinel, result;
    lhs.fill(2.0f);
    rhs.fill(3.0f);
    sentinel.fill(42.0f);
    ggml_backend_tensor_set(a, lhs.data(), 0, sizeof(lhs));
    ggml_backend_tensor_set(b, rhs.data(), 0, sizeof(rhs));
    ggml_backend_tensor_set(z, sentinel.data(), 0, sizeof(sentinel));

    static int copy_calls;
    copy_calls = 0;
    const auto fail_copy = +[](void *, const void *, size_t, rtMemcpyKind, rtStream_t) -> rtError_t {
        ++copy_calls;
        return rtErrorInvalidValue;
    };
    const auto memcpy_async = backend_ctx.memcpy_async;
    backend_ctx.memcpy_async = fail_copy;
    const bool submitted = ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, y);
    backend_ctx.memcpy_async = memcpy_async;
    const auto & blocks = backend_ctx.pool.blocks;
    const auto & inflight = backend_ctx.inflight;
    const void * tmp = inflight.size() == 1 ? inflight.front()->outputs.front()->ptr.get() : nullptr;
    const bool deferred = std::any_of(blocks.begin(), blocks.end(), [tmp](const auto & block) {
        return block->data == tmp && block->used;
    });
    ggml_backend_synchronize(backend);
    if (submitted || copy_calls != 1 || !deferred || !inflight.empty() ||
        std::any_of(blocks.begin(), blocks.end(), [](const auto & block) { return block->used; })) {
        return false;
    }

    ggml_backend_tensor_get(z, result.data(), 0, sizeof(result));
    if (result != sentinel || ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }

    // The retry first writes 5 into y (and b), then adds y and b.
    std::array<float, 8> expected;
    expected.fill(10.0f);
    ggml_backend_tensor_get(z, result.data(), 0, sizeof(result));
    return result == expected;
}

static int run_fatal_case(const char * name, ggml_backend_dev_t dev) {
    const rlimit no_core = { 0, 0 };
    if (setrlimit(RLIMIT_CORE, &no_core) != 0) {
        return EXIT_FAILURE;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return EXIT_FAILURE;
    }
    test_graph graph(backend.get());
    if (!graph.buffer) {
        return EXIT_FAILURE;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    std::array<float, 8> input;
    input.fill(1.0f);
    ggml_backend_tensor_set(graph.a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(graph.b, input.data(), 0, sizeof(input));

    static const char * expected_error;
    static const char * expected_abort = "GGML_ASSERT(ok)";
    static bool saw_error = false;
    static size_t expected_inflight = 0;
    static const auto * observed_ctx = &ctx;
    const auto synchronize_stream = ctx.synchronize_stream;
    if (strcmp(name, "layout") == 0) {
        graph.b->ne[0] = 3;
        expected_error = "invalid operand layout or type";
    } else if (strcmp(name, "storage") == 0) {
        graph.a->data = nullptr;
        expected_error = "invalid storage for src0";
    } else if (strcmp(name, "unsupported") == 0) {
        auto * sub = ggml_sub(graph.ctx.get(), graph.y, graph.b);
        ggml_build_forward_expand(graph.graph, sub);
        expected_error = "unsupported operation SUB";
        expected_inflight = 1;
    } else if (strcmp(name, "writeback") == 0) {
        graph.y->data = graph.b->data;
        ctx.memcpy_async = +[](void *, const void *, size_t, rtMemcpyKind, rtStream_t) {
            return rtErrorInvalidValue;
        };
        expected_error = "rtMemcpyAsync failed";
        expected_inflight = 1;
    } else if (strcmp(name, "oom") == 0) {
        graph.y->data = graph.b->data;
        ctx.pool.malloc_device = +[](void **, size_t) { return rtErrorMemoryAllocation; };
        expected_error = "temporary output allocation failed";
    } else if (strcmp(name, "synchronize") == 0) {
        ctx.synchronize_stream = +[](rtStream_t) { return rtErrorInvalidValue; };
        expected_error = "rtStreamSynchronize failed";
        expected_abort = "cannot confirm completion";
        expected_inflight = 1;
    } else {
        return EXIT_FAILURE;
    }
    ggml_log_set(+[](ggml_log_level, const char * text, void *) {
        saw_error |= strstr(text, expected_error) != nullptr;
        fputs(text, stderr);
    }, nullptr);
    ggml_set_abort_callback(+[](const char * message) {
        fprintf(stderr, "%s\n", message);
        if (!saw_error || strstr(message, expected_abort) == nullptr ||
            observed_ctx->inflight.size() != expected_inflight) {
            std::_Exit(EXIT_FAILURE);
        }
    });
    ggml_backend_graph_compute(backend.get(), graph.graph);
    // Restore real synchronization in case a regression lets the call return.
    ctx.synchronize_stream = synchronize_stream;
    ggml_backend_synchronize(backend.get());
    return EXIT_FAILURE;
}

static bool test_fatal_case(char * executable, const char * name) {
    char option[] = "--fatal-case";
    char * args[] = { executable, option, const_cast<char *>(name), nullptr };
    pid_t child;
    if (posix_spawnp(&child, executable, nullptr, nullptr, args, environ) != 0) {
        return false;
    }
    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited == -1 && errno == EINTR);
    return waited == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

/**
 * @brief Checks the wait and result of asynchronous and synchronous submission.
 *
 * @param backend The AllSpark backend that owns the test stream.
 * @return True if both submission paths produce the expected result and waits.
 */
static bool test_async_graphs(ggml_backend_t backend) {
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
    // Broadcast in-place ADD requires the temporary output/writeback path.
    auto * intermediate = ggml_add_inplace(ctx.get(), a, b);
    auto * output = ggml_add_inplace(ctx.get(), intermediate, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    auto * first = ggml_new_graph_custom(ctx.get(), 1, false);
    auto * second = ggml_new_graph_custom(ctx.get(), 1, false);
    ggml_graph_add_node(first, intermediate);
    ggml_graph_add_node(second, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer || ggml_graph_n_nodes(graph) != 2) {
        return false;
    }

    static int waits;
    static decltype(backend_ctx.synchronize_stream) synchronize_stream;
    waits = 0;
    synchronize_stream = backend_ctx.synchronize_stream;
    backend_ctx.synchronize_stream = +[](rtStream_t stream) {
        ++waits;
        return synchronize_stream(stream);
    };
    const float one = 1.0f;
    const std::array<float, 8> zero = {};
    ggml_backend_tensor_set(b, &one, 0, sizeof(one));
    ggml_backend_tensor_set(a, zero.data(), 0, sizeof(zero));

    const bool enqueued = ggml_backend_graph_compute_async(backend, first) == GGML_STATUS_SUCCESS &&
        waits == 0 && backend_ctx.inflight.size() == 1 &&
        ggml_backend_graph_compute_async(backend, second) == GGML_STATUS_SUCCESS &&
        waits == 0 && backend_ctx.inflight.size() == 2;
    ggml_backend_synchronize(backend);
    std::array<float, 8> result, expected;
    expected.fill(2.0f);
    ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
    const bool completed = waits == 1 && backend_ctx.inflight.empty() && result == expected;

    ggml_backend_tensor_set(a, zero.data(), 0, sizeof(zero));
    waits = 0;
    const bool synchronous = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS &&
        waits == 1 && backend_ctx.inflight.empty();
    ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
    backend_ctx.synchronize_stream = synchronize_stream;
    return enqueued && completed && synchronous && result == expected &&
        backend_ctx.pool.stats.reserved_bytes <= backend_ctx.pool.cache_limit;
}

static bool test_metadata_views(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 4);
    auto * b = ggml_dup_tensor(ctx.get(), a);
    auto * y = ggml_add(ctx.get(), a, b);
    auto * view = ggml_view_1d(ctx.get(), y, 4, sizeof(float));
    // The nested view may extend past its immediate source, while staying in y.
    auto * nested = ggml_view_1d(ctx.get(), view, 4, 5 * sizeof(float));
    auto * reshaped = ggml_reshape_2d(ctx.get(), nested, 2, 2);
    auto * permuted = ggml_permute(ctx.get(), reshaped, 1, 0, 2, 3);
    auto * transposed = ggml_transpose(ctx.get(), y);
    auto * flat = ggml_view_1d(ctx.get(), transposed, 4, 10 * sizeof(float));
    auto * rhs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    auto * z = ggml_add(ctx.get(), nested, rhs);
    auto * w = ggml_add(ctx.get(), z, rhs);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, permuted);
    ggml_build_forward_expand(graph, flat);
    ggml_build_forward_expand(graph, w);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return false;
    }

    std::array<float, 16> input, ones, expected, result;
    ones.fill(1.0f);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = (float) i;
        expected[i] = input[i] + 1.0f;
    }
    ggml_backend_tensor_set(a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(b, ones.data(), 0, sizeof(ones));
    ggml_backend_tensor_set(rhs, ones.data(), 0, 4 * sizeof(float));

    // Validate the actual view used by ADD: inconsistent address, out-of-root
    // span and misaligned address must all fail before the consuming ADD.
    const ggml_tensor saved = *nested;
    const std::array<size_t, 3> offsets = { saved.view_offs + sizeof(float),
        ggml_nbytes(y) - sizeof(float), saved.view_offs + 1 };
    std::array<float, 4> view_result;
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    for (size_t i = 0; i < offsets.size(); ++i) {
        nested->view_offs = offsets[i];
        if (i != 0) {
            nested->data = (char *) y->data + offsets[i];
        }
        const bool submitted = ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, z);
        *nested = saved;
        if (submitted) {
            ggml_backend_synchronize(backend);
            return false;
        }
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(y, result.data(), 0, sizeof(result));
    if (result != expected) {
        return false;
    }
    // The valid nested and flattened views must expose the correct root ranges.
    ggml_backend_tensor_get(nested, view_result.data(), 0, sizeof(view_result));
    if (!std::equal(view_result.begin(), view_result.end(), expected.begin() + 6)) {
        return false;
    }
    ggml_backend_tensor_get(flat, view_result.data(), 0, sizeof(view_result));
    if (!std::equal(view_result.begin(), view_result.end(), expected.begin() + 10)) {
        return false;
    }
    std::array<float, 4> expected_w;
    for (size_t i = 0; i < expected_w.size(); ++i) {
        expected_w[i] = expected[i + 6] + 2.0f;
    }
    ggml_backend_tensor_get(w, view_result.data(), 0, sizeof(view_result));
    return view_result == expected_w;
}

static bool test_mixed_backend_view(ggml_backend_t backend, ggml_backend_t cpu) {
    ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_1d(cpu_ctx.get(), GGML_TYPE_F32, 16);
    auto * a = ggml_new_tensor_1d(cpu_ctx.get(), GGML_TYPE_F32, 8);
    auto * reference_view = ggml_view_1d(cpu_ctx.get(), root, 8, 3 * sizeof(float));
    auto * reference_y = ggml_add(cpu_ctx.get(), a, reference_view);
    auto * reference_z = ggml_sqr(cpu_ctx.get(), reference_y);
    auto * reference_graph = ggml_new_graph(cpu_ctx.get());
    ggml_build_forward_expand(reference_graph, reference_z);
    ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));
    if (!cpu_buffer) {
        return false;
    }

    std::array<float, 16> input;
    std::array<float, 8> addend, expected, result;
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = float(i);
    }
    addend.fill(2.0f);
    ggml_backend_tensor_set(root, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(a, addend.data(), 0, sizeof(addend));
    if (ggml_backend_graph_compute(cpu, reference_graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(reference_z, expected.data(), 0, sizeof(expected));

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * view = ggml_view_1d(ctx.get(), root, 8, 3 * sizeof(float));
    auto * y = ggml_add(ctx.get(), a, view);
    auto * z = ggml_sqr(ctx.get(), y);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, z);
    ggml_backend_t backends[] = { backend, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));
    ggml_backend_sched_set_tensor_backend(sched.get(), y, backend);
    ggml_backend_sched_set_tensor_backend(sched.get(), z, cpu);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) {
        return false;
    }
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    // The first split executes the device ADD, and the CPU split consumes it.
    if (ggml_backend_sched_get_n_splits(sched.get()) != 2 ||
        ggml_graph_n_nodes(graph) != 3 || ggml_graph_node(graph, 0) != view ||
        view->view_src != root || root->buffer != cpu_buffer.get() || view->buffer != root->buffer ||
        ggml_backend_sched_get_tensor_backend(sched.get(), view) != cpu ||
        ggml_backend_sched_get_tensor_backend(sched.get(), y) != backend ||
        ggml_backend_sched_get_tensor_backend(sched.get(), z) != cpu ||
        !y->src[1] || y->src[1] == view || !y->src[1]->buffer ||
        ggml_backend_buffer_get_type(y->src[1]->buffer) != buft ||
        !y->buffer || ggml_backend_buffer_get_type(y->buffer) != buft ||
        ggml_backend_sched_graph_compute_async(sched.get(), graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    const auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    const bool producer_completed = backend_ctx.inflight.empty();
    ggml_backend_tensor_get(z, result.data(), 0, sizeof(result));
    ggml_backend_sched_synchronize(sched.get());
    return producer_completed && result == expected;
}

static bool test_cpu_view_rejected(ggml_backend_t backend, ggml_backend_t cpu) {
    ggml_context_ptr cpu_ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_1d(cpu_ctx.get(), GGML_TYPE_F32, 16);
    auto * view = ggml_view_1d(cpu_ctx.get(), root, 8, 3 * sizeof(float));
    ggml_backend_buffer_ptr cpu_buffer(ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu));

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    auto * y = ggml_add(ctx.get(), a, view);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!cpu_buffer || !buffer || view->buffer != cpu_buffer.get()) {
        return false;
    }

    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    return ggml_backend_supports_op(backend, y) && !ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, y);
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
    const std::array<size_t, 4> expected_blocks = { 0, 0, 0, 1 };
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
        if (result != expected || output_blocks != (pool.cache_limit == 0 ? 0 : expected_blocks[round])) {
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
    // Feed identical logical values to ACLIB views and contiguous CPU inputs.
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
    if (argc == 3 && strcmp(argv[1], "--fatal-case") == 0) {
        auto * dev = ggml_backend_dev_by_name("allspark:0");
        return dev ? run_fatal_case(argv[2], dev) : EXIT_FAILURE;
    }
    const char * backend_params = nullptr;
    if (argc == 3 && strcmp(argv[1], "--backend-params") == 0) {
        backend_params = argv[2];
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--backend-params target=GX815P[,pool_cache_limit_mib=N]]\n", argv[0]);
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("allspark:0");
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) {
        fprintf(stderr, "AllSpark ADD: missing device\n");
        return 1;
    }
    for (const char * name : { "layout", "storage", "unsupported", "writeback", "oom", "synchronize" }) {
        if (!test_fatal_case(argv[0], name)) {
            fprintf(stderr, "AllSpark ADD: fatal case %s failed\n", name);
            return 1;
        }
        printf("AllSpark ADD: fatal case %s passed\n", name);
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
    size_t copy_cases = 0;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_I32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        for (auto layout : { copy_layout::dense, copy_layout::row_gap, copy_layout::transpose, copy_layout::permute }) {
            if (!test_copy_layout(backend.get(), type, layout)) {
                fprintf(stderr, "AllSpark: copy failed for type=%s layout=%d\n", ggml_type_name(type), (int) layout);
                return 1;
            }
            ++copy_cases;
        }
    }
    printf("AllSpark: %zu same-device copy layout/dtype cases passed\n", copy_cases);
    if (!test_copy_boundaries(backend.get())) {
        print_test(dev, "copy-boundaries", "failed");
        return 1;
    }
    print_test(dev, "copy-boundaries", "passed");
    if (!test_pool_selection(dev)) {
        print_test(dev, "pool-selection", "failed");
        return 1;
    }
    print_test(dev, "pool-selection", "passed");
    if (!test_pool_oom(dev)) {
        print_test(dev, "pool-oom", "failed");
        return 1;
    }
    print_test(dev, "pool-oom", "passed");
    if (!test_graph_pool_recovery(dev)) {
        print_test(dev, "graph-pool-recovery", "failed");
        return 1;
    }
    print_test(dev, "graph-pool-recovery", "passed");
    if (!test_pool_budget(dev)) {
        print_test(dev, "pool-budget", "failed");
        return 1;
    }
    print_test(dev, "pool-budget", "passed");
    {
        ggml_backend_ptr no_cache(ggml_backend_dev_init(dev, "pool_cache_limit_mib=0"));
        if (!no_cache || !test_stream_pool_reuse(no_cache.get(), true)) {
            print_test(dev, "stream-pool-reuse-no-cache", "failed");
            return 1;
        }
    }
    print_test(dev, "stream-pool-reuse-no-cache", "passed");
    if (!test_stream_pool_reuse(backend.get(), false) || !test_stream_pool_reuse(backend.get(), true)) {
        print_test(dev, "stream-pool-reuse", "failed");
        return 1;
    }
    print_test(dev, "stream-pool-reuse", "passed");
    if (!test_async_graphs(backend.get())) {
        print_test(dev, "async-graphs", "failed");
        return 1;
    }
    print_test(dev, "async-graphs", "passed");
    if (!test_invalid_add_operands(backend.get())) {
        print_test(dev, "invalid-add-operands", "failed");
        return 1;
    }
    print_test(dev, "invalid-add-operands", "passed");
    if (!test_add_writeback_failure(backend.get())) {
        print_test(dev, "add-writeback-failure", "failed");
        return 1;
    }
    print_test(dev, "add-writeback-failure", "passed");
    if (!test_metadata_views(backend.get())) {
        print_test(dev, "metadata-views", "failed");
        return 1;
    }
    print_test(dev, "metadata-views", "passed");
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
    if (!test_mixed_backend_view(backend.get(), cpu.get())) {
        print_test(dev, "mixed-backend-view", "failed");
        return 1;
    }
    print_test(dev, "mixed-backend-view", "passed");
    if (!test_cpu_view_rejected(backend.get(), cpu.get())) {
        print_test(dev, "cpu-view-rejected", "failed");
        return 1;
    }
    print_test(dev, "cpu-view-rejected", "passed");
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
    if (ggml_backend_buffer_copy_tensor(reference.a, actual.a)) {
        print_test(dev, "reject-cross-backend-copy", "failed");
        return 1;
    }
    print_test(dev, "reject-cross-backend-copy", "passed");
    for (auto * tensor : { actual.a, actual.b, actual.y }) {
        printf("AllSpark ADD: test=descriptor backend=%s device=%s tensor=%s begin\n", ggml_backend_name(backend.get()), ggml_backend_dev_description(dev), ggml_get_name(tensor));
        fflush(stdout);
        if (!test_descriptor(tensor)) {
            print_test(dev, "descriptor", "failed");
            return 1;
        }
        print_test(dev, "descriptor", "passed");
    }
    auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    if (ggml_allspark_binary_op<ggml_allspark_add>(backend_ctx, reference.y)) {
        print_test(dev, "reject-cpu-storage", "failed");
        return 1;
    }
    print_test(dev, "reject-cpu-storage", "passed");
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
