#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/allspark_ops.h"
#include "test-allspark-elementwise.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static void print_test(ggml_backend_dev_t dev, const char * test, const char * status) {
    printf("AllSpark backend: test=%s backend=%s device=%s %s\n", test, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), status);
    fflush(stdout);
}

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * y;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend, bool with_silu_back = false) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
        y = ggml_add(ctx.get(), a, b);
        ggml_set_name(a, "input-a");
        ggml_set_name(b, "input-b");
        ggml_set_name(y, "allspark-add");
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, with_silu_back ? ggml_silu_back(ctx.get(), y, a) : y);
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
        !ggml_backend_dev_supports_op(dev, ggml_sqr(ctx.get(), a)) ||
        ggml_backend_dev_supports_op(dev, ggml_silu_back(ctx.get(), a, b))) {
        return false;
    }
    for (auto * tensor : { transposed, view, reshaped, permuted }) {
        if (!ggml_backend_dev_supports_op(dev, tensor)) {
            return false;
        }
    }
    view->view_offs = 32;
    // Metadata-only nodes are always supported.
    return ggml_backend_dev_supports_op(dev, view) &&
        !ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, a)) &&
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), a, half));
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
    if (result != input) {
        return false;
    }

    std::vector<uint8_t> sentinel(root_bytes, 0xa5);
    ggml_backend_tensor_set_async(backend, dst_root, sentinel.data(), 0, root_bytes);
    ggml_backend_tensor_set_async(backend, src, input.data(), 0, bytes);
    ggml_backend_tensor_copy_async(backend, backend, src, dst);
    ggml_backend_tensor_get_async(backend, dst_root, result.data(), 0, root_bytes);
    ggml_backend_synchronize(backend);
    std::copy_n(input.begin(), bytes, expected.begin() + offset);
    return result == expected;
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
    const auto copy_async = backend->iface.cpy_tensor_async;
    if (!copy_async || !copy_async(backend, backend, src, alias) ||
        !copy_async(backend, backend, empty_a, empty_b) || copy_async(backend, backend, src, partial)) {
        return false;
    }
    ggml_backend_tensor_copy_async(backend, backend, src, partial);
    ggml_backend_tensor_get(root, result.data(), 0, bytes);
    if (result != expected) {
        return false;
    }

    const size_t element_size = sizeof(ggml_fp16_t);
    const size_t host_stride = 2 * element_size;
    auto patch = std::array<uint8_t, 8>{ 0xff, 0xfe, 0, 0, 0xfd, 0xfc, 0, 0 };
    std::array<uint8_t, 8> downloaded = {};
    ggml_backend_tensor_set_async(backend, empty_a, nullptr, 0, 0);
    ggml_backend_tensor_get_async(backend, empty_b, nullptr, 0, 0);
    ggml_backend_tensor_set_2d_async(backend, strided, patch.data(), element_size, element_size, 2, strided->nb[1], host_stride);
    ggml_backend_tensor_get_2d_async(backend, strided, downloaded.data(), element_size, element_size, 2, strided->nb[1], host_stride);
    ggml_backend_tensor_copy_async(backend, backend, src, disjoint);
    ggml_backend_tensor_get_async(backend, root, result.data(), 0, bytes);
    ggml_backend_synchronize(backend);
    std::copy_n(patch.begin(), element_size, expected.begin() + element_size);
    std::copy_n(patch.begin() + host_stride, element_size, expected.begin() + strided->nb[1] + element_size);
    std::copy_n(expected.begin() + offset, copy_bytes, expected.begin() + disjoint_offset);
    return downloaded == patch && result == expected;
}

static bool test_async_copy_fallback(ggml_backend_t backend, ggml_backend_t cpu, const char * backend_params) {
    ggml_backend_ptr other(ggml_backend_dev_init(ggml_backend_get_device(backend), backend_params));
    if (!other) {
        return false;
    }
    test_graph src(backend);
    test_graph dst(other.get());
    test_graph host(cpu);
    if (!src.buffer || !dst.buffer || !host.buffer) {
        return false;
    }
    const auto copy_async = other->iface.cpy_tensor_async;
    if (!copy_async || copy_async(backend, other.get(), src.a, dst.a) ||
        copy_async(cpu, other.get(), host.a, dst.a) ||
        copy_async(other.get(), other.get(), host.a, dst.a)) {
        return false;
    }
    const std::array<float, 8> input = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const std::array<float, 8> previous = {};
    std::array<float, 8> result;
    ggml_backend_tensor_set_async(backend, src.a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set_async(other.get(), dst.a, previous.data(), 0, sizeof(previous));
    ggml_backend_tensor_copy_async(backend, other.get(), src.a, dst.a);
    ggml_backend_tensor_copy_async(other.get(), cpu, dst.a, host.a);
    ggml_backend_tensor_copy_async(cpu, other.get(), host.a, dst.b);
    ggml_backend_tensor_get_async(other.get(), dst.b, result.data(), 0, sizeof(result));
    ggml_backend_synchronize(other.get());
    return result == input;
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
        printf("AllSpark backend: pool strided_rhs=%d round=%d graph_bytes=%zu output_blocks=%zu workspace_blocks=%zu raw_bytes=%zu\n",
               strided_rhs, round, ggml_gallocr_get_buffer_size(alloc.get(), 0), output_blocks, workspace_blocks, raw_bytes);
        if (result != expected || output_blocks != 0 || workspace_blocks > 1 ||
            raw_bytes != pool.stats.reserved_bytes || raw_bytes > pool.cache_limit ||
            (round && pool.cache_limit == SIZE_MAX && pool.stats.new_allocations != before.new_allocations)) {
            return false;
        }
    }
    return true;
}

static int run_fatal_case(const char * name, ggml_backend_dev_t dev) {
    const rlimit no_core = { 0, 0 };
    if (setrlimit(RLIMIT_CORE, &no_core) != 0) {
        return EXIT_FAILURE;
    }

    // These fatal cases check eager diagnostics and the ordinary in-flight list.
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, "graph=off"));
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
    static const char * expected_abort;
    static bool saw_error = false;
    static size_t expected_inflight = 0;
    static const auto * observed_ctx = &ctx;
    const auto synchronize_stream = ctx.synchronize_stream;
    const bool async_copy = strcmp(name, "async-copy") == 0;
    if (strcmp(name, "synchronize") == 0) {
        ctx.synchronize_stream = +[](rtStream_t) { return rtErrorInvalidValue; };
        expected_error = "rtStreamSynchronize failed";
        expected_abort = "cannot confirm completion";
        expected_inflight = 1;
    } else if (async_copy) {
        ctx.memcpy_async = +[](void *, const void *, size_t, rtMemcpyKind, rtStream_t) { return rtErrorInvalidValue; };
        expected_error = "rtMemcpyAsync D2D failed";
        expected_abort = "rtMemcpyAsync D2D submission failed";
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
    if (async_copy) {
        ggml_backend_tensor_copy_async(backend.get(), backend.get(), graph.a, graph.b);
    } else {
        ggml_backend_graph_compute(backend.get(), graph.graph);
    }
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
    auto * b = ggml_dup_tensor(ctx.get(), a);
    auto * intermediate = ggml_add_inplace(ctx.get(), a, b);
    auto * output = ggml_add_inplace(ctx.get(), intermediate, b);
    auto * copied = ggml_dup_tensor(ctx.get(), output);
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
    static decltype(backend_ctx.memcpy_async) memcpy_async;
    static rtStream_t expected_stream;
    static std::vector<rtMemcpyKind> directions;
    memcpy_async = backend_ctx.memcpy_async;
    expected_stream = backend_ctx.stream;
    directions.clear();
    backend_ctx.memcpy_async = +[](void * dst, const void * src, size_t size, rtMemcpyKind kind, rtStream_t stream) {
        GGML_ASSERT(stream == expected_stream);
        directions.push_back(kind);
        return memcpy_async(dst, src, size, kind, stream);
    };
    std::array<float, 8> ones;
    ones.fill(1.0f);
    const std::array<float, 8> zero = {};
    ggml_backend_tensor_set_async(backend, b, ones.data(), 0, sizeof(ones));
    ggml_backend_tensor_set_async(backend, a, zero.data(), 0, sizeof(zero));

    const bool enqueued = ggml_backend_graph_compute_async(backend, first) == GGML_STATUS_SUCCESS &&
        waits == 0 && submitted_ops(backend_ctx).size() == 1 &&
        ggml_backend_graph_compute_async(backend, second) == GGML_STATUS_SUCCESS &&
        waits == 0 && submitted_ops(backend_ctx).size() == (backend_ctx.graph_cache ? 1 : 2);
    std::array<float, 8> result, expected;
    expected.fill(2.0f);
    ggml_backend_tensor_copy_async(backend, backend, output, copied);
    ggml_backend_tensor_get_async(backend, copied, result.data(), 0, sizeof(result));
    const bool transfers_enqueued = waits == 0 && directions == std::vector<rtMemcpyKind>{
        rtMemcpyHostToDevice, rtMemcpyHostToDevice, rtMemcpyDeviceToDevice, rtMemcpyDeviceToHost,
    };
    ggml_backend_synchronize(backend);
    const bool completed = waits == 1 && backend_ctx.inflight.empty() && result == expected;
    backend_ctx.memcpy_async = memcpy_async;

    ggml_backend_tensor_set(a, zero.data(), 0, sizeof(zero));
    waits = 0;
    const bool synchronous = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS &&
        waits == 1 && backend_ctx.inflight.empty();
    ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
    backend_ctx.synchronize_stream = synchronize_stream;
    return enqueued && transfers_enqueued && completed && synchronous && result == expected &&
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

static bool test_mixed_backend_view(ggml_backend_t backend, ggml_backend_t cpu, bool parallel) {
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
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, parallel, false));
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
    const auto & backend_ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    void * output = graph.y->data;
    // Reuse the same graph across independently allocated and aliased outputs.
    const std::array<void *, 4> addresses = { output, graph.a->data, graph.b->data, output };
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
        const bool inplace = graph.y->data != output;
        const auto status = ggml_backend_graph_compute_async(backend.get(), graph.graph);
        const auto & ops = submitted_ops(backend_ctx);
        const bool submitted = status == GGML_STATUS_SUCCESS && ops.size() == 1 &&
            (inplace ? std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp_>>(ops.front()->op) :
                       std::holds_alternative<std::unique_ptr<allspark::aclib::AddOp>>(ops.front()->op)) &&
            ops.front()->outputs.front()->ptr.get() == graph.y->data;
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(graph.y, result.data(), 0, sizeof(result));
        size_t output_blocks = 0;
        for (const auto & block : backend_ctx.pool.blocks) {
            output_blocks += block->alignment == GGML_ALLSPARK_ALIGNMENT;
        }
        if (!submitted || result != expected || output_blocks != 0) {
            return false;
        }
    }
    return true;
}

namespace graph_tests {

using values = std::array<float, 256>;

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * sum;
    ggml_tensor * output;
    ggml_cgraph * graph;

    explicit test_graph(ggml_backend_t backend, bool inplace = false, bool multiply_a = false) {
        ctx.reset(ggml_init({ 1024 * 1024, nullptr, true }));
        GGML_ASSERT(ctx);
        a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
        b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
        sum = inplace ? ggml_add_inplace(ctx.get(), a, b) : ggml_add(ctx.get(), a, b);
        output = ggml_mul(ctx.get(), sum, multiply_a ? a : b);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, output);
        if (backend) {
            buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
            GGML_ASSERT(buffer);
        }
    }

    values compute(ggml_backend_t backend, const values & x, const values & y) {
        ggml_backend_tensor_set(a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set(b, y.data(), 0, sizeof(y));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        values result;
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        return result;
    }
};

static ggml_backend_allspark_context & context(ggml_backend_t backend) {
    return *static_cast<ggml_backend_allspark_context *>(backend->context);
}

static void test_invalid_bindings(ggml_backend_t backend) {
    test_graph g(backend, true);
    auto & ctx = context(backend);
    values input{}, result{};
    input.fill(3);
    ggml_backend_tensor_set(g.a, input.data(), 0, sizeof(input));
    ggml_backend_tensor_set(g.b, input.data(), 0, sizeof(input));
    const auto reject = [&]() {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_FAILED);
        GGML_ASSERT(ctx.inflight.empty());
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(g.a, result.data(), 0, sizeof(result));
        GGML_ASSERT(result == input);
    };
    g.b->ne[0] = 3;
    reject();
    g.b->ne[0] = 256;
    void * saved = g.a->data;
    g.a->data = nullptr;
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_FAILED);
    g.a->data = saved;
    void * output = g.output->data;
    g.output->data = nullptr;
    reject();
    g.output->data = output;
    // SUB forces the eager path. It must not overwrite a before MUL validation.
    g.sum->op = GGML_OP_SUB;
    g.output->data = (char *) output + 1;
    reject();
    g.sum->op = GGML_OP_ADD;
    g.output->op = GGML_OP_SUB;
    reject();
    g.output->op = GGML_OP_MUL;
    g.output->data = output;
    g.sum->view_src = nullptr;
    g.sum->data = (char *) g.a->data + sizeof(float);
    reject();
}

static void test_natural_reuse(ggml_backend_t backend, ggml_backend_t cpu, bool multiply_a) {
    test_graph g(nullptr, false, multiply_a);
    test_graph reference(cpu, false, multiply_a);
    ggml_backend_t backends[] = { backend, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));
    GGML_ASSERT(sched);
    for (auto * t : { g.a, g.b, g.sum, g.output }) {
        ggml_backend_sched_set_tensor_backend(sched.get(), t, backend);
    }
    ggml_set_input(g.a);
    ggml_set_input(g.b);
    ggml_set_output(g.output);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), g.graph));
    const size_t bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend);
    GGML_ASSERT(bytes == 2 * sizeof(values));
    GGML_ASSERT(g.sum->data == (multiply_a ? g.b : g.a)->data && g.output->data == g.sum->data);

    auto & ctx = context(backend);
    const auto before = ctx.pool.stats;
    static int copies;
    copies = 0;
    static decltype(ctx.memcpy_async) memcpy_async;
    memcpy_async = ctx.memcpy_async;
    ctx.memcpy_async = [](void * dst, const void * src, size_t size, rtMemcpyKind kind, rtStream_t stream) {
        copies += kind == rtMemcpyDeviceToDevice;
        return memcpy_async(dst, src, size, kind, stream);
    };
#ifdef GGML_ALLSPARK_USE_GRAPH
    const auto & cache = ctx.graph_cache;
    const size_t captures = cache ? cache->captures : 0;
    const size_t hits = cache ? cache->hits : 0;
    const size_t launches = cache ? cache->launches : 0;
    const size_t bypasses = cache ? cache->bypasses : 0;
#endif
    for (int k = 0; k < 3; ++k) {
        values x{}, y{}, result{};
        for (int i = 0; i < 256; ++i) {
            x[i] = float(i % 13 - 7 * k);
            y[i] = float(k + 1 + i % 5);
        }
        const auto expected = reference.compute(cpu, x, y);
        ggml_backend_tensor_set(g.a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set(g.b, y.data(), 0, sizeof(y));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), g.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
        GGML_ASSERT(result == expected && g.sum->src[0] == g.a && g.sum->src[1] == g.b);
    }
    ctx.memcpy_async = memcpy_async;
    GGML_ASSERT(copies == 0 && before.new_allocations == ctx.pool.stats.new_allocations &&
        before.reuse_hits == ctx.pool.stats.reuse_hits);
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (cache) {
        GGML_ASSERT(cache->captures == captures + 1 && cache->hits == hits + 2 &&
            cache->launches == launches + 3 && cache->bypasses == bypasses);
        GGML_ASSERT(!cache->lru.front().resources->workspace);
    }
#endif
    std::printf("AllSpark graph: %s (A+B)*%s bytes=%zu D2D=%d CPU comparison passed\n",
        ctx.graph_cache ? "graph" : "eager", multiply_a ? "A" : "B", bytes, copies);
}

#ifdef GGML_ALLSPARK_USE_GRAPH
static void test_workspace(ggml_backend_t backend) {
    auto & ctx = context(backend);
    auto & pool = ctx.pool;
    constexpr size_t alignment = GGML_ALLSPARK_WORKSPACE_ALIGNMENT;
    {
        ggml_allspark_graph_resources entry(pool);
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(!entry.allocate_workspace(SIZE_MAX, borrow));
        GGML_ASSERT(!entry.workspace && !borrow.data() && pool.blocks.empty());
        GGML_ASSERT(entry.allocate_workspace(alignment + 1, borrow));
        GGML_ASSERT(entry.workspace == borrow.get() && pool.stats.graph_bytes == 2 * alignment);
        GGML_ASSERT((uintptr_t) borrow.data() % alignment == 0 && entry.workspace->capacity >= alignment + 1);
        GGML_ASSERT(entry.workspace->raw_bytes == 2 * alignment && entry.workspace->graph_refs == 1);
    }
    GGML_ASSERT(!pool.stats.graph_bytes && pool.blocks.front()->reclaimable());
    // Reuse a larger idle block and count the full allocation once.
    {
        ggml_allspark_graph_resources entry(pool);
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(entry.allocate_workspace(1, borrow));
        GGML_ASSERT(pool.blocks.size() == 1 && pool.stats.graph_bytes == 2 * alignment);
    }
    ggml_backend_synchronize(backend);
    pool.trim(0);
    GGML_ASSERT(pool.blocks.empty());
}

/**
 * @brief Checks that only the entry count limits the graph LRU.
 *
 * @param device Device providing the capture stream and workspace pool.
 */
static void test_workspace_lru(ggml_backend_dev_t device) {
    ggml_backend_ptr backend(ggml_backend_dev_init(device, "graph=on,graph_cache_capacity=3,pool_cache_limit_mib=0"));
    GGML_ASSERT(backend);
    auto & ctx = context(backend.get());
    auto & cache = *ctx.graph_cache;
    const auto & stats = ctx.pool.stats;
    constexpr size_t mib = 1024 * 1024;
    static int64_t request;
    cache.workspace_size = [](const auto &, int64_t & bytes) {
        bytes = request;
        return allspark::aclib::Status::kLibSuccess;
    };

    test_graph a(backend.get()), b(backend.get()), c(backend.get()), d(backend.get());
    values x{}, y{}, expected{};
    x.fill(3);
    y.fill(2);
    expected.fill(10);
    auto run = [&](test_graph & g, size_t size) {
        request = size;
        GGML_ASSERT(g.compute(backend.get(), x, y) == expected);
    };

    // The shared block and C together exceed 64 MiB. All three entries fit.
    run(a, 8 * mib);
    run(b, 8 * mib);
    run(c, 60 * mib);
    GGML_ASSERT(cache.captures == 3 && cache.lru.size() == 3 && !cache.evictions);
    GGML_ASSERT(stats.graph_bytes > 64 * mib && stats.new_allocations == 2);
    run(b, 8 * mib);
    auto * shared = cache.lru.front().resources->workspace;
    GGML_ASSERT(shared == cache.lru.back().resources->workspace && shared->graph_refs == 2);

    // Allocation failure must leave the existing entries and their bindings intact.
    const auto allocate = ctx.pool.malloc_device;
    ctx.pool.malloc_device = [](void **, size_t) -> rtError_t { return rtErrorMemoryAllocation; };
    request = 66 * mib;
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), d.graph) == GGML_STATUS_ALLOC_FAILED);
    ctx.pool.malloc_device = allocate;
    GGML_ASSERT(cache.lru.size() == 3 && !cache.evictions && !cache.bypasses && shared->graph_refs == 2);

    // D alone exceeds 64 MiB. Only A leaves the LRU, and B keeps its address.
    run(d, 66 * mib);
    GGML_ASSERT(cache.captures == 4 && cache.evictions == 1 && cache.lru.size() == 3);
    GGML_ASSERT(shared->graph_refs == 1 && stats.new_allocations == 3);
    run(b, 8 * mib);
    GGML_ASSERT(cache.lru.front().resources->workspace == shared);
    run(c, 60 * mib);
    run(d, 66 * mib);
    GGML_ASSERT(cache.hits == 4 && !cache.bypasses && stats.graph_bytes == stats.reserved_bytes);

    b.buffer.reset();
    c.buffer.reset();
    d.buffer.reset();
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(cache.lru.empty() && !stats.graph_bytes && ctx.pool.blocks.empty());
    std::puts("AllSpark graph: large workspaces, shared bindings and entry LRU passed");
}

static void test_shared_workspace(ggml_backend_dev_t device) {
    ggml_backend_ptr backend(ggml_backend_dev_init(device, "graph=on,graph_cache_capacity=1"));
    GGML_ASSERT(backend);
    auto & ctx = context(backend.get());
    auto & cache = *ctx.graph_cache;
    test_graph g(backend.get());
    ggml_graph_add_node(g.graph, g.output);
    ggml_graph_add_node(g.graph, g.sum);

    // Native ADD/MUL currently request zero bytes. Inject four requests and
    // record device writes into the shared allocation on the capture stream.
    static int64_t requests[] = { 123, 0, 2097153, 1 };
    static std::array<const ggml_allspark_inflight_op *, 4> tasks;
    static std::array<void *, 4> bindings;
    static size_t queries, records;
    static ggml_backend_allspark_context * owner;
    owner = &ctx;
    cache.workspace_size = [](const auto & op, int64_t & bytes) {
        const size_t i = queries++ % tasks.size();
        tasks[i] = &op;
        bindings[i] = nullptr;
        bytes = requests[i];
        return allspark::aclib::Status::kLibSuccess;
    };
    static bool fail_binding;
    cache.set_workspace = [](const auto & op, void * data) {
        const size_t i = std::find(tasks.begin(), tasks.end(), &op) - tasks.begin();
        GGML_ASSERT(i < tasks.size() && requests[i] && data && !bindings[i]);
        bindings[i] = data;
        return fail_binding && i == 2 ? allspark::aclib::Status::kLibError : op.set_workspace(data);
    };
    cache.record = [](const auto & op) {
        const size_t i = records++ % tasks.size();
        GGML_ASSERT(tasks[i] == &op);
        const auto status = op.execute_async();
        if (i == 0 || i == 2) {
            // Use the last complete float to exercise the full workspace request.
            GGML_ASSERT(requests[i] >= (int64_t) sizeof(float));
            auto * scratch = static_cast<float *>(bindings[i]) + requests[i] / sizeof(float) - 1;
            void * dst = op.outputs[0]->ptr.get();
            auto copy = [](void * to, const void * from) {
                GGML_ASSERT(owner->memcpy_async(to, from, sizeof(float), rtMemcpyDeviceToDevice, owner->stream) == rtSuccess);
            };
            copy(scratch, dst);
            copy(dst, op.inputs[0]->ptr.get());
            copy(dst, scratch);
        }
        return status;
    };

    auto & pool = ctx.pool;
    const auto & stats = pool.stats;
    const size_t bytes = 4 * 1024 * 1024;
    fail_binding = true;
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), g.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(cache.lru.empty() && !stats.graph_bytes && !records && queries == 4);
    fail_binding = false;
    queries = 0;
    GGML_ASSERT(stats.new_allocations == 1 && stats.reserved_bytes == bytes && pool.blocks.front()->reclaimable());
    pool.cache_limit = 0;
    std::array<values, 3> inputs, results;
    values y{};
    y.fill(2);
    ggml_backend_tensor_set(g.b, y.data(), 0, sizeof(y));
    for (size_t k = 0; k < inputs.size(); ++k) {
        inputs[k].fill(float(k + 1));
        ggml_backend_tensor_set_async(backend.get(), g.a, inputs[k].data(), 0, sizeof(values));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(queries == 4 && records == 4 && stats.graph_bytes == bytes);
        GGML_ASSERT(bindings[0] && !bindings[1] && bindings[0] == bindings[2] && bindings[0] == bindings[3]);
        GGML_ASSERT((uintptr_t) bindings[0] % GGML_ALLSPARK_WORKSPACE_ALIGNMENT == 0);
        ggml_backend_tensor_get_async(backend.get(), g.output, results[k].data(), 0, sizeof(values));
    }
    ggml_backend_synchronize(backend.get());
    for (size_t k = 0; k < results.size(); ++k) {
        values expected;
        expected.fill(float((k + 3) * 2));
        GGML_ASSERT(results[k] == expected);
    }
    GGML_ASSERT(cache.captures == 1 && cache.hits == 2 && stats.new_allocations == 1 && stats.reuse_hits == 1);
    auto * block = cache.lru.front().resources->workspace;
    GGML_ASSERT(!block->used && block->graph_refs == 1 && block->data == bindings[0]);
    GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    {
        ggml_allspark_pool_alloc workspace(ctx);
        GGML_ASSERT(workspace.alloc(1, GGML_ALLSPARK_WORKSPACE_ALIGNMENT, GGML_ALLSPARK_POOL_WORKSPACE));
        GGML_ASSERT(workspace.get() == block);
        GGML_ASSERT(ctx.memcpy_async(workspace.data(), g.a->data, sizeof(float),
                                    rtMemcpyDeviceToDevice, ctx.stream) == rtSuccess);
    }
    g.sum->op_params[0] = 1;
    GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ctx.inflight_graphs.size() == 2 && cache.lru.size() == 1 && cache.evictions == 1);
    GGML_ASSERT(block->graph_refs == 2 && bindings[0] == block->data && stats.graph_bytes == bytes);
    GGML_ASSERT(stats.new_allocations == 1 && stats.reuse_hits == 3 && stats.peak_graph_bytes == bytes);
    const auto wait = ctx.synchronize_stream;
    ctx.synchronize_stream = [](rtStream_t) { return rtErrorInvalidValue; };
    GGML_ASSERT(!ggml_allspark_wait(ctx) && block->graph_refs == 2 && ctx.inflight_graphs.size() == 2);
    ctx.synchronize_stream = wait;
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(ctx.inflight_graphs.empty() && block->graph_refs == 1 && stats.graph_bytes == bytes);
    GGML_ASSERT(g.compute(backend.get(), inputs[0], y) == results[0] && cache.hits == 4);

    // A generic temporary cannot alias W. Reclaim it on OOM without moving W.
    {
        ggml_allspark_pool_alloc temp(ctx);
        GGML_ASSERT(temp.alloc(32, GGML_ALLSPARK_ALIGNMENT) && temp.get() != block);
    }
    static decltype(pool.malloc_device) allocate;
    allocate = pool.malloc_device;
    static int attempts;
    pool.malloc_device = [](void ** ptr, size_t size) {
        return ++attempts == 1 ? rtErrorMemoryAllocation : allocate(ptr, size);
    };
    {
        ggml_allspark_pool_alloc temp(ctx);
        GGML_ASSERT(temp.alloc(1024, GGML_ALLSPARK_ALIGNMENT) && temp.get() != block);
        GGML_ASSERT(attempts == 2 && stats.oom_retry_successes == 1 && block->graph_refs == 1);
    }
    pool.malloc_device = allocate;
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(pool.blocks.size() == 1 && pool.blocks.front().get() == block);
    GGML_ASSERT(g.compute(backend.get(), inputs[1], y) == results[1]);

    // A larger graph cannot move or unpin the pending binding.
    GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    g.sum->op_params[0] = 2;
    requests[2] = 64 * 1024 * 1024 + sizeof(float);
    const size_t large_bytes = requests[2] + GGML_ALLSPARK_WORKSPACE_ALIGNMENT - 1;
    GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(!cache.bypasses && cache.captures == 3 && cache.evictions == 2);
    GGML_ASSERT(ctx.inflight_graphs.size() == 2 && block->graph_refs == 1);
    GGML_ASSERT(cache.lru.front().resources->workspace != block);
    GGML_ASSERT(stats.graph_bytes == bytes + large_bytes);
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(pool.blocks.size() == 1 && stats.graph_bytes == large_bytes);
    GGML_ASSERT(g.compute(backend.get(), inputs[0], y) == results[0] && cache.captures == 3);
    g.buffer.reset();
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(cache.lru.empty() && !stats.graph_bytes && pool.blocks.empty());
    owner = nullptr;
    std::puts("AllSpark graph: shared workspace, in-flight eviction, pool trim and OOM retry passed");
}

/**
 * @brief Alternates two in-place graphs across one shared workspace.
 *
 * @param device Device providing the backend stream.
 */
static void test_alternating_replay(ggml_backend_dev_t device) {
    ggml_backend_ptr backend(ggml_backend_dev_init(device, "graph=on,graph_cache_capacity=2,pool_cache_limit_mib=0"));
    GGML_ASSERT(backend);
    auto & ctx = context(backend.get());
    auto & cache = *ctx.graph_cache;
    test_graph a(backend.get(), true), b(backend.get(), true);
    values x{}, y{}, result{};
    x.fill(1);
    y.fill(2);
    for (auto * g : { &a, &b }) {
        ggml_backend_tensor_set(g->a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set(g->b, y.data(), 0, sizeof(y));
    }
    cache.workspace_size = [](const auto &, int64_t & bytes) {
        bytes = 256;
        return allspark::aclib::Status::kLibSuccess;
    };
    // Prewarm the ordinary workspace path before either capture.
    {
        ggml_allspark_pool_alloc borrow(ctx);
        GGML_ASSERT(borrow.alloc(256, GGML_ALLSPARK_WORKSPACE_ALIGNMENT, GGML_ALLSPARK_POOL_WORKSPACE));
    }
    for (int i = 0; i < 32; ++i) {
        auto & g = i % 2 ? b : a;
        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g.graph) == GGML_STATUS_SUCCESS);
    }
    GGML_ASSERT(cache.hits == 30 && cache.launches == 32 && ctx.inflight_graphs.size() == 2);
    GGML_ASSERT(ctx.pool.stats.new_allocations == 1 && ctx.pool.stats.reuse_hits == 2);
    GGML_ASSERT(ctx.pool.blocks.front()->graph_refs == 2 && !ctx.pool.blocks.front()->used);
    GGML_ASSERT(ctx.pool.stats.graph_bytes == ctx.pool.stats.reserved_bytes);
    GGML_ASSERT(ctx.inflight_graphs[0]->replay_event && ctx.inflight_graphs[1]->replay_event);
    ggml_backend_synchronize(backend.get());
    for (auto * g : { &a, &b }) {
        ggml_backend_tensor_get(g->output, result.data(), 0, sizeof(result));
        GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float v) { return v == 66; }));
    }
    GGML_ASSERT(ctx.inflight_graphs.empty() && ctx.pool.blocks.front()->graph_refs == 2);
    std::puts("AllSpark graph: 32 alternating launches, 2 executables and 1 pool block passed");
}

static void test_replay(ggml_backend_t backend, ggml_backend_t cpu) {
    auto & cache = *context(backend).graph_cache;
    test_graph first(backend), second(backend), reference(cpu);
    std::array<values, 3> x, y, result, expected;
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 256; ++i) {
            x[k][i] = float(i % 13 - 7 * k);
            y[k][i] = float(k + 1 + i % 5);
        }
        expected[k] = reference.compute(cpu, x[k], y[k]);
    }

    for (int k = 0; k < 3; ++k) {
        ggml_backend_tensor_set_async(backend, first.a, x[k].data(), 0, sizeof(values));
        ggml_backend_tensor_set_async(backend, first.b, y[k].data(), 0, sizeof(values));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, first.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get_async(backend, first.output, result[k].data(), 0, sizeof(values));
    }
    GGML_ASSERT(cache.captures == 1 && cache.launches == 3 && cache.hits == 2);
    GGML_ASSERT(cache.lru.front().resources->pending && context(backend).inflight.empty());
    ggml_backend_synchronize(backend);
    GGML_ASSERT(!cache.lru.front().resources->pending && result == expected);

    GGML_ASSERT(second.compute(backend, x[0], y[0]) == expected[0]);
    GGML_ASSERT(first.compute(backend, x[1], y[1]) == expected[1]);
    GGML_ASSERT(cache.captures == 2 && cache.hits == 3 && cache.lru.size() == 2);
    first.sum->op_params[0] = 1;
    GGML_ASSERT(first.compute(backend, x[2], y[2]) == expected[2]);
    GGML_ASSERT(cache.captures == 3 && cache.evictions == 1);
    first.sum->op_params[0] = 0;
    GGML_ASSERT(first.compute(backend, x[0], y[0]) == expected[0]);
    GGML_ASSERT(cache.hits == 4);

    first.output->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    first.compute(backend, x[1], y[1]);
    GGML_ASSERT(cache.captures == 4 && cache.lru.front().resources->ops.size() == 1);
    first.sum->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    GGML_ASSERT(ggml_backend_graph_compute(backend, first.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(cache.launches == 8);
    first.buffer.reset();
    ggml_backend_synchronize(backend);
    GGML_ASSERT(cache.lru.empty());

    test_graph alias(backend, true);
    GGML_ASSERT(alias.compute(backend, x[0], y[0]) == expected[0]);
    GGML_ASSERT(alias.compute(backend, x[1], y[1]) == expected[1]);
    GGML_ASSERT(cache.bypasses == 0 && cache.launches == 10 && cache.hits == 5);
}

static void test_bindings(ggml_backend_t backend) {
    auto & cache = *context(backend).graph_cache;
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * root = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 512);
    auto * a = ggml_view_1d(ctx.get(), root, 256, 0);
    auto * b = ggml_view_1d(ctx.get(), root, 256, sizeof(values));
    auto * out = ggml_mul(ctx.get(), a, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buffer);
    values x{}, y{}, result{};
    x.fill(3);
    y.fill(2);
    ggml_backend_tensor_set(a, x.data(), 0, sizeof(x));
    ggml_backend_tensor_set(b, y.data(), 0, sizeof(y));
    auto check = [&](float expected) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, result.data(), 0, sizeof(result));
        for (float value : result) {
            GGML_ASSERT(value == expected);
        }
    };
    check(6);
    b->data = root->data;
    b->view_offs = 0;
    check(9);
    b->data = (char *) root->data + sizeof(values);
    b->view_offs = sizeof(values);
    check(6);
    GGML_ASSERT(cache.captures == captures + 2 && cache.hits == hits + 1);

    // Alternate root metadata, same live allocation and effective consumer address.
    ggml_tensor other_root = *root;
    other_root.data = b->data;
    other_root.ne[0] = 256;
    b->view_src = &other_root;
    b->view_offs = 0;
    check(6);
    b->view_offs = sizeof(float);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_FAILED);
    b->view_src = root;
    b->view_offs = sizeof(values);

    // Removing metadata nodes does not change the recorded multiplication.
    graph = ggml_new_graph(ctx.get());
    ggml_graph_add_node(graph, out);
    check(6);
    GGML_ASSERT(cache.captures == captures + 2 && cache.hits == hits + 3);

    // Simulate expiration of the previous allocation at the same device address.
    auto & dependencies = cache.lru.front().dependencies;
    GGML_ASSERT(dependencies.size() == 1);
    dependencies.front().reset();
    check(6);
    GGML_ASSERT(cache.captures == captures + 3 && cache.hits == hits + 3);

    std::swap(out->src[0], out->src[1]);
    check(6);
    GGML_ASSERT(cache.captures == captures + 4 && cache.hits == hits + 3);
    std::swap(out->src[0], out->src[1]);
    check(6);
    GGML_ASSERT(cache.captures == captures + 4 && cache.hits == hits + 4);

    // Even an unused singleton stride is part of the recorded descriptor.
    out->nb[3] += sizeof(float);
    check(6);
    GGML_ASSERT(cache.captures == captures + 5);
    for (auto * t : { a, b, out }) {
        t->ne[0] = 128;
        t->ne[1] = 2;
        t->nb[1] = 128 * sizeof(float);
    }
    check(6);
    GGML_ASSERT(cache.captures == captures + 6);
    buffer.reset();
    ggml_backend_synchronize(backend);
    GGML_ASSERT(cache.lru.empty());
}

static void test_retirement(ggml_backend_dev_t device) {
    ggml_backend_ptr backend(ggml_backend_dev_init(device, "graph=on,graph_cache_capacity=1"));
    GGML_ASSERT(backend);
    auto & cache = *context(backend.get()).graph_cache;
    test_graph a(backend.get()), b(backend.get());
    values x{}, y{}, result{};
    x.fill(3);
    y.fill(2);
    for (auto * g : { &a, &b, &a }) {
        ggml_backend_tensor_set_async(backend.get(), g->a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set_async(backend.get(), g->b, y.data(), 0, sizeof(y));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), g->graph) == GGML_STATUS_SUCCESS);
    }
    GGML_ASSERT(context(backend.get()).inflight_graphs.size() == 2 && cache.lru.size() == 1 && cache.bypasses == 1);
    ggml_backend_synchronize(backend.get());
    GGML_ASSERT(context(backend.get()).inflight_graphs.empty() && cache.captures == 2 && cache.launches == 2);
    ggml_backend_tensor_get(a.output, result.data(), 0, sizeof(result));
    for (float value : result) {
        GGML_ASSERT(value == 10);
    }
    GGML_ASSERT(a.compute(backend.get(), x, y) == result && cache.captures == 3);
}

static void test_failures(ggml_backend_t backend) {
    auto & cache = *context(backend).graph_cache;
    test_graph g(backend);
    const auto record = cache.record;
    const auto instantiate = cache.instantiate;
    auto & ctx = context(backend);
    const auto launch = cache.launch;
    const auto launched = cache.launches;
    static int recorded = 0;
    cache.record = [](const ggml_allspark_inflight_op & op) {
        if (++recorded == 2) {
            throw std::runtime_error("injected recording failure");
        }
        return op.execute_async();
    };
    GGML_ASSERT(ggml_backend_graph_compute(backend, g.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(recorded == 2 && cache.lru.empty() && cache.launches == launched);
    cache.record = record;

    cache.instantiate = [](rtGraphExec_t *, rtGraph_t) { return rtErrorInvalidValue; };
    GGML_ASSERT(ggml_backend_graph_compute(backend, g.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(cache.lru.empty() && cache.launches == launched);
    cache.instantiate = instantiate;

    values x{}, y{}, sentinel{};
    x.fill(1);
    y.fill(2);
    sentinel.fill(-5);
    g.compute(backend, x, y);
    void * saved = g.a->data;
    g.a->data = nullptr;
    GGML_ASSERT(ggml_backend_graph_compute(backend, g.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(cache.launches == launched + 1 && context(backend).inflight.empty());
    g.a->data = saved;
    ggml_backend_tensor_set(g.output, sentinel.data(), 0, sizeof(sentinel));
    cache.launch = [](rtGraphExec_t, rtStream_t) { return rtErrorInvalidValue; };
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(cache.lru.empty() && ctx.inflight_graphs.size() == 1);
    cache.launch = launch;
    const auto wait = ctx.synchronize_stream;
    ctx.synchronize_stream = [](rtStream_t) { return rtErrorInvalidValue; };
    GGML_ASSERT(!ggml_allspark_wait(ctx));
    GGML_ASSERT(ctx.inflight_graphs.size() == 1 && ctx.inflight_graphs.front()->pending);
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_FAILED);
    ctx.synchronize_stream = wait;
    ggml_backend_synchronize(backend);
    GGML_ASSERT(ctx.inflight_graphs.empty() && cache.launches == launched + 1);
    values result;
    ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
    GGML_ASSERT(result == sentinel);
    GGML_ASSERT(g.compute(backend, x, y).front() == 6 && cache.launches == launched + 2);

    // An error after submission must never trigger an eager in-place retry.
    test_graph inplace(backend, true);
    ggml_backend_tensor_set(inplace.a, x.data(), 0, sizeof(x));
    ggml_backend_tensor_set(inplace.b, y.data(), 0, sizeof(y));
    static decltype(cache.launch) submit;
    const auto query = cache.workspace_size;
    cache.workspace_size = [](const auto &, int64_t & bytes) {
        bytes = 64;
        return allspark::aclib::Status::kLibSuccess;
    };
    submit = launch;
    cache.launch = [](rtGraphExec_t exec, rtStream_t stream) {
        GGML_ASSERT(submit(exec, stream) == rtSuccess);
        return rtErrorInvalidValue;
    };
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, inplace.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(ctx.inflight.empty() && ctx.inflight_graphs.size() == 1);
    cache.launch = launch;
    cache.workspace_size = query;
    auto * block = ctx.inflight_graphs.front()->workspace;
    GGML_ASSERT(block && block->used && block->graph_refs == 1);
    ggml_backend_synchronize(backend);
    GGML_ASSERT(block->reclaimable() && !ctx.pool.stats.graph_bytes);
    ggml_backend_tensor_get(inplace.a, result.data(), 0, sizeof(result));
    GGML_ASSERT(result.front() == 3 && result.back() == 3);
    ggml_backend_tensor_get(inplace.output, result.data(), 0, sizeof(result));
    GGML_ASSERT(result.front() == 6 && result.back() == 6);
}

static void test_eager_fallback(ggml_backend_t backend) {
    auto & ctx = context(backend);
    auto & cache = *ctx.graph_cache;
    const size_t bypasses = cache.bypasses;
    const size_t launches = cache.launches;
    test_graph g(backend, false, true);
    g.sum->op = GGML_OP_SUB;
    g.output->op = GGML_OP_ADD;
    g.output->data = g.a->data;
    values x{}, y{}, expected{};
    x.fill(5);
    y.fill(2);
    expected.fill(8);
    GGML_ASSERT(g.compute(backend, x, y) == expected);
    GGML_ASSERT(g.output->src[1] == g.a && cache.bypasses == bypasses && cache.launches == launches + 1);
    GGML_ASSERT(cache.incompatible_node == -1);

    // Aliasing the SUB output requires staging the middle node.
    test_graph mixed(nullptr, true);
    mixed.output->op = GGML_OP_SUB;
    auto * final = ggml_mul(mixed.ctx.get(), mixed.output, mixed.b);
    ggml_build_forward_expand(mixed.graph, final);
    mixed.buffer.reset(ggml_backend_alloc_ctx_tensors(mixed.ctx.get(), backend));
    GGML_ASSERT(mixed.buffer);
    mixed.output->data = mixed.sum->data;
    ggml_backend_tensor_set(mixed.a, x.data(), 0, sizeof(x));
    ggml_backend_tensor_set(mixed.b, y.data(), 0, sizeof(y));
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, mixed.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(cache.incompatible_node == 1 && cache.bypasses == bypasses + 1 && cache.launches == launches + 1);
    GGML_ASSERT(ctx.inflight.size() == 3 && ctx.inflight_graphs.empty());
    ggml_backend_synchronize(backend);
    values result;
    ggml_backend_tensor_get(final, result.data(), 0, sizeof(result));
    expected.fill(10);
    GGML_ASSERT(result == expected);
    final->data = nullptr;
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, mixed.graph) == GGML_STATUS_FAILED);
    GGML_ASSERT(ctx.inflight.empty() && ctx.inflight_graphs.empty());
}

/**
 * @brief Checks event reuse and a single stream reference per executable.
 *
 * @param backend Graph-enabled backend with a real simulator stream.
 */
static void test_pending_replay(ggml_backend_t backend) {
    auto & ctx = context(backend);
    auto & cache = *ctx.graph_cache;
    static decltype(cache.create_event) create;
    static decltype(cache.record_event) record;
    static decltype(ctx.synchronize_stream) wait;
    static int creates, records, waits;
    create = cache.create_event;
    record = cache.record_event;
    wait = ctx.synchronize_stream;
    cache.create_event = [](rtEvent_t * event) {
        ++creates;
        return create(event);
    };
    cache.record_event = [](rtEvent_t event, rtStream_t stream) {
        ++records;
        return record(event, stream);
    };
    ctx.synchronize_stream = [](rtStream_t stream) {
        ++waits;
        return wait(stream);
    };
    const size_t captures = cache.captures;
    const size_t hits = cache.hits;
    test_graph g(backend, true);
    values x{}, y{}, result{};
    x.fill(1);
    y.fill(2);
    ggml_backend_tensor_set(g.a, x.data(), 0, sizeof(x));
    ggml_backend_tensor_set(g.b, y.data(), 0, sizeof(y));
    for (int i = 0; i < 8; ++i) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_SUCCESS);
    }
    GGML_ASSERT(cache.captures == captures + 1 && cache.hits == hits + 7);
    GGML_ASSERT(creates == 1 && records == 7 && waits == 0 && ctx.inflight_graphs.size() == 1);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
    GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float v) { return v == 34; }));
    GGML_ASSERT(waits == 1 && ctx.inflight_graphs.empty());
    GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(records == 7 && waits == 1);
    cache.create_event = create;
    cache.record_event = record;
    ctx.synchronize_stream = wait;
    ggml_backend_synchronize(backend);
    std::puts("AllSpark graph: 8 async launches, 1 event, 7 records and 1 final wait passed");
}

/**
 * @brief Verifies that a marker failure cannot duplicate an in-place write.
 *
 * @param backend Backend with capture enabled.
 */
static void test_event_failures(ggml_backend_t backend) {
    auto & ctx = context(backend);
    auto & cache = *ctx.graph_cache;
    const auto create = cache.create_event;
    const auto record = cache.record_event;
    for (bool fail_create : { true, false }) {
        test_graph g(backend, true);
        values x{}, y{}, result{};
        x.fill(1);
        y.fill(2);
        ggml_backend_tensor_set(g.a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set(g.b, y.data(), 0, sizeof(y));
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_SUCCESS);
        std::weak_ptr<ggml_allspark_graph_resources> live = cache.lru.front().resources;
        if (fail_create) {
            cache.create_event = [](rtEvent_t *) { return rtErrorInvalidValue; };
        } else {
            cache.record_event = [](rtEvent_t, rtStream_t) { return rtErrorInvalidValue; };
        }
        const size_t launches = cache.launches;
        GGML_ASSERT(ggml_backend_graph_compute_async(backend, g.graph) == GGML_STATUS_FAILED);
        GGML_ASSERT(cache.launch_failed && cache.lru.empty() && !live.expired());
        GGML_ASSERT(ctx.inflight_graphs.size() == 1 && ctx.inflight.empty() && cache.launches == launches);
        ggml_backend_synchronize(backend);
        GGML_ASSERT(live.expired() && !cache.launch_failed);
        ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
        GGML_ASSERT(std::all_of(result.begin(), result.end(), [](float v) { return v == 6; }));
        cache.create_event = create;
        cache.record_event = record;
    }
}

static void test_scheduler(ggml_backend_t backend, ggml_backend_t cpu) {
    auto & cache = *context(backend).graph_cache;
    const size_t launches = cache.launches;
    test_graph g(nullptr);
    ggml_backend_t backends[] = { backend, cpu };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false));
    GGML_ASSERT(sched);
    for (auto * tensor : { g.a, g.b, g.sum, g.output }) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, backend);
        ggml_set_output(tensor);
    }
    ggml_set_input(g.a);
    ggml_set_input(g.b);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), g.graph));
    for (int round = 1; round <= 2; ++round) {
        values x{}, y{}, result{};
        x.fill(float(round));
        y.fill(2);
        ggml_backend_tensor_set(g.a, x.data(), 0, sizeof(x));
        ggml_backend_tensor_set(g.b, y.data(), 0, sizeof(y));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), g.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(g.output, result.data(), 0, sizeof(result));
        for (float value : result) {
            GGML_ASSERT(value == (round + 2) * 2);
        }
    }
    GGML_ASSERT(cache.launches == launches + 2);
}
#endif

static void run(ggml_backend_dev_t device, ggml_backend_dev_t cpu_device) {
    for (const char * invalid : { "graph=yes", "graph=on,graph=off", "graph_cache_capacity=-1",
            "graph_cache_capacity=18446744073709551615", "graph_cache_capacity=1,graph_cache_capacity=2" }) {
        GGML_ASSERT(!ggml_backend_dev_init(device, invalid));
    }
    ggml_backend_ptr eager(ggml_backend_dev_init(device, "graph=off"));
    ggml_backend_ptr cpu(ggml_backend_dev_init(cpu_device, nullptr));
    GGML_ASSERT(cpu && eager && !context(eager.get()).graph_cache);
    test_graph actual(eager.get()), reference(cpu.get());
    values x{}, y{};
    x.fill(3);
    y.fill(2);
    GGML_ASSERT(actual.compute(eager.get(), x, y) == reference.compute(cpu.get(), x, y));
    test_invalid_bindings(eager.get());
    test_natural_reuse(eager.get(), cpu.get(), false);
    test_natural_reuse(eager.get(), cpu.get(), true);

#ifdef GGML_ALLSPARK_USE_GRAPH
    {
        ggml_backend_ptr disabled(ggml_backend_dev_init(device, "graph=on,graph_cache_capacity=0"));
        GGML_ASSERT(disabled && !context(disabled.get()).graph_cache);
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, "target=GX815P,graph=on,graph_cache_capacity=2"));
    GGML_ASSERT(backend && context(backend.get()).graph_cache);
    test_workspace(backend.get());
    test_workspace_lru(device);
    test_shared_workspace(device);
    test_alternating_replay(device);
    test_replay(backend.get(), cpu.get());
    test_bindings(backend.get());
    test_retirement(device);
    test_failures(backend.get());
    test_eager_fallback(backend.get());
    test_pending_replay(backend.get());
    test_event_failures(backend.get());
    test_scheduler(backend.get(), cpu.get());
    test_invalid_bindings(backend.get());
    test_natural_reuse(backend.get(), cpu.get(), false);
    test_natural_reuse(backend.get(), cpu.get(), true);
    std::puts("AllSpark graph: replay, async copies, LRU, failure handling and scheduler passed");
#else
    GGML_ASSERT(!ggml_backend_dev_init(device, "graph=on"));
    std::puts("AllSpark graph: eager execution and disabled build passed");
#endif
}

} // namespace graph_tests

int main(int argc, char ** argv) {
    if (argc == 3 && strcmp(argv[1], "--fatal-case") == 0) {
        auto * dev = ggml_backend_dev_by_name("allspark:0");
        return dev ? run_fatal_case(argv[2], dev) : EXIT_FAILURE;
    }
    const bool graph_only = argc == 2 && strcmp(argv[1], "--graph-only") == 0;
    const char * backend_params = nullptr;
    if (argc == 3 && strcmp(argv[1], "--backend-params") == 0) {
        backend_params = argv[2];
    } else if (argc != 1 && !graph_only) {
        fprintf(stderr, "usage: %s [--graph-only | --backend-params target=GX815P[,pool_cache_limit_mib=N]]\n", argv[0]);
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("allspark:0");
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) {
        fprintf(stderr, "AllSpark backend: missing device\n");
        return 1;
    }
    graph_tests::run(dev, cpu_dev);
    if (graph_only) {
        return 0;
    }
    for (const char * name : { "synchronize", "async-copy" }) {
        if (!test_fatal_case(argv[0], name)) {
            fprintf(stderr, "AllSpark backend: fatal case %s failed\n", name);
            return 1;
        }
        printf("AllSpark backend: fatal case %s passed\n", name);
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
    // SILU_BACK has no eager implementation. Reject it before writing ADD.
    {
        test_graph invalid(backend.get(), true);
        GGML_ASSERT(invalid.buffer);
        std::array<float, 8> sentinel{}, actual{};
        sentinel.fill(-1.0f);
        ggml_backend_tensor_set(invalid.y, sentinel.data(), 0, sizeof(sentinel));
        auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend.get()->context);
        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), invalid.graph) == GGML_STATUS_FAILED);
        GGML_ASSERT(ctx.inflight.empty() && ctx.inflight_graphs.empty());
        ggml_backend_synchronize(backend.get());
        ggml_backend_tensor_get(invalid.y, actual.data(), 0, sizeof(actual));
        GGML_ASSERT(actual == sentinel);
    }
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
    if (!test_async_copy_fallback(backend.get(), cpu.get(), backend_params)) {
        print_test(dev, "async-copy-fallback", "failed");
        return 1;
    }
    print_test(dev, "async-copy-fallback", "passed");
    if (!test_mixed_backend_view(backend.get(), cpu.get(), false) ||
        !test_mixed_backend_view(backend.get(), cpu.get(), true)) {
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
        printf("AllSpark backend: test=descriptor backend=%s device=%s tensor=%s begin\n", ggml_backend_name(backend.get()), ggml_backend_dev_description(dev), ggml_get_name(tensor));
        fflush(stdout);
        if (!test_descriptor(tensor)) {
            print_test(dev, "descriptor", "failed");
            return 1;
        }
        print_test(dev, "descriptor", "passed");
    }
    const std::array<float, 8> a_integer = { 1, -2, 3, 0, 10, 20, -5, 7 };
    if (!test_roundtrip(dev, actual.a, a_integer)) {
        fprintf(stderr, "AllSpark backend: transfer roundtrip failed\n");
        return 1;
    }
    return 0;
}
