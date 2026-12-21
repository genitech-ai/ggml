#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-allspark/allspark_ops.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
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
        ggml_backend_dev_supports_op(dev, ggml_add(ctx.get(), half, a));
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

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return EXIT_FAILURE;
    }
    const bool unsupported = strcmp(name, "unsupported") == 0;
    test_graph graph(backend.get(), unsupported);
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
    const bool async_copy = strcmp(name, "async-copy") == 0;
    if (strcmp(name, "layout") == 0) {
        graph.b->ne[0] = 3;
        expected_error = "invalid operand layout or type";
    } else if (strcmp(name, "storage") == 0) {
        graph.a->data = nullptr;
        expected_error = "invalid storage for src0";
    } else if (unsupported) {
        expected_error = "unsupported operation SILU_BACK";
        expected_inflight = 1;
    } else if (strcmp(name, "overlap") == 0) {
        graph.y->data = graph.b->data;
        expected_error = "unsupported ADD output overlap";
    } else if (strcmp(name, "synchronize") == 0) {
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
        waits == 0 && backend_ctx.inflight.size() == 1 &&
        ggml_backend_graph_compute_async(backend, second) == GGML_STATUS_SUCCESS &&
        waits == 0 && backend_ctx.inflight.size() == 2;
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
    const std::array<void *, 3> addresses = { output, graph.a->data, output };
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
        const bool inplace = graph.y->data == graph.a->data;
        const bool submitted = ggml_backend_graph_compute_async(backend.get(), graph.graph) == GGML_STATUS_SUCCESS &&
            backend_ctx.inflight.size() == 1 && backend_ctx.inflight.front()->op.index() == size_t(inplace) &&
            backend_ctx.inflight.front()->outputs.front()->ptr.get() == graph.y->data;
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
        fprintf(stderr, "AllSpark backend: missing device\n");
        return 1;
    }
    for (const char * name : { "layout", "storage", "unsupported", "overlap", "synchronize", "async-copy" }) {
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
