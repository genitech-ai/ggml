#include "ops.h"
#include "op_tensor.h"

#include <limits>

// pool

ggml_allspark_allocation * ggml_allspark_pool::alloc(size_t size, size_t alignment, rtStream_t kernel_stream) {
    GGML_ASSERT(kernel_stream == stream && alignment && (alignment & (alignment - 1)) == 0);
    for (auto & block : blocks) {
        if (!block->used && block->capacity >= size && block->alignment >= alignment) {
            block->used = true;
            return block.get();
        }
    }
    if (size > SIZE_MAX - (alignment - 1) ||
        !ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device)) {
        return nullptr;
    }
    auto block = std::make_unique<ggml_allspark_allocation>();
    // Grow the owner list before allocating device memory.
    blocks.push_back(std::move(block));
    auto * result = blocks.back().get();
    if (!ggml_allspark_check(rtMalloc(&result->raw, size + alignment - 1), "rtMalloc", device)) {
        return nullptr;
    }
    const uintptr_t raw = (uintptr_t) result->raw;
    if (!raw || size + alignment - 1 > UINTPTR_MAX - raw) {
        return nullptr;
    }
    const uintptr_t aligned = (raw + alignment - 1) & ~(uintptr_t) (alignment - 1);
    result->data = (void *) aligned;
    result->capacity = size + alignment - 1 - (aligned - raw);
    result->alignment = alignment;
    result->used = true;
    return result;
}

void ggml_allspark_pool::release_on_stream(ggml_allspark_allocation * block, rtStream_t kernel_stream) {
    GGML_ASSERT(kernel_stream == stream);
    if (block) {
        GGML_ASSERT(block->used);
        block->used = false;
    }
}

void ggml_allspark_pool::release_completed() {
    for (auto & block : blocks) {
        block->used = false;
    }
}

void ggml_allspark_pool::clear() {
    for (auto & block : blocks) {
        GGML_ASSERT(!block->used);
        if (block->raw && (!ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device) ||
            !ggml_allspark_check(rtFree(block->raw), "rtFree", device))) {
            GGML_ABORT("AllSpark: cannot free pool memory on device %d", device);
        }
    }
    blocks.clear();
}

static bool ggml_allspark_ace_check(allspark::aclib::Status status, const char * function, const ggml_tensor * tensor, const ggml_backend_allspark_context & ctx) {
    if (status != allspark::aclib::Status::kLibSuccess) {
        GGML_LOG_ERROR("AllSpark: %s failed for %s on device %d, stream %p: error %d\n", function, tensor->name, ctx.device, ctx.stream, (int) status);
        return false;
    }
    return true;
}

bool ggml_allspark_add(ggml_backend_allspark_context & ctx, const ggml_tensor * tensor) {
    GGML_ASSERT(ctx.ace.stream == ctx.stream && ctx.pool.stream == ctx.stream && ctx.pool.device == ctx.device);
    const uintptr_t a = (uintptr_t) tensor->src[0]->data;
    const uintptr_t b = (uintptr_t) tensor->src[1]->data;
    const uintptr_t y = (uintptr_t) tensor->data;
    const bool overlap = (y < a + 32 && a < y + 32) || (y < b + 32 && b < y + 32);
    void * output = tensor->data;
    ggml_allspark_allocation * tmp = nullptr;
    if (overlap) {
        tmp = ctx.pool.alloc(32, GGML_ALLSPARK_ALIGNMENT, ctx.stream);
        if (!tmp) {
            return false;
        }
        output = tmp->data;
    }
    auto pending = std::make_unique<ggml_allspark_inflight_op>();
    pending->inputs = { ggml_allspark_to_ace(tensor->src[0], tensor->src[0]->data),
                        ggml_allspark_to_ace(tensor->src[1], tensor->src[1]->data) };
    pending->outputs = { ggml_allspark_to_ace(tensor, output) };
    pending->op = std::make_unique<allspark::aclib::AddOp>(pending->inputs, pending->outputs,
        allspark::aclib::AddAttrs(1.0), ctx.ace);
    int64_t bytes = 0;
    if (!ggml_allspark_ace_check(pending->op->GetWorkspaceSize(bytes), "GetWorkspaceSize", tensor, ctx)) {
        return false;
    }
    if (bytes < 0 || (uint64_t) bytes > SIZE_MAX) {
        GGML_LOG_ERROR("AllSpark: invalid workspace size %lld for %s on device %d\n", (long long) bytes, tensor->name, ctx.device);
        return false;
    }
    ggml_allspark_allocation * workspace = nullptr;
    if (bytes > 0) {
        workspace = ctx.pool.alloc((size_t) bytes, GGML_ALLSPARK_WORKSPACE_ALIGNMENT, ctx.stream);
        if (!workspace || !ggml_allspark_ace_check(pending->op->SetWorkspace(workspace->data), "SetWorkspace", tensor, ctx)) {
            return false;
        }
    }
    auto * op = pending->op.get();
    ctx.inflight.push_back(std::move(pending));
    if (!ggml_allspark_ace_check(op->ExecutorASync(), "ExecutorASync", tensor, ctx)) {
        return false;
    }
    if (overlap && !ggml_allspark_check(rtMemcpyAsync(tensor->data, output, 32, rtMemcpyDeviceToDevice, ctx.stream),
                                      "rtMemcpyAsync", ctx.device)) {
        return false;
    }
    // All uses are queued on this stream, including the copy from tmp. On failure, synchronize before reuse.
    ctx.pool.release_on_stream(workspace, ctx.stream);
    ctx.pool.release_on_stream(tmp, ctx.stream);
    return true;
}
