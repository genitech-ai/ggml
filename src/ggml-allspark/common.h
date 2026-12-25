#pragma once

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <op_api.h>

#define RT_GET_DEVICE_INTERFACES
#include <rt/interface_device.h>
#define RT_GET_STREAM_INTERFACES
#include <rt/interface_stream.h>
#define RT_GET_MEMORY_INTERFACES
#include <rt/interface_memory.h>

#ifdef GGML_ALLSPARK_USE_GRAPH
#include "op_tensor.h"

#define RT_GET_EVENT_INTERFACES
#include <rt/interface_event.h>
#define RT_GET_GRAPH_INTERFACES
#include <rt/interface_graph.h>

#include <list>
#endif

#include <array>
#include <memory>
#include <variant>
#include <vector>

constexpr size_t GGML_ALLSPARK_ALIGNMENT = 256;
constexpr size_t GGML_ALLSPARK_WORKSPACE_ALIGNMENT = 2 * 1024 * 1024;

/**
 * @brief Checks a runtime status and reports an error on failure.
 *
 * @param status The runtime result code.
 * @param function The runtime function name used for diagnostics.
 * @param device The associated device index, or -1 if not applicable.
 * @return True on success, false otherwise.
 */
bool ggml_allspark_check(rtError_t status, const char * function, int device);

/**
 * @brief Tests whether two device storage ranges intersect.
 *
 * Compares the distance between the start addresses to avoid overflow from
 * forming end addresses. Empty ranges and adjacent ranges do not intersect.
 *
 * @param a Start of the first validated range.
 * @param a_bytes Size of the first range in bytes.
 * @param b Start of the second validated range.
 * @param b_bytes Size of the second range in bytes.
 * @return True if the ranges share at least one byte, false otherwise.
 */
static inline bool ggml_allspark_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    if (!a_bytes || !b_bytes) {
        return false;
    }
    const uintptr_t x = (uintptr_t) a;
    const uintptr_t y = (uintptr_t) b;
    return x <= y ? y - x < a_bytes : x - y < b_bytes;
}

/**
 * @brief Represents an owned device allocation with an aligned usable region.
 */
struct ggml_allspark_allocation {
    void * raw = nullptr;
    void * data = nullptr;
    size_t raw_bytes = 0; // actual device allocation size, including alignment padding
    size_t capacity = 0;  // usable bytes starting at data
    size_t alignment = 0;
    size_t last_used = 0;
    size_t graph_refs = 0; // captured addresses survive returns to the stream pool
    bool graph_temporary = false; // spans multiple tasks, cannot alias their workspace
    bool used = false;    // outstanding borrow, not device execution status

    /**
     * @brief Checks whether the block can be freed after a stream wait.
     *
     * @return True if no borrower or graph retains the allocation.
     */
    bool reclaimable() const { return !used && !graph_refs; }
};

enum ggml_allspark_pool_use {
    GGML_ALLSPARK_POOL_TEMPORARY,
    GGML_ALLSPARK_POOL_WORKSPACE,
    GGML_ALLSPARK_POOL_GRAPH,
};

/**
 * @brief Tracks cumulative allocation counters and reserved device memory
 * sizes.
 */
struct ggml_allspark_pool_stats {
    size_t reuse_hits = 0;
    size_t new_allocations = 0;
    size_t reserved_bytes = 0;
    size_t peak_reserved_bytes = 0;
    size_t graph_bytes = 0; // subset of reserved_bytes, counted once per block
    size_t peak_graph_bytes = 0;
    size_t trimmed_bytes = 0;
    size_t oom_retries = 0;
    size_t oom_retry_successes = 0;
};

struct ggml_backend_allspark_context;

/**
 * @brief Manages reusable temporary device allocations for one backend stream.
 *
 * Returned blocks can be reused by subsequent work on the same stream. Stream
 * synchronization is required before releasing cached device memory.
 */
struct ggml_allspark_pool {
    int device = -1;
    rtStream_t stream = nullptr;
    std::vector<std::unique_ptr<ggml_allspark_allocation>> blocks;
    size_t cache_limit = SIZE_MAX; // budget applied after stream synchronization
    size_t graph_id = 0;
    ggml_allspark_pool_stats stats;

    // Runtime allocation functions also allow deterministic failure tests of the pool.
    decltype(&rtMalloc) malloc_device = rtMalloc;
    decltype(&rtFree) free_device = rtFree;

    /**
     * @brief Borrows a suitably aligned block from the temporary pool.
     *
     * Reuses an available block or allocates a new one if needed. On an
     * out-of-memory error, the pool may synchronize and discard cached blocks
     * before retrying.
     *
     * @param size Minimum usable bytes; must be nonzero.
     * @param alignment The required power-of-two address alignment.
     * @param ctx The owning backend context.
     * @param use Captured blocks can be reused only for the same purpose.
     * @return The borrowed block, or nullptr on failure.
     */
    ggml_allspark_allocation * alloc(size_t size, size_t alignment, ggml_backend_allspark_context & ctx,
            ggml_allspark_pool_use use = GGML_ALLSPARK_POOL_TEMPORARY);

    /**
     * @brief Returns a block for subsequent use on the same stream.
     *
     * The block remains allocated and may be reused without waiting for the
     * queued work to finish.
     *
     * @param block The borrowed block, or nullptr if no block was borrowed.
     * @param kernel_stream The stream on which the block was used.
     */
    void release_on_stream(ggml_allspark_allocation * block, rtStream_t kernel_stream);

    /**
     * @brief Returns all blocks after completion of the stream.
     *
     * Call this after synchronization when all local borrowers have finished.
     */
    void release_completed();

    /**
     * @brief Releases cached blocks to reduce reserved memory.
     *
     * Borrowed and graph-bound blocks are preserved even if they exceed the requested
     * budget.
     *
     * @param limit The target reserved memory size in bytes.
     *
     * @pre The stream has completed.
     */
    void trim(size_t limit);

    /**
     * @brief Frees all device allocations owned by the pool.
     *
     * @pre The stream has completed and all blocks have been returned.
     */
    void clear();

private:
    /**
     * @brief Frees a runtime allocation on the owning device.
     *
     * @param raw The original device address returned by the runtime.
     */
    void free_raw(void * raw);
    /**
     * @brief Frees and removes the last cached block.
     *
     * @pre The last block exists, is not borrowed and has no queued uses.
     */
    void free_last();
};

/**
 * @brief Owns an ACLIB operator, descriptors and host transfer data until stream completion.
 */
struct ggml_allspark_inflight_op {
    std::array<uint8_t, 2 * sizeof(float)> host_data{};
    allspark::aclib::Tensors_ptr inputs;
    allspark::aclib::Tensors_ptr outputs;
    std::vector<int64_t> host_indices;
    void * device_indices = nullptr;
    std::shared_ptr<void> host_buffer;
    allspark::aclib::MixedInputs mixed_inputs;
    allspark::aclib::Scalars scalars;
    std::variant<std::unique_ptr<allspark::aclib::AddOp>, std::unique_ptr<allspark::aclib::AddOp_>,
                 std::unique_ptr<allspark::aclib::MulOp>, std::unique_ptr<allspark::aclib::SubOp>, std::unique_ptr<allspark::aclib::SubOp_>,
                 std::unique_ptr<allspark::aclib::DivOp>, std::unique_ptr<allspark::aclib::DivTrueOp>, std::unique_ptr<allspark::aclib::DivTrueOp_>,
                 std::unique_ptr<allspark::aclib::AbsOp>, std::unique_ptr<allspark::aclib::AbsOp_>, std::unique_ptr<allspark::aclib::ClampOp>, std::unique_ptr<allspark::aclib::ClampOp_>,
                 std::unique_ptr<allspark::aclib::NegOp>, std::unique_ptr<allspark::aclib::NegOp_>, std::unique_ptr<allspark::aclib::SignOp>, std::unique_ptr<allspark::aclib::SignOp_>,
                 std::unique_ptr<allspark::aclib::SumOp>, std::unique_ptr<allspark::aclib::RepeatOp>,
                 std::unique_ptr<allspark::aclib::ContiguousOp>, std::unique_ptr<allspark::aclib::SqrtOp>, std::unique_ptr<allspark::aclib::SqrtOp_>,
                 std::unique_ptr<allspark::aclib::SigmoidOp>, std::unique_ptr<allspark::aclib::SiluOp>,
                 std::unique_ptr<allspark::aclib::SigmoidOp_>, std::unique_ptr<allspark::aclib::SiluOp_>,
                 std::unique_ptr<allspark::aclib::SoftplusOp_>,
                 std::unique_ptr<allspark::aclib::SoftplusOp>, std::unique_ptr<allspark::aclib::GeluOp>,
                 std::unique_ptr<allspark::aclib::GeluOp_>, std::unique_ptr<allspark::aclib::EluOp>,
                 std::unique_ptr<allspark::aclib::EluOp_>, std::unique_ptr<allspark::aclib::HardswishOp>, std::unique_ptr<allspark::aclib::HardswishOp_>,
                 std::unique_ptr<allspark::aclib::TanhOp>, std::unique_ptr<allspark::aclib::TanhOp_>,
                 std::unique_ptr<allspark::aclib::FloorOp>, std::unique_ptr<allspark::aclib::FloorOp_>,
                 std::unique_ptr<allspark::aclib::StepOp>, std::unique_ptr<allspark::aclib::StepOp_>,
                 std::unique_ptr<allspark::aclib::ExpOp>, std::unique_ptr<allspark::aclib::ExpOp_>,
                 std::unique_ptr<allspark::aclib::LogOp>, std::unique_ptr<allspark::aclib::LogOp_>,
                 std::unique_ptr<allspark::aclib::CosOp>, std::unique_ptr<allspark::aclib::CosOp_>,
                 std::unique_ptr<allspark::aclib::ZerosOp>, std::unique_ptr<allspark::aclib::PadOp>,
                 std::unique_ptr<allspark::aclib::AvgPool1dOp>, std::unique_ptr<allspark::aclib::AvgPool2dOp>,
                 std::unique_ptr<allspark::aclib::MaxPool1dOp>, std::unique_ptr<allspark::aclib::MaxPool2dOp>,
                 std::unique_ptr<allspark::aclib::ClampMinOp_>,
                 std::unique_ptr<allspark::aclib::ArgmaxOp>, std::unique_ptr<allspark::aclib::FullOp>,
                 std::unique_ptr<allspark::aclib::MeanOp>,
                 std::unique_ptr<allspark::aclib::ArangeOp>, std::unique_ptr<allspark::aclib::FullLikeOp>,
                 std::unique_ptr<allspark::aclib::FillOp>, std::unique_ptr<allspark::aclib::GgmlLightningIndexerOp>,
                 std::unique_ptr<allspark::aclib::EinsumOp>, std::unique_ptr<allspark::aclib::CopyOp>,
                 std::unique_ptr<allspark::aclib::ConcatOp>, std::unique_ptr<allspark::aclib::TopkOp>,
                 std::unique_ptr<allspark::aclib::ArgsortOp>,
                 std::unique_ptr<allspark::aclib::InterpolateOp>, std::unique_ptr<allspark::aclib::IndexSelectOp>,
                 std::unique_ptr<allspark::aclib::CastOp>, std::unique_ptr<allspark::aclib::ScatterOp_>,
                 std::unique_ptr<allspark::aclib::DequantizeOp>,
                 std::unique_ptr<allspark::aclib::DiagEmbedOp>, std::unique_ptr<allspark::aclib::SolveTriangularOp>,
                 std::unique_ptr<allspark::aclib::LayerNormOp>, std::unique_ptr<allspark::aclib::RmsNormOp>,
                 std::unique_ptr<allspark::aclib::L2NormOp>, std::unique_ptr<allspark::aclib::L2NormOp_>,
                 std::unique_ptr<allspark::aclib::TriuOp>, std::unique_ptr<allspark::aclib::TrilOp>,
                 std::unique_ptr<allspark::aclib::GroupNormOp>, std::unique_ptr<allspark::aclib::GroupNormOp_>,
                 std::unique_ptr<allspark::aclib::MmOp>, std::unique_ptr<allspark::aclib::MatmulOp>,
                 std::unique_ptr<allspark::aclib::CumsumOp>, std::unique_ptr<allspark::aclib::SoftmaxOp>,
                 std::unique_ptr<allspark::aclib::RollOp>,
                 std::unique_ptr<allspark::aclib::SquareOp>, std::unique_ptr<allspark::aclib::SquareOp_>,
                 std::unique_ptr<allspark::aclib::SinOp>, std::unique_ptr<allspark::aclib::SinOp_>,
                 std::unique_ptr<allspark::aclib::LeakyReluOp>, std::unique_ptr<allspark::aclib::LeakyReluOp_>,
                 std::unique_ptr<allspark::aclib::CeilOp>, std::unique_ptr<allspark::aclib::CeilOp_>,
                 std::unique_ptr<allspark::aclib::TruncOp>, std::unique_ptr<allspark::aclib::TruncOp_>,
                 std::unique_ptr<allspark::aclib::RoundOp>, std::unique_ptr<allspark::aclib::RoundOp_>,
                 std::unique_ptr<allspark::aclib::ReluOp>, std::unique_ptr<allspark::aclib::ReluOp_>,
                 std::unique_ptr<allspark::aclib::HardsigmoidOp>, std::unique_ptr<allspark::aclib::HardsigmoidOp_>,
                 std::unique_ptr<allspark::aclib::Expm1Op>, std::unique_ptr<allspark::aclib::Expm1Op_>,
                 std::unique_ptr<allspark::aclib::ActAndMulOp>, std::unique_ptr<allspark::aclib::RopeOp>,
                 std::unique_ptr<allspark::aclib::FusedRecurrentGatedDeltaRuleOp>,
                 std::unique_ptr<allspark::aclib::MulOp_>, std::unique_ptr<allspark::aclib::FmaOp_>> op;

    /**
     * @brief Uploads optional index data immediately before the consuming task.
     *
     * @param ctx Backend owning the stream used for execution or capture.
     * @return True if the transfer succeeded or no upload was needed.
     */
    bool upload_indices(ggml_backend_allspark_context & ctx) const;

    /**
     * @brief Queries scratch storage before execution or capture.
     *
     * @param bytes Workspace size reported by ACLIB.
     * @return The ACLIB query status.
     */
    allspark::aclib::Status workspace_size(int64_t & bytes) const;

    /**
     * @brief Binds caller-owned device scratch storage.
     *
     * @param data Aligned workspace retained through the last use.
     * @return The ACLIB binding status.
     */
    allspark::aclib::Status set_workspace(void * data) const;

    /**
     * @brief Issues the prepared operator on its bound stream.
     *
     * @return Submission or capture status, not device completion.
     */
    allspark::aclib::Status execute_async() const;
};

#ifdef GGML_ALLSPARK_USE_GRAPH
struct ggml_allspark_pool_alloc;

struct ggml_allspark_graph_binding {
    ggml_type type;
    void * data;
    std::array<int64_t, GGML_MAX_DIMS> ne;
    std::array<size_t, GGML_MAX_DIMS> nb;
};

struct ggml_allspark_graph_node {
    ggml_op op;
    ggml_allspark_binary_route route;
    std::array<int32_t, GGML_MAX_OP_PARAMS / sizeof(int32_t)> params;
    std::array<ggml_allspark_graph_binding, 4> bindings; // dst and up to three sources
};

// Only the executable node properties survive capture.
struct ggml_allspark_graph_request_node {
    ggml_allspark_graph_node key;
    int index;
};

// Shared by the LRU and the stream until its last launch completes.
struct ggml_allspark_graph_resources {
    ggml_allspark_pool & pool;
    std::vector<std::unique_ptr<ggml_allspark_inflight_op>> ops;
    std::vector<ggml_allspark_allocation *> blocks;
    rtGraph_t graph = nullptr;
    rtGraphExec_t exec = nullptr;
    rtEvent_t replay_event = nullptr;
    ggml_allspark_allocation * workspace = nullptr;
    bool pending = false;

    /**
     * @brief Associates the captured tasks with their owning stream pool.
     *
     * @param pool Pool that outlives all resources on this stream.
     */
    explicit ggml_allspark_graph_resources(ggml_allspark_pool & pool) : pool(pool) {}

    ggml_allspark_graph_resources(const ggml_allspark_graph_resources &) = delete;
    ggml_allspark_graph_resources & operator=(const ggml_allspark_graph_resources &) = delete;

    /**
     * @brief Keeps a pool address valid across stream returns and cache trims.
     *
     * @param block Borrowed temporary or workspace used by the graph.
     */
    void pin(ggml_allspark_allocation * block);

    /**
     * @brief Borrows the peak workspace and pins its address for replay.
     *
     * @param peak Largest nonzero workspace request, in bytes.
     * @param borrow Short borrow retained through the first launch.
     * @return True if the workspace was acquired.
     */
    bool allocate_workspace(size_t peak, ggml_allspark_pool_alloc & borrow);

    /**
     * @brief Destroys Runtime handles before dropping the pool bindings.
     *
     * @pre The owning device is selected and no launch is in flight.
     */
    ~ggml_allspark_graph_resources();
};

struct ggml_allspark_graph {
    std::vector<ggml_allspark_graph_node> nodes;
    std::vector<std::weak_ptr<void>> dependencies;
    std::shared_ptr<ggml_allspark_graph_resources> resources;

    /**
     * @brief Compares ordered executable nodes and all bound device addresses.
     *
     * @param request Current validated operations in execution order.
     * @return True when replay would issue the same tasks with the same bindings.
     */
    bool matches(const std::vector<ggml_allspark_graph_request_node> & request) const {
        if (nodes.size() != request.size()) {
            return false;
        }
        for (size_t i = 0; i < request.size(); ++i) {
            const auto & a = nodes[i];
            const auto & b = request[i].key;
            if (a.op != b.op || a.route != b.route || a.params != b.params) {
                return false;
            }
            for (size_t j = 0; j < a.bindings.size(); ++j) {
                const auto & x = a.bindings[j];
                const auto & y = b.bindings[j];
                if (x.type != y.type || x.data != y.data || x.ne != y.ne || x.nb != y.nb) {
                    return false;
                }
            }
        }
        return true;
    }
};

struct ggml_allspark_graph_cache {
    size_t capacity;
    int incompatible_node = -1;
    bool launch_failed = false;
    bool indices_valid = false; // Only for uninterrupted replay of the same pending graph.
    ggml_allspark_graph_resources * preparing = nullptr;
    std::list<ggml_allspark_graph> lru;
    std::vector<ggml_allspark_graph_request_node> scratch;

    size_t hits = 0;
    size_t captures = 0;
    size_t launches = 0;
    size_t bypasses = 0;
    size_t evictions = 0;

    // Injectable SDK calls for workspace and submission tests on a real stream.
    allspark::aclib::Status (*workspace_size)(const ggml_allspark_inflight_op &, int64_t &) =
        [](const auto & op, int64_t & bytes) { return op.workspace_size(bytes); };
    allspark::aclib::Status (*set_workspace)(const ggml_allspark_inflight_op &, void *) =
        [](const auto & op, void * data) { return op.set_workspace(data); };
    allspark::aclib::Status (*record)(const ggml_allspark_inflight_op &) =
        [](const auto & op) { return op.execute_async(); };
    decltype(&rtEventCreate) create_event = rtEventCreate;
    decltype(&rtEventRecord) record_event = rtEventRecord;
    decltype(&rtGraphInstantiate) instantiate = rtGraphInstantiate;
    decltype(&rtGraphLaunch) launch = rtGraphLaunch;

    /**
     * @brief Collects the key for a compatible task before cache lookup.
     *
     * @param dst Validated node with its original source order.
     * @param index Node position within this submission.
     * @param route Selected binary writeback implementation.
     */
    void inspect(const ggml_tensor * dst, int index, ggml_allspark_binary_route route);

    /**
     * @brief Drops the stream's graph references after a successful wait.
     *
     * @param ctx Backend whose stream has completed.
     */
    void complete(ggml_backend_allspark_context & ctx);
};
#else
struct ggml_allspark_graph_cache;
struct ggml_allspark_graph_resources;
#endif

/**
 * @brief Holds resources owned by a single AllSpark backend instance.
 *
 * The ACLIB context and temporary memory pool use the same device and stream.
 */
struct ggml_backend_allspark_context {
    int device;
    rtStream_t stream = nullptr;
    allspark::aclib::Context aclib;
    ggml_allspark_pool pool;
    std::vector<std::unique_ptr<ggml_allspark_inflight_op>> inflight;

    std::shared_ptr<ggml_allspark_graph_cache> graph_cache;
    std::vector<std::shared_ptr<ggml_allspark_graph_resources>> inflight_graphs;

    // Runtime callbacks also used to test transfer submission and stream waits.
    decltype(&rtMemcpyAsync) memcpy_async = rtMemcpyAsync;
    decltype(&rtStreamSynchronize) synchronize_stream = rtStreamSynchronize;
};

/**
 * @brief Checks whether submissions only collect descriptors for capture.
 *
 * @param ctx Backend owning the task list.
 * @return True while preparing a graph after all input checks.
 */
static inline bool ggml_allspark_preparing_graph(const ggml_backend_allspark_context & ctx) {
#ifdef GGML_ALLSPARK_USE_GRAPH
    return ctx.graph_cache && ctx.graph_cache->preparing;
#else
    GGML_UNUSED(ctx);
    return false;
#endif
}

/**
 * @brief Manages a temporary pool borrow through RAII.
 *
 * Returns the block on destruction unless release was deferred because work may
 * have been queued before a submission failure.
 */
struct ggml_allspark_pool_alloc {
    /**
     * @brief Creates a pool borrow wrapper without allocating device memory.
     *
     * @param ctx The backend context whose pool will be used.
     */
    explicit ggml_allspark_pool_alloc(ggml_backend_allspark_context & ctx) : ctx(ctx) {}

    /**
     * @brief Returns the borrowed block unless its release was deferred.
     */
    ~ggml_allspark_pool_alloc() {
        if (block && !deferred) {
            ctx.pool.release_on_stream(block, ctx.stream);
        }
    }

    /**
     * @brief Acquires one block from the backend temporary pool.
     *
     * @param size Minimum usable size in bytes.
     * @param alignment Required power-of-two address alignment.
     * @param use Purpose of the temporary storage.
     * @return True if a block was acquired, false otherwise.
     *
     * @pre The wrapper does not already hold a block.
     */
    bool alloc(size_t size, size_t alignment, ggml_allspark_pool_use use = GGML_ALLSPARK_POOL_TEMPORARY) {
        GGML_ASSERT(!block);
        block = ctx.pool.alloc(size, alignment, ctx, use);
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (block && use == GGML_ALLSPARK_POOL_TEMPORARY && ctx.graph_cache && ctx.graph_cache->preparing) {
            ctx.graph_cache->preparing->pin(block);
        }
#endif
        return block != nullptr;
    }

    /**
     * @brief Gets the stable pool record for a captured binding.
     *
     * @return The borrowed block, owned by the backend pool.
     */
    ggml_allspark_allocation * get() const { return block; }

    /**
     * @brief Retrieves the aligned address of the borrowed block.
     *
     * @return The aligned device address, or nullptr if no block was acquired.
     */
    void * data() const { return block ? block->data : nullptr; }

    /**
     * @brief Defers returning the block to the pool.
     *
     * A failed submission may have queued work. Keep the block until stream
     * synchronization.
     */
    void defer_release() {
#ifdef GGML_ALLSPARK_USE_GRAPH
        // Preparation only builds descriptors. No work has reached the stream.
        if (ctx.graph_cache && ctx.graph_cache->preparing) {
            return;
        }
#endif
        deferred = true;
    }
    /**
     * @brief Allows the destructor to return the block again.
     *
     * Call this once all uses have been queued in stream order.
     */
    void allow_release() { deferred = false; }

    ggml_allspark_pool_alloc(const ggml_allspark_pool_alloc &) = delete;
    ggml_allspark_pool_alloc(ggml_allspark_pool_alloc &&) = delete;
    ggml_allspark_pool_alloc & operator=(const ggml_allspark_pool_alloc &) = delete;
    ggml_allspark_pool_alloc & operator=(ggml_allspark_pool_alloc &&) = delete;

private:
    ggml_backend_allspark_context & ctx;
    ggml_allspark_allocation * block = nullptr;
    bool deferred = false;
};

/**
 * @brief Validates the owning device buffer and complete tensor storage span.
 *
 * @param tensor The tensor to validate.
 * @param device The expected AllSpark device index.
 * @param nbytes The previously validated complete tensor span in bytes.
 * @return True if the storage is valid for the device, false otherwise.
 */
bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device, size_t nbytes);

/**
 * @brief Waits for the backend stream to complete.
 *
 * In-flight operators are destroyed on success. Existing pool borrows are
 * unchanged.
 *
 * @param ctx The backend context.
 * @return True if completion was confirmed, false otherwise.
 */
bool ggml_allspark_wait(ggml_backend_allspark_context & ctx);

/**
 * @brief Completes queued work, returns all pool blocks and trims the cache.
 *
 * Aborts if stream completion cannot be confirmed.
 *
 * @param ctx The backend context.
 *
 * @pre No local borrowers remain.
 */
void ggml_allspark_synchronize(ggml_backend_allspark_context & ctx);
