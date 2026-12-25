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
    bool used = false;    // outstanding borrow, not device execution status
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
     * @return The borrowed block, or nullptr on a reported allocation failure.
     */
    ggml_allspark_allocation * alloc(size_t size, size_t alignment, ggml_backend_allspark_context & ctx);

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
     * Outstanding borrows are preserved even if they exceed the requested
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
                 std::unique_ptr<allspark::aclib::GeluQuickOp>, std::unique_ptr<allspark::aclib::GeluQuickOp_>,
                 std::unique_ptr<allspark::aclib::AddIdOp>, std::unique_ptr<allspark::aclib::Im2colOp>,
                 std::unique_ptr<allspark::aclib::Dsv4HcPreGatedOp>, std::unique_ptr<allspark::aclib::Dsv4HcPostOp>,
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
                 std::unique_ptr<allspark::aclib::SoftMaxInplaceOp>,
                 std::unique_ptr<allspark::aclib::SoftMaxExtOp>, std::unique_ptr<allspark::aclib::SoftMaxExtInplaceOp>,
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
                 std::unique_ptr<allspark::aclib::RegluOp>, std::unique_ptr<allspark::aclib::GegluOp>,
                 std::unique_ptr<allspark::aclib::GegluErfOp>, std::unique_ptr<allspark::aclib::GegluQuickOp>,
                 std::unique_ptr<allspark::aclib::FusedRecurrentGatedDeltaRuleOp>,
                 std::unique_ptr<allspark::aclib::MulOp_>, std::unique_ptr<allspark::aclib::FmaOp_>,
                 std::unique_ptr<allspark::aclib::XieluOp>> op;
};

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
    void * iq4_nl_table = nullptr; // Device-resident pairs of decoded low and high nibbles.
    std::vector<std::unique_ptr<ggml_allspark_inflight_op>> inflight;

    // Runtime callbacks also used to test transfer submission and stream waits.
    decltype(&rtMemcpyAsync) memcpy_async = rtMemcpyAsync;
    decltype(&rtStreamSynchronize) synchronize_stream = rtStreamSynchronize;
};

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
     * @return True if a block was acquired, false otherwise.
     *
     * @pre The wrapper does not already hold a block.
     */
    bool alloc(size_t size, size_t alignment) {
        GGML_ASSERT(!block);
        block = ctx.pool.alloc(size, alignment, ctx);
        return block != nullptr;
    }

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
    void defer_release() { deferred = true; }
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
