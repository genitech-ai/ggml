#include "ggml-allspark.h"
#include "common.h"
#include "allspark_ops.h"
#include "op_tensor.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

/**
 * @brief Checks a runtime status and reports an error on failure.
 *
 * Logs the failing runtime function, device and error code.
 *
 * @param status The runtime result code.
 * @param function The runtime function name.
 * @param device The associated device index, or -1 if not applicable.
 * @return True on success, false otherwise.
 */
bool ggml_allspark_check(rtError_t status, const char * function, int device) {
    if (status != rtSuccess) {
        GGML_LOG_ERROR("AllSpark: %s failed on device %d: error %d\n", function, device, (int) status);
        return false;
    }
    return true;
}

// backend

/**
 * @brief Retrieves the name of the backend's registered device.
 *
 * @param backend The AllSpark backend instance.
 * @return The device name owned by the registry.
 */
static const char * ggml_backend_allspark_get_name(ggml_backend_t backend) {
    return ggml_backend_dev_name(backend->device);
}

/**
 * @brief Waits for the backend stream to complete.
 *
 * Selects the owning device before synchronization and destroys in-flight ACLIB
 * objects only after completion is confirmed. Outstanding pool borrows are
 * unchanged, which permits allocation retries to preserve current borrows.
 *
 * @param ctx The backend context.
 * @return True if completion was confirmed, false otherwise.
 */
bool ggml_allspark_wait(ggml_backend_allspark_context & ctx) {
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device) ||
        !ggml_allspark_check(ctx.synchronize_stream(ctx.stream), "rtStreamSynchronize", ctx.device)) {
        return false;
    }
    ctx.inflight.clear();
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache) {
        ctx.graph_cache->complete(ctx);
    }
#endif
    return true;
}

/**
 * @brief Synchronizes the backend and reclaims resources used on its stream.
 *
 * Waits for queued work, clears in-flight operators, returns all pool blocks
 * and trims the cache to its configured limit. Aborts if completion cannot be
 * confirmed.
 *
 * @param ctx The backend context.
 *
 * @pre No local borrowers remain.
 */
void ggml_allspark_synchronize(ggml_backend_allspark_context & ctx) {
    if (!ggml_allspark_wait(ctx)) {
        GGML_ABORT("AllSpark: cannot confirm completion on device %d, stream %p", ctx.device, ctx.stream);
    }
    ctx.pool.release_completed();
    ctx.pool.trim(ctx.pool.cache_limit);
}

/**
 * @brief Synchronizes work submitted to the AllSpark backend.
 *
 * @param backend The backend instance whose stream and temporary pool are
 * synchronized.
 */
static void ggml_backend_allspark_synchronize(ggml_backend_t backend) {
    ggml_allspark_synchronize(*(ggml_backend_allspark_context *) backend->context);
}

/**
 * @brief Releases an AllSpark backend instance.
 *
 * Waits for queued work, reports pool statistics, frees device allocations and
 * destroys the owned stream before deleting the context and backend.
 *
 * @param backend The backend instance to destroy.
 */
static void ggml_backend_allspark_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_allspark_context *) backend->context;
    ggml_backend_allspark_synchronize(backend);
    const auto & stats = ctx->pool.stats;
    GGML_LOG_DEBUG("AllSpark: pool[%d] stream %p: hits=%zu allocations=%zu reserved=%zu peak=%zu trimmed=%zu oom_retries=%zu oom_retry_successes=%zu\n",
                   ctx->device, ctx->stream, stats.reuse_hits, stats.new_allocations, stats.reserved_bytes,
                   stats.peak_reserved_bytes, stats.trimmed_bytes, stats.oom_retries, stats.oom_retry_successes);
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx->graph_cache) {
        const auto & cache = *ctx->graph_cache;
        GGML_LOG_DEBUG("AllSpark: graph[%d] hits=%zu captures=%zu launches=%zu bypasses=%zu evictions=%zu graph_bytes=%zu peak_graph_bytes=%zu\n",
                       ctx->device, cache.hits, cache.captures, cache.launches, cache.bypasses, cache.evictions,
                       stats.graph_bytes, stats.peak_graph_bytes);
        ctx->graph_cache->lru.clear();
        ctx->graph_cache.reset();
    }
#endif
    ctx->pool.clear();
    if (!ggml_allspark_check(rtStreamDestroy(ctx->stream), "rtStreamDestroy", ctx->device)) {
        GGML_ABORT("AllSpark: cannot destroy stream %p on device %d", ctx->stream, ctx->device);
    }
    delete ctx;
    delete backend;
}

/**
 * @brief Dispatches a ggml computation node to its AllSpark operator.
 *
 * The operator wrapper validates its operands and prepares the ACLIB layouts
 * before dispatching work to the backend stream.
 *
 * @param ctx The backend context owning the execution stream.
 * @param dst The destination tensor of the operation.
 * @return True on successful submission, false otherwise.
 */
static bool ggml_allspark_compute_forward(ggml_backend_allspark_context & ctx, ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ACC:
            return ggml_allspark_acc(ctx, dst);
        case GGML_OP_OUT_PROD:
            return ggml_allspark_out_prod(ctx, dst);
        case GGML_OP_COS:
            return ggml_allspark_cos(ctx, dst);
        case GGML_OP_ROLL:
            return ggml_allspark_roll(ctx, dst);
        case GGML_OP_ROPE:
            return ggml_allspark_rope(ctx, dst);
        case GGML_OP_CUMSUM:
            return ggml_allspark_cumsum(ctx, dst);
        case GGML_OP_SOFT_MAX:
            return ggml_allspark_soft_max(ctx, dst);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_SWIGLU:
                    return ggml_allspark_swiglu(ctx, dst);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return ggml_allspark_swiglu_oai(ctx, dst);
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_allspark_swiglu_clamp(ctx, dst);
                default:
                    return false;
            }
        case GGML_OP_MEAN:
            return ggml_allspark_mean(ctx, dst);
        case GGML_OP_GET_ROWS:
            return ggml_allspark_get_rows(ctx, dst);
        case GGML_OP_SET_ROWS:
            return ggml_allspark_set_rows(ctx, dst);
        case GGML_OP_ARANGE:
            return ggml_allspark_arange(ctx, dst);
        case GGML_OP_FILL:
            return ggml_allspark_fill(ctx, dst);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_allspark_lightning_indexer(ctx, dst);
        case GGML_OP_SSM_CONV:
            return ggml_allspark_ssm_conv(ctx, dst);
        case GGML_OP_SET:
            return ggml_allspark_set(ctx, dst);
        case GGML_OP_CONCAT:
            return ggml_allspark_concat(ctx, dst);
        case GGML_OP_CONT:
            return ggml_allspark_cont(ctx, dst);
        case GGML_OP_DIAG:
            return ggml_allspark_diag(ctx, dst);
        case GGML_OP_SOLVE_TRI:
            return ggml_allspark_solve_tri(ctx, dst);
        case GGML_OP_MUL_MAT:
            return ggml_allspark_mul_mat(ctx, dst);
        case GGML_OP_CPY:
            return ggml_allspark_cpy(ctx, dst);
        case GGML_OP_ADD:
            return ggml_allspark_binary_op<ggml_allspark_add>(ctx, dst);
        case GGML_OP_MUL:
            return ggml_allspark_binary_op<ggml_allspark_mul>(ctx, dst);
        case GGML_OP_SUB:
            return ggml_allspark_binary_op<ggml_allspark_sub>(ctx, dst);
        case GGML_OP_DIV:
            return ggml_allspark_binary_op<ggml_allspark_div>(ctx, dst);
        case GGML_OP_SCALE:
            return ggml_allspark_scale(ctx, dst);
        case GGML_OP_LOG:
            return ggml_allspark_log(ctx, dst);
        case GGML_OP_REPEAT:
            return ggml_allspark_repeat(ctx, dst);
        case GGML_OP_SUM:
            return ggml_allspark_sum(ctx, dst);
        case GGML_OP_PAD:
            return ggml_allspark_pad(ctx, dst);
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_allspark_pad_reflect_1d(ctx, dst);
        case GGML_OP_ARGMAX:
            return ggml_allspark_argmax(ctx, dst);
        case GGML_OP_TOP_K:
            return ggml_allspark_top_k(ctx, dst);
        case GGML_OP_ARGSORT:
            return ggml_allspark_argsort(ctx, dst);
        case GGML_OP_POOL_1D:
            return ggml_allspark_pool_1d(ctx, dst);
        case GGML_OP_POOL_2D:
            return ggml_allspark_pool_2d(ctx, dst);
        case GGML_OP_UPSCALE:
            return ggml_allspark_upscale(ctx, dst);
        case GGML_OP_SUM_ROWS:
            return ggml_allspark_sum_rows(ctx, dst);
        case GGML_OP_DUP:
            return ggml_allspark_dup(ctx, dst);
        case GGML_OP_SQRT:
            return ggml_allspark_sqrt(ctx, dst);
        case GGML_OP_SQR:
            return ggml_allspark_sqr(ctx, dst);
        case GGML_OP_SIN:
            return ggml_allspark_sin(ctx, dst);
        case GGML_OP_LEAKY_RELU:
            return ggml_allspark_leaky_relu(ctx, dst);
        case GGML_OP_NORM:
            return ggml_allspark_norm(ctx, dst);
        case GGML_OP_RMS_NORM:
            return ggml_allspark_rms_norm(ctx, dst);
        case GGML_OP_L2_NORM:
            return ggml_allspark_l2_norm(ctx, dst);
        case GGML_OP_TRI:
            return ggml_allspark_tri(ctx, dst);
        case GGML_OP_GROUP_NORM:
            return ggml_allspark_group_norm(ctx, dst);
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_STEP:
                    return ggml_allspark_step(ctx, dst);
                case GGML_UNARY_OP_ABS:
                    return ggml_allspark_abs(ctx, dst);
                case GGML_UNARY_OP_NEG:
                    return ggml_allspark_neg(ctx, dst);
                case GGML_UNARY_OP_SGN:
                    return ggml_allspark_sgn(ctx, dst);
                case GGML_UNARY_OP_SIGMOID:
                    return ggml_allspark_sigmoid(ctx, dst);
                case GGML_UNARY_OP_SILU:
                    return ggml_allspark_silu(ctx, dst);
                case GGML_UNARY_OP_SOFTPLUS:
                    return ggml_allspark_softplus(ctx, dst);
                case GGML_UNARY_OP_GELU:
                    return ggml_allspark_gelu(ctx, dst);
                case GGML_UNARY_OP_TANH:
                    return ggml_allspark_tanh(ctx, dst);
                case GGML_UNARY_OP_ELU:
                    return ggml_allspark_elu(ctx, dst);
                case GGML_UNARY_OP_HARDSWISH:
                    return ggml_allspark_hardswish(ctx, dst);
                case GGML_UNARY_OP_GELU_ERF:
                    return ggml_allspark_gelu_erf(ctx, dst);
                case GGML_UNARY_OP_FLOOR:
                    return ggml_allspark_floor(ctx, dst);
                case GGML_UNARY_OP_ROUND:
                    return ggml_allspark_round(ctx, dst);
                case GGML_UNARY_OP_EXP:
                    return ggml_allspark_exp(ctx, dst);
                case GGML_UNARY_OP_RELU:
                    return ggml_allspark_relu(ctx, dst);
                case GGML_UNARY_OP_HARDSIGMOID:
                    return ggml_allspark_hardsigmoid(ctx, dst);
                case GGML_UNARY_OP_CEIL:
                    return ggml_allspark_ceil(ctx, dst);
                case GGML_UNARY_OP_TRUNC:
                    return ggml_allspark_trunc(ctx, dst);
                case GGML_UNARY_OP_EXPM1:
                    return ggml_allspark_expm1(ctx, dst);
                default:
                    GGML_LOG_ERROR("AllSpark: unsupported unary operation %s\n", ggml_op_desc(dst));
                    return false;
            }
        case GGML_OP_CLAMP:
            return ggml_allspark_clamp(ctx, dst);
        default:
            GGML_LOG_ERROR("AllSpark: unsupported operation %s\n", ggml_op_name(dst->op));
            return false;
    }
}

/**
 * @brief Holds the owned runtime allocation and size of an AllSpark buffer.
 */
struct ggml_backend_allspark_buffer_context {
    int device;
    void * data = nullptr;
    size_t size = 0;
#ifdef GGML_ALLSPARK_USE_GRAPH
    std::shared_ptr<void> token = std::make_shared<char>();
#endif
};

#ifdef GGML_ALLSPARK_USE_GRAPH
/**
 * @brief Identifies the root buffer independently of its device address.
 *
 * @param tensor Tensor already checked by ggml_allspark_tensor_storage.
 * @return A non-owning reference to this allocation's unique token.
 */
static std::weak_ptr<void> ggml_allspark_buffer_token(const ggml_tensor * tensor) {
    return static_cast<ggml_backend_allspark_buffer_context *>(tensor->buffer->context)->token;
}

/**
 * @brief Pins a distinct address once even when multiple batches reuse it.
 *
 * @param block Borrowed temporary or workspace used by the graph.
 */
void ggml_allspark_graph_resources::pin(ggml_allspark_allocation * block) {
    if (std::find(blocks.begin(), blocks.end(), block) != blocks.end()) {
        return;
    }
    blocks.push_back(block);
    if (block->graph_refs++ == 0) {
        block->graph_temporary = block != workspace;
        auto & stats = pool.stats;
        stats.graph_bytes += block->raw_bytes;
        stats.peak_graph_bytes = std::max(stats.peak_graph_bytes, stats.graph_bytes);
    }
}

/**
 * @brief Pins one pool block for all serial tasks until the graph is released.
 *
 * @param peak Largest nonzero workspace request, in bytes.
 * @param borrow Temporary exclusive use during binding and submission.
 * @return True if the workspace was acquired.
 */
bool ggml_allspark_graph_resources::allocate_workspace(size_t peak, ggml_allspark_pool_alloc & borrow) {
    GGML_ASSERT(!borrow.get() && !workspace);
    if (!borrow.alloc(peak, GGML_ALLSPARK_WORKSPACE_ALIGNMENT, GGML_ALLSPARK_POOL_GRAPH)) {
        return false;
    }
    workspace = borrow.get();
    pin(workspace);
    return true;
}

/**
 * @brief Releases Runtime handles before the operators and their workspace.
 *
 * @pre No launch is pending on the backend stream.
 */
ggml_allspark_graph_resources::~ggml_allspark_graph_resources() {
    const int device = pool.device;
    GGML_ASSERT(!pending);
    if ((replay_event && !ggml_allspark_check(rtEventDestroy(replay_event), "rtEventDestroy", device)) ||
        (exec && !ggml_allspark_check(rtGraphExecDestroy(exec), "rtGraphExecDestroy", device)) ||
        (graph && !ggml_allspark_check(rtGraphDestroy(graph), "rtGraphDestroy", device))) {
        GGML_ABORT("AllSpark: cannot destroy graph on device %d", device);
    }
    ops.clear();
    for (auto * block : blocks) {
        GGML_ASSERT(block->graph_refs > 0 && pool.stats.graph_bytes >= block->raw_bytes);
        if (--block->graph_refs == 0) {
            pool.stats.graph_bytes -= block->raw_bytes;
            block->graph_temporary = false;
        }
    }
}

/**
 * @brief Removes entries referencing released buffers from lookup.
 *
 * @param cache Cache belonging to the current stream.
 */
static void ggml_allspark_graph_prune(ggml_allspark_graph_cache & cache) {
    cache.lru.remove_if([](const auto & entry) {
        return std::any_of(entry.dependencies.begin(), entry.dependencies.end(),
            [](const auto & dependency) { return dependency.expired(); });
    });
}

/**
 * @brief Releases evicted resources and resets the per-executable marker.
 *
 * @param ctx Backend with a successfully synchronized stream.
 */
void ggml_allspark_graph_cache::complete(ggml_backend_allspark_context & ctx) {
    launch_failed = false;
    indices_valid = false;
    for (auto & resources : ctx.inflight_graphs) {
        resources->pending = false;
    }
    ctx.inflight_graphs.clear();
    ggml_allspark_graph_prune(*this);
}

/**
 * @brief Checks whether a validated node can be recorded on the backend stream.
 *
 * Only compare the output with this node's live inputs. Other nodes may
 * reuse either address once the previous value is no longer needed.
 *
 * @param dst Computation node with validated device storage.
 * @param route Writeback path selected for ADD or MUL.
 * @return True if the selected implementation supports capture.
 */
static bool ggml_allspark_graph_compatible(const ggml_tensor * dst, ggml_allspark_binary_route route) {
    const int sources = dst->op == GGML_OP_SET_ROWS ? 3 : 2;
    if (std::any_of(dst->src + sources, dst->src + GGML_MAX_SRC, [](const auto * src) { return src != nullptr; })) {
        return false;
    }
    switch (dst->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
            return route != GGML_ALLSPARK_BINARY_STAGED && ggml_allspark_dense_f32_binary(dst);
        case GGML_OP_GLU:
            if (!ggml_allspark_supports_glu(dst, true)) {
                return false;
            }
            break;
        case GGML_OP_UNARY:
        case GGML_OP_SUB:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_MEAN:
        case GGML_OP_SUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_L2_NORM:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_CONT:
        case GGML_OP_FILL:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_REPEAT:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_SSM_CONV:
        case GGML_OP_CUMSUM:
        case GGML_OP_CONCAT:
        case GGML_OP_GET_ROWS:
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_OUT_PROD:
            // Empty contractions produce zeros without reading either operand.
            if (dst->src[0]->ne[dst->op == GGML_OP_MUL_MAT ? 0 : 1] == 0) {
                return !dst->view_src && ggml_is_contiguous(dst);
            }
            break;
        case GGML_OP_CPY:
            // Preflight validated src1 as the target. The copy plan snapshots overlapping reads.
            return true;
        case GGML_OP_SET_ROWS:
            if (dst->data != dst->src[2]->data || !ggml_are_same_layout(dst, dst->src[2])) {
                return false;
            }
            break;
        case GGML_OP_UPSCALE:
            // Antialiasing requires incompatible GSM sizes during instantiation.
            if (ggml_get_op_params_i32(dst, 0) & GGML_SCALE_FLAG_ANTIALIAS) {
                return false;
            }
            break;
        case GGML_OP_ROLL: {
            // Keep identity and contiguous single-axis rolls on the direct path.
            int axes = 0;
            for (int i = 0; i < GGML_MAX_DIMS; ++i) {
                axes += ggml_get_op_params_i32(dst, i) % dst->ne[i] != 0;
            }
            if (!axes || (axes == 1 && ggml_is_contiguous(dst->src[0]))) {
                return false;
            }
            break;
        }
        default:
            return false;
    }
    if (dst->op != GGML_OP_SET_ROWS && (dst->view_src || !ggml_is_contiguous(dst))) {
        return false;
    }
    const size_t bytes = ggml_nbytes(dst);
    for (const auto * src : { dst->src[0], dst->src[1] }) {
        if (src && (ggml_is_empty(src) || ggml_allspark_ranges_overlap(dst->data, bytes, src->data, ggml_nbytes(src)))) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Records the first unsupported implementation or appends its key.
 *
 * @param dst Node with validated storage.
 * @param index Original graph index for preparation.
 * @param route Selected writeback path for binary operators.
 */
void ggml_allspark_graph_cache::inspect(const ggml_tensor * dst, int index, ggml_allspark_binary_route route) {
    if (incompatible_node >= 0) {
        return;
    }
    if (dst->op == GGML_OP_CPY && dst->src[0]->data == dst->data && ggml_are_same_layout(dst->src[0], dst)) {
        return;
    }
    if (!ggml_allspark_graph_compatible(dst, route)) {
        incompatible_node = index;
        return;
    }

    auto & request = scratch.emplace_back();
    request.index = index;
    auto & node = request.key;
    node.op = dst->op;
    node.route = route;
    std::copy_n(dst->op_params, node.params.size(), node.params.begin());
    for (size_t j = 0; j < node.bindings.size(); ++j) {
        const auto * t = j == 0 ? dst : dst->src[j - 1];
        if (!t) {
            continue;
        }
        auto & binding = node.bindings[j];
        binding.type = t->type;
        binding.data = t->data;
        std::copy_n(t->ne, GGML_MAX_DIMS, binding.ne.begin());
        std::copy_n(t->nb, GGML_MAX_DIMS, binding.nb.begin());
    }
}

/**
 * @brief Prepares operators before entering capture on the backend stream.
 *
 * @param ctx Owning backend and stream.
 * @param graph Current validated nodes used to construct ACLIB descriptors.
 * @param entry Unpublished graph with stable task descriptors.
 * @param borrow Shared workspace returned after successful submission.
 * @return Preparation status before capture begins.
 */
static ggml_status ggml_allspark_graph_prepare(ggml_backend_allspark_context & ctx,
        ggml_cgraph * graph, ggml_allspark_graph & entry, ggml_allspark_pool_alloc & borrow) {
    auto & cache = *ctx.graph_cache;
    const auto & nodes = cache.scratch;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    std::vector<size_t> sizes;
    sizes.reserve(nodes.size());
    entry.nodes.reserve(nodes.size());
    auto & resources = *entry.resources;
    resources.ops.reserve(nodes.size());
    size_t peak = 0;
    for (const auto & node : nodes) {
        auto * dst = graph->nodes[node.index];
        for (const auto * t : { dst, dst->src[0], dst->src[1], dst->src[2] }) {
            if (t && buffers.insert(t->buffer).second) {
                entry.dependencies.push_back(ggml_allspark_buffer_token(t));
            }
        }
        entry.nodes.push_back(node.key);
        // Row-wise operators may append several tasks for a single node.
        const size_t start = resources.ops.size();
        cache.preparing = &resources;
        struct reset_preparation {
            ggml_allspark_graph_cache & cache;
            ~reset_preparation() { cache.preparing = nullptr; }
        } reset{cache};
        if (!ggml_allspark_compute_forward(ctx, dst) || resources.ops.size() == start) {
            return GGML_STATUS_FAILED;
        }
    }

    for (const auto & task : resources.ops) {
        int64_t bytes = 0;
        const auto status = cache.workspace_size(*task, bytes);
        if (status != allspark::aclib::Status::kLibSuccess || bytes < 0 || (uint64_t) bytes > SIZE_MAX) {
            GGML_LOG_ERROR("AllSpark: invalid graph workspace at task %zu, status %d\n", sizes.size(), (int) status);
            return GGML_STATUS_FAILED;
        }
        sizes.push_back((size_t) bytes);
        peak = std::max(peak, sizes.back());
    }

    if (!peak) {
        return GGML_STATUS_SUCCESS;
    }
    // Every task finishes using scratch before the next task on this stream.
    if (!resources.allocate_workspace(peak, borrow)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) {
            continue;
        }
        const auto status = cache.set_workspace(*resources.ops[i], borrow.data());
        if (status != allspark::aclib::Status::kLibSuccess) {
            GGML_LOG_ERROR("AllSpark: graph SetWorkspace failed at task %zu, status %d\n",
                           i, (int) status);
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

/**
 * @brief Records prepared operators and instantiates one executable.
 *
 * @param ctx Backend owning the active stream.
 * @param entry Candidate with stable descriptors and workspace.
 * @return True only after a successful end and instantiation.
 */
static bool ggml_allspark_graph_capture(ggml_backend_allspark_context & ctx, ggml_allspark_graph_resources & entry) {
    if (!ggml_allspark_check(rtStreamBeginCapture(ctx.stream), "rtStreamBeginCapture", ctx.device)) {
        GGML_ABORT("AllSpark: unknown capture state on device %d", ctx.device);
    }
    bool recorded = true;
    try {
        for (size_t i = 0; i < entry.ops.size(); ++i) {
            const auto & task = *entry.ops[i];
            if (!task.upload_indices(ctx)) {
                recorded = false;
                break;
            }
            const auto status = ctx.graph_cache->record(task);
            if (status != allspark::aclib::Status::kLibSuccess) {
                GGML_LOG_ERROR("AllSpark: capture failed at task %zu, status %d\n",
                               i, (int) status);
                recorded = false;
                break;
            }
        }
    } catch (...) {
        GGML_LOG_ERROR("AllSpark: exception recording graph on device %d\n", ctx.device);
        recorded = false;
    }
    if (!ggml_allspark_check(rtStreamEndCapture(ctx.stream, &entry.graph), "rtStreamEndCapture", ctx.device)) {
        GGML_ABORT("AllSpark: cannot confirm end of capture on device %d", ctx.device);
    }
    return recorded && entry.graph &&
        ggml_allspark_check(ctx.graph_cache->instantiate(&entry.exec, entry.graph), "rtGraphInstantiate", ctx.device) &&
        entry.exec;
}

/**
 * @brief Enqueues one executable and retains it until stream completion.
 *
 * On GX815P a same-stream event separates pending launches of the same
 * executable without a host wait. A failed submission may have queued work.
 *
 * @param ctx Owner of the stream and its in-flight references.
 * @param entry Detached candidate or cache hit, published only on success.
 * @param borrow First-launch workspace, empty for a cache hit.
 * @return True on successful asynchronous submission.
 */
static bool ggml_allspark_graph_launch(ggml_backend_allspark_context & ctx, ggml_allspark_graph & entry,
        ggml_allspark_pool_alloc & borrow) {
    auto & cache = *ctx.graph_cache;
    auto & resources = *entry.resources;
    const bool replay = resources.pending;
    if (!replay) {
        ctx.inflight_graphs.push_back(entry.resources);
        resources.pending = true;
    }
    cache.launch_failed = true;
    if (replay) {
        if (!resources.replay_event &&
            !ggml_allspark_check(cache.create_event(&resources.replay_event), "rtEventCreate", ctx.device)) {
            return false;
        }
        if (!ggml_allspark_check(cache.record_event(resources.replay_event, ctx.stream), "rtEventRecord", ctx.device)) {
            return false;
        }
    }
    borrow.defer_release();
    if (!ggml_allspark_check(cache.launch(resources.exec, ctx.stream), "rtGraphLaunch", ctx.device)) {
        return false;
    }
    borrow.allow_release();
    cache.launch_failed = false;
    ++cache.launches;
    return true;
}

/**
 * @brief Replays a matching graph or captures the current submission once.
 *
 * @param ctx Backend with a private cache on its selected device and stream.
 * @param graph Validated graph, borrowed only until this function returns.
 * @return No value permits eager dispatch. A failed launch is never retried.
 */
static std::optional<ggml_status> ggml_allspark_try_graph(ggml_backend_allspark_context & ctx, ggml_cgraph * graph) {
    auto & cache = *ctx.graph_cache;
    GGML_ASSERT(ctx.stream == ctx.aclib.stream && ctx.stream == ctx.pool.stream && ctx.device == ctx.pool.device);
    const bool uninterrupted = cache.indices_valid;
    cache.indices_valid = false;
    if (cache.incompatible_node >= 0) {
        return std::nullopt;
    }
    if (cache.scratch.empty()) {
        return GGML_STATUS_SUCCESS;
    }
    try {
        ggml_allspark_graph_prune(cache);
        // A pending launch owns its inputs until synchronization. Reuse the
        // index checks only across consecutive launches with no intervening writes.
        const bool repeat = uninterrupted && !cache.lru.empty() && cache.lru.front().resources->pending &&
            cache.lru.front().matches(cache.scratch);
        if (!repeat) {
            for (const auto & request : cache.scratch) {
                if (request.key.op != GGML_OP_GET_ROWS && request.key.op != GGML_OP_SET_ROWS) {
                    continue;
                }
                const auto * node = graph->nodes[request.index];
                const auto * ids = node->src[1];
                // Computed or recycled indices require validation at the node itself.
                for (const auto & writer : cache.scratch) {
                    const auto * out = graph->nodes[writer.index];
                    if (ggml_allspark_ranges_overlap(ids->data, ggml_nbytes(ids), out->data, ggml_nbytes(out))) {
                        return std::nullopt;
                    }
                }
                bool ordered;
                if (!ggml_allspark_validate_rows(ctx, node, &ordered)) {
                    return GGML_STATUS_FAILED;
                }
                if (ordered) {
                    return std::nullopt;
                }
            }
        }
        auto it = repeat ? cache.lru.begin() : std::find_if(cache.lru.begin(), cache.lru.end(), [&](const auto & entry) {
            return entry.matches(cache.scratch);
        });
        ggml_allspark_pool_alloc borrow(ctx);
        std::list<ggml_allspark_graph> candidate;
        if (it != cache.lru.end()) {
            const auto & blocks = it->resources->blocks;
            GGML_ASSERT(&it->resources->pool == &ctx.pool);
            if (std::any_of(blocks.begin(), blocks.end(), [](const auto * block) { return block->used; })) {
                return std::nullopt;
            }
            candidate.splice(candidate.begin(), cache.lru, it);
            ++cache.hits;
        } else {
            // Count each live executable once, including evicted launches.
            const size_t remaining = 2 * cache.capacity - ctx.inflight_graphs.size();
            if (!remaining) {
                return std::nullopt;
            }
            if (cache.lru.size() >= remaining) {
                const auto idle = [](const auto & item) { return !item.resources->pending; };
                if ((size_t) std::count_if(cache.lru.begin(), cache.lru.end(), idle) >= remaining) {
                    cache.lru.erase(std::next(std::find_if(cache.lru.rbegin(), cache.lru.rend(), idle)).base());
                    ++cache.evictions;
                }
            }
            auto & entry = candidate.emplace_back();
            entry.resources = std::make_shared<ggml_allspark_graph_resources>(ctx.pool);
            auto status = ggml_allspark_graph_prepare(ctx, graph, entry, borrow);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            if (!ggml_allspark_graph_capture(ctx, *entry.resources)) {
                return GGML_STATUS_FAILED;
            }
            ++cache.captures;
        }

        if (!ggml_allspark_graph_launch(ctx, candidate.front(), borrow)) {
            return GGML_STATUS_FAILED;
        }
        cache.indices_valid = true;
        cache.lru.splice(cache.lru.begin(), candidate);
        if (cache.lru.size() > cache.capacity) {
            cache.lru.pop_back();
            ++cache.evictions;
        }
        return GGML_STATUS_SUCCESS;
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: graph execution failed on device %d: %s\n", ctx.device, e.what());
    } catch (...) {
        GGML_LOG_ERROR("AllSpark: graph execution failed on device %d\n", ctx.device);
    }
    return GGML_STATUS_FAILED;
}
#endif

/**
 * @brief Validates each executable node before the first device write.
 *
 * An eager-only node stops key collection, but the rest of the submission
 * still needs valid bindings. Metadata nodes have no device work.
 *
 * @param backend Backend selected by the scheduler or direct caller.
 * @param graph Graph or scheduler view with allocated tensors.
 * @return True if every operation has a valid execution path.
 */
static bool ggml_allspark_preflight(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
#ifdef GGML_ALLSPARK_USE_GRAPH
    auto * cache = ctx.graph_cache.get();
    if (cache) {
        if (cache->launch_failed) {
            return false;
        }
        cache->scratch.clear();
        cache->incompatible_node = -1;
    }
#endif
    const auto valid = [&](const ggml_tensor * tensor) {
        size_t bytes;
        return ggml_allspark_nbytes(tensor, bytes) && ggml_allspark_tensor_storage(tensor, ctx.device, bytes) &&
            (ggml_blck_size(tensor->type) != 1 || (uintptr_t) tensor->data % ggml_type_size(tensor->type) == 0);
    };
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (!ggml_allspark_should_compute(node)) {
            continue;
        }
        ggml_allspark_binary_route route = GGML_ALLSPARK_BINARY_DIRECT;
        const bool binary = node->op == GGML_OP_ADD || node->op == GGML_OP_MUL;
        if (binary) {
            if (!ggml_allspark_validate_binary_binding(node, ctx.device, route)) {
                return false;
            }
        } else {
            if (!valid(node)) {
                return false;
            }
            for (const auto * src : node->src) {
                if (src && !valid(src)) {
                    return false;
                }
            }
        }
        if ((!binary || !ggml_allspark_dense_f32_binary(node)) && !ggml_backend_dev_supports_op(backend->device, node)) {
            GGML_LOG_ERROR("AllSpark: unsupported operation %s at node %d on device %d\n",
                           ggml_op_name(node->op), i, ctx.device);
            return false;
        }
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (cache) {
            cache->inspect(node, i, route);
        }
#endif
    }
    return true;
}

/**
 * @brief Submits a ggml computation graph to the AllSpark backend stream.
 *
 * Tries replay or capture for eligible graphs. The eager path skips
 * non-computing nodes and submits the rest in graph order.
 *
 * @param backend The backend instance owning the execution stream.
 * @param graph The computation graph to submit.
 * @return Submission status. Completion still requires synchronization.
 */
static enum ggml_status ggml_backend_allspark_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device)) {
        GGML_ABORT("AllSpark: cannot select device %d for stream %p", ctx.device, ctx.stream);
    }
    ++ctx.pool.graph_id;
    try {
        if (!ggml_allspark_preflight(backend, graph)) {
            return GGML_STATUS_FAILED;
        }
    } catch (const std::bad_alloc &) {
        return GGML_STATUS_ALLOC_FAILED;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: graph preflight failed on device %d: %s\n", ctx.device, e.what());
        return GGML_STATUS_FAILED;
    }
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache) {
        if (auto status = ggml_allspark_try_graph(ctx, graph)) {
            return *status;
        }
        ++ctx.graph_cache->bypasses;
    }
#endif
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];
        if (!ggml_allspark_should_compute(node)) {
            continue;
        }
        try {
            const bool ok = ggml_allspark_compute_forward(ctx, node);
            if (!ok) {
                GGML_LOG_ERROR("AllSpark: compute failed for %s (%s) on device %d, stream %p\n",
                               node->name, ggml_op_name(node->op), ctx.device, ctx.stream);
                if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL ||
                    node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_SET_ROWS) {
                    return GGML_STATUS_FAILED;
                }
            }
            GGML_ASSERT(ok);
        } catch (const std::exception & e) {
            GGML_ABORT("AllSpark: exception computing %s (%s) on device %d, stream %p: %s",
                       node->name, ggml_op_name(node->op), ctx.device, ctx.stream, e.what());
        } catch (...) {
            GGML_ABORT("AllSpark: exception computing %s (%s) on device %d, stream %p",
                       node->name, ggml_op_name(node->op), ctx.device, ctx.stream);
        }
    }
    return GGML_STATUS_SUCCESS;
}

/**
 * @brief Retrieves the identifier shared by AllSpark backend instances.
 *
 * @return The AllSpark backend GUID.
 */
static ggml_guid_t ggml_backend_allspark_guid() {
    static ggml_guid guid = { 0x87, 0x8c, 0x42, 0x31, 0xba, 0x6d, 0x44, 0xc9,
                              0xb7, 0x0f, 0x2e, 0x91, 0x5c, 0xa3, 0x68, 0xf2 };
    return &guid;
}

/**
 * @brief Checks whether a backend belongs to AllSpark.
 *
 * Compares its GUID with the identifier shared by AllSpark backend instances.
 *
 * @param backend The backend instance, which may be nullptr.
 * @return True for an AllSpark backend, false otherwise.
 */
bool ggml_backend_is_allspark(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_allspark_guid());
}

// buffer

/**
 * @brief Retrieves the base address of an AllSpark buffer.
 *
 * @param buffer The AllSpark device buffer.
 * @return The device address owned by the buffer.
 */
static void * ggml_backend_allspark_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    return ctx->data;
}

/**
 * @brief Finds the buffer that owns a tensor's storage.
 *
 * A view uses the buffer of its root tensor.
 *
 * @param tensor The tensor whose buffer is requested.
 * @return The owning buffer, or nullptr if none has been assigned.
 */
static ggml_backend_buffer_t ggml_allspark_tensor_buffer(const ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
}

/**
 * @brief Checks whether a tensor access fits within its owning buffer.
 *
 * Validates the requested byte range, complete storage span and buffer
 * identity. For a nonempty view, also verifies that its address and span agree
 * with the root tensor and accumulated view offset.
 *
 * @param buffer The expected owning buffer.
 * @param tensor The tensor to validate.
 * @param nbytes The previously validated complete tensor span in bytes.
 * @param offset The requested byte offset within the tensor.
 * @param size The requested access size in bytes.
 * @return True if the range and storage are valid, false otherwise.
 */
static bool ggml_allspark_buffer_range(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t nbytes, size_t offset, size_t size) {
    if (!tensor || offset > nbytes || size > nbytes - offset ||
        !buffer || buffer->iface.get_base != ggml_backend_allspark_buffer_get_base ||
        ggml_allspark_tensor_buffer(tensor) != buffer || tensor->buffer != buffer) {
        return false;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (nbytes == 0) {
        return size == 0;
    }
    const uintptr_t base = (uintptr_t) ctx->data;
    const uintptr_t addr = (uintptr_t) tensor->data;
    if (!base || !addr || ctx->size > UINTPTR_MAX - base || addr < base ||
        addr - base > ctx->size || nbytes > ctx->size - (addr - base)) {
        return false;
    }
    if (tensor->view_src) {
        const ggml_tensor * root = tensor->view_src;
        size_t root_size;
        const uintptr_t root_addr = (uintptr_t) root->data;
        if (root == tensor || root->view_src || root->type != tensor->type ||
            !ggml_allspark_nbytes(root, root_size) || tensor->view_offs > root_size ||
            nbytes > root_size - tensor->view_offs || root_addr < base || root_addr - base > ctx->size ||
            root_size > ctx->size - (root_addr - base) || addr != root_addr + tensor->view_offs) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Validates tensor storage on the expected device.
 *
 * Reuses the previously validated byte span, avoiding a second span
 * calculation.
 *
 * @param tensor The tensor to validate.
 * @param device The expected device index.
 * @param nbytes The previously validated tensor storage span in bytes.
 * @return True if the complete storage belongs to the device, false otherwise.
 */
bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device, size_t nbytes) {
    if (!tensor) {
        return false;
    }
    ggml_backend_buffer_t buffer = ggml_allspark_tensor_buffer(tensor);
    if (!ggml_allspark_buffer_range(buffer, tensor, nbytes, 0, nbytes)) {
        return false;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    return ctx->device == device;
}

/**
 * @brief Releases the device allocation owned by an AllSpark buffer.
 *
 * Selects the owning device, frees the allocation if present and destroys the
 * buffer context. Failure to release the allocation is fatal.
 *
 * @param buffer The AllSpark buffer whose resources are to be released.
 */
static void ggml_backend_allspark_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->data && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtFree(ctx->data), "rtFree", ctx->device))) {
        GGML_ABORT("AllSpark: cannot free buffer on device %d", ctx->device);
    }
    delete ctx;
}

/**
 * @brief Initializes a tensor in an existing AllSpark buffer.
 *
 * Tensor addresses have already been assigned by ggml. This callback validates
 * the tensor span and its relationship to the owning buffer without allocating
 * storage.
 *
 * @param buffer The owning device buffer.
 * @param tensor The tensor whose storage has been assigned.
 * @return GGML_STATUS_SUCCESS for valid storage, or GGML_STATUS_FAILED
 * otherwise.
 */
static enum ggml_status ggml_backend_allspark_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    size_t size;
    return ggml_allspark_nbytes(tensor, size) && ggml_allspark_buffer_range(buffer, tensor, size, 0, size) ?
        GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

/**
 * @brief Checks a byte range before accessing an AllSpark buffer.
 *
 * Validates the complete tensor span and selects the owning device for the
 * synchronous access. Aborts on invalid storage, range or device selection.
 *
 * @param buffer The owning device buffer.
 * @param tensor The tensor to access.
 * @param offset The byte offset within the tensor.
 * @param size The access size in bytes.
 */
static void ggml_allspark_buffer_check(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    size_t nbytes;
    if (!ggml_allspark_nbytes(tensor, nbytes) || !ggml_allspark_buffer_range(buffer, tensor, nbytes, offset, size) ||
        !ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device)) {
        GGML_ABORT("AllSpark: invalid buffer access on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Copies a byte range from host memory to an AllSpark tensor.
 *
 * Uses synchronous runtime transfer after validating storage and range. Aborts
 * on a reported transfer failure.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The destination tensor.
 * @param data The host source data.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    if (size == 0) {
        return;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (!data || !ggml_allspark_check(rtMemcpy((char *) tensor->data + offset, data, size, rtMemcpyHostToDevice), "rtMemcpy H2D", ctx->device)) {
        GGML_ABORT("AllSpark: upload failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Copies a byte range from an AllSpark tensor to host memory.
 *
 * Uses synchronous runtime transfer after validating storage and range. Aborts
 * on a reported transfer failure.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The source tensor.
 * @param data The destination host buffer.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    if (size == 0) {
        return;
    }
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (!data || !ggml_allspark_check(rtMemcpy(data, (char *) tensor->data + offset, size, rtMemcpyDeviceToHost), "rtMemcpy D2H", ctx->device)) {
        GGML_ABORT("AllSpark: download failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Sets a byte range of an AllSpark tensor to a specified value.
 *
 * Validates the range and selects the owning device before calling the
 * synchronous runtime memory set.
 *
 * @param buffer The device buffer containing the tensor.
 * @param tensor The tensor to modify.
 * @param value The byte value to write.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to set.
 */
static void ggml_backend_allspark_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (size && !ggml_allspark_check(rtMemset((char *) tensor->data + offset, value, size), "rtMemset", ctx->device)) {
        GGML_ABORT("AllSpark: memset failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

/**
 * @brief Fills an entire AllSpark buffer with a specified byte value.
 *
 * Selects the owning device before clearing nonempty storage.
 *
 * @param buffer The device buffer to clear.
 * @param value The byte value to write.
 */
static void ggml_backend_allspark_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->size && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtMemset(ctx->data, value, ctx->size), "rtMemset", ctx->device))) {
        GGML_ABORT("AllSpark: clear failed on device %d, size %zu", ctx->device, ctx->size);
    }
}

/**
 * @brief Copies tensors with identical layouts on the same AllSpark device.
 *
 * Copies their full byte span, including gaps between strided elements. Empty
 * or exactly aliased tensors need no transfer. Partially overlapping ranges are
 * rejected so the generic ggml entry point can perform a staged copy.
 *
 * @param buffer The destination device buffer.
 * @param src The source tensor.
 * @param dst The destination tensor.
 * @return True if the copy succeeded or was unnecessary, false for unsupported
 * storage, layout or overlap.
 *
 * @note A reported runtime copy failure is fatal.
 */
static bool ggml_backend_allspark_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    size_t size;
    if (!ggml_are_same_layout(src, dst) || !ggml_allspark_nbytes(src, size) ||
        !ggml_allspark_tensor_storage(src, ctx->device, size) ||
        !ggml_allspark_buffer_range(buffer, dst, size, 0, size)) {
        return false;
    }
    if (!size || src->data == dst->data) {
        return true;
    }
    if (ggml_allspark_ranges_overlap(src->data, size, dst->data, size)) {
        return false;
    }
    if (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtMemcpy(dst->data, src->data, size, rtMemcpyDeviceToDevice), "rtMemcpy D2D", ctx->device)) {
        GGML_ABORT("AllSpark: copy failed on device %d, size %zu", ctx->device, size);
    }
    return true;
}

static const ggml_backend_buffer_i ggml_backend_allspark_buffer_interface = {
    /* .free_buffer   = */ ggml_backend_allspark_buffer_free_buffer,
    /* .get_base      = */ ggml_backend_allspark_buffer_get_base,
    /* .init_tensor   = */ ggml_backend_allspark_buffer_init_tensor,
    /* .memset_tensor = */ ggml_backend_allspark_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_allspark_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_allspark_buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ ggml_backend_allspark_buffer_cpy_tensor,
    /* .clear         = */ ggml_backend_allspark_buffer_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

// buffer type

/**
 * @brief Retrieves the name of an AllSpark buffer type.
 *
 * @param buft The buffer type associated with a registered device.
 * @return The name of the registered device.
 */
static const char * ggml_backend_allspark_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_name(buft->device);
}

/**
 * @brief Allocates an AllSpark device buffer for tensor storage.
 *
 * Allocates memory directly from the runtime, independently of the temporary
 * pool. Checks address alignment and releases the allocation if buffer
 * initialization fails.
 *
 * @param buft The buffer type identifying the owning device.
 * @param size The requested buffer size in bytes.
 * @return The allocated buffer, or nullptr on failure.
 */
static ggml_backend_buffer_t ggml_backend_allspark_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const int device = *(int *) buft->context;
    std::unique_ptr<ggml_backend_allspark_buffer_context> ctx;
    try {
        ctx = std::make_unique<ggml_backend_allspark_buffer_context>();
        ctx->device = device;
        ctx->size = size;
        if (size > 0) {
            if (!ggml_allspark_check(rtSetDevice(device), "rtSetDevice", device)) {
                return nullptr;
            }
            const bool allocated = ggml_allspark_check(rtMalloc(&ctx->data, size), "rtMalloc", device);
            if (!allocated || !ctx->data || (uintptr_t) ctx->data % GGML_ALLSPARK_ALIGNMENT != 0 ||
                size > UINTPTR_MAX - (uintptr_t) ctx->data) {
                if (ctx->data && !ggml_allspark_check(rtFree(ctx->data), "rtFree", device)) {
                    GGML_ABORT("AllSpark: cannot release failed allocation on device %d", device);
                }
                GGML_LOG_ERROR("AllSpark: invalid allocation on device %d, size %zu\n", device, size);
                return nullptr;
            }
        }
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft, ggml_backend_allspark_buffer_interface, ctx.get(), size);
        ctx.release();
        return buffer;
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: buffer allocation failed on device %d: %s\n", device, e.what());
        if (ctx && ctx->data && !ggml_allspark_check(rtFree(ctx->data), "rtFree", device)) {
            GGML_ABORT("AllSpark: cannot release buffer after initialization failure");
        }
        return nullptr;
    }
}

/**
 * @brief Retrieves the alignment required by AllSpark tensor buffers.
 *
 * @param buft The AllSpark buffer type.
 * @return The required alignment in bytes.
 */
static size_t ggml_backend_allspark_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_ALLSPARK_ALIGNMENT;
}

/**
 * @brief Computes the storage required for a tensor in an AllSpark buffer.
 *
 * Uses the full byte span, including gaps in strided layouts. Invalid metadata
 * or size arithmetic is fatal.
 *
 * @param buft The AllSpark buffer type.
 * @param tensor The tensor whose storage size is requested.
 * @return The required storage size in bytes.
 */
static size_t ggml_backend_allspark_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    size_t size;
    if (!ggml_allspark_nbytes(tensor, size)) {
        GGML_ABORT("AllSpark: invalid tensor allocation size");
    }
    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_allspark_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_allspark_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_allspark_buffer_type_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_allspark_buffer_type_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_allspark_buffer_type_get_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

// asynchronous transfers

/**
 * @brief Validates a tensor byte range for transfer on the backend stream.
 *
 * Validates the view and owning allocation before examining the private buffer
 * context, then checks that the allocation is on the stream's device.
 *
 * @param ctx The backend context owning the stream.
 * @param tensor The allocated tensor to access.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to access.
 */
static void ggml_allspark_check_async_access(const ggml_backend_allspark_context & ctx, const ggml_tensor * tensor, size_t offset, size_t size) {
    const auto buffer = ggml_allspark_tensor_buffer(tensor);
    size_t nbytes;
    if (!ggml_allspark_nbytes(tensor, nbytes) || !ggml_allspark_buffer_range(buffer, tensor, nbytes, offset, size) ||
        static_cast<const ggml_backend_allspark_buffer_context *>(buffer->context)->device != ctx.device) {
        GGML_ABORT("AllSpark: invalid async buffer access on device %d, offset %zu, size %zu", ctx.device, offset, size);
    }
}

/**
 * @brief Submits a nonempty transfer to the backend stream.
 *
 * Selects the stream's device and treats runtime failures as fatal. A failed
 * submission can have queued work, so callers cannot retry with a sync copy.
 *
 * @param ctx The backend context owning the stream.
 * @param dst The validated destination address.
 * @param src The validated source address.
 * @param size The number of bytes to transfer.
 * @param kind The runtime transfer direction.
 * @param operation The runtime operation and direction for diagnostics.
 */
static void ggml_allspark_submit_copy(ggml_backend_allspark_context & ctx, void * dst, const void * src,
        size_t size, rtMemcpyKind kind, const char * operation) {
#ifdef GGML_ALLSPARK_USE_GRAPH
    if (ctx.graph_cache && kind != rtMemcpyDeviceToHost) {
        ctx.graph_cache->indices_valid = false;
    }
#endif
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device) ||
        !ggml_allspark_check(ctx.memcpy_async(dst, src, size, kind, ctx.stream), operation, ctx.device)) {
        GGML_ABORT("AllSpark: %s submission failed on device %d, size %zu", operation, ctx.device, size);
    }
}

/**
 * @brief Queues a host-to-device transfer of a tensor byte range.
 *
 * The source data must remain valid and unchanged, and the device allocation
 * must remain valid, until the transfer completes on the backend stream.
 *
 * @param backend The AllSpark backend instance.
 * @param tensor The destination tensor on the backend device.
 * @param data The host source address, which may be null for an empty copy.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    ggml_allspark_check_async_access(ctx, tensor, offset, size);
    if (size == 0) {
        return;
    }
    if (!data) {
        GGML_ABORT("AllSpark: null async upload source");
    }
    ggml_allspark_submit_copy(ctx, (char *) tensor->data + offset, data, size, rtMemcpyHostToDevice, "rtMemcpyAsync H2D");
}

/**
 * @brief Queues a device-to-host transfer of a tensor byte range.
 *
 * Both allocations must remain valid until the transfer completes. The caller
 * must wait for completion before reading or modifying the host destination.
 *
 * @param backend The AllSpark backend instance.
 * @param tensor The source tensor on the backend device.
 * @param data The host destination, which may be null for an empty copy.
 * @param offset The byte offset within the tensor.
 * @param size The number of bytes to copy.
 */
static void ggml_backend_allspark_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend->context);
    ggml_allspark_check_async_access(ctx, tensor, offset, size);
    if (size == 0) {
        return;
    }
    if (!data) {
        GGML_ABORT("AllSpark: null async download destination");
    }
    ggml_allspark_submit_copy(ctx, data, (const char *) tensor->data + offset, size, rtMemcpyDeviceToHost, "rtMemcpyAsync D2H");
}

/**
 * @brief Queues a copy of identical tensor layouts on one backend stream.
 *
 * Copies the full storage span, including stride gaps. Both allocations must
 * stay valid until completion. Empty and exactly aliased spans need no work.
 *
 * @param backend_src The backend that owns the source work.
 * @param backend_dst The backend that owns the destination work.
 * @param src The source tensor.
 * @param dst The destination tensor.
 * @return True if the copy was queued or unnecessary. False leaves both
 * streams untouched for the synchronous fallback.
 */
static bool ggml_backend_allspark_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst,
        const ggml_tensor * src, ggml_tensor * dst) {
    if (backend_src != backend_dst || !ggml_backend_is_allspark(backend_dst)) {
        return false;
    }
    auto & ctx = *static_cast<ggml_backend_allspark_context *>(backend_dst->context);
    size_t size;
    if (!ggml_are_same_layout(src, dst) || !ggml_allspark_nbytes(src, size) ||
        !ggml_allspark_tensor_storage(src, ctx.device, size) || !ggml_allspark_tensor_storage(dst, ctx.device, size)) {
        return false;
    }
    if (!size || src->data == dst->data) {
        return true;
    }
    if (ggml_allspark_ranges_overlap(src->data, size, dst->data, size)) {
        return false;
    }
    ggml_allspark_submit_copy(ctx, dst->data, src->data, size, rtMemcpyDeviceToDevice, "rtMemcpyAsync D2D");
    return true;
}

static const ggml_backend_i ggml_backend_allspark_interface = {
    /* .get_name                = */ ggml_backend_allspark_get_name,
    /* .free                    = */ ggml_backend_allspark_free,
    /* .set_tensor_async        = */ ggml_backend_allspark_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_allspark_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ ggml_backend_allspark_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_allspark_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_allspark_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

// device

/**
 * @brief Holds the stable metadata and buffer type of a registered AllSpark
 * device.
 */
struct ggml_backend_allspark_device_context {
    int device;
    std::string name;
    std::string description;
    ggml_backend_buffer_type buffer_type;
};

/**
 * @brief Retrieves an AllSpark device's registered name.
 *
 * @param dev The registered device.
 * @return The device name owned by the registry.
 */
static const char * ggml_backend_allspark_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->name.c_str();
}

/**
 * @brief Retrieves an AllSpark device's registered description.
 *
 * @param dev The registered device.
 * @return The device description owned by the registry.
 */
static const char * ggml_backend_allspark_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->description.c_str();
}

/**
 * @brief Queries the free and total memory of an AllSpark device.
 *
 * Selects the device before querying the runtime. Sets both output values to
 * zero if the query fails.
 *
 * @param dev The registered device.
 * @param free Pointer to the free device memory size in bytes.
 * @param total Pointer to the total device memory size in bytes.
 */
static void ggml_backend_allspark_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    *free = *total = 0;
    if (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device)) {
        return;
    }
    if (!ggml_allspark_check(rtMemGetInfo(free, total), "rtMemGetInfo", ctx->device)) {
        *free = *total = 0;
    }
}

/**
 * @brief Retrieves the ggml device classification for AllSpark.
 *
 * @param dev The registered device.
 * @return GGML_BACKEND_DEVICE_TYPE_GPU.
 */
static enum ggml_backend_dev_type ggml_backend_allspark_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

/**
 * @brief Retrieves the properties of an AllSpark device.
 *
 * Populates the device properties and advertises asynchronous transfers on
 * the backend stream.
 *
 * @param dev The registered device.
 * @param props The output device properties.
 */
static void ggml_backend_allspark_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_allspark_device_get_name(dev);
    props->description = ggml_backend_allspark_device_get_description(dev);
    props->type        = ggml_backend_allspark_device_get_type(dev);
    ggml_backend_allspark_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async  = true;
}

struct ggml_allspark_params {
    size_t pool_limit = SIZE_MAX;
    bool graph = false;
    size_t graph_capacity = 4;
};

/**
 * @brief Parses comma-separated options once per backend instance.
 *
 * @param params Optional backend parameters, with explicit graph mode taking
 * precedence over the environment.
 * @param config Defaults updated with validated parameter values.
 * @return False on unknown keys, duplicate keys or invalid values.
 */
static bool ggml_allspark_parse_params(const char * params, ggml_allspark_params & config) {
    constexpr size_t mib = 1024 * 1024;
    bool has_target = false;
    bool has_pool_limit = false;
    bool has_graph = false;
    bool has_capacity = false;
    std::string_view remaining(params ? params : "");
    while (!remaining.empty()) {
        const size_t comma = remaining.find(',');
        const auto param = remaining.substr(0, comma);
        const size_t eq = param.find('=');
        if (eq == std::string_view::npos) {
            return false;
        }
        const auto key = param.substr(0, eq);
        const auto value = param.substr(eq + 1);
        auto parse_size = [&](size_t & dst, bool & seen, size_t unit) {
            size_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            if (seen || result.ec != std::errc{} || result.ptr != value.data() + value.size() || number > SIZE_MAX / unit) {
                return false;
            }
            dst = number * unit;
            seen = true;
            return true;
        };
        if (key == "target" && value == "GX815P" && !has_target) {
            has_target = true;
        } else if (key == "graph" && (value == "on" || value == "off") && !has_graph) {
            config.graph = value == "on";
            has_graph = true;
        } else if (key == "pool_cache_limit_mib") {
            if (!parse_size(config.pool_limit, has_pool_limit, mib)) {
                return false;
            }
        } else if (key == "graph_cache_capacity") {
            if (!parse_size(config.graph_capacity, has_capacity, 1) || config.graph_capacity > SIZE_MAX / 2) {
                return false;
            }
        } else {
            return false;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        remaining.remove_prefix(comma + 1);
        if (remaining.empty()) {
            return false;
        }
    }
    if (!has_graph) {
        const char * mode = std::getenv("GGML_ALLSPARK_GRAPH");
        config.graph = mode && std::string_view(mode) == "on";
    }
    return true;
}

/**
 * @brief Initializes an AllSpark backend for the registered device.
 *
 * Validates optional parameters, selects the device and creates a backend
 * context with one stream shared by ACLIB and the temporary memory pool. Cleans
 * up a stream created during failed initialization.
 *
 * @param dev The registered device.
 * @param params The optional backend parameters, or nullptr for defaults.
 * @return The initialized backend, or nullptr on failure.
 */
static ggml_backend_t ggml_backend_allspark_device_init(ggml_backend_dev_t dev, const char * params) {
    auto * dev_ctx = (ggml_backend_allspark_device_context *) dev->context;
    ggml_allspark_params config;
    if (!ggml_allspark_parse_params(params, config)) {
        GGML_LOG_ERROR("AllSpark: invalid target, pool_cache_limit_mib, graph or graph_cache_capacity\n");
        return nullptr;
    }
#ifndef GGML_ALLSPARK_USE_GRAPH
    if (config.graph) {
        GGML_LOG_ERROR("AllSpark: graph=on requires a build with GGML_ALLSPARK_USE_GRAPH=ON\n");
        return nullptr;
    }
#endif
    if (!ggml_allspark_check(rtSetDevice(dev_ctx->device), "rtSetDevice", dev_ctx->device)) {
        return nullptr;
    }

    try {
        auto ctx = std::make_unique<ggml_backend_allspark_context>();
        ctx->device          = dev_ctx->device;
        ctx->pool.cache_limit = config.pool_limit;
#ifdef GGML_ALLSPARK_USE_GRAPH
        if (config.graph && config.graph_capacity) {
            ctx->graph_cache = std::make_shared<ggml_allspark_graph_cache>();
            ctx->graph_cache->capacity = config.graph_capacity;
        }
#endif
        ctx->aclib.target      = "GX815P";
        ctx->aclib.cluster_num = 1;
        auto backend = std::make_unique<ggml_backend>(ggml_backend{
            /* .guid    = */ ggml_backend_allspark_guid(),
            /* .iface   = */ ggml_backend_allspark_interface,
            /* .device  = */ dev,
            /* .context = */ ctx.get(),
        });
        if (!ggml_allspark_check(rtStreamCreate(&ctx->stream), "rtStreamCreate", ctx->device)) {
            if (ctx->stream && !ggml_allspark_check(rtStreamDestroy(ctx->stream), "rtStreamDestroy", ctx->device)) {
                GGML_ABORT("AllSpark: cannot release stream after initialization failure");
            }
            return nullptr;
        }
        if (!ctx->stream) {
            GGML_LOG_ERROR("AllSpark: rtStreamCreate returned a null stream on device %d\n", ctx->device);
            return nullptr;
        }
        ctx->aclib.stream = ctx->stream;
        ctx->pool.device = ctx->device;
        ctx->pool.stream = ctx->stream;
        ctx.release();
        return backend.release();
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: failed to initialize device %d: %s\n", dev_ctx->device, e.what());
        return nullptr;
    }
}

/**
 * @brief Retrieves the buffer type for an AllSpark device.
 *
 * @param dev The registered device.
 * @return The buffer type owned by the device context.
 */
static ggml_backend_buffer_type_t ggml_backend_allspark_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return &ctx->buffer_type;
}

/**
 * @brief Checks whether an AllSpark device supports a ggml operation.
 *
 * Checks operand descriptors and operation-specific layout restrictions.
 * The ADD execution path retains its existing storage checks.
 *
 * @param dev The registered device.
 * @param op The operation to query.
 * @return True if the operation is supported, false otherwise.
 */
static bool ggml_backend_allspark_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);

    if (!op) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_ACC:
            return ggml_allspark_supports_acc(op);
        case GGML_OP_OUT_PROD:
            return ggml_allspark_supports_out_prod(op);
        case GGML_OP_COS:
            return ggml_allspark_supports_cos(op);
        case GGML_OP_ROLL:
            return ggml_allspark_supports_roll(op);
        case GGML_OP_MEAN:
            return ggml_allspark_supports_mean(op);
        case GGML_OP_ROPE:
            return ggml_allspark_supports_rope(op);
        case GGML_OP_CUMSUM:
            return ggml_allspark_supports_cumsum(op);
        case GGML_OP_SOFT_MAX:
            return ggml_allspark_supports_soft_max(op);
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_SWIGLU:
                    return ggml_allspark_supports_swiglu(op);
                case GGML_GLU_OP_SWIGLU_OAI:
                    return ggml_allspark_supports_glu(op, true);
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    return ggml_allspark_supports_glu(op, false);
                default:
                    return false;
            }
        case GGML_OP_GET_ROWS:
            return ggml_allspark_supports_get_rows(op);
        case GGML_OP_SET_ROWS:
            return ggml_allspark_supports_set_rows(op);
        case GGML_OP_ARANGE:
            return ggml_allspark_supports_arange(op);
        case GGML_OP_FILL:
            return ggml_allspark_supports_fill(op);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_allspark_supports_lightning_indexer(op);
        case GGML_OP_SSM_CONV:
            return ggml_allspark_supports_ssm_conv(op);
        case GGML_OP_SET:
            return ggml_allspark_supports_set(op);
        case GGML_OP_CONCAT:
            return ggml_allspark_supports_concat(op);
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return true;

        case GGML_OP_MUL_MAT:
            return ggml_allspark_supports_mul_mat(op);
        case GGML_OP_CPY:
            return ggml_allspark_supports_cpy(op);

        case GGML_OP_SCALE:
            return ggml_allspark_supports_scale(op);
        case GGML_OP_CONT:
            return ggml_allspark_supports_cont(op);
        case GGML_OP_DIAG:
            return ggml_allspark_supports_diag(op);
        case GGML_OP_SOLVE_TRI:
            return ggml_allspark_supports_solve_tri(op);

        case GGML_OP_REPEAT:
            return ggml_allspark_supports_repeat(op);
        case GGML_OP_SUM:
            return ggml_allspark_supports_sum(op);
        case GGML_OP_PAD:
            return ggml_allspark_supports_pad(op);
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_allspark_supports_pad_reflect_1d(op);
        case GGML_OP_ARGMAX:
            return ggml_allspark_supports_argmax(op);
        case GGML_OP_TOP_K:
            return ggml_allspark_supports_top_k(op);
        case GGML_OP_ARGSORT:
            return ggml_allspark_supports_argsort(op);
        case GGML_OP_POOL_1D:
            return ggml_allspark_supports_pool_1d(op);
        case GGML_OP_POOL_2D:
            return ggml_allspark_supports_pool_2d(op);
        case GGML_OP_UPSCALE:
            return ggml_allspark_supports_upscale(op);
        case GGML_OP_SUM_ROWS:
        case GGML_OP_DUP:
        case GGML_OP_SQRT:
        case GGML_OP_SQR:
        case GGML_OP_SIN:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_TRI:
        case GGML_OP_GROUP_NORM:
            return ggml_allspark_supports_single(op);

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_GELU: {
                    if (op->view_src) return ggml_allspark_supports_unary_inplace(op);
                    ggml_allspark_unary_plan plan;
                    return ggml_allspark_prepare_unary(op, plan);
                }
                case GGML_UNARY_OP_STEP:
                    return ggml_allspark_supports_step(op);
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG: {
                    if (!op->view_src) {
                        ggml_allspark_unary_plan plan;
                        return ggml_allspark_prepare_unary(op, plan);
                    }
                    const ggml_tensor * src = op->src[0];
                    if (!src || op->src[1] || op->type != src->type ||
                        (op->type != GGML_TYPE_F32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_BF16) ||
                        !ggml_are_same_shape(op, src) || !ggml_are_same_stride(op, src)) {
                        return false;
                    }
                    const size_t unit = ggml_type_size(op->type);
                    for (int axis = 0; axis < GGML_MAX_DIMS; ++axis) {
                        if (op->ne[axis] <= 0 || op->nb[axis] % unit || op->nb[axis] / unit > INT64_MAX) {
                            return false;
                        }
                    }
                    return true;
                }
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_HARDSWISH:
                    return ggml_allspark_supports_cos(op);
                case GGML_UNARY_OP_ROUND: {
                    size_t span;
                    return ggml_allspark_supports_cos(op) && op->src[0]->nb[0] == ggml_type_size(op->type) &&
                           (!op->view_src || ggml_are_same_stride(op, op->src[0])) &&
                           ggml_allspark_storage_layout(op->src[0], op->view_src != nullptr, span);
                }
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_EXPM1:
                    return ggml_allspark_supports_single(op);
                default:
                    break;
            }
            {
                ggml_allspark_unary_plan plan;
                return ggml_allspark_prepare_unary(op, plan);
            }
        case GGML_OP_LOG:
        case GGML_OP_CLAMP: {
            ggml_allspark_unary_plan plan;
            return ggml_allspark_prepare_unary(op, plan);
        }
        case GGML_OP_ADD:
        case GGML_OP_DIV: {
            ggml_allspark_binary_plan plan;
            return ggml_allspark_prepare_binary(op, plan);
        }
        case GGML_OP_MUL:
        case GGML_OP_SUB: {
            ggml_allspark_binary_plan plan;
            if (!ggml_allspark_prepare_binary(op, plan)) {
                return false;
            }
            const ggml_type left = op->src[0]->type;
            const ggml_type right = op->src[1]->type;
            ggml_type common = left;
            if (left != right) {
                if (left == GGML_TYPE_F32 || right == GGML_TYPE_F32 ||
                    (left == GGML_TYPE_F16 && right == GGML_TYPE_BF16) ||
                    (left == GGML_TYPE_BF16 && right == GGML_TYPE_F16)) {
                    common = GGML_TYPE_F32;
                } else if (left == GGML_TYPE_F16 || right == GGML_TYPE_F16) {
                    common = GGML_TYPE_F16;
                } else if (left == GGML_TYPE_BF16 || right == GGML_TYPE_BF16) {
                    common = GGML_TYPE_BF16;
                } else {
                    common = ggml_type_size(left) >= ggml_type_size(right) ? left : right;
                }
            }
            if (op->op == GGML_OP_SUB) {
                const bool left_float = left == GGML_TYPE_F32 || left == GGML_TYPE_F16 || left == GGML_TYPE_BF16;
                const bool common_float = common == GGML_TYPE_F32 || common == GGML_TYPE_F16 || common == GGML_TYPE_BF16;
                return op->type == left && (left_float || !common_float);
            }
            return common == op->type || (op->op == GGML_OP_MUL &&
                   (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) && common == GGML_TYPE_F32);
        }

        default:
            return false;
    }
}

/**
 * @brief Checks whether a buffer type is supported by an AllSpark device.
 *
 * @param dev The registered device.
 * @param buft The buffer type to query.
 * @return True if the buffer type belongs to this device, false otherwise.
 */
static bool ggml_backend_allspark_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_allspark_device_get_buffer_type(dev);
}

static const ggml_backend_device_i ggml_backend_allspark_device_interface = {
    /* .get_name             = */ ggml_backend_allspark_device_get_name,
    /* .get_description      = */ ggml_backend_allspark_device_get_description,
    /* .get_memory           = */ ggml_backend_allspark_device_get_memory,
    /* .get_type             = */ ggml_backend_allspark_device_get_type,
    /* .get_props            = */ ggml_backend_allspark_device_get_props,
    /* .init_backend         = */ ggml_backend_allspark_device_init,
    /* .get_buffer_type      = */ ggml_backend_allspark_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_allspark_device_supports_op,
    /* .supports_buft        = */ ggml_backend_allspark_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// backend registry

/**
 * @brief Owns the device contexts and devices exposed by the AllSpark registry.
 */
struct ggml_backend_allspark_reg_context {
    std::vector<std::unique_ptr<ggml_backend_allspark_device_context>> device_contexts;
    std::vector<std::unique_ptr<ggml_backend_device>> devices;
};

/**
 * @brief Retrieves the name of the AllSpark backend registry.
 *
 * @param reg The AllSpark registry.
 * @return The registry name.
 */
static const char * ggml_backend_allspark_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "AllSpark";
}

/**
 * @brief Retrieves the number of devices registered by AllSpark.
 *
 * @param reg The AllSpark registry.
 * @return The number of registered devices.
 */
static size_t ggml_backend_allspark_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_allspark_reg_context *) reg->context;
    return ctx->devices.size();
}

/**
 * @brief Retrieves a registered AllSpark device by index.
 *
 * @param reg The AllSpark registry.
 * @param index The zero-based device index, which must be in range.
 * @return The registered device.
 */
static ggml_backend_dev_t ggml_backend_allspark_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto * ctx = (ggml_backend_allspark_reg_context *) reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index].get();
}

static const ggml_backend_reg_i ggml_backend_allspark_reg_interface = {
    /* .get_name         = */ ggml_backend_allspark_reg_get_name,
    /* .get_device_count = */ ggml_backend_allspark_reg_get_device_count,
    /* .get_device       = */ ggml_backend_allspark_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

/**
 * @brief Initializes and retrieves the shared AllSpark backend registry.
 *
 * Enumerates runtime devices only once and creates stable device and
 * buffer-type objects owned by the registry. Both the public and generic
 * backend entry points use these same objects.
 *
 * @return The shared registry, or nullptr if registry initialization fails.
 */
ggml_backend_reg_t ggml_backend_allspark_reg(void) {
    static ggml_backend_reg_t reg = []() -> ggml_backend_reg_t {
        try {
            auto ctx = std::make_unique<ggml_backend_allspark_reg_context>();
            auto reg = std::make_unique<ggml_backend_reg>(ggml_backend_reg{
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_allspark_reg_interface,
                /* .context     = */ ctx.get(),
            });
            int count = 0;
            const rtError_t status = rtGetDeviceCount(&count);
            if (ggml_allspark_check(status, "rtGetDeviceCount", -1) && count >= 0) {
                for (int i = 0; i < count; i++) {
                    auto dev_ctx = std::make_unique<ggml_backend_allspark_device_context>();
                    dev_ctx->device      = i;
                    dev_ctx->name        = "allspark:" + std::to_string(i);
                    dev_ctx->description = "AllSpark GX815P device " + std::to_string(i);
                    auto dev = std::make_unique<ggml_backend_device>(ggml_backend_device{
                        /* .iface   = */ ggml_backend_allspark_device_interface,
                        /* .reg     = */ reg.get(),
                        /* .context = */ dev_ctx.get(),
                    });
                    dev_ctx->buffer_type = ggml_backend_buffer_type{
                        /* .iface   = */ ggml_backend_allspark_buffer_type_interface,
                        /* .device  = */ dev.get(),
                        /* .context = */ &dev_ctx->device,
                    };
                    ctx->device_contexts.push_back(std::move(dev_ctx));
                    ctx->devices.push_back(std::move(dev));
                }
            } else if (status == rtSuccess) {
                GGML_LOG_ERROR("AllSpark: invalid device count %d\n", count);
            }
            ctx.release();
            return reg.release();
        } catch (const std::exception & e) {
            GGML_LOG_ERROR("AllSpark: failed to create registry: %s\n", e.what());
            return nullptr;
        }
    }();
    return reg;
}

// public backend API

/**
 * @brief Resolves a device index through the shared AllSpark registry.
 *
 * Checks the registry and index before calling the generic device accessor.
 *
 * @param device The zero-based device index.
 * @return The registered device, or nullptr for an invalid or unavailable
 * index.
 */
static ggml_backend_dev_t ggml_backend_allspark_get_device(int device) {
    ggml_backend_reg_t reg = ggml_backend_allspark_reg();
    if (!reg || device < 0 || (size_t) device >= ggml_backend_reg_dev_count(reg)) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, device);
}

/**
 * @brief Initializes an AllSpark backend with default parameters.
 *
 * Resolves the registered device and delegates to the generic device
 * initialization callback, which owns the stream and context creation path.
 *
 * @param device The zero-based device index.
 * @return The initialized backend, or nullptr on failure.
 */
ggml_backend_t ggml_backend_allspark_init(int device) {
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    if (!dev) {
        GGML_LOG_ERROR("%s: invalid or unavailable device %d\n", __func__, device);
        return nullptr;
    }
    return ggml_backend_dev_init(dev, nullptr);
}

/**
 * @brief Retrieves a device buffer type from the shared registry.
 *
 * @param device The zero-based device index.
 * @return The device buffer type, or nullptr for an invalid or unavailable
 * device.
 */
ggml_backend_buffer_type_t ggml_backend_allspark_buffer_type(int device) {
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    return dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
}

/**
 * @brief Retrieves the number of available AllSpark devices.
 *
 * @return The registered device count, or zero if the registry is unavailable.
 */
int ggml_backend_allspark_get_device_count(void) {
    ggml_backend_reg_t reg = ggml_backend_allspark_reg();
    return reg ? (int) ggml_backend_reg_dev_count(reg) : 0;
}

/**
 * @brief Copies the device description into a caller-owned buffer.
 *
 * A nonzero capacity guarantees a null-terminated string. An invalid device
 * returns an empty string. A zero capacity performs no write.
 *
 * @param device The zero-based device index.
 * @param description The destination buffer, required if description_size is
 * nonzero.
 * @param description_size The buffer capacity in bytes.
 */
void ggml_backend_allspark_get_device_description(int device, char * description, size_t description_size) {
    if (description_size == 0) {
        return;
    }
    GGML_ASSERT(description);
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    snprintf(description, description_size, "%s", dev ? ggml_backend_dev_description(dev) : "");
}

/**
 * @brief Queries the free and total device memory in bytes.
 *
 * Resolves the registered device and delegates to its memory callback. Both
 * output sizes are zero if the device is unavailable or the query fails.
 *
 * @param device The zero-based device index.
 * @param free Pointer to the free memory size.
 * @param total Pointer to the total memory size.
 *
 * @pre Both output pointers are valid.
 */
void ggml_backend_allspark_get_device_memory(int device, size_t * free, size_t * total) {
    GGML_ASSERT(free && total);
    ggml_backend_dev_t dev = ggml_backend_allspark_get_device(device);
    if (!dev) {
        *free = *total = 0;
        return;
    }
    ggml_backend_dev_memory(dev, free, total);
}
