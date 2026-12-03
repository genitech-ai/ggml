#include "ggml-allspark.h"
#include "common.h"
#include "allspark_ops.h"
#include "op_tensor.h"

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

bool ggml_allspark_check(rtError_t status, const char * function, int device) {
    if (status != rtSuccess) {
        GGML_LOG_ERROR("AllSpark: %s failed on device %d: error %d\n", function, device, (int) status);
        return false;
    }
    return true;
}

// backend

static bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device, size_t nbytes);

static const char * ggml_backend_allspark_get_name(ggml_backend_t backend) {
    return ggml_backend_dev_name(backend->device);
}

void ggml_allspark_synchronize(ggml_backend_allspark_context & ctx) {
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device) ||
        !ggml_allspark_check(rtStreamSynchronize(ctx.stream), "rtStreamSynchronize", ctx.device)) {
        GGML_ABORT("AllSpark: cannot confirm completion on device %d, stream %p", ctx.device, ctx.stream);
    }
    ctx.inflight.clear();
    ctx.pool.release_completed();
}

static void ggml_backend_allspark_synchronize(ggml_backend_t backend) {
    ggml_allspark_synchronize(*(ggml_backend_allspark_context *) backend->context);
}

static void ggml_backend_allspark_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_allspark_context *) backend->context;
    ggml_backend_allspark_synchronize(backend);
    ctx->pool.clear();
    if (!ggml_allspark_check(rtStreamDestroy(ctx->stream), "rtStreamDestroy", ctx->device)) {
        GGML_ABORT("AllSpark: cannot destroy stream %p on device %d", ctx->stream, ctx->device);
    }
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_allspark_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & ctx = *(ggml_backend_allspark_context *) backend->context;
    if (!ggml_allspark_check(rtSetDevice(ctx.device), "rtSetDevice", ctx.device)) {
        return GGML_STATUS_FAILED;
    }
    bool success = true;
    try {
        // Validate the entire graph before submitting any work. Plans are local to this submission.
        std::vector<ggml_allspark_add_plan> plans;
        plans.reserve(graph->n_nodes);
        for (int i = 0; i < graph->n_nodes; i++) {
            const ggml_tensor * node = graph->nodes[i];
            if (ggml_allspark_is_metadata(node)) {
                if (!ggml_allspark_valid_metadata(node) || !ggml_allspark_tensor_storage(node, ctx.device)) {
                    GGML_LOG_ERROR("AllSpark: invalid metadata node %s on device %d\n", node->name, ctx.device);
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
            if (ggml_is_empty(node) || node->op == GGML_OP_NONE || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                continue;
            }
            auto & plan = plans.emplace_back();
            if (!ggml_allspark_prepare_add(node, plan) ||
                !ggml_allspark_tensor_storage(node->src[0], ctx.device, plan.span_bytes[0]) ||
                !ggml_allspark_tensor_storage(node->src[1], ctx.device, plan.span_bytes[1]) ||
                !ggml_allspark_tensor_storage(node, ctx.device, plan.span_bytes[2]) ||
                (uintptr_t) node->src[0]->data % plan.element_size ||
                (uintptr_t) node->src[1]->data % plan.element_size ||
                (uintptr_t) node->data % plan.element_size) {
                GGML_LOG_ERROR("AllSpark: unsupported node or storage: %s (%s), device %d\n", node->name, ggml_op_name(node->op), ctx.device);
                return GGML_STATUS_FAILED;
            }
        }
        for (const auto & plan : plans) {
            if (!ggml_allspark_add(ctx, plan)) {
                success = false;
                break;
            }
        }
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: compute failed on device %d, stream %p: %s\n", ctx.device, ctx.stream, e.what());
        success = false;
    } catch (...) {
        GGML_LOG_ERROR("AllSpark: compute failed on device %d, stream %p\n", ctx.device, ctx.stream);
        success = false;
    }
    ggml_allspark_synchronize(ctx);
    return success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const ggml_backend_i ggml_backend_allspark_interface = {
    /* .get_name                = */ ggml_backend_allspark_get_name,
    /* .free                    = */ ggml_backend_allspark_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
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

static ggml_guid_t ggml_backend_allspark_guid() {
    static ggml_guid guid = { 0x87, 0x8c, 0x42, 0x31, 0xba, 0x6d, 0x44, 0xc9,
                              0xb7, 0x0f, 0x2e, 0x91, 0x5c, 0xa3, 0x68, 0xf2 };
    return &guid;
}

// buffer

struct ggml_backend_allspark_buffer_context {
    int device;
    void * data = nullptr;
    size_t size = 0;
};

static void * ggml_backend_allspark_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    return ctx->data;
}

static ggml_backend_buffer_t ggml_allspark_tensor_buffer(const ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
}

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

static bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device, size_t nbytes) {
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

bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device) {
    size_t nbytes;
    return ggml_allspark_nbytes(tensor, nbytes) && ggml_allspark_tensor_storage(tensor, device, nbytes);
}

static void ggml_backend_allspark_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->data && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtFree(ctx->data), "rtFree", ctx->device))) {
        GGML_ABORT("AllSpark: cannot free buffer on device %d", ctx->device);
    }
    delete ctx;
}

static enum ggml_status ggml_backend_allspark_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    size_t size;
    return ggml_allspark_nbytes(tensor, size) && ggml_allspark_buffer_range(buffer, tensor, size, 0, size) ?
        GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static void ggml_allspark_buffer_check(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset, size_t size) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    size_t nbytes;
    if (!ggml_allspark_nbytes(tensor, nbytes) || !ggml_allspark_buffer_range(buffer, tensor, nbytes, offset, size) ||
        !ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device)) {
        GGML_ABORT("AllSpark: invalid buffer access on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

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

static void ggml_backend_allspark_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_allspark_buffer_check(buffer, tensor, offset, size);
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (size && !ggml_allspark_check(rtMemset((char *) tensor->data + offset, value, size), "rtMemset", ctx->device)) {
        GGML_ABORT("AllSpark: memset failed on device %d, offset %zu, size %zu", ctx->device, offset, size);
    }
}

static void ggml_backend_allspark_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (ctx->size && (!ggml_allspark_check(rtSetDevice(ctx->device), "rtSetDevice", ctx->device) ||
        !ggml_allspark_check(rtMemset(ctx->data, value, ctx->size), "rtMemset", ctx->device))) {
        GGML_ABORT("AllSpark: clear failed on device %d, size %zu", ctx->device, ctx->size);
    }
}

static bool ggml_backend_allspark_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    auto * ctx = (ggml_backend_allspark_buffer_context *) buffer->context;
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_allspark_tensor_storage(src, ctx->device) || !ggml_allspark_tensor_storage(dst, ctx->device) ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || !ggml_are_same_shape(src, dst)) {
        return false;
    }
    const size_t size = ggml_nbytes(src);
    const uintptr_t a = (uintptr_t) src->data;
    const uintptr_t b = (uintptr_t) dst->data;
    if (!size || a == b) {
        return true;
    }
    if (a < b + size && b < a + size) {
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

static const char * ggml_backend_allspark_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return ggml_backend_dev_name(buft->device);
}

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

static size_t ggml_backend_allspark_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_ALLSPARK_ALIGNMENT;
}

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

// device

struct ggml_backend_allspark_device_context {
    int device;
    std::string name;
    std::string description;
    ggml_backend_buffer_type buffer_type;
};

static const char * ggml_backend_allspark_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_allspark_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return ctx->description.c_str();
}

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

static enum ggml_backend_dev_type ggml_backend_allspark_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_allspark_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    *props = {};
    props->name        = ggml_backend_allspark_device_get_name(dev);
    props->description = ggml_backend_allspark_device_get_description(dev);
    props->type        = ggml_backend_allspark_device_get_type(dev);
    ggml_backend_allspark_device_get_memory(dev, &props->memory_free, &props->memory_total);
}

static ggml_backend_t ggml_backend_allspark_device_init(ggml_backend_dev_t dev, const char * params) {
    auto * dev_ctx = (ggml_backend_allspark_device_context *) dev->context;
    if (params && params[0] && strcmp(params, "target=N93P") != 0) {
        GGML_LOG_ERROR("AllSpark: invalid backend parameters: %s\n", params);
        return nullptr;
    }
    if (!ggml_allspark_check(rtSetDevice(dev_ctx->device), "rtSetDevice", dev_ctx->device)) {
        return nullptr;
    }

    try {
        auto ctx = std::make_unique<ggml_backend_allspark_context>();
        ctx->device          = dev_ctx->device;
        // The backend supports N93P only. Runtime device names can be generic.
        ctx->ace.target      = "N93P";
        ctx->ace.cluster_num = 1;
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
        ctx->ace.stream = ctx->stream;
        ctx->pool.device = ctx->device;
        ctx->pool.stream = ctx->stream;
        ctx.release();
        return backend.release();
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("AllSpark: failed to initialize device %d: %s\n", dev_ctx->device, e.what());
        return nullptr;
    }
}

static ggml_backend_buffer_type_t ggml_backend_allspark_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * ctx = (ggml_backend_allspark_device_context *) dev->context;
    return &ctx->buffer_type;
}

static bool ggml_backend_allspark_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);

    if (!op) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_NONE:
            return true;

        case GGML_OP_ADD:
            return ggml_allspark_supports_add(op);

        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            return ggml_allspark_valid_metadata(op);

        default:
            return false;
    }
}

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

struct ggml_backend_allspark_reg_context {
    std::vector<std::unique_ptr<ggml_backend_allspark_device_context>> device_contexts;
    std::vector<std::unique_ptr<ggml_backend_device>> devices;
};

static const char * ggml_backend_allspark_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "AllSpark";
}

static size_t ggml_backend_allspark_reg_get_device_count(ggml_backend_reg_t reg) {
    auto * ctx = (ggml_backend_allspark_reg_context *) reg->context;
    return ctx->devices.size();
}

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
                    dev_ctx->description = "AllSpark device " + std::to_string(i);
                    rtDeviceProp props = {};
                    if (ggml_allspark_check(rtGetDeviceProperties(&props, i), "rtGetDeviceProperties", i)) {
                        props.name[sizeof(props.name) - 1] = '\0';
                        if (props.name[0] != '\0') {
                            dev_ctx->description = props.name;
                        }
                    }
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
