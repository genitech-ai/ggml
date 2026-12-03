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

bool ggml_allspark_check(rtError_t status, const char * function, int device);

struct ggml_allspark_allocation {
    void * raw = nullptr;
    void * data = nullptr;
    size_t capacity = 0;
    size_t alignment = 0;
    bool used = false;
};

struct ggml_allspark_pool {
    int device = -1;
    rtStream_t stream = nullptr;
    std::vector<std::unique_ptr<ggml_allspark_allocation>> blocks;

    ggml_allspark_allocation * alloc(size_t size, size_t alignment, rtStream_t kernel_stream);
    void release_on_stream(ggml_allspark_allocation * block, rtStream_t kernel_stream);
    void release_completed();
    void clear();
};

struct ggml_allspark_inflight_op {
    allspark::aclib::Tensors_ptr inputs;
    allspark::aclib::Tensors_ptr outputs;
    std::variant<std::unique_ptr<allspark::aclib::AddOp>
#if GGML_ALLSPARK_HAS_ADD_INPLACE
        , std::unique_ptr<allspark::aclib::AddOp_>
#endif
        > op;
};

struct ggml_backend_allspark_context {
    int device;
    rtStream_t stream = nullptr;
    allspark::aclib::Context ace;
    ggml_allspark_pool pool;
    std::vector<std::unique_ptr<ggml_allspark_inflight_op>> inflight;
};

bool ggml_allspark_tensor_storage(const ggml_tensor * tensor, int device);
void ggml_allspark_synchronize(ggml_backend_allspark_context & ctx);
