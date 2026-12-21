#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static bool run(ggml_backend_t device, ggml_backend_t cpu, int width, int left, int right, bool offset) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * base = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width * 3 + (offset ? 1 : 0));
    auto * input = ggml_view_2d(ctx.get(), base, width, 3, width * sizeof(float), offset ? sizeof(float) : 0);
    auto * output = ggml_pad_reflect_1d(ctx.get(), input, left, right);
    if (!ggml_backend_supports_op(device, output)) {
        return false;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    if (!buffer || input->data == output->data) {
        return false;
    }

    std::vector<float> values(ggml_nelements(base));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(i + 1);
    }
    values[values.size() - 3] = -0.f;
    values[values.size() - 2] = std::numeric_limits<float>::quiet_NaN();
    values[values.size() - 1] = std::numeric_limits<float>::infinity();
    ggml_backend_tensor_set(base, values.data(), 0, values.size() * sizeof(float));

    auto copy = ggml_backend_graph_copy(cpu, graph);
    if (!copy.buffer) {
        return false;
    }
    const bool cpu_ok = ggml_backend_graph_compute(cpu, copy.graph) == GGML_STATUS_SUCCESS;
    std::vector<float> expected(ggml_nelements(output));
    if (cpu_ok) {
        auto * ref = ggml_graph_node(copy.graph, ggml_graph_n_nodes(copy.graph) - 1);
        ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
    }
    ggml_backend_graph_copy_free(copy);
    if (!cpu_ok || ggml_backend_graph_compute(device, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    const bool match = std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) == 0;
    std::printf("PAD_REFLECT_1D width=%d left=%d right=%d offset=%d CPU bitwise match=%d\n",
                width, left, right, offset, match);
    return match;
}

static bool check_rejections(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, 2);
    auto * output = ggml_pad_reflect_1d(ctx.get(), input, 2, 1);
    auto invalid = *output;
    invalid.type = GGML_TYPE_I8;
    if (ggml_backend_supports_op(device, &invalid)) {
        return false;
    }
    invalid = *output;
    invalid.op_params[0] = 3;
    invalid.op_params[1] = 0;
    if (ggml_backend_supports_op(device, &invalid)) {
        return false;
    }
    invalid = *output;
    invalid.view_src = input;
    if (ggml_backend_supports_op(device, &invalid)) {
        return false;
    }
    input->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(device, output)) {
        return false;
    }
    input->ne[0] = INT64_MAX;
    return !ggml_backend_supports_op(device, output);
}

int main() {
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    return device && cpu && check_rejections(device.get()) &&
        run(device.get(), cpu.get(), 3, 2, 1, false) && run(device.get(), cpu.get(), 3, 2, 1, true) &&
        run(device.get(), cpu.get(), 1, 0, 0, false) && run(device.get(), cpu.get(), 5, 0, 4, true) ? 0 : 1;
}
