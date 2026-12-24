#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "test-allspark-compare.h"

#include <cstdio>

// Use a dense CPU reference so packed blocks remain aligned on the host.
static bool scores(ggml_backend_t backend, ggml_type type, bool padded, std::vector<float> & result) {
    constexpr int heads = 4, tokens = 3, streams = 4, keys = 7, masks = 2;
    const int dim = ggml_is_quantized(type) ? 64 : 33;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, dim, heads, tokens, streams);
    auto * storage = ggml_new_tensor_4d(ctx.get(), type, padded ? 2 * dim : dim, 1, keys, streams);
    const size_t offset = ggml_is_quantized(type) ? 1 : ggml_type_size(type);
    auto * k = padded ? ggml_view_4d(ctx.get(), storage, dim, 1, keys, streams, storage->nb[1],
                                     storage->nb[2], storage->nb[3], offset) : storage;
    auto * w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, heads, tokens, 1, streams);
    auto * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, keys, tokens, 1, masks);
    auto * out = ggml_lightning_indexer(ctx.get(), q, k, w, mask);
    if (!ggml_backend_supports_op(backend, out)) return false;
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;

    std::vector<float> query(ggml_nelements(q)), weights(ggml_nelements(w)), row(dim);
    std::vector<ggml_fp16_t> bias(ggml_nelements(mask));
    for (int i = 0; i < ggml_nelements(q); ++i) query[i] = ((i * 7) % 29 - 14) / 16.0f;
    for (int i = 0; i < ggml_nelements(w); ++i) weights[i] = (i % 7 - 3) / 8.0f;
    for (int i = 0; i < ggml_nelements(mask); ++i) {
        bias[i] = ggml_fp32_to_fp16(i % 11 == 0 ? -INFINITY : (i % 13 - 6) / 4.0f);
    }
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    const size_t bytes = ggml_row_size(type, dim);
    std::vector<uint8_t> encoded(bytes);
    for (int i = 0; i < keys * streams; ++i) {
        for (int j = 0; j < dim; ++j) row[j] = ((j * 5 + i * 3) % 37 - 18) / 16.0f;
        if (type == GGML_TYPE_F32) {
            std::memcpy(encoded.data(), row.data(), bytes);
        } else {
            ggml_get_type_traits(type)->from_float_ref(row.data(), encoded.data(), dim);
        }
        ggml_backend_tensor_set(k, encoded.data(), i * k->nb[2], bytes);
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
    result.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    return true;
}

static bool check_rejections(ggml_backend_t backend) {
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    if (!ctx) return false;
    auto * q = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 256, 4, 3, 4);
    auto * k = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_0, 256, 1, 7, 4);
    auto * w = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, 4, 3, 1, 4);
    auto * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 7, 3, 1, 2);
    auto * out = ggml_lightning_indexer(ctx.get(), q, k, w, mask);
    if (!ggml_backend_supports_op(backend, out)) return false;
    k->ne[0] = q->ne[0] = 255;
    if (ggml_backend_supports_op(backend, out)) return false;
    k->ne[0] = q->ne[0] = 256;
    out->nb[1] += sizeof(float);
    if (ggml_backend_supports_op(backend, out)) return false;
    out->nb[1] -= sizeof(float);
    mask->ne[3] = 3;
    if (ggml_backend_supports_op(backend, out)) return false;
    mask->ne[3] = 2;
    q->nb[0] *= 2;
    if (ggml_backend_supports_op(backend, out)) return false;
    q->nb[0] /= 2;
    out->view_src = q;
    if (ggml_backend_supports_op(backend, out)) return false;
    out->view_src = nullptr;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) return false;
    auto * saved = out->data;
    out->data = static_cast<char *>(q->data) + sizeof(float);
    const bool overlaps = ggml_backend_supports_op(backend, out);
    out->data = saved;
    if (overlaps || !ggml_backend_supports_op(backend, out)) return false;
    out->src[1] = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_Q4_K, 256, 1, 7, 4);
    return !ggml_backend_supports_op(backend, out);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("allspark:0", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!device || !cpu || !check_rejections(device.get())) return 1;
    for (auto type : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F8_E4M3,
                       GGML_TYPE_Q8_0, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q4_0,
                       GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL }) {
        std::vector<float> expected, actual;
        const bool ok = scores(cpu.get(), type, false, expected) && scores(device.get(), type, true, actual) &&
                        allspark_compare(actual, expected).passed(1e-6);
        std::printf("LIGHTNING_INDEXER %s padded: %s\n", ggml_type_name(type), ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }
    return 0;
}
