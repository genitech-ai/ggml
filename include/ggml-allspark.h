#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// backend API

/**
 * @brief Initializes an AllSpark backend for a specified device.
 *
 * Uses the default GX815P backend parameters. The caller releases the returned
 * backend with ggml_backend_free.
 *
 * @param device The zero-based device index.
 * @return The initialized backend, or NULL on failure.
 *
 * @note Use ggml_backend_dev_init to supply custom backend parameters.
 * With GGML_ALLSPARK_USE_GRAPH, graph=on enables single-stream replay for
 * compatible device operations. graph=off overrides GGML_ALLSPARK_GRAPH=on.
 * graph_cache_capacity limits the number of cached graphs (default 4).
 * Set it to zero to disable replay. Cached and in-flight graphs retain their
 * workspace addresses even when the pool trims idle blocks.
 * @note After ggml_backend_graph_compute_async, synchronize the backend before
 * directly reading, overwriting or freeing buffers used by the graph.
 */
GGML_BACKEND_API ggml_backend_t ggml_backend_allspark_init(int device);

/**
 * @brief Checks whether a backend belongs to AllSpark.
 *
 * @param backend The backend instance, which may be NULL.
 * @return True for an AllSpark backend, false otherwise.
 */
GGML_BACKEND_API bool ggml_backend_is_allspark(ggml_backend_t backend);

// device buffer

/**
 * @brief Retrieves the AllSpark buffer type for a specified device.
 *
 * The buffer type is owned by the shared registry.
 *
 * @param device The zero-based device index.
 * @return The device buffer type, or NULL for an invalid or unavailable device.
 */
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_allspark_buffer_type(int device);

// device information

/**
 * @brief Retrieves the number of available AllSpark devices.
 *
 * @return The registered device count, or zero if the registry is unavailable.
 */
GGML_BACKEND_API int ggml_backend_allspark_get_device_count(void);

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
GGML_BACKEND_API void ggml_backend_allspark_get_device_description(int device, char * description, size_t description_size);

/**
 * @brief Queries the free and total device memory in bytes.
 *
 * Both output pointers must be valid. Both sizes are zero on failure or for an
 * invalid device.
 *
 * @param device The zero-based device index.
 * @param free Pointer to the free memory size.
 * @param total Pointer to the total memory size.
 */
GGML_BACKEND_API void ggml_backend_allspark_get_device_memory(int device, size_t * free, size_t * total);

// backend registry

/**
 * @brief Retrieves the shared AllSpark backend registry.
 *
 * The registry owns the registered devices and their buffer types.
 *
 * @return The shared registry, or NULL if initialization failed.
 */
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_allspark_reg(void);

#ifdef __cplusplus
}
#endif
