#include "ggml.h"
#include "ggml-allspark.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>

static void print_test(ggml_backend_dev_t dev, const char * test, const char * status) {
    printf("AllSpark: test=%s backend=%s device=%s %s\n", test, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), status);
    fflush(stdout);
}

static bool test_invalid_devices(int count) {
    if (ggml_backend_is_allspark(nullptr)) {
        return false;
    }
    for (int device : { -1, count }) {
        ggml_backend_ptr backend(ggml_backend_allspark_init(device));
        char description[8] = "invalid";
        size_t free = 1, total = 1;
        ggml_backend_allspark_get_device_description(device, description, sizeof(description));
        ggml_backend_allspark_get_device_memory(device, &free, &total);
        if (backend || ggml_backend_allspark_buffer_type(device) || description[0] != '\0' || free != 0 || total != 0) {
            return false;
        }
    }
    return true;
}

static bool test_device_api(int device, ggml_backend_dev_t dev) {
    const char * expected = ggml_backend_dev_description(dev);
    char description[64];
    ggml_backend_allspark_get_device_description(device, description, sizeof(description));
    if (strcmp(description, expected) != 0) {
        return false;
    }

    char truncated[6] = {};
    truncated[5] = 'x';
    ggml_backend_allspark_get_device_description(device, truncated, 5);
    if (strncmp(truncated, expected, 4) != 0 || truncated[4] != '\0' || truncated[5] != 'x') {
        return false;
    }
    char single = 'x';
    ggml_backend_allspark_get_device_description(device, &single, 0);
    ggml_backend_allspark_get_device_description(device, nullptr, 0);
    if (single != 'x') {
        return false;
    }
    ggml_backend_allspark_get_device_description(device, &single, 1);
    if (single != '\0') {
        return false;
    }

    size_t free, total, dev_free, dev_total;
    ggml_backend_allspark_get_device_memory(device, &free, &total);
    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
    // The available memory may change between calls; the total should remain the same.
    return free <= total && dev_free <= dev_total && total == dev_total &&
        ggml_backend_allspark_buffer_type(device) == ggml_backend_dev_buffer_type(dev);
}

int main(int argc, char ** argv) {
    bool registration_only = false;
    if (argc == 2 && strcmp(argv[1], "--registration-only") == 0) {
        registration_only = true;
    } else if (argc != 1) {
        fprintf(stderr, "usage: %s [--registration-only]\n", argv[0]);
        return 1;
    }

    printf("AllSpark: test=registry backend=AllSpark begin\n");
    fflush(stdout);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("AllSpark");
    if (!reg || reg != ggml_backend_allspark_reg() || reg != ggml_backend_allspark_reg()) {
        fprintf(stderr, "AllSpark registry is missing or unstable\n");
        return 1;
    }
    printf("AllSpark: test=registry backend=%s passed\n", ggml_backend_reg_name(reg));
    fflush(stdout);

    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return 1;
    }
    ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    ggml_tensor * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    ggml_tensor * add = ggml_add(ctx.get(), a, b);
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, add);

    const size_t count = ggml_backend_reg_dev_count(reg);
    if (ggml_backend_allspark_get_device_count() != (int) count || !test_invalid_devices((int) count)) {
        fprintf(stderr, "AllSpark public API device enumeration or invalid-device handling failed\n");
        return 1;
    }
    printf("AllSpark: test=public-api-invalid-device passed\n");
    if (count == 0) {
        fprintf(stderr, "AllSpark: no devices; device initialization was not tested\n");
        return registration_only ? 0 : 1;
    }

    for (size_t i = 0; i < count; i++) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        const char * name = ggml_backend_dev_name(dev);
        print_test(dev, "device-registration", "begin");
        char expected[64];
        snprintf(expected, sizeof(expected), "allspark:%zu", i);
        if (strcmp(name, expected) != 0 || ggml_backend_dev_by_name(name) != dev ||
            ggml_backend_dev_backend_reg(dev) != reg) {
            print_test(dev, "device-registration", "failed");
            return 1;
        }
        print_test(dev, "device-registration", "passed");

        print_test(dev, "device-properties", "begin");
        snprintf(expected, sizeof(expected), "AllSpark GX815P device %zu", i);
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        if (strcmp(props.name, name) != 0 ||
            strcmp(props.description, expected) != 0 ||
            strcmp(props.description, ggml_backend_dev_description(dev)) != 0 ||
            props.type != GGML_BACKEND_DEVICE_TYPE_GPU || props.memory_free > props.memory_total ||
            !props.caps.async || props.caps.host_buffer || props.caps.buffer_from_host_ptr ||
            props.caps.events || props.caps.mmap_support || ggml_backend_event_new(dev) != nullptr) {
            print_test(dev, "device-properties", "failed");
            return 1;
        }
        print_test(dev, "device-properties", "passed");

        print_test(dev, "public-api-device", "begin");
        if (!test_device_api((int) i, dev)) {
            print_test(dev, "public-api-device", "failed");
            return 1;
        }
        print_test(dev, "public-api-device", "passed");

        print_test(dev, "capabilities", "begin");
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (!buft || buft != ggml_backend_dev_buffer_type(dev) || ggml_backend_buft_get_device(buft) != dev ||
            ggml_backend_buft_is_host(buft) || !ggml_backend_dev_supports_buft(dev, buft) ||
            !ggml_backend_dev_supports_op(dev, add)) {
            print_test(dev, "capabilities", "failed");
            return 1;
        }
        for (size_t j = 0; j < count; j++) {
            if (j != i && ggml_backend_dev_supports_buft(dev, ggml_backend_dev_buffer_type(ggml_backend_reg_dev_get(reg, j)))) {
                fprintf(stderr, "AllSpark unexpectedly accepted another device's buffer type\n");
                return 1;
            }
        }
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu && ggml_backend_dev_supports_buft(dev, ggml_backend_dev_buffer_type(cpu))) {
            fprintf(stderr, "AllSpark unexpectedly accepted a CPU buffer type\n");
            return 1;
        }
        print_test(dev, "capabilities", "passed");
        if (registration_only) {
            print_test(dev, "initialization", "skipped (registration-only)");
            printf("AllSpark: registration passed for %s (%s); initialization was not tested\n", name, props.description);
            continue;
        }

        if (cpu) {
            ggml_backend_ptr cpu_backend(ggml_backend_dev_init(cpu, nullptr));
            if (!cpu_backend || ggml_backend_is_allspark(cpu_backend.get())) {
                print_test(dev, "public-api-backend-type", "failed");
                return 1;
            }
        }

        print_test(dev, "reject-unsupported-target", "begin");
        ggml_backend_ptr unsupported(ggml_backend_dev_init(dev, "target=unsupported"));
        if (unsupported) {
            print_test(dev, "reject-unsupported-target", "failed");
            return 1;
        }
        print_test(dev, "reject-unsupported-target", "passed");

        print_test(dev, "pool-parameters", "begin");
        for (const char * invalid : { "pool_cache_limit_mib=-1", "pool_cache_limit_mib=+1", "pool_cache_limit_mib=",
                "pool_cache_limit_mib=1.5", "pool_cache_limit_mib=18446744073709551615", "pool_cache_limit_mib=18446744073709551616",
                "pool_cache_limit_mib=1,pool_cache_limit_mib=2", "target=GX815P,target=GX815P", "target=GX815P,",
                "unknown=1", "pool_cache_limit_mib=1,target=unsupported" }) {
            ggml_backend_ptr rejected(ggml_backend_dev_init(dev, invalid));
            if (rejected) {
                print_test(dev, "pool-parameters", "failed");
                return 1;
            }
        }
        for (const char * valid : { "", "pool_cache_limit_mib=0", "target=GX815P,pool_cache_limit_mib=64",
                "pool_cache_limit_mib=1,target=GX815P" }) {
            ggml_backend_ptr configured(ggml_backend_dev_init(dev, valid));
            if (!configured) {
                print_test(dev, "pool-parameters", "failed");
                return 1;
            }
        }
        print_test(dev, "pool-parameters", "passed");

        print_test(dev, "initialization", "begin");
        ggml_backend_ptr backend(ggml_backend_allspark_init((int) i));
        ggml_backend_ptr backend_other(ggml_backend_dev_init(dev, "target=GX815P"));
        if (!backend || !backend_other || backend.get() == backend_other.get() ||
            !ggml_backend_is_allspark(backend.get()) || !ggml_backend_is_allspark(backend_other.get()) ||
            ggml_backend_get_device(backend.get()) != dev ||
            ggml_backend_get_device(backend_other.get()) != dev ||
            ggml_backend_get_default_buffer_type(backend.get()) != buft ||
            ggml_backend_get_default_buffer_type(backend_other.get()) != buft ||
            strcmp(ggml_backend_name(backend.get()), name) != 0) {
            print_test(dev, "initialization", "failed");
            return 1;
        }
        print_test(dev, "initialization", "passed");
        print_test(dev, "synchronize", "begin");
        ggml_backend_synchronize(backend.get());
        ggml_backend_synchronize(backend_other.get());
        print_test(dev, "synchronize", "passed");
        print_test(dev, "backend-lifetime", "begin");
        backend.reset();
        ggml_backend_synchronize(backend_other.get());
        backend_other.reset();
        print_test(dev, "backend-lifetime", "passed");
        printf("AllSpark: registration and initialization passed for %s (%s)\n", name, props.description);
    }
    if (std::getenv("GGML_ALLSPARK_DUMP_MAPS")) {
        // Capture the test process itself while its backend libraries are still loaded.
        std::ifstream maps("/proc/self/maps");
        std::ofstream("device-init.maps") << maps.rdbuf();
    }
    return 0;
}
