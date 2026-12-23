if (GGML_BACKEND_DL)
    message(FATAL_ERROR "AllSpark: dynamic backend loading is not supported; use GGML_BACKEND_DL=OFF")
endif()

if (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "AllSpark: only Linux is supported")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ALLSPARK_SYSTEM_PROCESSOR)
if (NOT ALLSPARK_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|aarch64|arm64)$")
    message(FATAL_ERROR "AllSpark: unsupported target architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()

option(GGML_ALLSPARK_USE_GRAPH "Enable AllSpark Runtime graph capture and replay" OFF)

set(ALLSPARK_ACLIB_ROOT    "" CACHE PATH     "AllSpark ACLIB SDK root directory")
set(ALLSPARK_ACLIB_LIBRARY "" CACHE FILEPATH "AllSpark ACLIB libop.so for the target architecture")
set(ALLSPARK_RUNTIME_ROOT "" CACHE PATH     "AllSpark Runtime SDK or IDK root directory")

if (NOT ALLSPARK_ACLIB_ROOT OR NOT ALLSPARK_ACLIB_LIBRARY OR NOT ALLSPARK_RUNTIME_ROOT)
    message(FATAL_ERROR "AllSpark: set ALLSPARK_ACLIB_ROOT, ALLSPARK_ACLIB_LIBRARY and ALLSPARK_RUNTIME_ROOT")
endif()

unset(ALLSPARK_RUNTIME_INCLUDE_DIR CACHE)
find_path(ALLSPARK_RUNTIME_INCLUDE_DIR
    NAMES rt/interface_device.h
    HINTS "${ALLSPARK_RUNTIME_ROOT}"
    PATH_SUFFIXES include/runtime_api include/cca/include include inc/cca/include
    NO_DEFAULT_PATH)
mark_as_advanced(ALLSPARK_RUNTIME_INCLUDE_DIR)
if (NOT ALLSPARK_RUNTIME_INCLUDE_DIR)
    message(FATAL_ERROR "AllSpark: Runtime headers not found under ${ALLSPARK_RUNTIME_ROOT}; expected include/runtime_api, include/cca/include, include or inc/cca/include")
endif()

set(ALLSPARK_INCLUDE_DIRS
    "${ALLSPARK_ACLIB_ROOT}/include"
    "${ALLSPARK_RUNTIME_INCLUDE_DIR}")
set(ALLSPARK_RUNTIME_LIBRARY "${ALLSPARK_RUNTIME_ROOT}/lib/libruntime.so")

foreach(header op_api.h op_attrs.h op_types.h)
    if (NOT EXISTS "${ALLSPARK_ACLIB_ROOT}/include/${header}")
        message(FATAL_ERROR "AllSpark: missing ACLIB header: ${ALLSPARK_ACLIB_ROOT}/include/${header}")
    endif()
endforeach()
foreach(header interface_device.h interface_stream.h interface_memory.h interface_error.h)
    if (NOT EXISTS "${ALLSPARK_RUNTIME_INCLUDE_DIR}/rt/${header}")
        message(FATAL_ERROR "AllSpark: missing Runtime header: ${ALLSPARK_RUNTIME_INCLUDE_DIR}/rt/${header}")
    endif()
endforeach()
foreach(library "${ALLSPARK_ACLIB_LIBRARY}" "${ALLSPARK_RUNTIME_LIBRARY}")
    if (NOT EXISTS "${library}" OR IS_DIRECTORY "${library}")
        message(FATAL_ERROR "AllSpark: missing SDK library: ${library}")
    endif()
endforeach()

function(ggml_allspark_check_sdk)
    include(CheckCXXSourceCompiles)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_REQUIRED_INCLUDES ${ALLSPARK_INCLUDE_DIRS})
    set(CMAKE_REQUIRED_LIBRARIES "${ALLSPARK_ACLIB_LIBRARY}" "${ALLSPARK_RUNTIME_LIBRARY}")
    set(CMAKE_REQUIRED_LINK_OPTIONS "-Wl,-rpath-link,${ALLSPARK_RUNTIME_ROOT}/lib")
    unset(GGML_ALLSPARK_SDK_LINKS CACHE)
    check_cxx_source_compiles([[
        #include <op_api.h>
        #define RT_GET_DEVICE_INTERFACES
        #include <rt/interface_device.h>
        #define RT_GET_STREAM_INTERFACES
        #include <rt/interface_stream.h>
        #define RT_GET_MEMORY_INTERFACES
        #include <rt/interface_memory.h>
        int main() {
            int count = 0;
            rtGetDeviceCount(&count);
            rtDeviceProp props{};
            rtGetDeviceProperties(&props, 0);
            rtSetDevice(0);
            size_t free = 0, total = 0;
            rtMemGetInfo(&free, &total);
            rtStream_t stream = nullptr;
            rtStreamCreate(&stream);
            rtStreamSynchronize(stream);
            rtStreamDestroy(stream);
            void * data = nullptr;
            rtMalloc(&data, 32);
            rtMemcpy(data, data, 0, rtMemcpyDeviceToDevice);
            rtMemcpyAsync(data, data, 0, rtMemcpyDeviceToDevice, stream);
            rtMemset(data, 0, 0);
            rtFree(data);
            using namespace allspark::aclib;
            Context context;
            auto check_op = [](auto & op) {
                int64_t bytes = 0;
                op.GetWorkspaceSize(bytes);
                op.SetWorkspace(nullptr);
                op.ExecutorASync();
            };
            AddOp add({}, {}, AddAttrs(1.0), context);
            AddOp_ inplace({}, {}, AddAttrs(1.0), context);
            MulOp mul({}, {}, MulAttrs{}, context);
            MulOp_ mul_inplace({}, {}, MulAttrs{}, context);
            DivOp div(MixedInputs{}, {}, DivAttrs(std::nullopt), context);
            DivTrueOp div_true({}, {}, DivTrueAttrs{}, context);
            AbsOp abs({}, {}, AbsAttrs{}, context);
            ClampOp clamp({}, {}, ClampAttrs(-1.0, 1.0), context);
            RopeOp rope({}, {}, RopeAttrs(false, 1, 2), context);
            check_op(rope);
            check_op(add);
            check_op(inplace);
            check_op(mul);
            check_op(mul_inplace);
            check_op(div);
            check_op(div_true);
            check_op(abs);
            check_op(clamp);
            return 0;
        }
    ]] GGML_ALLSPARK_SDK_LINKS)
    if (NOT GGML_ALLSPARK_SDK_LINKS)
        message(FATAL_ERROR "AllSpark: SDK compile/link check failed; check ACLIB AddOp/AddOp_, MulOp/MulOp_, DivOp/DivTrueOp, AbsOp, ClampOp and RopeOp support, target architecture, ABI and Runtime dependencies in the CMake error log")
    endif()

    if (GGML_ALLSPARK_USE_GRAPH)
        unset(GGML_ALLSPARK_GRAPH_LINKS CACHE)
        check_cxx_source_compiles([[
            #define RT_GET_MEMORY_TYPES
            #include <rt/interface_memory.h>
            #define RT_GET_EVENT_INTERFACES
            #include <rt/interface_event.h>
            #define RT_GET_GRAPH_INTERFACES
            #include <rt/interface_graph.h>
            int main() {
                rtStream_t stream = nullptr;
                rtGraph_t graph = nullptr;
                rtGraphExec_t exec = nullptr;
                rtStreamBeginCapture(stream);
                rtStreamEndCapture(stream, &graph);
                rtGraphInstantiate(&exec, graph);
                rtEvent_t event = nullptr;
                rtEventCreate(&event);
                rtEventRecord(event, stream);
                rtGraphLaunch(exec, stream);
                rtEventDestroy(event);
                rtGraphExecDestroy(exec);
                rtGraphDestroy(graph);
                return 0;
            }
        ]] GGML_ALLSPARK_GRAPH_LINKS)
        if (NOT GGML_ALLSPARK_GRAPH_LINKS)
            message(FATAL_ERROR "AllSpark: GGML_ALLSPARK_USE_GRAPH requires Runtime graph capture, replay and event APIs")
        endif()
    endif()
endfunction()

ggml_allspark_check_sdk()

ggml_add_backend_library(ggml-allspark
    ggml-allspark.cpp
    op_tensor.cpp
    op_tensor.h
    allspark_ops.cpp
    allspark_ops.h
    common.h)

if (GGML_ALLSPARK_USE_GRAPH)
    target_compile_definitions(ggml-allspark PRIVATE GGML_ALLSPARK_USE_GRAPH)
endif()

target_compile_features(ggml-allspark PRIVATE cxx_std_17)
target_include_directories(ggml-allspark SYSTEM PRIVATE ${ALLSPARK_INCLUDE_DIRS})
target_link_libraries(ggml-allspark PRIVATE "${ALLSPARK_ACLIB_LIBRARY}" "${ALLSPARK_RUNTIME_LIBRARY}")
target_link_options(ggml-allspark PRIVATE "-Wl,-rpath-link,${ALLSPARK_RUNTIME_ROOT}/lib")

# Resolve ggml-base in the installed library directory or the parent build directory.
set_target_properties(ggml-allspark PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN;$ORIGIN/.."
    INSTALL_RPATH_USE_LINK_PATH FALSE)

message(STATUS "AllSpark: ACLIB library: ${ALLSPARK_ACLIB_LIBRARY}")
message(STATUS "AllSpark: Runtime headers: ${ALLSPARK_RUNTIME_INCLUDE_DIR}")
message(STATUS "AllSpark: Runtime library: ${ALLSPARK_RUNTIME_LIBRARY}")
