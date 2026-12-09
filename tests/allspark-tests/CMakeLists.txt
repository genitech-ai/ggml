# Keep assertions enabled in release builds.
add_definitions(-UNDEBUG)

add_executable(test-allspark test-allspark.cpp)
target_link_libraries(test-allspark PRIVATE ggml)
add_test(NAME test-allspark-registration COMMAND $<TARGET_FILE:test-allspark> --registration-only)
set_property(TEST test-allspark-registration PROPERTY LABELS "backend")
set_property(TEST test-allspark-registration PROPERTY ENVIRONMENT "LLVM_PROFILE_FILE=test-allspark.profraw")

if (GGML_CPU)
    # The operator tests require an AllSpark device and use the CPU as a reference.
    add_executable(test-allspark-ops test-allspark-ops.cpp)
    target_link_libraries(test-allspark-ops PRIVATE ggml ggml-allspark)
    target_include_directories(test-allspark-ops PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
    target_include_directories(test-allspark-ops SYSTEM PRIVATE
        "${ALLSPARK_ACLIB_ROOT}/include"
        "${ALLSPARK_RUNTIME_INCLUDE_DIR}")
    add_executable(test-allspark-mul test-allspark-mul.cpp)
    target_link_libraries(test-allspark-mul PRIVATE ggml ggml-allspark)
    add_executable(test-allspark-sub test-allspark-sub.cpp)
    target_link_libraries(test-allspark-sub PRIVATE ggml ggml-allspark)
endif()
