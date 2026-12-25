# Keep assertions enabled in release builds.
add_definitions(-UNDEBUG)

add_executable(test-allspark test-allspark.cpp)
target_link_libraries(test-allspark PRIVATE ggml)
add_test(NAME test-allspark-registration COMMAND $<TARGET_FILE:test-allspark> --registration-only)
set_property(TEST test-allspark-registration PROPERTY LABELS "backend")
set_property(TEST test-allspark-registration PROPERTY ENVIRONMENT "LLVM_PROFILE_FILE=test-allspark.profraw")

if (GGML_CPU)
    # The operator tests require an AllSpark device and use the CPU as a reference.
    file(GLOB allspark_test_sources LIST_DIRECTORIES false RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
        CONFIGURE_DEPENDS "*.cpp")
    list(REMOVE_ITEM allspark_test_sources test-allspark.cpp)
    foreach(test_source IN LISTS allspark_test_sources)
        string(REGEX REPLACE "\\.cpp$" "" test_target "${test_source}")
        add_executable(${test_target} "${test_source}")
        target_link_libraries(${test_target} PRIVATE ggml ggml-allspark)
        if (test_target MATCHES "^test-allspark-(add|mul|backend|graph|div|abs|neg|sgn|clamp|sigmoid|silu|softplus|gelu|exp|rope|cos|sqr|sin|leaky-relu|tanh|elu|hardswish|gelu-erf|floor|ceil|trunc|round|expm1|relu|l2-norm|hardsigmoid)$")
            target_include_directories(${test_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
            target_include_directories(${test_target} SYSTEM PRIVATE
                "${ALLSPARK_ACLIB_ROOT}/include"
                "${ALLSPARK_RUNTIME_INCLUDE_DIR}")
            if (GGML_ALLSPARK_USE_GRAPH)
                target_compile_definitions(${test_target} PRIVATE GGML_ALLSPARK_USE_GRAPH)
            endif()
        endif()
    endforeach()
endif()
