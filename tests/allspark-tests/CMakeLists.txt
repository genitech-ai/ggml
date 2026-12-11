# Keep assertions enabled in release builds.
add_definitions(-UNDEBUG)

add_executable(test-allspark test-allspark.cpp)
target_link_libraries(test-allspark PRIVATE ggml)
add_test(NAME test-allspark-registration COMMAND $<TARGET_FILE:test-allspark> --registration-only)
set_property(TEST test-allspark-registration PROPERTY LABELS "backend")
set_property(TEST test-allspark-registration PROPERTY ENVIRONMENT "LLVM_PROFILE_FILE=test-allspark.profraw")

if (GGML_CPU)
    add_executable(test-allspark-sum-rows test-allspark-sum-rows.cpp)
    target_link_libraries(test-allspark-sum-rows PRIVATE ggml ggml-allspark)
    add_executable(test-allspark-cumsum test-allspark-cumsum.cpp)
    target_link_libraries(test-allspark-cumsum PRIVATE ggml ggml-allspark)
    add_executable(test-allspark-repeat test-allspark-repeat.cpp)
    target_link_libraries(test-allspark-repeat PRIVATE ggml ggml-allspark)
    # The operator tests require an AllSpark device and use the CPU as a reference.
    file(GLOB allspark_test_sources LIST_DIRECTORIES false RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
        CONFIGURE_DEPENDS "*.cpp")
    list(REMOVE_ITEM allspark_test_sources test-allspark.cpp test-allspark-sum-rows.cpp test-allspark-cumsum.cpp test-allspark-repeat.cpp)
    foreach(test_source IN LISTS allspark_test_sources)
        string(REGEX REPLACE "\\.cpp$" "" test_target "${test_source}")
        add_executable(${test_target} "${test_source}")
        target_link_libraries(${test_target} PRIVATE ggml ggml-allspark)
        if (test_target STREQUAL "test-allspark-add" OR test_target STREQUAL "test-allspark-backend")
            target_include_directories(${test_target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../src")
            target_include_directories(${test_target} SYSTEM PRIVATE
                "${ALLSPARK_ACLIB_ROOT}/include"
                "${ALLSPARK_RUNTIME_INCLUDE_DIR}")
        endif()
    endforeach()
endif()
