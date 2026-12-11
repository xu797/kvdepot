cmake_minimum_required(VERSION 3.20)

project(kvdepot VERSION 0.1.0 LANGUAGES CXX)

option(KVDEPOT_BUILD_EXAMPLES "Build example programs" ON)
option(KVDEPOT_BUILD_BENCHMARKS "Build CPU microbenchmarks" OFF)
option(KVDEPOT_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(KVDEPOT_ENABLE_SANITIZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR MSVC)
        message(FATAL_ERROR "Sanitizers require GCC or Clang with a Unix-style toolchain")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

function(kvdepot_enable_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
    endif()
endfunction()

add_library(kvdepot src/host_store.cpp src/prefix.cpp src/types.cpp src/version.cpp)
add_library(kvdepot::kvdepot ALIAS kvdepot)

target_compile_features(kvdepot PUBLIC cxx_std_20)
target_include_directories(
    kvdepot
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

kvdepot_enable_warnings(kvdepot)

if(KVDEPOT_BUILD_EXAMPLES)
    add_executable(kvdepot_demo examples/hello.cpp)
    target_link_libraries(kvdepot_demo PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_demo)
    add_executable(kvdepot_prefix_demo examples/prefix.cpp)
    target_link_libraries(kvdepot_prefix_demo PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_prefix_demo)
endif()

if(KVDEPOT_BUILD_BENCHMARKS)
    add_executable(kvdepot_host_bench benchmarks/host_store_bench.cpp)
    target_link_libraries(kvdepot_host_bench PRIVATE kvdepot::kvdepot)
    target_compile_definitions(kvdepot_host_bench PRIVATE
        KVDEPOT_BENCH_BUILD_TYPE="$<CONFIG>"
        KVDEPOT_BENCH_COMPILER="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
    )
    kvdepot_enable_warnings(kvdepot_host_bench)
endif()

include(CTest)

if(BUILD_TESTING)
    add_executable(kvdepot_tests tests/test_main.cpp)
    target_link_libraries(kvdepot_tests PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_tests)
    add_test(NAME kvdepot_tests COMMAND kvdepot_tests)
    add_executable(kvdepot_prefix_tests tests/prefix_test.cpp)
    target_link_libraries(kvdepot_prefix_tests PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_prefix_tests)
    add_test(NAME kvdepot_prefix_tests COMMAND kvdepot_prefix_tests)
    add_executable(kvdepot_contract_tests tests/host_store_contract_test.cpp)
    target_link_libraries(kvdepot_contract_tests PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_contract_tests)
    add_test(NAME kvdepot_contract_tests COMMAND kvdepot_contract_tests)
    if(KVDEPOT_BUILD_BENCHMARKS)
        add_test(NAME kvdepot_benchmark_smoke COMMAND kvdepot_host_bench
            --blocks 4 --payload-bytes 64 --iterations 16 --rounds 1)
        add_test(NAME kvdepot_benchmark_invalid COMMAND kvdepot_host_bench --blocks 0)
        set_tests_properties(kvdepot_benchmark_invalid PROPERTIES WILL_FAIL TRUE)
    endif()
endif()
