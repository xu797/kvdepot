cmake_minimum_required(VERSION 3.20)

project(kvdepot VERSION 0.1.0 LANGUAGES CXX)

option(KVDEPOT_BUILD_EXAMPLES "Build example programs" ON)
option(KVDEPOT_BUILD_BENCHMARKS "Build CPU microbenchmarks" OFF)
option(KVDEPOT_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KVDEPOT_ENABLE_CUDA "Build the optional CUDA transfer backend" OFF)
option(KVDEPOT_BUILD_PYTHON "Build the optional CPU-only Python binding" OFF)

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

if(KVDEPOT_BUILD_PYTHON)
    find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)
    find_package(pybind11 3.0 CONFIG REQUIRED)
    set_target_properties(kvdepot PROPERTIES POSITION_INDEPENDENT_CODE ON)
    pybind11_add_module(_kvdepot bindings/python.cpp)
    target_link_libraries(_kvdepot PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(_kvdepot)
endif()

if(KVDEPOT_ENABLE_CUDA)
    # Runtime copies need no kernels or CUDA language compilation. Keeping this
    # lookup conditional allows the core to build without any CUDA installation.
    find_package(CUDAToolkit REQUIRED)
    add_library(kvdepot_cuda cuda/cuda_transfer.cpp)
    add_library(kvdepot::cuda ALIAS kvdepot_cuda)
    target_link_libraries(kvdepot_cuda PUBLIC kvdepot::kvdepot CUDA::cudart)
    kvdepot_enable_warnings(kvdepot_cuda)
endif()

if(KVDEPOT_BUILD_EXAMPLES)
    add_executable(kvdepot_demo examples/hello.cpp)
    target_link_libraries(kvdepot_demo PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_demo)
    add_executable(kvdepot_prefix_demo examples/prefix.cpp)
    target_link_libraries(kvdepot_prefix_demo PRIVATE kvdepot::kvdepot)
    kvdepot_enable_warnings(kvdepot_prefix_demo)
    if(KVDEPOT_ENABLE_CUDA)
        add_executable(kvdepot_cuda_demo examples/cuda_roundtrip.cpp)
        target_link_libraries(kvdepot_cuda_demo PRIVATE kvdepot::cuda)
        kvdepot_enable_warnings(kvdepot_cuda_demo)
        add_executable(kvdepot_cache_demo examples/cache_lifecycle.cpp)
        target_link_libraries(kvdepot_cache_demo PRIVATE kvdepot::cuda)
        target_compile_definitions(kvdepot_cache_demo PRIVATE
            KVDEPOT_DEMO_BUILD_TYPE="$<CONFIG>"
            KVDEPOT_DEMO_COMPILER="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
        )
        kvdepot_enable_warnings(kvdepot_cache_demo)
    endif()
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
    if(KVDEPOT_ENABLE_CUDA)
        add_executable(kvdepot_cuda_tests tests/cuda_transfer_test.cpp)
        target_link_libraries(kvdepot_cuda_tests PRIVATE kvdepot::cuda)
        kvdepot_enable_warnings(kvdepot_cuda_tests)
        add_test(NAME kvdepot_cuda_tests COMMAND kvdepot_cuda_tests)
        set_tests_properties(kvdepot_cuda_tests PROPERTIES LABELS "cuda" TIMEOUT 120)
        if(KVDEPOT_BUILD_EXAMPLES)
            foreach(scenario IN ITEMS shared full miss)
                set(suffix_tokens 1)
                if(scenario STREQUAL "shared")
                    set(reuse_blocks 1)
                elseif(scenario STREQUAL "full")
                    set(reuse_blocks 3)
                    set(suffix_tokens 0)
                else()
                    set(reuse_blocks 0)
                endif()
                add_test(NAME kvdepot_lifecycle_${scenario} COMMAND kvdepot_cache_demo
                    --blocks 3 --reuse-blocks ${reuse_blocks} --block-tokens 4
                    --suffix-tokens ${suffix_tokens} --layers 2 --kv-heads 2 --head-dim 8 --rounds 2)
                set_tests_properties(kvdepot_lifecycle_${scenario}
                    PROPERTIES LABELS "cuda;lifecycle" TIMEOUT 120)
            endforeach()
            add_test(NAME kvdepot_lifecycle_invalid COMMAND kvdepot_cache_demo --block-tokens 0)
            set_tests_properties(kvdepot_lifecycle_invalid PROPERTIES WILL_FAIL TRUE)
        endif()
    endif()
    if(KVDEPOT_BUILD_BENCHMARKS)
        add_test(NAME kvdepot_benchmark_smoke COMMAND kvdepot_host_bench
            --blocks 4 --payload-bytes 64 --iterations 16 --rounds 1)
        add_test(NAME kvdepot_benchmark_invalid COMMAND kvdepot_host_bench --blocks 0)
        set_tests_properties(kvdepot_benchmark_invalid PROPERTIES WILL_FAIL TRUE)
    endif()
endif()
