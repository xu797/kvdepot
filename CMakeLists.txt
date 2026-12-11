cmake_minimum_required(VERSION 3.20)

project(kvdepot VERSION 0.1.0 LANGUAGES CXX)

option(KVDEPOT_BUILD_EXAMPLES "Build example programs" ON)

add_library(kvdepot src/host_store.cpp src/prefix.cpp src/types.cpp src/version.cpp)
add_library(kvdepot::kvdepot ALIAS kvdepot)

target_compile_features(kvdepot PUBLIC cxx_std_20)
target_include_directories(
    kvdepot
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(kvdepot PRIVATE /W4 /permissive-)
else()
    target_compile_options(kvdepot PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
endif()

if(KVDEPOT_BUILD_EXAMPLES)
    add_executable(kvdepot_demo examples/hello.cpp)
    target_link_libraries(kvdepot_demo PRIVATE kvdepot::kvdepot)
    add_executable(kvdepot_prefix_demo examples/prefix.cpp)
    target_link_libraries(kvdepot_prefix_demo PRIVATE kvdepot::kvdepot)
endif()

include(CTest)

if(BUILD_TESTING)
    add_executable(kvdepot_tests tests/test_main.cpp)
    target_link_libraries(kvdepot_tests PRIVATE kvdepot::kvdepot)
    add_test(NAME kvdepot_tests COMMAND kvdepot_tests)
    add_executable(kvdepot_prefix_tests tests/prefix_test.cpp)
    target_link_libraries(kvdepot_prefix_tests PRIVATE kvdepot::kvdepot)
    add_test(NAME kvdepot_prefix_tests COMMAND kvdepot_prefix_tests)
endif()
