cmake_minimum_required(VERSION 3.26)
project(vkslang VERSION 0.1.0 LANGUAGES CXX)

option(VKSLANG_BUILD_STREAM "Build vkstream DMA, VRAM cache, and N-D tiling library" ON)
option(VKSLANG_BUILD_DEMOS "Build standalone vkrt_demo and vkstream_demo executables" ${PROJECT_IS_TOP_LEVEL})
option(VKSLANG_INSTALL "Generate CMake install and find_package(vkslang) targets" ${PROJECT_IS_TOP_LEVEL})
option(VKSLANG_USE_OPENMP "Enable OpenMP parallel host memcpy in vkstream when available" ON)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
endif()

try_compile(VKSLANG_HAS_EXPLICIT_THIS
    SOURCE_FROM_CONTENT vkslang_check_explicit_this.cpp
    "struct S { template<typename Self> void f(this Self) {} }; int main() { S{}.f(); }\n"
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)
if(NOT VKSLANG_HAS_EXPLICIT_THIS)
    message(FATAL_ERROR
        "vkslang requires C++23 explicit object parameters (deducing this; GCC 14+ or Clang 18+). "
        "Detected: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}.")
endif()

find_package(Vulkan REQUIRED)
if(VKSLANG_BUILD_STREAM AND VKSLANG_USE_OPENMP)
    find_package(OpenMP QUIET)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkslang.cmake")
if(PROJECT_IS_TOP_LEVEL)
    message(STATUS "vkslang shader compile concurrency limit: ${VKSLANG_MAX_BUILD_JOBS} jobs")
endif()

set(_VKSLANG_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND _VKSLANG_WARN_FLAGS -Wall -Wextra -Wpedantic)
    if(PROJECT_IS_TOP_LEVEL)
        list(APPEND _VKSLANG_WARN_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O3> $<$<NOT:$<CONFIG:Debug>>:-march=native>)
    endif()
endif()

add_subdirectory(tools)
add_subdirectory(src)

if(VKSLANG_BUILD_DEMOS)
    add_subdirectory(examples)
endif()

if(VKSLANG_INSTALL)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/install.cmake")
endif()
