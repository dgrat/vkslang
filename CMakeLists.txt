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

find_package(Vulkan REQUIRED)
if(VKSLANG_BUILD_STREAM AND VKSLANG_USE_OPENMP)
    find_package(OpenMP QUIET)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_slots.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/slang.cmake")

if(PROJECT_IS_TOP_LEVEL)
    set(VKSLANG_MAX_JOBS "0" CACHE STRING "Max concurrent C++/Slang compile jobs (0 = auto, capped at 8)")
    limit_build_slots(MAX_JOBS "${VKSLANG_MAX_JOBS}" CAP 8 OUT_JOBS _VKSLANG_MAX_JOBS)
    message(STATUS "vkslang build concurrency limit: ${_VKSLANG_MAX_JOBS} slots (override via -DVKSLANG_MAX_JOBS=N)")
endif()

set(_VKSLANG_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    list(APPEND _VKSLANG_WARN_FLAGS -Wall -Wextra -Wpedantic)
    if(PROJECT_IS_TOP_LEVEL)
        list(APPEND _VKSLANG_WARN_FLAGS $<$<NOT:$<CONFIG:Debug>>:-O3> $<$<NOT:$<CONFIG:Debug>>:-march=native>)
    endif()
endif()

# Standalone SPIR-V reflection tool generating strongly-typed C++23 KernelSpec headers.
add_executable(spv_header_gen tools/spv_header_gen.cpp)
add_executable(vkslang::spv_header_gen ALIAS spv_header_gen)
target_compile_features(spv_header_gen PRIVATE cxx_std_23)
target_compile_options(spv_header_gen PRIVATE ${_VKSLANG_WARN_FLAGS})

# Core Vulkan 1.3 compute runtime (strict Vulkan header firewall inside src/vkrt/).
add_library(vkrt STATIC
    src/vkrt/buffer.cpp
    src/vkrt/device.cpp
    src/vkrt/profiler.cpp
)
add_library(vkslang::vkrt ALIAS vkrt)
target_compile_features(vkrt PUBLIC cxx_std_23)
target_compile_options(vkrt PRIVATE ${_VKSLANG_WARN_FLAGS})
target_include_directories(vkrt
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/vkrt
)
target_link_libraries(vkrt PRIVATE Vulkan::Vulkan)

set(_VKSLANG_INSTALL_TARGETS spv_header_gen vkrt)

# Optional VRAM streaming, caching, and N-D tiling library over vkrt.
if(VKSLANG_BUILD_STREAM)
    add_library(vkstream STATIC
        src/vkstream/dma_pipe.cpp
        src/vkstream/stream_cache.cpp
    )
    add_library(vkslang::vkstream ALIAS vkstream)
    target_compile_features(vkstream PUBLIC cxx_std_23)
    target_compile_options(vkstream PRIVATE ${_VKSLANG_WARN_FLAGS})
    target_include_directories(vkstream
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(vkstream PUBLIC vkrt)
    if(VKSLANG_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(vkstream PRIVATE OpenMP::OpenMP_CXX)
    endif()
    list(APPEND _VKSLANG_INSTALL_TARGETS vkstream)
endif()

# Standalone examples.
if(VKSLANG_BUILD_DEMOS)
    add_slang_library(vkrt_demo_shaders
        ROOT "${CMAKE_CURRENT_SOURCE_DIR}/examples/vkrt_demo"
        SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/examples/vkrt_demo/demo.slang"
    )
    add_kernel(vkrt_demo_shaders demo_axpby)

    add_executable(vkrt_demo examples/vkrt_demo/demo.cpp)
    target_compile_options(vkrt_demo PRIVATE ${_VKSLANG_WARN_FLAGS})
    target_link_libraries(vkrt_demo PRIVATE vkslang::vkrt vkrt_demo_shaders)

    if(VKSLANG_BUILD_STREAM)
        add_executable(vkstream_demo examples/vkstream_demo/demo.cpp)
        target_compile_options(vkstream_demo PRIVATE ${_VKSLANG_WARN_FLAGS})
        target_link_libraries(vkstream_demo PRIVATE vkslang::vkstream)
    endif()
endif()

# Install and CMake package export (find_package(vkslang)).
if(VKSLANG_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    set(_VKSLANG_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/vkslang")

    install(TARGETS ${_VKSLANG_INSTALL_TARGETS}
        EXPORT vkslangTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )

    install(DIRECTORY include/vkrt DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    if(VKSLANG_BUILD_STREAM)
        install(DIRECTORY include/vkstream DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
    endif()

    install(FILES
        cmake/build_slots.cmake
        cmake/slang.cmake
        cmake/slang_index.cmake
        cmake/slang_compile.cmake
        DESTINATION "${_VKSLANG_CMAKE_DIR}"
    )
    install(PROGRAMS
        cmake/limit_jobs.sh
        DESTINATION "${_VKSLANG_CMAKE_DIR}"
    )

    install(EXPORT vkslangTargets
        FILE vkslangTargets.cmake
        NAMESPACE vkslang::
        DESTINATION "${_VKSLANG_CMAKE_DIR}"
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkslangConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/vkslangConfig.cmake"
        INSTALL_DESTINATION "${_VKSLANG_CMAKE_DIR}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/vkslangConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/vkslangConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/vkslangConfigVersion.cmake"
        DESTINATION "${_VKSLANG_CMAKE_DIR}"
    )
endif()
