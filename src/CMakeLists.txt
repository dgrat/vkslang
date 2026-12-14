include(GNUInstallDirs)

# Core Vulkan 1.3 compute runtime with a strict Vulkan header firewall.
add_library(vkrt STATIC
    vkrt/buffer.cpp
    vkrt/device.cpp
    vkrt/profiler.cpp
)
add_library(vkslang::vkrt ALIAS vkrt)
set_target_properties(vkrt PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(vkrt PUBLIC cxx_std_23)
target_compile_options(vkrt PRIVATE ${_VKSLANG_WARN_FLAGS})
target_include_directories(vkrt
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/vkrt
)
target_link_libraries(vkrt PRIVATE Vulkan::Vulkan)

if(VKSLANG_BUILD_STREAM)
    add_library(vkstream STATIC
        vkstream/dma_pipe.cpp
        vkstream/stream_cache.cpp
    )
    add_library(vkslang::vkstream ALIAS vkstream)
    set_target_properties(vkstream PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_features(vkstream PUBLIC cxx_std_23)
    target_compile_options(vkstream PRIVATE ${_VKSLANG_WARN_FLAGS})
    target_include_directories(vkstream
        PUBLIC
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(vkstream PUBLIC vkrt)
    if(VKSLANG_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(vkstream PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()
