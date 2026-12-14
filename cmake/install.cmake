include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(_VKSLANG_INSTALL_TARGETS spv_header_gen vkrt)
if(VKSLANG_BUILD_STREAM)
    list(APPEND _VKSLANG_INSTALL_TARGETS vkstream)
endif()

if(VKSLANG_BUILD_STREAM AND VKSLANG_USE_OPENMP AND OpenMP_CXX_FOUND)
    set(_VKSLANG_NEEDS_OPENMP ON)
else()
    set(_VKSLANG_NEEDS_OPENMP OFF)
endif()

set(_VKSLANG_INSTALL_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/vkslang")

install(TARGETS ${_VKSLANG_INSTALL_TARGETS}
    EXPORT vkslangTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/vkrt" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
if(VKSLANG_BUILD_STREAM)
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/vkstream" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()

install(FILES
    "${PROJECT_SOURCE_DIR}/cmake/vkslang.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/vkrt.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/index_slang_sources.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/compile_slang_shader.cmake"
    DESTINATION "${_VKSLANG_INSTALL_CMAKE_DIR}"
)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/cmake/internal" DESTINATION "${_VKSLANG_INSTALL_CMAKE_DIR}")

install(EXPORT vkslangTargets
    FILE vkslangTargets.cmake
    NAMESPACE vkslang::
    DESTINATION "${_VKSLANG_INSTALL_CMAKE_DIR}"
)

configure_package_config_file(
    "${PROJECT_SOURCE_DIR}/cmake/vkslangConfig.cmake.in"
    "${PROJECT_BINARY_DIR}/vkslangConfig.cmake"
    INSTALL_DESTINATION "${_VKSLANG_INSTALL_CMAKE_DIR}"
)
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/vkslangConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${PROJECT_BINARY_DIR}/vkslangConfig.cmake"
    "${PROJECT_BINARY_DIR}/vkslangConfigVersion.cmake"
    DESTINATION "${_VKSLANG_INSTALL_CMAKE_DIR}"
)
