include_guard(GLOBAL)

set(_VKSLANG_CMAKE_DIR "${CMAKE_CURRENT_LIST_DIR}")

include("${_VKSLANG_CMAKE_DIR}/index_slang_sources.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/slang_to_snake.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/slang_to_pascal.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/expand_specialization_items.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/add_slang_library.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/add_specialization_set.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/add_kernel.cmake")
include("${_VKSLANG_CMAKE_DIR}/internal/finalize_slang_library.cmake")
