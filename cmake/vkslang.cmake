include_guard(GLOBAL)

set(VKSLANG_MAX_BUILD_JOBS 8 CACHE STRING "Maximum concurrent Slang compile jobs")
if(VKSLANG_MAX_BUILD_JOBS LESS 1)
    message(FATAL_ERROR "VKSLANG_MAX_BUILD_JOBS must be at least 1")
endif()
get_property(_VKSLANG_EXISTING_POOLS GLOBAL PROPERTY JOB_POOLS)
if(NOT ";${_VKSLANG_EXISTING_POOLS};" MATCHES ";vkslang_compile=")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS "vkslang_compile=${VKSLANG_MAX_BUILD_JOBS}")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/vkrt.cmake")
