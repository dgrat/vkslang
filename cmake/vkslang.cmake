include_guard(GLOBAL)

set(VKSLANG_MAX_BUILD_JOBS 8 CACHE STRING "Maximum concurrent C++ and Slang compile jobs")
if(VKSLANG_MAX_BUILD_JOBS LESS 1)
    message(FATAL_ERROR "VKSLANG_MAX_BUILD_JOBS must be at least 1")
endif()
set_property(GLOBAL PROPERTY JOB_POOLS "compile=${VKSLANG_MAX_BUILD_JOBS};link=2")
set(CMAKE_JOB_POOL_COMPILE compile)
set(CMAKE_JOB_POOL_LINK link)

include("${CMAKE_CURRENT_LIST_DIR}/vkrt.cmake")
