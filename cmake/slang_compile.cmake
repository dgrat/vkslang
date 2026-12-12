# Pure-CMake single-shader build worker (`cmake -P`).
# Compiles one Slang compute entry point to Vulkan 1.3 SPIR-V, optimizes/validates it,
# and invokes spv_header_gen to emit a strongly-typed C++23 kernel header.

if(DEFINED SLANG_LOCK_DIR AND NOT SLANG_LOCK_DIR STREQUAL "" AND DEFINED SLANG_MAX_JOBS AND SLANG_MAX_JOBS GREATER 0)
    file(MAKE_DIRECTORY "${SLANG_LOCK_DIR}")
    string(MD5 _slang_hash "${HDR_OUT}")
    string(SUBSTRING "${_slang_hash}" 0 2 _slang_hex)
    math(EXPR _slot_start "0x${_slang_hex} % ${SLANG_MAX_JOBS}")

    set(_slot_acquired FALSE)
    set(_slot_attempt 0)
    while(NOT _slot_acquired)
        foreach(_slot_off RANGE 1 ${SLANG_MAX_JOBS})
            math(EXPR _slot "(${_slot_start} + ${_slot_off} - 1) % ${SLANG_MAX_JOBS}")
            file(LOCK "${SLANG_LOCK_DIR}/slot_${_slot}.lock" GUARD FILE TIMEOUT 0 RESULT_VARIABLE _lock_rc)
            if(_lock_rc STREQUAL "0")
                set(_slot_acquired TRUE)
                break()
            endif()
        endforeach()
        if(NOT _slot_acquired)
            math(EXPR _wait_slot "(${_slot_start} + ${_slot_attempt}) % ${SLANG_MAX_JOBS}")
            math(EXPR _slot_attempt "${_slot_attempt} + 1")
            file(LOCK "${SLANG_LOCK_DIR}/slot_${_wait_slot}.lock" GUARD FILE TIMEOUT 1 RESULT_VARIABLE _lock_rc)
            if(_lock_rc STREQUAL "0")
                set(_slot_acquired TRUE)
            endif()
        endif()
    endwhile()
endif()

set(SLANG_INC_ARGS "")
if(DEFINED SLANG_INCLUDE_DIRS AND NOT SLANG_INCLUDE_DIRS STREQUAL "")
    string(REPLACE "," ";" INC_ITEMS "${SLANG_INCLUDE_DIRS}")
    foreach(INC_DIR IN LISTS INC_ITEMS)
        list(APPEND SLANG_INC_ARGS "-I${INC_DIR}")
    endforeach()
endif()

set(SLANG_SPEC_ARGS "")
if(DEFINED SPECIALIZE AND NOT SPECIALIZE STREQUAL "")
    string(REPLACE "," ";" SPEC_ITEMS "${SPECIALIZE}")
    foreach(SPEC_TYPE IN LISTS SPEC_ITEMS)
        list(APPEND SLANG_SPEC_ARGS "-specialize" "${SPEC_TYPE}")
    endforeach()
endif()

set(SLANG_LINK_ARGS "")
if(DEFINED LINK_SRCS AND NOT LINK_SRCS STREQUAL "")
    string(REPLACE "," ";" LINK_ITEMS "${LINK_SRCS}")
    foreach(LINK_FILE IN LISTS LINK_ITEMS)
        list(APPEND SLANG_LINK_ARGS "${LINK_FILE}")
    endforeach()
endif()

execute_process(
    COMMAND "${SLANGC}"
        ${SLANG_INC_ARGS}
        -O3
        -target spirv
        -profile "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformShuffle+spvGroupNonUniformArithmetic+spvGroupNonUniformVote+spvGroupNonUniformBallot+spvCooperativeMatrixKHR"
        -fvk-use-scalar-layout
        -entry "${ENTRY}"
        ${SLANG_SPEC_ARGS}
        -o "${SPV_OUT}"
        "${SRC}"
        ${SLANG_LINK_ARGS}
    TIMEOUT 120
    RESULT_VARIABLE slang_rc
)
if(NOT slang_rc EQUAL 0)
    message(FATAL_ERROR "slangc failed for ${SRC} (${ENTRY})")
endif()

if(SPIRV_OPT)
    execute_process(
        COMMAND "${SPIRV_OPT}" -O "${SPV_OUT}" -o "${SPV_OUT}"
        RESULT_VARIABLE opt_rc
    )
    if(NOT opt_rc EQUAL 0)
        message(FATAL_ERROR "spirv-opt failed for ${SPV_OUT}")
    endif()
endif()

if(SPIRV_VAL)
    execute_process(
        COMMAND "${SPIRV_VAL}" --target-env vulkan1.3 "${SPV_OUT}"
        RESULT_VARIABLE val_rc
    )
    if(NOT val_rc EQUAL 0)
        message(FATAL_ERROR "spirv-val failed for ${SPV_OUT}")
    endif()
endif()

execute_process(
    COMMAND "${SPV_GEN}" "${SPV_OUT}" "${HDR_OUT}" "${VN_IDENT}" "${SRC}" "${ENTRY}" "${SPECIALIZE}"
    RESULT_VARIABLE gen_rc
)
if(NOT gen_rc EQUAL 0)
    message(FATAL_ERROR "spv_header_gen failed for ${SPV_OUT}")
endif()
