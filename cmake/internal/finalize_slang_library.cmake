function(_slang_finalize_target TARGET)
    get_property(_ENTRIES GLOBAL PROPERTY _SLANG_${TARGET}_ENTRIES)
    get_property(_EXPLICIT GLOBAL PROPERTY _SLANG_${TARGET}_EXPLICIT_ENTRIES)

    set(_MISSING "")
    foreach(_EP IN LISTS _ENTRIES)
        list(FIND _EXPLICIT "${_EP}" _EIDX)
        if(_EIDX EQUAL -1)
            list(APPEND _MISSING "${_EP}")
        endif()
    endforeach()
    if(_MISSING)
        string(JOIN ", " _MISSING_STR ${_MISSING})
        message(FATAL_ERROR "Slang library '${TARGET}': compute entry point(s) missing add_kernel(): ${_MISSING_STR}")
    endif()

    get_property(_OUT_DIR GLOBAL PROPERTY _SLANG_${TARGET}_OUT_DIR)
    get_property(_HDR_GEN GLOBAL PROPERTY _SLANG_${TARGET}_HEADER_GEN)
    get_property(_INC_CSV GLOBAL PROPERTY _SLANG_${TARGET}_INC_CSV)
    get_property(_SPECS GLOBAL PROPERTY _SLANG_${TARGET}_SPECS)

    set(_COMPILE_SCRIPT "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../compile_slang_shader.cmake")
    set(_HEADERS "")

    foreach(_SPEC_REC IN LISTS _SPECS)
        string(FIND "${_SPEC_REC}" "|" _B1)
        string(SUBSTRING "${_SPEC_REC}" 0 ${_B1} _NAME)
        math(EXPR _A1 "${_B1} + 1")
        string(SUBSTRING "${_SPEC_REC}" ${_A1} -1 _REST)
        string(FIND "${_REST}" "|" _B2)
        string(SUBSTRING "${_REST}" 0 ${_B2} _EP)
        math(EXPR _A2 "${_B2} + 1")
        string(SUBSTRING "${_REST}" ${_A2} -1 _SPEC_CSV)

        slang_resolve_entry("${TARGET}" "${_EP}" "${_SPEC_CSV}" _SRC _LINK_CSV _DEPS)

        set(_SPV "${_OUT_DIR}/${_NAME}.spv")
        set(_HDR "${_OUT_DIR}/${_NAME}.hpp")
        _slang_to_pascal("${_NAME}" _PASCAL)
        set(_VN "kSpv${_PASCAL}")

        add_custom_command(
            OUTPUT "${_HDR}"
            COMMAND "${CMAKE_COMMAND}"
                "-DSLANGC=${SLANGC}"
                "-DSPIRV_VAL=${SPIRV_VAL}"
                "-DSPIRV_OPT=${SPIRV_OPT}"
                "-DSPV_GEN=$<TARGET_FILE:${_HDR_GEN}>"
                "-DSLANG_INCLUDE_DIRS=${_INC_CSV}"
                "-DSRC=${_SRC}"
                "-DENTRY=${_EP}"
                "-DSPECIALIZE=${_SPEC_CSV}"
                "-DLINK_SRCS=${_LINK_CSV}"
                "-DSPV_OUT=${_SPV}"
                "-DHDR_OUT=${_HDR}"
                "-DVN_IDENT=${_VN}"
                -P "${_COMPILE_SCRIPT}"
            DEPENDS ${_HDR_GEN} ${_DEPS} "${_COMPILE_SCRIPT}"
            COMMENT "Compiling Slang shader ${_NAME} (${_EP})"
            JOB_POOL vkslang_compile
            VERBATIM
        )
        list(APPEND _HEADERS "${_HDR}")
    endforeach()

    get_property(_COLLECTION_HEADERS GLOBAL PROPERTY _SLANG_${TARGET}_COLLECTION_HEADERS)
    foreach(_COLLECTION_HEADER IN LISTS _COLLECTION_HEADERS)
        get_property(_ITEMS GLOBAL PROPERTY _SLANG_${TARGET}_COLLECTION_ITEMS_${_COLLECTION_HEADER})
        list(LENGTH _ITEMS _NITEMS)
        if(_NITEMS EQUAL 0)
            continue()
        endif()
        string(REGEX REPLACE "\\.hpp$" "" _COLLECTION_NAME "${_COLLECTION_HEADER}")
        _slang_to_pascal("${_COLLECTION_NAME}" _COLLECTION_PASCAL)
        list(GET _ITEMS 0 _FIRST_ITEM)
        _slang_to_pascal("${_FIRST_ITEM}" _FIRST_PASCAL)

        set(_CODE "#pragma once\n// Auto-generated kernel collection '${_COLLECTION_HEADER}'.\n\n")
        foreach(_ITEM IN LISTS _ITEMS)
            string(APPEND _CODE "#include \"${_ITEM}.hpp\"\n")
        endforeach()
        string(APPEND _CODE "\n#include <array>\n#include <type_traits>\n\n")
        string(APPEND _CODE "inline constexpr std::array<std::remove_cv_t<decltype(k${_FIRST_PASCAL})>, ${_NITEMS}> k${_COLLECTION_PASCAL}{{\n")
        foreach(_ITEM IN LISTS _ITEMS)
            _slang_to_pascal("${_ITEM}" _ITEM_PASCAL)
            string(APPEND _CODE "    k${_ITEM_PASCAL},\n")
        endforeach()
        string(APPEND _CODE "}};\n")

        set(_COLLECTION_PATH "${_OUT_DIR}/${_COLLECTION_HEADER}")
        set(_WRITE_HDR TRUE)
        if(EXISTS "${_COLLECTION_PATH}")
            file(READ "${_COLLECTION_PATH}" _OLD_CODE)
            if("${_OLD_CODE}" STREQUAL "${_CODE}")
                set(_WRITE_HDR FALSE)
            endif()
        endif()
        if(_WRITE_HDR)
            file(WRITE "${_COLLECTION_PATH}" "${_CODE}")
        endif()
    endforeach()

    add_custom_target(${TARGET}_spv DEPENDS ${_HEADERS})
    add_dependencies(${TARGET} ${TARGET}_spv)

    list(LENGTH _HEADERS _TOTAL)
    list(LENGTH _ENTRIES _N_ENTRIES)
    message(STATUS "Slang library '${TARGET}': ${_TOTAL} shaders (${_N_ENTRIES} entries)")
endfunction()
