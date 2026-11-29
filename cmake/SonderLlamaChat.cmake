# Sonder Inference - sonder_llama_chat: the chat subset of llama.cpp's common/ library.
#
# Included from src/backends/llamacpp/CMakeLists.txt after FetchContent_MakeAvailable(llamacpp),
# so llamacpp_SOURCE_DIR points at the pinned, patched tree. LLAMA_BUILD_COMMON stays OFF: this
# target compiles only the files the chat stack needs (Jinja engine, PEG parser, dedicated chat
# handlers, differential autoparser, JSON-schema-to-grammar and the helpers they call) and leaves
# out arg.cpp, download.cpp, the cpp-httplib target and the other CLI-only files.
#
# Link closure (checked on v1.0.0 with MSVC 14.44): common.cpp's common_fit_apply calls
# common_base_params_to_speculative (speculative.cpp), and speculative.cpp needs the three ngram-*
# files, so those four are in the list even though SI never calls speculative decoding through
# common/. With them the target links with no arg.cpp / download.cpp / httplib symbol.
#
# The only SI code that includes upstream chat.h is src/backends/llamacpp/chat_format.cpp (the
# seam). Design: wf/si-design-chat-templates-2026-11-29.md section 5.1.
#
# Defines (when called with SONDER_LLAMACPP_CHAT_TEMPLATES ON):
#   sonder_llama_chat   STATIC, EXCLUDE_FROM_ALL, C++17, warnings off (upstream code).
#
# A pin bump that renames or drops one of the listed files fails here at configure time with the
# pin named, not later at link time.

function(sonder_add_llama_chat_target)
    set(_slc_common "${llamacpp_SOURCE_DIR}/common")
    set(_slc_parsers_cmake "${_slc_common}/parsers/sources.cmake")

    set(_slc_rel_sources
        chat.cpp
        chat-auto-parser-generator.cpp
        chat-auto-parser-helpers.cpp
        chat-diff-analyzer.cpp
        chat-peg-parser.cpp
        chat-tts-norm.cpp
        peg-parser.cpp
        json-schema-to-grammar.cpp
        json-schema.cpp
        json.cpp
        jinja/lexer.cpp
        jinja/parser.cpp
        jinja/runtime.cpp
        jinja/value.cpp
        jinja/string.cpp
        jinja/caps.cpp
        common.cpp
        sampling.cpp
        reasoning-budget.cpp
        fit.cpp
        log.cpp
        unicode.cpp
        trie.cpp
        llguidance.cpp
        speculative.cpp
        ngram-cache.cpp
        ngram-map.cpp
        ngram-mod.cpp
        build-info.cpp.in
        chat.h
        ../src/llama-ext.h
    )

    set(_slc_missing "")
    foreach(_slc_rel IN LISTS _slc_rel_sources)
        if(NOT EXISTS "${_slc_common}/${_slc_rel}")
            list(APPEND _slc_missing "common/${_slc_rel}")
        endif()
    endforeach()
    if(NOT EXISTS "${_slc_parsers_cmake}")
        list(APPEND _slc_missing "common/parsers/sources.cmake")
    endif()
    if(_slc_missing)
        message(FATAL_ERROR
            "sonder_llama_chat: llama.cpp ${SONDER_LLAMACPP_RESOLVED_TAG} (${SONDER_LLAMACPP_PIN_FILE}) is missing "
            "${_slc_missing}. The pinned tree changed its common/ layout: update cmake/SonderLlamaChat.cmake, "
            "or configure with -DSONDER_LLAMACPP_CHAT_TEMPLATES=OFF.")
    endif()

    # LLAMA_CHAT_PARSERS_SOURCES: the dedicated handlers (qwen3-coder, gpt-oss, ...), listed upstream.
    include("${_slc_parsers_cmake}")
    if(NOT LLAMA_CHAT_PARSERS_SOURCES)
        message(FATAL_ERROR "sonder_llama_chat: ${_slc_parsers_cmake} did not set LLAMA_CHAT_PARSERS_SOURCES")
    endif()
    foreach(_slc_p IN LISTS LLAMA_CHAT_PARSERS_SOURCES)
        if(NOT EXISTS "${_slc_p}")
            message(FATAL_ERROR "sonder_llama_chat: ${_slc_parsers_cmake} lists missing file ${_slc_p}")
        endif()
    endforeach()

    # build-info.cpp, as upstream's common/CMakeLists.txt generates it. The pinned archive has no
    # .git, so the commit comes from the pin manifest and the build number is 0.
    file(READ "${SONDER_LLAMACPP_PIN_FILE}" _slc_pin_json)
    string(JSON _slc_commit ERROR_VARIABLE _slc_err GET "${_slc_pin_json}" tracks mainline commit)
    if(_slc_err OR NOT _slc_commit MATCHES "^[0-9a-f]+$")
        message(FATAL_ERROR "sonder_llama_chat: tracks.mainline.commit missing or malformed in ${SONDER_LLAMACPP_PIN_FILE}")
    endif()
    set(LLAMA_BUILD_NUMBER 0)
    set(LLAMA_BUILD_COMMIT "${_slc_commit}")
    set(BUILD_COMPILER "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
    set(BUILD_TARGET "${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
    set(_slc_build_info "${CMAKE_CURRENT_BINARY_DIR}/sonder_llama_chat/build-info.cpp")
    configure_file("${_slc_common}/build-info.cpp.in" "${_slc_build_info}" @ONLY)

    set(_slc_sources "")
    foreach(_slc_rel IN LISTS _slc_rel_sources)
        if(_slc_rel MATCHES "\\.cpp$")
            list(APPEND _slc_sources "${_slc_common}/${_slc_rel}")
        endif()
    endforeach()
    foreach(_slc_p IN LISTS LLAMA_CHAT_PARSERS_SOURCES)
        if(_slc_p MATCHES "\\.cpp$")
            list(APPEND _slc_sources "${_slc_p}")
        endif()
    endforeach()
    list(APPEND _slc_sources "${_slc_build_info}")

    find_package(Threads REQUIRED)
    add_library(sonder_llama_chat STATIC EXCLUDE_FROM_ALL ${_slc_sources})
    # Upstream common/ is written against C++17 (same reason as the llama target in the caller).
    set_target_properties(sonder_llama_chat PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
    # common/ stays private: the caller exposes it to chat_format.cpp alone, as an external dir.
    # common.cpp and fit.cpp reach ../src/llama-ext.h by relative include from their own directory.
    target_include_directories(sonder_llama_chat PRIVATE "${_slc_common}")
    # nlohmann is used by json.cpp only; vendor::hash supplies hash_sha256_hex for the seam. Both
    # are PRIVATE so llama.cpp's vendor/ include root does not reach every sonder_backend_llamacpp
    # TU (static-library link dependencies still propagate); chat_format.cpp gets that root through
    # its own per-file external include in src/backends/llamacpp/CMakeLists.txt.
    target_link_libraries(sonder_llama_chat PUBLIC llama Threads::Threads
                                            PRIVATE vendor::nlohmann vendor::hash)
    # LLAMA_USE_LLGUIDANCE is deliberately not defined: llguidance.cpp compiles to nothing and SI's
    # own llguidance_sampler.cpp stays the only llguidance user.
    if(MSVC)
        target_compile_options(sonder_llama_chat PRIVATE /utf-8 /bigobj /w)
        # /EHsc comes from CMAKE_CXX_FLAGS; /EHs then /EHc- keeps "s" and drops "c" (last letter wins),
        # so a throw through an extern "C" frame is still caught, as for sonder_backend_llamacpp.
        target_compile_options(sonder_llama_chat PRIVATE /EHs /EHc-)
        target_compile_definitions(sonder_llama_chat PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(sonder_llama_chat PRIVATE -w)
    endif()

    list(LENGTH _slc_sources _slc_count)
    message(STATUS "sonder_llama_chat: ${_slc_count} translation units from llama.cpp "
                   "${SONDER_LLAMACPP_RESOLVED_TAG} common/ (LLAMA_BUILD_COMMON stays OFF)")
endfunction()
