# Verify and update the optional llguidance checkout to the exact pinned commit.
# Invoked as ExternalProject_Add(sonder_llguidance_ext UPDATE_COMMAND ...) so
# incremental builds stay offline when HEAD already matches EXPECTED_TAG, while
# pin bumps on reused build directories never link a stale checkout.

if(NOT GIT_EXECUTABLE OR NOT SOURCE_DIR OR NOT EXPECTED_TAG)
    message(FATAL_ERROR "UpdateLlguidancePin.cmake requires GIT_EXECUTABLE, SOURCE_DIR, and EXPECTED_TAG")
endif()

string(LENGTH "${EXPECTED_TAG}" _tag_len)
if(NOT _tag_len EQUAL 40 OR NOT EXPECTED_TAG MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "llguidance pin '${EXPECTED_TAG}' must be a 40-character lowercase hex commit SHA")
endif()

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" rev-parse HEAD
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _head
    ERROR_VARIABLE _err
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _rc EQUAL 0)
    message(FATAL_ERROR "llguidance: git rev-parse HEAD failed in '${SOURCE_DIR}': ${_err}")
endif()

if(_head STREQUAL EXPECTED_TAG)
    message(STATUS "llguidance: checkout verified at ${EXPECTED_TAG}")
    return()
endif()

message(STATUS "llguidance: updating checkout from ${_head} to ${EXPECTED_TAG}")
execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" checkout --detach "${EXPECTED_TAG}"
    RESULT_VARIABLE _co_rc
    OUTPUT_QUIET
    ERROR_QUIET
)

if(NOT _co_rc EQUAL 0)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" fetch origin "${EXPECTED_TAG}"
        RESULT_VARIABLE _fetch_rc
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(NOT _fetch_rc EQUAL 0)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" fetch origin
            RESULT_VARIABLE _fetch_all_rc
            OUTPUT_QUIET
            ERROR_VARIABLE _fetch_err
        )
        if(NOT _fetch_all_rc EQUAL 0)
            message(FATAL_ERROR "llguidance: git fetch failed while moving to ${EXPECTED_TAG}: ${_fetch_err}")
        endif()
    endif()
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" checkout --detach "${EXPECTED_TAG}"
        RESULT_VARIABLE _co2_rc
        OUTPUT_QUIET
        ERROR_VARIABLE _co2_err
    )
    if(NOT _co2_rc EQUAL 0)
        message(FATAL_ERROR "llguidance: git checkout ${EXPECTED_TAG} failed: ${_co2_err}")
    endif()
endif()

execute_process(
    COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" rev-parse HEAD
    RESULT_VARIABLE _verify_rc
    OUTPUT_VARIABLE _head_after
    ERROR_VARIABLE _verify_err
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT _verify_rc EQUAL 0 OR NOT _head_after STREQUAL EXPECTED_TAG)
    message(FATAL_ERROR "llguidance: checkout HEAD '${_head_after}' does not match pinned commit '${EXPECTED_TAG}' (${_verify_err})")
endif()
