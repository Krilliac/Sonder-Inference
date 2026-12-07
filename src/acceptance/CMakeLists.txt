# Sonder acceptance module: quant/config correctness acceptance library
# (probe suite, graders, anchor mask, tolerance rules, JSON report). Pure: no
# HTTP, no process, no clock. Picked up by the root CMakeLists
# (SONDER_MODULE_DIRS); tests register as sonder.acceptance.<case>.

# The suite is compiled into the binary byte for byte (a tuner must not depend
# on a file next to the executable). The source is generated at configure time
# as a byte array: a string literal would hit MSVC's 16 KB literal limit as the
# suite grows. Editing the JSON re-runs configure.
set(_sonder_acceptance_suite "${PROJECT_SOURCE_DIR}/bench/corpus/acceptance.json")
set(_sonder_acceptance_embedded "${CMAKE_CURRENT_BINARY_DIR}/embedded_suite.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_sonder_acceptance_suite}")
file(READ "${_sonder_acceptance_suite}" _sonder_acceptance_hex HEX)
if(_sonder_acceptance_hex STREQUAL "")
    message(FATAL_ERROR "acceptance suite is empty or unreadable: ${_sonder_acceptance_suite}")
endif()
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _sonder_acceptance_bytes "${_sonder_acceptance_hex}")
# 16 entries of five characters ("0xNN,") per line.
string(REPEAT "....." 16 _sonder_acceptance_row)
string(REGEX REPLACE "(${_sonder_acceptance_row})" "\\1\n    " _sonder_acceptance_bytes "${_sonder_acceptance_bytes}")
set(_sonder_acceptance_source
"// Generated from bench/corpus/acceptance.json by src/acceptance/CMakeLists.txt. Do not edit.
#include <cstddef>

namespace sonder::inference::acceptance::detail {

extern const unsigned char kEmbeddedSuite[];
extern const std::size_t kEmbeddedSuiteSize;

const unsigned char kEmbeddedSuite[] = {
    ${_sonder_acceptance_bytes}
};
const std::size_t kEmbeddedSuiteSize = sizeof(kEmbeddedSuite);

}  // namespace sonder::inference::acceptance::detail
")
# Rewrite only on change so an unchanged suite does not recompile the TU.
set(_sonder_acceptance_previous "")
if(EXISTS "${_sonder_acceptance_embedded}")
    file(READ "${_sonder_acceptance_embedded}" _sonder_acceptance_previous)
endif()
if(NOT _sonder_acceptance_previous STREQUAL _sonder_acceptance_source)
    file(WRITE "${_sonder_acceptance_embedded}" "${_sonder_acceptance_source}")
endif()

sonder_module_sources(
    src/status.cpp
    src/suite.cpp
    src/graders.cpp
    src/rules.cpp
    src/report.cpp
    src/selftest.cpp
    "${_sonder_acceptance_embedded}"
)
sonder_module_include_directories(include)
sonder_module_define(SONDER_HAS_ACCEPTANCE)

sonder_add_module_tests(acceptance
    tests/test_suite.cpp
    tests/test_graders.cpp
    tests/test_rules.cpp
    tests/test_report.cpp
)
if(TARGET sonder_acceptance_tests)
    target_compile_definitions(sonder_acceptance_tests PRIVATE
        SONDER_TEST_ACCEPTANCE_SUITE="${_sonder_acceptance_suite}"
        SONDER_TEST_QUALITY_PROBES_CORPUS="${PROJECT_SOURCE_DIR}/bench/corpus/bonsai_head2head.json")
endif()
