# Self-test for cmake/CheckTestNames.cmake. Builds a fixture tree whose source
# has unbalanced square brackets before a TEST_CASE name containing ';' (the
# shape that once hid a bad name from the scan) and requires the scan to fail
# and to report the right file:line.
# Usage: cmake -DSOURCE_DIR=<repo> -DWORK_DIR=<scratch> -P check_test_names_selftest.cmake
if(NOT SOURCE_DIR OR NOT WORK_DIR)
    message(FATAL_ERROR "pass -DSOURCE_DIR and -DWORK_DIR")
endif()
set(_fx "${WORK_DIR}/fx")
file(REMOVE_RECURSE "${_fx}")
file(WRITE "${_fx}/src/a.cpp"
"// unbalanced [ bracket
TEST_CASE(\"fine one\") {}
TEST_CASE(\"bad one; two\") {}
TEST_CASE(\"also fine [x]\") {}
")
execute_process(COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${_fx}
        -P "${SOURCE_DIR}/cmake/CheckTestNames.cmake"
    RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _err)
if(_rc EQUAL 0)
    message(FATAL_ERROR "CheckTestNames accepted a ';' name behind an unbalanced '['\n${_out}${_err}")
endif()
if(NOT _err MATCHES "src/a\.cpp:3: \"bad one; two\"")
    message(FATAL_ERROR "CheckTestNames failed but did not report src/a.cpp:3:\n${_out}${_err}")
endif()
if(_err MATCHES "fine one|also fine")
    message(FATAL_ERROR "CheckTestNames flagged a valid name:\n${_err}")
endif()
message(STATUS "check_test_names_selftest: ok")
