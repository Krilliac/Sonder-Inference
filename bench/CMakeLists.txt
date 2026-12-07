# Module: benchmark harness for native and compatibility backends.
# Library code compiles into sonder_inference (used by `sonder-infer bench`);
# `sonder-bench` is a standalone runner that also writes a markdown summary.
sonder_module_sources(src/benchmark.cpp src/report.cpp src/moe_cache_sim.cpp)
sonder_module_include_directories(include)
sonder_module_define(SONDER_HAS_BENCH)

add_executable(sonder-bench tools/sonder_bench.cpp)
target_link_libraries(sonder-bench PRIVATE sonder::inference)
sonder_set_warnings(sonder-bench)

# Offline replay of LLAMA_MOE_CACHE_TRACE routing traces (bench/README.md).
add_executable(sonder-moe-cache-sim tools/sonder_moe_cache_sim.cpp)
target_link_libraries(sonder-moe-cache-sim PRIVATE sonder::inference)
sonder_set_warnings(sonder-moe-cache-sim)

sonder_add_module_tests(bench tests/test_benchmark.cpp tests/test_benchmark_ext.cpp tests/test_moe_cache_sim.cpp)
if(TARGET sonder_bench_tests)
    target_compile_definitions(sonder_bench_tests PRIVATE
        SONDER_TEST_CORPUS="${CMAKE_CURRENT_SOURCE_DIR}/corpus/smoke.json"
        SONDER_TEST_BASELINE_CORPUS="${CMAKE_CURRENT_SOURCE_DIR}/corpus/baseline.json")
endif()

if(SONDER_BUILD_TESTS AND TARGET sonder-infer)
    add_test(NAME sonder.bench.cli_mock
        COMMAND sonder-infer bench --backend mock --model mock:tiny
                --corpus "${CMAKE_CURRENT_SOURCE_DIR}/corpus/smoke.json"
                --out "${CMAKE_CURRENT_BINARY_DIR}/bench-mock.json" --warmup 0 --runs 1)
    set_tests_properties(sonder.bench.cli_mock PROPERTIES TIMEOUT 60 ENVIRONMENT "SONDER_SKIP_COOPMAT_CANARY=1")
endif()

if(SONDER_BUILD_TESTS)
    # The tool is linked and runs; its behaviour is covered by tests/test_moe_cache_sim.cpp.
    add_test(NAME sonder.bench.moe_cache_sim_help COMMAND sonder-moe-cache-sim --help)
    set_tests_properties(sonder.bench.moe_cache_sim_help PROPERTIES
        PASS_REGULAR_EXPRESSION "usage: sonder-moe-cache-sim" TIMEOUT 30)

    add_test(NAME sonder.bench.tool_llamacpp
        COMMAND ${CMAKE_COMMAND}
            "-DBENCH_EXE=$<TARGET_FILE:sonder-bench>"
            "-DNATIVE_ENABLED=${SONDER_WITH_LLAMA_CPP}"
            "-DCORPUS=${CMAKE_CURRENT_SOURCE_DIR}/corpus/smoke.json"
            "-DOUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/bench-native-results"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_llamacpp_bench.cmake")
    set_tests_properties(sonder.bench.tool_llamacpp PROPERTIES
        SKIP_REGULAR_EXPRESSION "SKIP: native bench" TIMEOUT 180)

    add_test(NAME sonder.bench.tool_mock
        COMMAND sonder-bench --backend mock --model mock:tiny
                --corpus "${CMAKE_CURRENT_SOURCE_DIR}/corpus/baseline.json"
                --out-dir "${CMAKE_CURRENT_BINARY_DIR}/bench-results" --stem tool-mock
                --warmup 0 --runs 1 --hardware "CI runner")
    set_tests_properties(sonder.bench.tool_mock PROPERTIES TIMEOUT 60 ENVIRONMENT "SONDER_SKIP_COOPMAT_CANARY=1")
endif()

if(SONDER_BUILD_TESTS AND SONDER_BUILD_LLAMASERVER)
    # --dry-run prints the plan without contacting the backend: it must succeed
    # (exit 0) even though nothing listens on the loopback discard port.
    add_test(NAME sonder.bench.tool_dry_run_no_probe
        COMMAND sonder-bench --backend llamaserver --llamaserver-url http://127.0.0.1:9 --model dry-run-model
                --corpus "${CMAKE_CURRENT_SOURCE_DIR}/corpus/smoke.json" --dry-run)
    set_tests_properties(sonder.bench.tool_dry_run_no_probe PROPERTIES TIMEOUT 60)
endif()
