# Tests for the llama.cpp backend module. None of them download anything.
#  sonder.llamacpp.*          doctest cases, no model weights: pure helpers,
#                             llama.cpp error paths, tokenization against the
#                             vocab-only GGUF fixtures bundled with llama.cpp,
#                             and the core Backend adapter.
#  sonder.llamacpp.chat_format_* chat_format seam: golden renders of the pinned
#                             tree's templates (models/templates) and of
#                             golden/chat_format/templates, plus streaming parse
#                             round trips, and the seam's request limits,
#                             stderr silence, stream loss reporting, parse
#                             budget and PlanChat/Unload ordering
#                             (test_chat_format_hardening.cpp). Regenerate
#                             goldens only with SONDER_UPDATE_GOLDEN=1.
#  sonder.llamacpp.jinja provenance: * request-input marking through the Jinja
#                             engine (SI patch 0001, test_jinja_input_provenance.cpp).
#  sonder.llamacpp.qwen3 value residual* SI patch 0004 (test_qwen3_value_residual.cpp): tiny
#                             random-weight qwen3 GGUFs, load, lam=1 identity, lam!=1 divergence, refusals,
#                             and the quantizer cases (`qwen3 value residual quantizer: ...`).
#  sonder.llamacpp.glm4moe value residual* SI patch 0008 (test_glm4moe_value_residual.cpp): tiny
#                             random-weight glm4moe GGUFs (pure MoE and hybrid leading-dense), load,
#                             lam=1 identity, lam!=1 divergence, refusals, and quantizer cases.
#  sonder.llamacpp.integration real model via SONDER_TEST_GGUF=<file.gguf>;
#                             reported as Skipped (exit 77) when unset.
#  sonder.llamacpp.moe_cache_trace LLAMA_MOE_CACHE_TRACE from the process environment reaches the
#                             engine's MoE expert cache through LlamaCppBackend and the file starts
#                             with MCT1 (test_moe_cache_trace.cpp): tiny random-weight qwen3moe GGUF,
#                             experts on the host. Needs a discrete GPU device (the engine builds the
#                             cache only on a GPU backend); reported as Skipped (exit 77) without one.

sonder_add_module_tests(llamacpp
    test_aux_stream_gate.cpp
    test_gguf_compat.cpp
    test_kv_policy.cpp
    test_llamacpp_util.cpp
    test_llamacpp_nomodel.cpp
    test_llamacpp_adapter.cpp
    test_llamacpp_chat.cpp
    test_reasoning_budget.cpp
    test_llamacpp_frontier.cpp
    test_llamacpp_speculative_verifier.cpp
    test_pq2_reblock.cpp
    test_lora_registry.cpp
    test_json_schema_normalize.cpp
    test_llguidance_sampler.cpp
    test_embeddings.cpp
    test_kv_telemetry.cpp
    test_prefix_checkpoints.cpp
    test_graph_telemetry.cpp
    test_slot_store.cpp
    test_tool_grammar_preflight.cpp
    test_device_health.cpp
    test_spec_controller.cpp
    test_request_guards.cpp
    test_embed_ctx_clamp.cpp
    test_chat_format_golden.cpp
    test_chat_format_stream.cpp
    test_chat_format_hardening.cpp
    test_jinja_input_provenance.cpp
    test_qwen3_value_residual.cpp
    test_glm4moe_value_residual.cpp
    test_chat_plan.cpp
    test_chat_token_track.cpp
    test_fim_prompt.cpp
    test_ggml_rdna4_ops.cpp
    test_shared_prefix_gqa_decode.cpp
    test_cplm_sidecar.cpp
    test_cplm_tree_spec.cpp
    test_routed_moe_swiglu.cpp
    test_ocsr14_unpack.cpp
    test_wave14_seams.cpp
    test_wave14b_kernels_and_contracts.cpp
    test_wave15b_integration.cpp
    test_wave15c_tree2_and_routed_cpu_moe.cpp
    test_wave15d_integration.cpp
    test_wave15e_integration.cpp
    test_wave15f_integration.cpp
    test_wave15g_integration.cpp
    test_wave15i_daybreak_vcache_gumbel_and_seams.cpp
    test_wave15j_daybreak_moe_pair_tree2_and_orphans.cpp
    test_wave15k.cpp
    test_wave15l.cpp
    test_wave15m.cpp
    test_wave15n_si.cpp
    test_wave15o_si.cpp
    test_wave15p_si.cpp
    test_wave15q_si.cpp
    test_wave15r_si.cpp
    test_wave15s_si.cpp
    test_wave15t_si.cpp
    test_wave15u_si.cpp
    test_wave15v_si.cpp
    test_wave15w_si.cpp
    test_wave15x_si.cpp
    test_wave15y_si.cpp
    test_wave15z_si.cpp
    test_wave16a_si.cpp
    test_wave16b_si.cpp
    test_wave16c_si.cpp
    test_wave16d_si.cpp
    test_adaptive_top_p_cpu_moe.cpp
    test_llamacpp_backend.cpp
)
if(TARGET sonder_llamacpp_tests)
    # sonder_backend_llamacpp calls sonder_inference code (src/common/pq2_reblock.cpp) but cannot
    # link it (sonder_inference links the backend, and may be shared). Name sonder_inference again
    # after the backend so single-pass GNU ld sees it after the archive that needs it.
    target_link_libraries(sonder_llamacpp_tests PRIVATE sonder_backend_llamacpp sonder::inference)
    target_link_libraries(sonder_llamacpp_tests PRIVATE llama ggml)
    if(WIN32)
        target_link_libraries(sonder_llamacpp_tests PRIVATE ws2_32)
    endif()
    target_include_directories(sonder_llamacpp_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
    if(SONDER_WAVE15I)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_WAVE15I=1)
        target_include_directories(sonder_llamacpp_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/sampling/include")
    endif()
    if(SONDER_WAVE15J)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_WAVE15J=1)
    endif()
    if(SONDER_WAVE15K)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_WAVE15K=1)
    endif()
    if(SONDER_WAVE15L)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_WAVE15L=1)
    endif()
    if(SONDER_WAVE15M)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_WAVE15M=1)
    endif()
    if("SONDER_LLAMACPP_HAS_KV_UNIFIED=1" IN_LIST SONDER_LLAMACPP_FEATURE_DEFS)
        target_compile_definitions(sonder_llamacpp_tests PRIVATE SONDER_CPLM_TREE2_PROTOTYPE=1)
    endif()
    target_compile_definitions(sonder_llamacpp_tests PRIVATE
        SONDER_LLAMACPP_VOCAB_DIR="${SONDER_LLAMACPP_VOCAB_DIR}"
        SONDER_LLAMACPP_TEMPLATES_DIR="${llamacpp_SOURCE_DIR}/models/templates"
        SONDER_CHAT_FORMAT_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden/chat_format"
        SONDER_CPLM_GOLDEN_DIR="${CMAKE_BINARY_DIR}/cplm_goldens"
        SONDER_EXPECTED_LLAMACPP_TAG="${SONDER_LLAMACPP_RESOLVED_TAG}")
    # The tests of SI's upstream patches call common/ code compiled into sonder_llama_chat directly
    # (it reaches the test through sonder_backend_llamacpp's static link closure) and include its
    # headers as external directories, like chat_format.cpp: the Jinja engine
    # (test_jinja_input_provenance.cpp) and the JSON-schema converter's warning
    # (test_chat_format_hardening.cpp). Without the chat subset those cases compile out.
    if(SONDER_LLAMACPP_CHAT_TEMPLATES)
        if(MSVC)
            set_source_files_properties(test_jinja_input_provenance.cpp test_chat_format_hardening.cpp PROPERTIES
                COMPILE_OPTIONS "/external:I${llamacpp_SOURCE_DIR}/common;/external:W0")
        else()
            set_source_files_properties(test_jinja_input_provenance.cpp test_chat_format_hardening.cpp PROPERTIES
                COMPILE_OPTIONS "-isystem;${llamacpp_SOURCE_DIR}/common")
        endif()
    endif()
endif()

add_executable(sonder_llamacpp_integration test_llamacpp_integration.cpp)
target_link_libraries(sonder_llamacpp_integration PRIVATE
    sonder_backend_llamacpp sonder::inference sonder_doctest)
target_include_directories(sonder_llamacpp_integration PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
sonder_set_warnings(sonder_llamacpp_integration)
add_test(NAME sonder.llamacpp.integration COMMAND sonder_llamacpp_integration)
set_tests_properties(sonder.llamacpp.integration PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "SONDER_SKIP_COOPMAT_CANARY=1")

add_executable(sonder_llamacpp_moe_cache_trace test_moe_cache_trace.cpp)
# Backend first, then sonder_inference: single-pass GNU ld must see sonder_inference after the
# backend archive that needs it (same as sonder_llamacpp_tests above).
target_link_libraries(sonder_llamacpp_moe_cache_trace PRIVATE sonder_backend_llamacpp sonder::inference)
target_link_libraries(sonder_llamacpp_moe_cache_trace PRIVATE llama ggml)
target_include_directories(sonder_llamacpp_moe_cache_trace PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
sonder_set_warnings(sonder_llamacpp_moe_cache_trace)
add_test(NAME sonder.llamacpp.moe_cache_trace COMMAND sonder_llamacpp_moe_cache_trace)
# The variable is set on the test process, the way an operator sets it on `sonder-infer serve`.
set_tests_properties(sonder.llamacpp.moe_cache_trace PROPERTIES
    SKIP_RETURN_CODE 77 TIMEOUT 300
    ENVIRONMENT "SONDER_SKIP_COOPMAT_CANARY=1;LLAMA_MOE_CACHE_TRACE=${CMAKE_CURRENT_BINARY_DIR}/moe-cache-trace.mct")

if(GGML_CUDA AND TARGET ggml-cuda)
    include(SonderCudaCheck)
    sonder_register_cuda_sass_test(ggml-cuda)
endif()
