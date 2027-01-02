function(agr_add_test test_name source_file)
    add_executable(${test_name} ${source_file})
    target_link_libraries(${test_name} PRIVATE agr_orchestration agr_inference agr_residency agr_execution agr_primitives agr_analysis agr_engine agr_model agr_scheduler agr_backend agr_llm agr_mem agr_core agr_hydroxl)
    target_include_directories(${test_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
    add_dependencies(${test_name} agr_shaders)
    add_test(NAME ${test_name} COMMAND ${test_name})
endfunction()

# Phase 1
agr_add_test(test_cpu_detector hardware/test_cpu_detector.cpp)
agr_add_test(test_memory_detector memory/test_memory_detector.cpp)
agr_add_test(test_gpu_detector hardware/test_gpu_detector.cpp)
agr_add_test(test_vulkan_detector vulkan/test_vulkan_detector.cpp)
agr_add_test(test_cuda_detector cuda/test_cuda_detector.cpp)
agr_add_test(test_json_serialization hardware/test_json_serialization.cpp)

# Phase 2
agr_add_test(test_cpu_reference_vector_add hardware/test_cpu_reference_vector_add.cpp)
agr_add_test(test_vulkan_backend_lifecycle vulkan/test_vulkan_backend_lifecycle.cpp)
agr_add_test(test_vulkan_vector_add_correctness vulkan/test_vulkan_vector_add_correctness.cpp)
agr_add_test(test_vulkan_buffer_transfer vulkan/test_vulkan_buffer_transfer.cpp)
agr_add_test(test_vulkan_invalid_buffer_handling vulkan/test_vulkan_invalid_buffer_handling.cpp)
agr_add_test(test_benchmark_formatting benchmark/test_benchmark_formatting.cpp)
agr_add_test(test_vulkan_descriptor_reuse vulkan/test_vulkan_descriptor_reuse.cpp)

# Phase 3
agr_add_test(test_llm_availability llm/test_llm_availability.cpp)
agr_add_test(test_llm_model_path llm/test_llm_model_path.cpp)
agr_add_test(test_llm_cpu_inference llm/test_llm_cpu_inference.cpp)
agr_add_test(test_llm_vulkan_inference vulkan/test_llm_vulkan_inference.cpp)
agr_add_test(test_llm_mode_distinction llm/test_llm_mode_distinction.cpp)

# Phase 4 - Memory
agr_add_test(test_mem_cpu_alloc memory/test_mem_cpu_alloc.cpp)
agr_add_test(test_mem_vulkan_alloc vulkan/test_mem_vulkan_alloc.cpp)
agr_add_test(test_mem_cpu_to_gpu_transfer memory/test_mem_cpu_to_gpu_transfer.cpp)
agr_add_test(test_mem_gpu_to_cpu_transfer memory/test_mem_gpu_to_cpu_transfer.cpp)
agr_add_test(test_mem_statistics memory/test_mem_statistics.cpp)
agr_add_test(test_mem_pool_reuse memory/test_mem_pool_reuse.cpp)
agr_add_test(test_mem_lru_eviction memory/test_mem_lru_eviction.cpp)
agr_add_test(test_mem_priority_eviction memory/test_mem_priority_eviction.cpp)
agr_add_test(test_mem_invalid_ops memory/test_mem_invalid_ops.cpp)

# Phase 4 - Automatic Backend Selection
agr_add_test(test_backend_cpu_detected hardware/test_backend_cpu_detected.cpp)
agr_add_test(test_backend_vulkan_detected vulkan/test_backend_vulkan_detected.cpp)
agr_add_test(test_backend_cuda_graceful cuda/test_backend_cuda_graceful.cpp)
agr_add_test(test_backend_enumeration hardware/test_backend_enumeration.cpp)
agr_add_test(test_backend_auto_select hardware/test_backend_auto_select.cpp)
agr_add_test(test_backend_cpu_fallback hardware/test_backend_cpu_fallback.cpp)

set_tests_properties(
    test_vulkan_vector_add_correctness
    test_vulkan_buffer_transfer
    test_vulkan_descriptor_reuse
    test_llm_cpu_inference
    test_llm_vulkan_inference
    test_llm_mode_distinction
    test_mem_vulkan_alloc
    test_mem_cpu_to_gpu_transfer
    test_mem_gpu_to_cpu_transfer
    test_backend_vulkan_detected
    test_backend_auto_select
    PROPERTIES SKIP_RETURN_CODE 77
)

# Phase 5 - Adaptive Heterogeneous Scheduler
agr_add_test(test_sched_cpu_only scheduling/test_sched_cpu_only.cpp)
agr_add_test(test_sched_cost_model scheduling/test_sched_cost_model.cpp)
agr_add_test(test_sched_oom_rejection scheduling/test_sched_oom_rejection.cpp)
agr_add_test(test_sched_residency_bias scheduling/test_sched_residency_bias.cpp)
agr_add_test(test_sched_feedback_loop scheduling/test_sched_feedback_loop.cpp)
agr_add_test(test_sched_fallback scheduling/test_sched_fallback.cpp)

# Phase 6 - Model / Layer Manager & Prefetch
agr_add_test(test_model_manager scheduling/test_model_manager.cpp)
agr_add_test(test_layer_dependencies scheduling/test_layer_dependencies.cpp)
agr_add_test(test_residency_transitions scheduling/test_residency_transitions.cpp)
agr_add_test(test_prefetch_engine scheduling/test_prefetch_engine.cpp)

# Phase 7 - Inference Backend & HeteroRuntime
agr_add_test(test_inference_backend_init hardware/test_inference_backend_init.cpp)
agr_add_test(test_inference_runtime_init engine/test_inference_runtime_init.cpp)
agr_add_test(test_inference_invalid_model engine/test_inference_invalid_model.cpp)
agr_add_test(test_inference_model_info engine/test_inference_model_info.cpp)

# Phase 8 - Profiling & Auto-Tuning
agr_add_test(test_performance_history benchmark/test_performance_history.cpp)
agr_add_test(test_auto_tuner benchmark/test_auto_tuner.cpp)
agr_add_test(test_profiler_persistence benchmark/test_profiler_persistence.cpp)

# Phase 9 - Large-Model & Advanced Workload Optimization
agr_add_test(test_p9_model_types engine/test_p9_model_types.cpp)
agr_add_test(test_p9_workload_registry engine/test_p9_workload_registry.cpp)
agr_add_test(test_p9_execution_policy engine/test_p9_execution_policy.cpp)
agr_add_test(test_p9_multi_model engine/test_p9_multi_model.cpp)
agr_add_test(test_p9_memory_pressure memory/test_p9_memory_pressure.cpp)
agr_add_test(test_p9_cancellation engine/test_p9_cancellation.cpp)
agr_add_test(test_p9_strategy_selection engine/test_p9_strategy_selection.cpp)
agr_add_test(test_p9_policy_ceiling engine/test_p9_policy_ceiling.cpp)

# Phase 11 - Universal Execution Engine Interface
agr_add_test(test_p11_engine_interface engine/test_p11_engine_interface.cpp)
agr_add_test(test_p11_registry engine/test_p11_registry.cpp)
agr_add_test(test_p11_llm_via_engine llm/test_p11_llm_via_engine.cpp)

set_tests_properties(
    test_p11_llm_via_engine
    PROPERTIES SKIP_RETURN_CODE 77
)

# Phase 12 - Model Inspection and Capability Analysis
agr_add_test(test_p12_model_requirements engine/test_p12_model_requirements.cpp)
agr_add_test(test_p12_gguf_inspector engine/test_p12_gguf_inspector.cpp)
agr_add_test(test_p12_capability_analyzer engine/test_p12_capability_analyzer.cpp)

# Phase 13 - Execution Planner
agr_add_test(test_p13_execution_planner orchestration/test_p13_execution_planner.cpp)

# Phase 14 - Real Model Residency & Streaming
agr_add_test(test_p14_file_source orchestration/test_p14_file_source.cpp)
agr_add_test(test_p14_bounds_check orchestration/test_p14_bounds_check.cpp)
agr_add_test(test_p14_ram_residency orchestration/test_p14_ram_residency.cpp)
agr_add_test(test_p14_budget_enforcement orchestration/test_p14_budget_enforcement.cpp)
agr_add_test(test_p14_eviction orchestration/test_p14_eviction.cpp)
agr_add_test(test_p14_prefetch orchestration/test_p14_prefetch.cpp)
agr_add_test(test_p14_failure_handling orchestration/test_p14_failure_handling.cpp)
agr_add_test(test_p14_plan_integration orchestration/test_p14_plan_integration.cpp)
agr_add_test(test_p14_large_offsets orchestration/test_p14_large_offsets.cpp)
agr_add_test(test_p14_cancellation orchestration/test_p14_cancellation.cpp)
agr_add_test(test_p14_concurrent orchestration/test_p14_concurrent.cpp)
agr_add_test(test_p14_real_gguf orchestration/test_p14_real_gguf.cpp)

# Phase 15 - Heterogeneous Execution Graph
agr_add_test(test_p15_graph_validation engine/test_p15_graph_validation.cpp)
agr_add_test(test_p15_graph_scheduling scheduling/test_p15_graph_scheduling.cpp)
agr_add_test(test_p15_graph_failures engine/test_p15_graph_failures.cpp)
agr_add_test(test_p15_graph_integration engine/test_p15_graph_integration.cpp)

# Phase 16 - Native HeteroAccel Execution Primitives
agr_add_test(test_p16_tensor_types engine/test_p16_tensor_types.cpp)
agr_add_test(test_p16_host_buffer engine/test_p16_host_buffer.cpp)
agr_add_test(test_p16_tensor engine/test_p16_tensor.cpp)
agr_add_test(test_p16_cpu_ops engine/test_p16_cpu_ops.cpp)
agr_add_test(test_p16_backend_executor hardware/test_p16_backend_executor.cpp)
agr_add_test(test_p16_graph_integration engine/test_p16_graph_integration.cpp)

set_tests_properties(
    test_p12_gguf_inspector
    test_p14_large_offsets
    test_p14_real_gguf
    PROPERTIES SKIP_RETURN_CODE 77
)

# Phase 17 - HydroXL Native Inference Engine
agr_add_test(test_p17_dequant          hydroxl/test_p17_dequant.cpp)
agr_add_test(test_p17_ops              hydroxl/test_p17_ops.cpp)
agr_add_test(test_p17_kv_cache         hydroxl/test_p17_kv_cache.cpp)
agr_add_test(test_p17_sampler          hydroxl/test_p17_sampler.cpp)
agr_add_test(test_p17_gguf_loader      hydroxl/test_p17_gguf_loader.cpp)
agr_add_test(test_p17_engine_lifecycle hydroxl/test_p17_engine_lifecycle.cpp)
agr_add_test(test_p17_real_model       hydroxl/test_p17_real_model.cpp)

set_tests_properties(
    test_p17_gguf_loader
    test_p17_real_model
    PROPERTIES SKIP_RETURN_CODE 77
)

# Phase 18/19 - Plugin system (discovery, ABI negotiation, lifecycle)
agr_add_test(test_p18_plugin plugin/test_p18_plugin.cpp)
target_link_libraries(test_p18_plugin PRIVATE agr_plugin)
target_compile_definitions(test_p18_plugin PRIVATE
    AGR_TEST_PLUGIN_DIR="$<TARGET_FILE_DIR:hydroxl_test_plugin>"
)

# Phase 19 - Dequantization validated against the bundled GGML reference.
# The test links the real ggml library and calls its quantize_row_*_ref /
# dequantize_row_* functions directly (no transcribed reference code).
agr_add_test(test_p19_dequant_ref hydroxl/test_p19_dequant_ref.cpp)
target_link_libraries(test_p19_dequant_ref PRIVATE ggml)
target_include_directories(test_p19_dequant_ref PRIVATE
    ${llama_cpp_SOURCE_DIR}/ggml/src
    ${llama_cpp_SOURCE_DIR}/ggml/include
)

# Phase 19 - GGUF parser robustness + byte-level BPE tokenizer on a
# synthetic GGUF file whose tensors are quantized by the real ggml library.
agr_add_test(test_p19_gguf_tokenizer hydroxl/test_p19_gguf_tokenizer.cpp)
target_link_libraries(test_p19_gguf_tokenizer PRIVATE ggml)
target_include_directories(test_p19_gguf_tokenizer PRIVATE
    ${llama_cpp_SOURCE_DIR}/ggml/src
    ${llama_cpp_SOURCE_DIR}/ggml/include
)

# Ensure the plugin DLLs are built before the plugin test runs.
add_dependencies(test_p18_plugin hydroxl_test_plugin test_plugin_badabi)
set_tests_properties(test_p18_plugin PROPERTIES
    DEPENDS "hydroxl_test_plugin;test_plugin_badabi"
)
# Phase 20 - Maturation, Optimization, and Validation
agr_add_test(test_p20_context_validation hydroxl/test_p20_context_validation.cpp)
agr_add_test(test_p20_benchmark          hydroxl/test_p20_benchmark.cpp)

if(WIN32)
    target_link_libraries(test_p20_benchmark PRIVATE psapi)
endif()

set_tests_properties(
    test_p20_context_validation
    test_p20_benchmark
    PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
)

# Phase 21 - Universal Hardware-Aware Engine Orchestration
agr_add_test(test_p21_hardware_detector     orchestration/test_p21_hardware_detector.cpp)
agr_add_test(test_p21_orchestrator          orchestration/test_p21_orchestrator.cpp)
agr_add_test(test_p21_backend_capabilities  orchestration/test_p21_backend_capabilities.cpp)
agr_add_test(test_p21_e2e_orchestration     orchestration/test_p21_e2e_orchestration.cpp)

set_tests_properties(
    test_p21_e2e_orchestration
    PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
)

# Phase 22 - Vulkan Tensor Execution Pipeline
agr_add_test(test_p22_vulkan_ops    vulkan/test_p22_vulkan_ops.cpp)
agr_add_test(test_p22_vulkan_engine vulkan/test_p22_vulkan_engine.cpp)
set_tests_properties(test_p22_vulkan_ops test_p22_vulkan_engine
    PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# Phase 23 - Stable Public API and Developer SDK
agr_add_test(test_p23_sdk_init       sdk/test_p23_sdk_init.cpp)
target_link_libraries(test_p23_sdk_init PRIVATE agr_sdk)

agr_add_test(test_p23_sdk_model      sdk/test_p23_sdk_model.cpp)
target_link_libraries(test_p23_sdk_model PRIVATE agr_sdk)

agr_add_test(test_p23_sdk_infer      sdk/test_p23_sdk_infer.cpp)
target_link_libraries(test_p23_sdk_infer PRIVATE agr_sdk)

agr_add_test(test_p23_sdk_backends   sdk/test_p23_sdk_backends.cpp)
target_link_libraries(test_p23_sdk_backends PRIVATE agr_sdk)

agr_add_test(test_p23_sdk_concurrent sdk/test_p23_sdk_concurrent.cpp)
target_link_libraries(test_p23_sdk_concurrent PRIVATE agr_sdk)

set_tests_properties(
    test_p23_sdk_model
    test_p23_sdk_infer
    test_p23_sdk_concurrent
    PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
)

# Phase 24 - Native Streaming and Intelligent Runtime Resource Management
agr_add_test(test_p24_perf_profile sdk/test_p24_perf_profile.cpp)
target_link_libraries(test_p24_perf_profile PRIVATE agr_sdk)

agr_add_test(test_p24_memory_est   sdk/test_p24_memory_est.cpp)
target_link_libraries(test_p24_memory_est PRIVATE agr_sdk)

agr_add_test(test_p24_streaming    sdk/test_p24_streaming.cpp)
target_link_libraries(test_p24_streaming PRIVATE agr_sdk)

agr_add_test(test_p24_install      sdk/test_p24_install.cpp)
target_link_libraries(test_p24_install PRIVATE agr_sdk)

# The install test uses relative paths resolved from the repo root
set_tests_properties(test_p24_install PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

set_tests_properties(
    test_p24_streaming
    test_p24_memory_est
    PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
)

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    add_test(NAME test_p24_python_bindings
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../python/test_heteroaccel.py
    )
    set_tests_properties(test_p24_python_bindings PROPERTIES
        ENVIRONMENT "HETEROACCEL_LIB_PATH=$<TARGET_FILE:heteroaccel>"
        TIMEOUT 180
    )
    # Generated architecture catalog is in sync with its cached metadata (offline).
    add_test(NAME test_arch_catalog
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../scripts/arch_discovery.py check
    )
endif()

# Phase 25 — Release Readiness
agr_add_test(test_p25_version             cli/test_p25_version.cpp)
target_link_libraries(test_p25_version    PRIVATE agr_sdk)

agr_add_test(test_p25_license             cli/test_p25_license.cpp)
target_compile_definitions(test_p25_license PRIVATE
    HETEROACCEL_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

agr_add_test(test_p25_orchestrator_cli    cli/test_p25_orchestrator_cli.cpp)

agr_add_test(test_p25_release             cli/test_p25_release.cpp)
target_link_libraries(test_p25_release    PRIVATE agr_sdk)

agr_add_test(test_p25_perf_persist        cli/test_p25_perf_persist.cpp)
target_link_libraries(test_p25_perf_persist PRIVATE agr_sdk)

# Phase 26 - Real CUDA Backend & Explicit Backend Selection
agr_add_test(test_p26_cuda_runtime_errors cuda/test_p26_cuda_runtime_errors.cpp)
agr_add_test(test_p26_cuda_runtime_hw     cuda/test_p26_cuda_runtime_hw.cpp)
agr_add_test(test_p26_backend_selection   cuda/test_p26_backend_selection.cpp)
agr_add_test(test_p26_llama_selection     cuda/test_p26_llama_selection.cpp)
agr_add_test(test_p26_cuda_real_model     cuda/test_p26_cuda_real_model.cpp)

set_tests_properties(
    test_p26_cuda_runtime_hw
    test_p26_cuda_real_model
    PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 180
)
set_tests_properties(
    test_p26_llama_selection
    PROPERTIES
        TIMEOUT 180
)


agr_add_test(test_parallel_pool hydroxl/test_parallel_pool.cpp)
agr_add_test(test_quant_tiles hydroxl/test_quant_tiles.cpp)

# Phase 27 - HydroXL Universal Model & Quantization Support
agr_add_test(test_p27_quant_decoders hydroxl/test_p27_quant_decoders.cpp)
target_link_libraries(test_p27_quant_decoders PRIVATE ggml)
target_include_directories(test_p27_quant_decoders PRIVATE
    ${llama_cpp_SOURCE_DIR}/ggml/src
    ${llama_cpp_SOURCE_DIR}/ggml/include
)

agr_add_test(test_p27_architectures hydroxl/test_p27_architectures.cpp)
target_link_libraries(test_p27_architectures PRIVATE llama ggml)
target_include_directories(test_p27_architectures PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
)
set_tests_properties(
    test_p27_architectures
    PROPERTIES
        TIMEOUT 180
)

# Phase 28 - Cross-platform & hardware validation
agr_add_test(test_p28_portability compat/test_p28_portability.cpp)

# Phase 29 - Benchmark harness & performance regression gate
agr_add_test(test_p29_perf_regression benchmark/test_p29_perf_regression.cpp)
target_link_libraries(test_p29_perf_regression PRIVATE agr_bench)
set_tests_properties(test_p29_perf_regression PROPERTIES TIMEOUT 600)

agr_add_test(test_p29_real_model_equiv hydroxl/test_p29_real_model_equiv.cpp)
target_link_libraries(test_p29_real_model_equiv PRIVATE llama ggml)
target_include_directories(test_p29_real_model_equiv PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
)
set_tests_properties(test_p29_real_model_equiv PROPERTIES TIMEOUT 600)

# Phase 31 - Unified Collaborative Multi-Engine Inference Runtime
agr_add_test(test_p31_engine_contracts           orchestration/test_p31_engine_contracts.cpp)
agr_add_test(test_p31_collaborative_orchestrator orchestration/test_p31_collaborative_orchestrator.cpp)
agr_add_test(test_p31_hardware_matrix            orchestration/test_p31_hardware_matrix.cpp)
agr_add_test(test_p31_resource_memory_pressure   orchestration/test_p31_resource_memory_pressure.cpp)

agr_add_test(test_p31_e2e_unified_cli_sdk        sdk/test_p31_e2e_unified_cli_sdk.cpp)
target_link_libraries(test_p31_e2e_unified_cli_sdk PRIVATE agr_sdk)
set_tests_properties(test_p31_e2e_unified_cli_sdk PROPERTIES TIMEOUT 300)

# Phase 32 - Final Execution, Cross-Validation, Stabilization & Release
agr_add_test(test_p32_release_validation         compat/test_p32_release_validation.cpp)
target_link_libraries(test_p32_release_validation PRIVATE agr_sdk)
set_tests_properties(test_p32_release_validation PROPERTIES TIMEOUT 300)

# Phase 33 - Response Quality, Generation Control & Colibri Verification
agr_add_test(test_p33_response_quality           generation/test_p33_response_quality.cpp)
target_link_libraries(test_p33_response_quality PRIVATE agr_sdk)
set_tests_properties(test_p33_response_quality PROPERTIES TIMEOUT 600)

# Phase 34 - Model Compatibility, Format Support & Capability Registry
agr_add_test(test_p34_model_compat               compat/test_p34_model_compat.cpp)
target_link_libraries(test_p34_model_compat PRIVATE agr_sdk agr_compat)
target_compile_definitions(test_p34_model_compat PRIVATE AGR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_p34_model_compat PROPERTIES TIMEOUT 600)

# Phase 35 & 35A - HydroXL Native Engine & Runtime Correctness/Performance Audit
agr_add_test(test_p35_runtime_audit              orchestration/test_p35_runtime_audit.cpp)
target_link_libraries(test_p35_runtime_audit PRIVATE agr_sdk agr_compat)
target_compile_definitions(test_p35_runtime_audit PRIVATE AGR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
set_tests_properties(test_p35_runtime_audit PROPERTIES TIMEOUT 600)

agr_add_test(test_p36_universal_gpu_ecosystem    orchestration/test_p36_universal_gpu_ecosystem.cpp)
target_link_libraries(test_p36_universal_gpu_ecosystem PRIVATE agr_sdk agr_compat)
set_tests_properties(test_p36_universal_gpu_ecosystem PROPERTIES TIMEOUT 120)

agr_add_test(test_p36_metal_backend              metal/test_p36_metal_backend.cpp)
target_link_libraries(test_p36_metal_backend PRIVATE agr_sdk agr_compat)
set_tests_properties(test_p36_metal_backend PROPERTIES TIMEOUT 180)

# Phase 37 - Qwen3 / Qwen3-MoE, IQ4_XS Quantization & Scalability Verification
agr_add_test(test_p37_qwen3_moe_and_scalability hydroxl/test_p37_qwen3_moe_and_scalability.cpp)
target_link_libraries(test_p37_qwen3_moe_and_scalability PRIVATE agr_sdk agr_compat llama ggml)
target_include_directories(test_p37_qwen3_moe_and_scalability PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${llama_cpp_SOURCE_DIR}/ggml/src
)
set_tests_properties(test_p37_qwen3_moe_and_scalability PROPERTIES TIMEOUT 240)

# Phase 38 - Native Metal Execution Audit, Memory Telemetry, Batched Prefill & SDK APIs
agr_add_test(test_p38_metal_audit_perf_and_sdk metal/test_p38_metal_audit_perf_and_sdk.cpp)
target_link_libraries(test_p38_metal_audit_perf_and_sdk PRIVATE agr_sdk agr_compat llama ggml)
target_include_directories(test_p38_metal_audit_perf_and_sdk PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${llama_cpp_SOURCE_DIR}/ggml/src
)
set_tests_properties(test_p38_metal_audit_perf_and_sdk PROPERTIES TIMEOUT 240)

# Phase 39 - Inference Engine Performance Intelligence & Optimization
agr_add_test(test_p39_perf_intelligence hydroxl/test_p39_perf_intelligence.cpp)
target_link_libraries(test_p39_perf_intelligence PRIVATE agr_sdk agr_compat llama ggml)
target_include_directories(test_p39_perf_intelligence PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${llama_cpp_SOURCE_DIR}/ggml/src
)
target_compile_definitions(test_p39_perf_intelligence PRIVATE
    AGR_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_tests_properties(test_p39_perf_intelligence PROPERTIES TIMEOUT 300)

# Phase 39.1 - Model Inference Correctness, Numerical Validation & Reference Parity
agr_add_test(test_p39_1_inference_correctness hydroxl/test_p39_1_inference_correctness.cpp)
target_link_libraries(test_p39_1_inference_correctness PRIVATE agr_sdk agr_compat llama ggml)
target_include_directories(test_p39_1_inference_correctness PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${llama_cpp_SOURCE_DIR}/ggml/src
)
set_tests_properties(test_p39_1_inference_correctness PROPERTIES TIMEOUT 300)

# M0-M2 - Native hydroxl CLI & M1/M2 Metal kernel parity tests
agr_add_test(test_hydroxl_cli cli/test_hydroxl_cli.cpp)
target_sources(test_hydroxl_cli PRIVATE
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/commands.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/config.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/home.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/hub.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/monitor.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/model_library.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/performance.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/selector.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/subprocess.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/terminal.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/tui.cpp
)
target_include_directories(test_hydroxl_cli PRIVATE
    ${llama_cpp_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src
    ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(test_hydroxl_cli PRIVATE agr_compat agr_orchestration agr_hydroxl agr_core)
target_compile_definitions(test_hydroxl_cli PRIVATE
    HYDROXL_CLI_VERSION="${PROJECT_VERSION}"
    HYDROXL_GIT_COMMIT="test"
)

# M18 - Cache for experts of models larger than memory
agr_add_test(test_expert_cache hydroxl/test_expert_cache.cpp)
target_link_libraries(test_expert_cache PRIVATE agr_hydroxl)

# M23 - Checking guessed tokens several at a time
agr_add_test(test_speculative_decoder hydroxl/test_speculative_decoder.cpp)
target_link_libraries(test_speculative_decoder PRIVATE agr_hydroxl)

# M15 - Calculator, formula rendering and loop detection
agr_add_test(test_math_assist generation/test_math_assist.cpp)
target_link_libraries(test_math_assist PRIVATE agr_generation)

# M13 - Self-updater: pure logic, then complete updates of a small self-replacing
# program built from the real update engine (loopback releases and local Git remotes).
set(HYDROXL_UPDATER_SOURCES
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/crypto.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/subprocess.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/terminal.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/updater.cpp
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src/update_notice.cpp
)
agr_add_test(test_hydroxl_updater cli/test_hydroxl_updater.cpp)
target_sources(test_hydroxl_updater PRIVATE ${HYDROXL_UPDATER_SOURCES})
target_include_directories(test_hydroxl_updater PRIVATE
    ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src ${llama_cpp_SOURCE_DIR}/vendor)

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    set(_fixtures)
    # fails_when_installed starts in the unpacked archive but not from its final location.
    foreach(_v old new fails fails_when_installed)
        add_executable(update_fixture_${_v} update/fixture_main.cpp ${HYDROXL_UPDATER_SOURCES})
        target_include_directories(update_fixture_${_v} PRIVATE
            ${CMAKE_SOURCE_DIR}/apps/hydroxl-cli/src ${llama_cpp_SOURCE_DIR}/vendor)
        target_link_libraries(update_fixture_${_v} PRIVATE Threads::Threads)
        list(APPEND _fixtures "--${_v}=$<TARGET_FILE:update_fixture_${_v}>")
    endforeach()
    target_compile_definitions(update_fixture_old PRIVATE FIXTURE_VERSION="1.0.0")
    target_compile_definitions(update_fixture_new PRIVATE FIXTURE_VERSION="1.1.0")
    target_compile_definitions(update_fixture_fails PRIVATE FIXTURE_VERSION="1.1.0" FIXTURE_FAILS=1)
    target_compile_definitions(update_fixture_fails_when_installed PRIVATE FIXTURE_VERSION="1.1.0" FIXTURE_FAILS=2)
    foreach(_suite Package Source)
        string(TOLOWER ${_suite} _name)
        add_test(NAME test_hydroxl_update_${_name}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/update/test_update.py ${_suite}
                ${_fixtures} --repo=${CMAKE_SOURCE_DIR} --json-include=${llama_cpp_SOURCE_DIR}/vendor
                --cmake=${CMAKE_COMMAND} "--generator=${CMAKE_GENERATOR}" "--cxx=${CMAKE_CXX_COMPILER}")
        set_tests_properties(test_hydroxl_update_${_name} PROPERTIES TIMEOUT 600)
    endforeach()
    # scripts/install.sh and scripts/install.ps1, with the same small program in real packages
    add_test(NAME test_install_script
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/install/test_install.py
            --old=$<TARGET_FILE:update_fixture_old> --new=$<TARGET_FILE:update_fixture_new> --fails=$<TARGET_FILE:update_fixture_fails>)
    set_tests_properties(test_install_script PROPERTIES TIMEOUT 600)
else()
    message(WARNING "Python 3 not found: the update integration tests are not registered.")
endif()

agr_add_test(test_m1_m2_metal_kernels metal/test_m1_m2_metal_kernels.cpp)
target_link_libraries(test_m1_m2_metal_kernels PRIVATE agr_sdk agr_compat llama ggml)
target_include_directories(test_m1_m2_metal_kernels PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
    ${llama_cpp_SOURCE_DIR}/ggml/src
)
set_tests_properties(test_m1_m2_metal_kernels PROPERTIES TIMEOUT 180)

if(AGR_USE_METAL)
    agr_add_test(test_metal_decode metal/test_metal_decode.cpp)
    target_link_libraries(test_metal_decode PRIVATE agr_hydroxl llama ggml)
    target_include_directories(test_metal_decode PRIVATE ${llama_cpp_SOURCE_DIR}/ggml/include ${llama_cpp_SOURCE_DIR}/ggml/src)
    set_tests_properties(test_metal_decode PROPERTIES TIMEOUT 180)
    agr_add_test(test_metal_matrix_units metal/test_metal_matrix_units.mm)
    set_source_files_properties(metal/test_metal_matrix_units.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(test_metal_matrix_units PRIVATE agr_sdk agr_compat llama ggml)
    target_include_directories(test_metal_matrix_units PRIVATE
        ${llama_cpp_SOURCE_DIR}/include
        ${llama_cpp_SOURCE_DIR}/ggml/include
        ${llama_cpp_SOURCE_DIR}/ggml/src
    )
    set_tests_properties(test_metal_matrix_units PROPERTIES TIMEOUT 180)
    agr_add_test(test_metal_projections metal/test_metal_projections.mm)
    set_source_files_properties(metal/test_metal_projections.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(test_metal_projections PRIVATE agr_sdk agr_compat llama ggml)
    target_include_directories(test_metal_projections PRIVATE
        ${llama_cpp_SOURCE_DIR}/include
        ${llama_cpp_SOURCE_DIR}/ggml/include
        ${llama_cpp_SOURCE_DIR}/ggml/src
    )
    set_tests_properties(test_metal_projections PROPERTIES TIMEOUT 180)
endif()

# M2.5 - Universal Conversational Intelligence & Chat Correctness regression suite
agr_add_test(test_conversational_intelligence generation/test_conversational_intelligence.cpp)
target_link_libraries(test_conversational_intelligence PRIVATE agr_generation agr_hydroxl agr_orchestration agr_core)
target_include_directories(test_conversational_intelligence PRIVATE
    ${CMAKE_SOURCE_DIR}/src
)
set_tests_properties(test_conversational_intelligence PROPERTIES TIMEOUT 60)

# Architecture registry: every executable graph against llama.cpp
agr_add_test(test_arch_parity hydroxl/test_arch_parity.cpp)
target_link_libraries(test_arch_parity PRIVATE agr_compat llama ggml)
target_include_directories(test_arch_parity PRIVATE
    ${llama_cpp_SOURCE_DIR}/include
    ${llama_cpp_SOURCE_DIR}/ggml/include
)
set_tests_properties(test_arch_parity PROPERTIES TIMEOUT 300)

# How replies end: completion status, repeated text, context limits and long answers, on every backend that runs here
add_executable(test_response_completion generation/test_response_completion.cpp)
target_link_libraries(test_response_completion PRIVATE agr_orchestration agr_generation)
target_include_directories(test_response_completion PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
add_dependencies(test_response_completion agr_shaders)
add_test(NAME test_response_completion_model COMMAND test_arch_parity --write qwen3moe test_response_completion_moe.gguf)
add_test(NAME test_response_completion COMMAND test_response_completion test_response_completion_moe.gguf)
set_tests_properties(test_response_completion_model PROPERTIES FIXTURES_SETUP reply_model)
set_tests_properties(test_response_completion PROPERTIES FIXTURES_REQUIRED reply_model TIMEOUT 300)

# Choosing a model in `hydroxl bench` and `hydroxl chat`: the real program in a pseudo-terminal, with small real models
if(Python3_Interpreter_FOUND)
    add_test(NAME test_hydroxl_select
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cli/test_select.py
            --cli=$<TARGET_FILE:hydroxl-cli> --fixtures=$<TARGET_FILE:test_arch_parity>)
    set_tests_properties(test_hydroxl_select PROPERTIES TIMEOUT 300)
endif()

# The documents: links lead somewhere, with the right upper and lower case; images and tables match the benchmark records
if(Python3_Interpreter_FOUND)
    add_test(NAME test_docs_links COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/docs/test_links.py)
    add_test(NAME test_version_numbers COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/docs/test_version.py)
    add_test(NAME test_docs_benchmarks COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/make_readme_charts.py --check)
endif()

target_compile_definitions(test_p24_install PRIVATE AGR_BUILD_DIR="${CMAKE_BINARY_DIR}")

# These compare what was compiled with the version of this project
foreach(t test_p23_sdk_init test_p24_install test_p25_version test_p25_release test_p38_metal_audit_perf_and_sdk)
    target_compile_definitions(${t} PRIVATE
        AGR_PROJECT_VERSION="${PROJECT_VERSION}"
        AGR_PROJECT_VERSION_MAJOR=${PROJECT_VERSION_MAJOR}
        AGR_PROJECT_VERSION_MINOR=${PROJECT_VERSION_MINOR}
        AGR_PROJECT_VERSION_PATCH=${PROJECT_VERSION_PATCH})
endforeach()

# A new installation from its first start: the program as in a package, in a user folder of its own
if(Python3_Interpreter_FOUND AND TARGET hydroxl-cli-package-test)
    add_test(NAME test_hydroxl_first_start
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cli/test_first_start.py
            --cli=$<TARGET_FILE:hydroxl-cli-package-test> --fixtures=$<TARGET_FILE:test_arch_parity>)
    set_tests_properties(test_hydroxl_first_start PROPERTIES TIMEOUT 300)
endif()
