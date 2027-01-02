# History

How the project developed, in numbered phases and milestones, and the reports written at the time. **These pages are not updated.** Numbers, paths and plans in them may be
out of date. Today's state: [README](../../README.md), [architecture](../../ARCHITECTURE.md), [benchmarks](../benchmarks/README.md).

## Reports

- M2.5 90+ tok/s Throughput Report (`100.97` / `95.37 tok/s` verified): [docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md](M2_5_90PLUS_THROUGHPUT_REPORT.md)
- M2.5 Conversational Intelligence Report: [docs/history/M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md](M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md)
- M2.5 Results Report (`95.87 tok/s` post-memfix baseline): [docs/history/M2_5_90TOKS_RESULTS_REPORT.md](M2_5_90TOKS_RESULTS_REPORT.md)
- M2.5 Memory Pressure Audit: [docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md](M2_5_MEMORY_PRESSURE_AUDIT.md)
- M1–M2 Results Report: [docs/history/M1_M2_RESULTS_REPORT.md](M1_M2_RESULTS_REPORT.md)
- M0 Audit & Normalized Baseline: [docs/history/M0_AUDIT_AND_BASELINE.md](M0_AUDIT_AND_BASELINE.md)
- Phase 39 Reports: [docs/history/PHASE39_IMPLEMENTATION_REPORT.md](PHASE39_IMPLEMENTATION_REPORT.md) | [docs/history/PHASE39_1_INFERENCE_CORRECTNESS_REPORT.md](PHASE39_1_INFERENCE_CORRECTNESS_REPORT.md)
- Phase 38 Native Metal Optimization, Execution Transparency & Developer Ecosystem Report: [docs/history/PHASE_38_COMPLETION_REPORT.md](PHASE_38_COMPLETION_REPORT.md)
- Phase 38 Metal Execution Transparency Audit: [docs/history/METAL_EXECUTION_AUDIT.md](METAL_EXECUTION_AUDIT.md)
- Phase 38 Developer Guide (C99 & C++17 SDKs + CLI Telemetry): [docs/history/PHASE_38_DEVELOPER_GUIDE.md](PHASE_38_DEVELOPER_GUIDE.md)
- Phase 37 Large-Model Execution, Qwen3-30B-A3B Validation & 744B Scalability Report: [docs/history/PHASE_37_COMPLETION_REPORT.md](PHASE_37_COMPLETION_REPORT.md)
- Phase 36 Universal GPU Ecosystem & Backend Orchestration Report: [docs/history/PHASE_36_REPORT.md](PHASE_36_REPORT.md)
- Phases 33–35 Independent Verification & Finalization Report: [docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md](PHASE_33_34_35_FINALIZATION_REPORT.md)
- Phase 35 & 35A Runtime Correctness & Performance Audit Report: [docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md](PHASE_35_RUNTIME_AUDIT_REPORT.md)
- Phase 34 Model Compatibility & Capability Registry Report: [docs/history/PHASE_34_REPORT.md](PHASE_34_REPORT.md)
- Phase 33 Response Quality & Evaluation Report: [docs/history/PHASE_33_EVALUATION_REPORT.md](PHASE_33_EVALUATION_REPORT.md)
- Phase 32 Final Engineering & Release Report: [docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md](PHASE_32_FINAL_ENGINEERING_REPORT.md)
- Release Validation Report (v0.30.0): [docs/history/RELEASE_VALIDATION_REPORT.md](RELEASE_VALIDATION_REPORT.md)
- Early phases: [3](phase3-setup.md), [4](phase4-memory.md), [13](phase13-execution-planner.md), [16](phase16-primitives.md), [17](phase17-hydroxl.md), [18](phase18-plugin.md),
  [19](phase19-dequant.md), [20](phase20-improvements.md), [21](phase21-universal-orchestration.md), [22](phase22-vulkan-execution.md), [23](phase23-public-api-sdk.md),
  [24](phase24-streaming-resource-management.md), [25](phase25-release-readiness.md)
- More on phase 39: [first audit](PHASE39_INITIAL_AUDIT.md), [benchmarks](PHASE39_BENCHMARK_REPORT.md), [platforms](PHASE39_CROSS_PLATFORM_MATRIX.md),
  39.1: [audit](PHASE39_1_INITIAL_AUDIT.md), [parity](PHASE39_1_REFERENCE_PARITY_REPORT.md), [tests](PHASE39_1_TEST_MATRIX.md), [open issues](PHASE39_1_REMAINING_ISSUES.md)
- [Audit before the architecture registry](UNIVERSAL_ARCH_AUDIT.md)

Old benchmark results are in [previous_bench.md](../benchmarks/previous_bench.md).

## Phases and milestones

As the README listed them until January 2027:

| Phase | Capability | Status | Notes |
|---|---|---|---|
| 1–2 | Hardware detection; Vulkan compute backend (vector add) | ✅ Implemented | Verified on Intel Iris Xe; logs in [phase2_verification_logs/](phase2_verification_logs/). |
| 3 | llama.cpp integration with Vulkan offload | ✅ Implemented | See [docs/history/phase3-setup.md](phase3-setup.md). |
| 4 | Unified memory manager; automatic backend selection | ✅ Implemented | Includes real CUDA Driver API allocator (`CUDAAllocator`) added in Phase 26. |
| 5 | Adaptive heterogeneous scheduler, cost model | ✅ Implemented | Multi-backend scheduling and cost estimation. |
| 6 | Model/layer manager, streaming, prefetch | ✅ Implemented | Layer residency and prefetching. |
| 7 | `HeteroRuntime`, `run`, `chat` | ✅ Implemented | Interactive and batch inference via llama.cpp (`--collaborate` flag supported). |
| 8–10 | Profiling, performance history, execution policies, hardening | ✅ Implemented | Auto-tuning and fault tolerance. |
| 11–15 | Engine registry, GGUF inspector, execution planner, residency, DAG graph | ✅ Implemented | `analyze`, `plan`, `residency`, `graph` CLI commands. |
| 16–20 | Native tensor primitives, HydroXL engine, plugin ABI, dequantization, optimizations | ✅ Implemented | Tied embeddings, zero hot-path allocations, multi-threaded dequant. |
| 21–22 | Hardware-aware orchestration & HydroXL Vulkan execution | ✅ Implemented | `EngineOrchestrator` + `VulkanTensorOps` SPIR-V compute pipeline. |
| 23 | Stable public C API and C++ RAII SDK | ✅ Implemented | `heteroaccel.h`, `HeteroAccel.hpp`, `libheteroaccel` shared/static targets. |
| 24 | Native token streaming, cancellation, MemoryEstimator, Python bindings, packaging | ✅ Implemented | `ha_infer_stream`, `ha_session_cancel`, `HeteroAccelConfig.cmake`, `heteroaccel.pc`. |
| 25 | Release readiness (`adaptive-gpu infer`, MIT `LICENSE`) | ✅ Implemented | CLI orchestration command and license verification. |
| 26 | Real NVIDIA CUDA backend & Driver API memory runtime | ✅ Implemented | `HETEROACCEL_ENABLE_CUDA`, `CudaRuntime`, `CUDAAllocator`, `LlamaCppEngineAdapter`, CPU fallback (`test_p26_*`). |
| 27 | HydroXL universal model architectures & 13 GGML quant decoders | ✅ Implemented | LLaMA, Mistral, Qwen2, Phi-3, Gemma 1/2 + Q4_0–Q8_K decoders (`test_p27_*`). |
| 28 | Cross-platform portability & software-Vulkan classification | ✅ Implemented | Windows/Linux/macOS portability, `DynamicLibrary`, `llvmpipe` detection, GitHub Actions CI (`test_p28_*`). |
| 29 | End-to-end benchmarking harness & HydroXL thread-pool `matvec` | ✅ Implemented | `heteroaccel-bench`, 4.36x HydroXL CPU speedup (1.56 → 6.80 tok/s), regression gates (`test_p29_*`). |
| 30 | Documentation audit, version `0.30.0` sync, release validation report | ✅ Implemented | Release validation report in [docs/history/RELEASE_VALIDATION_REPORT.md](RELEASE_VALIDATION_REPORT.md). |
| 31 | Unified Collaborative Multi-Engine Runtime (`HydroXL` + `llama.cpp` + `Colibri`) | ✅ Implemented | `ColibriEngine`, `QueryUnderstandingEngine`, `WorkloadPartitioner`, `CollaborativeExecutionOrchestrator`, `ResultFusionEngine` (`test_p31_*`). |
| 32 | Final cross-validation, UTF-8 streaming stabilization, OS RSS telemetry & release | ✅ Implemented | Streaming UTF-8 codepoint buffer, single-line nested loop parser, selective 1-engine fast paths, anti-majority-vote fusion, 136/136 tests (`test_p32_release_validation`), [docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md](PHASE_32_FINAL_ENGINEERING_REPORT.md). |
| 33 | Response quality, generation budgets, prompt isolation & optional Colibri verification | Implemented + Build-tested + Runtime-tested | Central `GenerationBudget` task profiles, versioned `PromptRegistry` (`<data>` delimiting & control-token sanitization), optional `ColibriVerifier` abstention/relevance gate, evidence-driven fusion, constrained Python + semantic eval (`test_p33_response_quality`), 137/137 tests, [docs/history/PHASE_33_EVALUATION_REPORT.md](PHASE_33_EVALUATION_REPORT.md). |
| 34 | Model compatibility registry, GGUF preflight validation & `model` CLI | Implemented + Build-tested + Runtime-tested | 4-level `CapabilityRegistry` (`recognized`, `loadable`, `generates-correctly`, `performance-validated`), header-only `ModelValidator` preflight before allocation, 24 `(arch × quant)` smoke generation pairs, drift-checked [docs/COMPATIBILITY_MATRIX.md](../COMPATIBILITY_MATRIX.md), `adaptive-gpu model info|validate|matrix`, 138/138 tests (`test_p34_model_compat`), [docs/history/PHASE_34_REPORT.md](PHASE_34_REPORT.md). |
| 35 / 35A | HydroXL native engine optimization, memory budget enforcement & runtime correctness audit | Implemented + Build-tested + Runtime-tested | Non-final prefill LM-head elimination (**3.09x faster TTFT**), multi-threaded attention `matvec` (**2.68x faster decode**), post-upload CPU weight release (`-1.89 GB`), pre-allocation memory budget gate, off-topic `GQA 7:1` & unsubstantiated benchmark claim rejection, `VerificationLevel` (`ANALYZED`, `CROSS_ENGINE_VALIDATED`, `TEST_VERIFIED`, `BENCHMARK_VERIFIED`), 139/139 tests (`test_p35_runtime_audit`), [docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md](PHASE_33_34_35_FINALIZATION_REPORT.md), [docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md](PHASE_35_RUNTIME_AUDIT_REPORT.md). |
| **36** | **Universal GPU Ecosystem & Intelligent Backend Orchestration (`0.36.0`)** | ✅ Implemented + Hardware-Validated (Apple Metal) | `MetalDetector`, `MetalBackend` (`GPUBackend`), `MetalTensorOps`, `HydroXLMetalEngineAdapter`, `GGML_METAL` integration, runtime registration/health/unregistration, vendor-neutral selection scoring + `PerfProfile`, `MultiGpuPlanner` (`SingleGpu`/`MultiGpuLayerSplit`/`CpuGpuHybrid`), collaborative `HardwareBackend::METAL`, CLI `devices`/`backends`/`backend info\|test`/`benchmark metal`, 141/141 CTest targets (`test_p36_universal_gpu_ecosystem`, `test_p36_metal_backend`), [docs/history/PHASE_36_REPORT.md](PHASE_36_REPORT.md). |
| **37** | **Large-Model Execution, Qwen 30B-A3B Validation & 744B Scalability** | ✅ Implemented + Hardware-Validated (Apple M5 Pro 24 GiB) | `qwen3` / `qwen3moe` (`128` experts top-8, QK-Norm, `head_dim != n_embd/n_heads`), `IQ4_XS` / `IQ4_NL` decoders + MSL kernels, zero-copy `MAP_SHARED` GGUF `mmap` (`MmapRegion` / `QuantTensorView`), FP16 GPU KV cache, single-`MTLCommandBuffer` encode, XNU reclaimable RAM fix, **real `Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB`)** execution (`49.01 tok/s` decode, `0.0 MiB` swap delta), distributed 744B scalability design, 142/142 CTest targets (`test_p37_qwen3_moe_and_scalability`), [docs/history/PHASE_37_COMPLETION_REPORT.md](PHASE_37_COMPLETION_REPORT.md). |
| **38** | **Native Metal Performance Optimization, Execution Transparency & Developer Ecosystem** | ✅ Implemented + Hardware-Validated (Apple M5 Pro 24 GiB) | `TILE_T=8` batched prefill & expert-grouped MoE (**`13.7x` prefill speedup: `9.06` → `124.17 ± 5.94 tok/s`**), parallel 3-dispatch MoE decode + GPU `argmax_f32` (**`+14.3%` decode: `47.99` → `54.83 ± 0.36 tok/s`**), sliding `384 MiB`-overlap `newBufferWithBytesNoCopy`, `MTLCommandBuffer` GPU hardware timestamps (`--trace-ops`, `--telemetry-json`), `MemoryTelemetry` (`mincore()` + pressure adaptation), `llama_synchronize(ctx_)` timing fix, additive C99/C++17 SDKs, 143/143 CTest targets (`test_p38_metal_audit_perf_and_sdk`), [docs/history/PHASE_38_COMPLETION_REPORT.md](PHASE_38_COMPLETION_REPORT.md), [docs/history/METAL_EXECUTION_AUDIT.md](METAL_EXECUTION_AUDIT.md), [docs/history/PHASE_38_DEVELOPER_GUIDE.md](PHASE_38_DEVELOPER_GUIDE.md). |
| **39 / 39.1** | **Performance Intelligence & Numerical Correctness Parity** | ✅ Implemented + Hardware-Validated | `KernelSelector`, `ParallelPool`, NEON+DotProd & AVX2+FMA quantized kernels, `simdgroup_matrix` `64×32` MMA, `HydroXLDebugTrace`, reference parity suite (`test_p39_perf_intelligence`, `test_p39_1_inference_correctness`), [docs/history/PHASE39_IMPLEMENTATION_REPORT.md](PHASE39_IMPLEMENTATION_REPORT.md). |
| **M0** | **Audit, Bandwidth Probe, Benchmark Fix & `./hydroxl` CLI Foundation** | ✅ Implemented + Hardware-Validated (`b379445`) | SpareCore (Apache 2.0) & `llama.cpp` (`47c786924`, MIT) audit, portable `MemoryBandwidthBench` (`275.85 GB/s` Triad on M5 Pro), fixed `--gpu-layers` routing bug in legacy `benchmark llm`, normalized baseline (`76.76 tok/s`), `./hydroxl` launcher + `.hydroxl/config.toml` ([M0_AUDIT_AND_BASELINE.md](M0_AUDIT_AND_BASELINE.md)). |
| **M1** | **Concurrent Metal Encoder, Zero-Alloc Plan & Interactive Chat CLI** | ✅ Implemented + Hardware-Validated (`f82c680`) | Pre-resolved `ResolvedMatvecPlan`, `MTLResourceStorageModePrivate` scratch/KV, `MTLDispatchTypeConcurrent` + `MTLBarrierScopeBuffers` (`77.96 tok/s`, `+1.56%`), full interactive `./hydroxl chat` & slash commands ([M1_M2_RESULTS_REPORT.md](M1_M2_RESULTS_REPORT.md)). |
| **M2** | **Specialized Quantized Metal Kernels & Parity Suite** | ✅ Implemented + Hardware-Validated (`d35f4c6`) | Alignment-safe (`packed_uchar4`/`packed_char4`) multi-block kernels, IQ4_XS MoE 2-blk (`gate+up`, `down`), fused QKV experiments, `test_hydroxl_cli` & `test_m1_m2_metal_kernels` (`80.91 tok/s`, `+5.41%` vs M0, `147/147` tests ON & OFF). |
| **M2.5** | **90+ tok/s Metal Engine, FlashDecoding GQA & Conversational Intelligence** | ✅ Implemented + Hardware-Validated (`06af2ac`, `470c692`, `0326537`, `bf6c48a`) | Env-toggle ordering fix, `commandBufferWithUnretainedReferences` + 2-CB early-commit pipelining (`SPLIT_LAYER=6`), 2-stage parallel `argmax_f32`, Split-K `F32` router (`64 TGs`), Split-K `Q8_0` (`256 TGs`), `NSG=2` `Q5_K`/`Q6_K`/`IQ4_XS`, concurrent specialized Q/K/V (`M2_FQKV=0`), OS-first `MemoryTelemetry`, `releaseUploadedF32Weights()` (`-42.12 MiB` footprint), **GQA-grouped Split-KV FlashDecoding**, **GPU repeat-penalty & exact logit candidate filtering (`GpuSampleFilter`)**, **exact `decode_steps` throughput tracking**, and **universal multi-model conversational intelligence (`ModelChatAdapter`, `ReasoningStreamParser`, `ConversationManager`, opt-in KV-prefix reuse)**. Verified 5-run medians: **`100.97 tok/s` (256-tok)** and **`95.37 tok/s` (1024-tok)** (`NORMAL` pressure, `0 MiB` swap) ([M2_5_90PLUS_THROUGHPUT_REPORT.md](M2_5_90PLUS_THROUGHPUT_REPORT.md), [M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md](M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md), [M2_5_MEMORY_PRESSURE_AUDIT.md](M2_5_MEMORY_PRESSURE_AUDIT.md)). |
| **M18–M19** | **Expert cache with reading ahead** | ✅ Implemented + Hardware-Validated (`638dbd5`, `7f3d440`) | Mixture-of-experts models larger than memory, with a bounded cache and identical results ([docs/design/EXPERT_CACHE.md](../design/EXPERT_CACHE.md)). |
| **M20–M21** | **Qwen3-Next on Metal, faster kernels** | ✅ Implemented + Hardware-Validated (`aeed2a5`, `31fe261`) | Recurrence, gated attention, routers and experts on the GPU, sharing memory with the cache. |
| **M22** | **Measured choice of backend, recovery after GPU errors** | ✅ Implemented + Hardware-Validated (`4ad9cd1`) | `--backend auto` ([docs/design/SCHEDULING.md](../design/SCHEDULING.md)). |
| **M23** | **Checking guessed tokens (`--speculate`)** | ✅ Implemented + Hardware-Validated (`85947cc`) | Helps with edited text on the CPU; no gain for the 80B model ([docs/design/SPECULATION.md](../design/SPECULATION.md)). |
| **M24** | **Hardening, targets, matrix units** | ✅ Implemented + Hardware-Validated (`f1832f3`) | `bench --standard`, `--report`, `--check`; prompts about ten times as fast on M5 GPUs ([docs/design/MATRIX_UNITS.md](../design/MATRIX_UNITS.md)). |
| **After M24** | **Faster decoding and prompts on Metal** | ✅ Implemented + Hardware-Validated (`f4c1fbd` to `028e7bc`) | One attention pass per layer, next token queued early, weights unpacked once for long prompts, Llama 3.1+ on Metal, Qwen3-Next prompts on the matrix units. Qwen3-30B-A3B decodes at `117 tok/s` ([docs/benchmarks/MODEL_PERFORMANCE.md](../benchmarks/MODEL_PERFORMANCE.md)). |

## Old drawings

[Banner](banner.svg), [steps of a run](pipeline.svg), [ways of an inference](inference-paths.svg)
