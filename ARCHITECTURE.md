# HeteroAccel — Architecture Overview

## Project Purpose

HeteroAccel is a heterogeneous CPU/GPU inference runtime for quantized LLM models. It provides hardware-aware backend selection, unified/discrete memory management, scheduling, execution telemetry, and a native inference engine (**HydroXL**) capable of running transformer and MoE models directly from GGUF files without requiring `llama.cpp` at runtime, alongside optional `llama.cpp` backends (`metal`, `cuda`).

## Subsystem Map

```
HeteroAccel/
├── apps/hydroxl-cli/  Native ./hydroxl CLI & interactive chat (commands, bench, update, monitoring)
├── scripts/           Normalized benchmark runner (benchmark_unified.py)
├── shaders/           Vulkan GLSL #version 450 compute shaders (11 total; 6 added in Phase 39)
├── tests/             147 CTest suites (incl. test_p38, test_p39, test_p39_1, test_hydroxl_cli, test_m1_m2_metal_kernels)
└── src/
    ├── core/          Shared types, HardwareInfo (ISA flags, perf cores, cache line), JSON serialization
    ├── hardware/      CPUDetector (macOS/Linux/Windows ISA & topology), GPU, CUDA, Vulkan, Metal detection
    ├── gpu/           VulkanBackend (incl. software-ICD detection), Metal helpers
    ├── llm/           LlamaCppEngine — wraps llama.cpp (commit 47c786924) for Metal/CUDA inference
    ├── mem/           MemoryManager — CPU/GPU pools, LRU eviction, MemoryTelemetry & pressure assessment
    ├── backend/       BackendManager, DeviceSelector — backend enumeration
    ├── scheduler/     Adaptive heterogeneous scheduler, cost model, feedback loop, auto-tuner
    ├── model/         LayerManager, residency tracking, GGUFRegionExtractor, streaming model I/O
    ├── inference/     HeteroRuntime — orchestrates engine + memory + scheduler
    ├── profiler/      PerformanceHistory, AutoTuner persistence
    ├── engine/        IExecutionEngine interface, ExecutionEngineRegistry, adapters
    ├── analysis/      GGUFInspector, CapabilityAnalyzer, CapabilityRegistry
    ├── planner/       ExecutionPlanner — chooses engine/backend for a request
    ├── execution/     ExecutionGraph — DAG of TensorComputeNodes
    ├── primitives/    Tensor, HostBuffer, CpuOps
    ├── hydroxl/       HydroXL native inference engine (Phases 17–39, see below)
    ├── plugin/        Dynamic engine plugin loader
    ├── orchestration/ Universal hardware-aware engine orchestration (Phase 21–39, see below)
    └── cli/           Command-line interface (adaptive-gpu)
```

## HydroXL Native Inference Engine (`src/hydroxl/`)

HydroXL parses GGUF v2/v3 files directly and executes full transformer and sparse MoE forward passes natively across CPU, Apple Metal, and Vulkan.

### Core Files

| File | Purpose |
|------|---------|
| `HydroXLTypes.h` | `GGMLType` enum, `GGUFTensorDesc`, model hparams, block-size constants |
| `GGUFLoader.h/.cpp` | GGUF v2/v3 binary parser — metadata, tensor descriptors, alignment, data reads |
| `HydroXLDequant.h/.cpp` | 15 quant formats (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q8_K`, `IQ4_NL`, `IQ4_XS`); Phase 39 `alignas(32)` `BlockQ8_0`/`BlockQ8_K`, vectorized row quantization, NEON+DotProd (`vqtbl1q_s8`+`vdotq_s32`) & runtime-gated AVX2+FMA `dot_quant_row_q8{_batch4}` |
| `QuantTiles.h/.cpp` | Products of 4 rows × 4 tokens for prompts on the CPU, ten formats, with ARM's I8MM instructions where the processor has them (`quant_tiles_supported`). Other processors, Intel and AMD included, use `dot_quant_row_q8_batch4` |
| `HydroXLOps.h/.cpp` | Phase 39 `ParallelPool` (`performance_cores`, `QOS_CLASS_USER_INTERACTIVE` on macOS, `alignas(128)` atomics, ~250 µs spin-yield), `cblas_sgemm` (Accelerate), `matmul_quant`, NEON `rms_norm`/`residual_add`/`causal_attention`, parallel `causal_attention_batch` |
| `HydroXLKVCache.h/.cpp` | Incremental KV cache for autoregressive generation |
| `HydroXLSampler.h/.cpp` | Greedy, temperature, top-k, top-p, repetition penalty |
| `HydroXLTokenizer.h/.cpp` | Byte-level BPE tokenizer (Qwen2 / Qwen3 compatible) |
| `HydroXLModel.h/.cpp` | GGUF weight loader with quantized mmap mode (`mmap_.reset()` when `!use_quant_mmap`) |
| `HydroXLForwardPass.h/.cpp` | Decode + `forwardBatch` prefill, 2-dispatch parallel CPU MoE decode sharing one `Q8_K`/`Q8_0` quantization, expert-grouped CPU MoE prefill |
| `KernelSelector.h/.cpp` | Phase 39 deterministic kernel selector (backend, ISA, `SystemMemoryPressure`, dims, quant type, batch size, EMA measured bandwidth) with human-readable selection reason |
| `MetalExecutionTelemetry.h` | Per-op GPU/CPU execution audit (`OpExecutionRecord` incl. `selected_kernel`, `kernel_reason`, GPU HW timestamps, fallback count, unified memory breakdown) |
| `MetalTensorOps.mm` | Native Metal backend (M0–M2.5): zero-copy quantized mmap views (`384 MiB` overlap), `ResolvedMatvecPlan` zero-alloc hot decode loop, `MTLResourceStorageModePrivate` state/KV/MoE scratch, `MTLDispatchTypeConcurrent` encoder + `MTLBarrierScopeBuffers`, `commandBufferWithUnretainedReferences` + 2-CB early-commit pipelining (`SPLIT_LAYER=6`), 2-stage parallel `argmax_f32`, Split-K `F32` router (`NSG=4, NR0=2`), Split-K `Q8_0` (`packed_char4`), `NSG=2` `Q5_K` 4-blk / `Q6_K` 2-blk (`packed_uchar4`) / `IQ4_XS` 2-blk kernels, concurrent specialized Q/K/V dispatches, M2 MoE `IQ4_XS` 2-blk kernels, `simdgroup_matrix` `64×32` MMA (`batch >= 16`), and full PSO cleanup in `shutdown()` |
| `MetalMatrixUnits.h/.mm` | Prompts on the matrix units of M5 GPUs (Metal 4): [MATRIX_UNITS.md](docs/design/MATRIX_UNITS.md) |
| `ExpertCache.h/.cpp` | Bounded cache for the experts of models larger than memory, with reading ahead: [EXPERT_CACHE.md](docs/design/EXPERT_CACHE.md) |
| `VulkanTensorOps.h/.cpp` | Vulkan compute ops: `VkPipelineCache`, persistent `VkFence` & primary `VkCommandBuffer` (`beginBatch`/`endBatchAndSubmit`), `isSoftwareDevice()`, optional loading of 6 Phase 39 `.spv` pipelines |
| `HydroXLEngine.h/.cpp` | `IExecutionEngine` adapter registered as `"hydroxl"` in `ExecutionEngineRegistry` |

### Supported Architectures & Quantizations (Phase 39)

- **Architectures (`src/hydroxl/ArchRegistry.cpp`, the single list):** see [ARCHITECTURE_REGISTRY.md](docs/development/ARCHITECTURE_REGISTRY.md) and the generated [COMPATIBILITY_MATRIX.md](docs/COMPATIBILITY_MATRIX.md).
- **HydroXL CPU / Metal Quant IDs:** `{0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 20, 23}` (`F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`).
- **HydroXL Vulkan Default Quant Gate:** `{0, 1, 7, 8}` (`F32`, `F16`, `Q5_1`, `Q8_0`); see `docs/COMPATIBILITY_MATRIX.md`.
- **Vulkan Shaders (`shaders/*.comp`):** `hydroxl_matvec`, `hydroxl_rmsnorm`, `hydroxl_elemwise`, `hydroxl_softmax`, `vector_add`, plus Phase 39 `hydroxl_qmatvec`, `hydroxl_qmatmul`, `hydroxl_qknorm_rope_kv`, `hydroxl_gqa_attention`, `hydroxl_moe_topk`, `hydroxl_argmax`.

## Orchestration Layer (`src/orchestration/`)

`OrchestratorInit.cpp` registers default backends based on compile flags and detected hardware:
- `hydroxl_cpu` — sole CPU backend (`--backend cpu` resolves here; no `llama.cpp` CPU backend is registered).
- `hydroxl_vulkan` — when Vulkan is available; `HydroXLVulkanEngineAdapter` detects software ICDs (`llvmpipe`/`lavapipe`/`SwiftShader`) and reports `SOFTWARE_ICD` transparently (`gpu_used = !is_sw`, `fallback_occurred = is_sw`).
- `hydroxl_metal` — native HydroXL Metal backend (compiled with `HETEROACCEL_ENABLE_METAL=ON`).
- `metal` — `llama.cpp` `GGML_METAL` backend (compiled with `HETEROACCEL_ENABLE_METAL=ON`).
- `cuda` — `llama.cpp` `GGML_CUDA` backend (compiled with `HETEROACCEL_ENABLE_CUDA=ON`).

### Backend Selection Algorithm

```
select_backend(req):
  1. forced_backend override (if set)
  2. filter: is_available(hw) && supports_quant && supports_arch && RAM/VRAM headroom
  3. score = (throughput * ram_headroom) / init_cost_factor + priority * 0.001
  4. pick highest score -> SelectionResult with reason + rejected list
  5. fallback to hydroxl_cpu if allow_cpu_fallback and no candidate passed
```

## Portable Core vs. Isolated Hardware Backends

HeteroAccel enforces a strict separation between **hardware-independent orchestration/core logic** and **conditionally compiled backend execution**:

| Layer | Components | Portability Guarantee |
|---|---|---|
| **Portable Core (C++17)** | HydroXL types/loader/forward pass/KV/sampler/tokenizer, `KernelSelector`, `Tensor`/`HostBuffer`, Colibri / `CapabilityRegistry`, `MemoryManager` / `CollaborativeResourceManager`, `WorkloadPartitioner`, `ExecutionGraph` DAG scheduler, `CollaborativeExecutionOrchestrator` / `EngineOrchestrator`, `ResultFusionEngine` | Zero Apple/NVIDIA/AMD/Vulkan-only headers or assumptions; compiles identically on macOS, Linux, and Windows. |
| **CPU Backend (Portable + ISA-gated)** | `HydroXLDequant.cpp`, `HydroXLOps.cpp`, `CPUDetector.cpp` | Runtime ISA detection (`NEON`, `DotProd`, `I8MM`, `FP16`, `AVX2`, `FMA`, `AVX-512F/BW/VNNI`, Apple Accelerate, optional `AGR_HAVE_CBLAS` OpenBLAS/MKL) with strictly `noinline` x86 SIMD helpers and portable scalar fallbacks. |
| **Apple Metal Backend** | `MetalTensorOps.mm`, `MetalExecutionTelemetry.h` (`#ifdef AGR_HAVE_METAL`) | Zero-copy quantized mmap, single-CB decode, batched prefill (`batch_cap = 64`), `simdgroup_matrix` MMA (`batch >= 16`), `MTLGPUFamilyApple7` check. Cleanly disabled via `HETEROACCEL_ENABLE_METAL=OFF`. |
| **Vulkan Backend** | `VulkanBackend.cpp`, `VulkanTensorOps.cpp`, 11 GLSL `#version 450` shaders (`#ifdef AGR_HAVE_VULKAN`) | `VkPipelineCache`, persistent CB/fence batching, quantized upload/dispatch, `Q5_1`, 128-thread parallel GQA reduction, explicit `SOFTWARE_ICD` tagging (`llvmpipe`/`lavapipe`/`SwiftShader`). |
| **CUDA Backend** | `LlamaCppEngine.cpp` (`GGML_CUDA`), `CudaRuntime` (`#ifdef AGR_HAVE_CUDA`) | Isolated optional NVIDIA backend; physical validation gated on NVIDIA runners. |
| **ROCm / Future Accelerators** | Extension point via `IExecutionEngine` / `ExecutionEngineRegistry` | Not yet implemented natively; AMD GPUs currently route via Vulkan or CPU. |

## Engine Independence, Discovery, Selection & Overrides

HeteroAccel separates **orchestration** (`src/orchestration/`) from **execution engines** (`HydroXL`, `llama.cpp`, `Colibri`):

- **Engine Independence:** `HydroXL` (`src/hydroxl/`) is a standalone, dependency-free inference engine with its own GGUF parser, quantized kernels, KV cache, tokenizer, and Metal/CPU/Vulkan backends — not a wrapper around `llama.cpp`. `llama.cpp` (`metal`, `llamacpp_vulkan`, `cuda`) and `Colibri` (`colibri_cpu`) implement the same `IInferenceEngine` interface.
- **Engine Discovery & Compatibility:** `HardwareDetector` enumerates CPU ISA features, Metal devices, physical vs software Vulkan ICDs, and CUDA driver availability without loading model weights or initializing every engine. `ModelValidator` / `CapabilityRegistry` inspect GGUF headers only to check architecture, quantization, and memory feasibility before allocating buffers.
- **Zero Duplicate Weight Loading:** Only the **selected** engine loads the model weights. In zero-copy Metal quantized mode, `HydroXLModel::releaseUploadedF32Weights()` also releases the `48.80 MiB` host-side F32 norm/bias/router copies after GPU upload completes.
- **Explicit User Overrides:** Passing `--backend <name>` (e.g., `./hydroxl bench --backend metal`, `adaptive-gpu infer --backend hydroxl_metal`) sets `forced_backend`. In `./hydroxl bench`, `allow_cpu_fallback = false` guarantees an error rather than silent CPU substitution.
- **Compatibility Checks vs. Real Benchmarks:** Header-only preflight (`model validate`, `devices`) never reports throughput numbers; performance figures come solely from real timed generation (`./hydroxl bench`, `scripts/benchmark_unified.py`, `heteroaccel-bench`).
- **OS-First Memory Telemetry:** On macOS, `MemoryTelemetry::captureSystem()` treats `kern.memorystatus_vm_pressure_level` as authoritative; percentage-of-RAM heuristics run only when an OS does not expose native kernel VM pressure.

## Implemented Today vs. Planned Roadmap

| Capability | Status |
|---|---|
| HydroXL native engine (`hydroxl_cpu`, `hydroxl_metal`, `hydroxl_vulkan`), M0–M2.5 Metal optimizations (`95.87 tok/s` verified on M5 Pro) | **Implemented & Validated** |
| Native `./hydroxl` CLI, interactive chat, `bench`, safe `update`, monitoring (`docs/reference/CLI.md`) | **Implemented & Validated** |
| `llama.cpp` backends (`metal`, `llamacpp_vulkan`, `cuda` compile/CI) & Colibri deterministic analyzer | **Implemented** (physical NVIDIA GPU pending) |
| Expert cache for models larger than memory, CPU and Metal ([EXPERT_CACHE.md](docs/design/EXPERT_CACHE.md)) | **Implemented & Validated** on macOS |
| Checking several guessed tokens at once, without a draft model ([SPECULATION.md](docs/design/SPECULATION.md)) | **Implemented & Validated**, off by default |
| Measured choice of backend ([SCHEDULING.md](docs/design/SCHEDULING.md)) | **Implemented & Validated** |
| Prompts on GPU matrix units ([MATRIX_UNITS.md](docs/design/MATRIX_UNITS.md)) | **Implemented & Validated** on an M5 Pro |
| Native AMD ROCm backend & multi-GPU tensor parallelism | **Planned (Not Started)** |

## Build System (Cross-Platform CMake + C++17)

- **macOS (Apple Silicon):** Ninja/Make, Apple clang, `HETEROACCEL_ENABLE_METAL=ON` (links Metal & Accelerate, enables `-march=armv8.2-a+dotprod+fp16` on `arm64`) or `HETEROACCEL_ENABLE_METAL=OFF`.
- **Linux / Windows:** CPU-only (with optional `HETEROACCEL_ENABLE_BLAS` for system CBLAS / OpenBLAS / MKL), Vulkan (optional Vulkan SDK + `glslc`; `copy_directory` copies all 11 `.spv` shaders on multi-config builds), and CUDA (`HETEROACCEL_ENABLE_CUDA=ON`).
- **Build & Test:** `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build --output-on-failure` (**`147/147` passing** on both `METAL=ON` and `METAL=OFF`).
- **M0–M2.5 Reports:** See [M0_AUDIT_AND_BASELINE.md](docs/history/M0_AUDIT_AND_BASELINE.md), [M1_M2_RESULTS_REPORT.md](docs/history/M1_M2_RESULTS_REPORT.md), [M2_5_90TOKS_RESULTS_REPORT.md](docs/history/M2_5_90TOKS_RESULTS_REPORT.md), and [M2_5_MEMORY_PRESSURE_AUDIT.md](docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md).
- **Phase 39 Status, Benchmarks & Matrix:** See [PHASE39_IMPLEMENTATION_REPORT.md](docs/history/PHASE39_IMPLEMENTATION_REPORT.md), [PHASE39_BENCHMARK_REPORT.md](docs/history/PHASE39_BENCHMARK_REPORT.md), and [PHASE39_CROSS_PLATFORM_MATRIX.md](docs/history/PHASE39_CROSS_PLATFORM_MATRIX.md).

## Research Archive

