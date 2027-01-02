# Phase 36 Engineering Report — Universal GPU Ecosystem & Intelligent Backend Orchestration

**Version:** `0.36.0` (`HETEROACCEL_VERSION_MINOR 36`)  
**Primary Development & Hardware Validation Host:** Apple M5 Pro (`arm64`, 15 CPU cores, 24 GB Unified Memory, Metal GPU Family `Apple9`, macOS 25.5.0)  
**Compiler & Build Configuration:** AppleClang (`clang 21.0.0`), Ninja `Release`, `HETEROACCEL_ENABLE_METAL=ON` (`GGML_METAL=ON`, `GGML_METAL_EMBED_LIBRARY=ON`), `AGR_HAVE_VULKAN=0`, `HETEROACCEL_CUDA_ENABLED=0`  
**Prior Baseline Hardware Recorded in Repository:** Windows 11 x64 (`12th Gen Intel Core i5-1235U`, Intel Iris Xe Graphics Vulkan `1.3.250`, `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`)  
**Automated Regression Suite:** **141 / 141 CTest targets passed (`0 failed, 0 skipped`, `26.21 s`)** (sandboxed); hardware-validated Metal targets also passed natively against physical Apple M5 Pro.

---

## 1. Executive Summary

Phase 36 unifies HeteroAccel into an extensible, hardware-adaptive accelerator ecosystem spanning **Apple Silicon (Metal)**, **NVIDIA (CUDA)**, **Intel / AMD (Vulkan)**, and **CPU fallback** through shared capability descriptors, runtime registration and health checks, vendor-neutral selection scoring, multi-GPU / CPU-GPU hybrid layer placement, and unified CLI hardware/backend diagnostics.

### Completion Gate Status

| Criterion | Status | Evidence |
|---|---|---|
| Unified backend interface & capability registry | Complete | `GPUBackend` (`backendName`, `isUnifiedMemory`, `deviceMemoryBytes`, `healthCheck`), `BackendCapabilities` (`supported_ops`, `supported_dtypes`, `execution_features`, `healthy`, `estimated_transfer_overhead_ms`) |
| Runtime device discovery across vendors | Complete | `MetalDetector.{h,mm,Stub.cpp}`, extended `HardwareDetector` (`has_metal`, `best_metal_gpu`, `best_vulkan_gpu`, `gpu_devices`, `devices_for_api`, `GPUVendor::Apple`) |
| Runtime registration, unregistration & health checks | Complete | `EngineOrchestrator::{register_backend, unregister_backend, set_backend_health, get_backend, load_perf_profile}` |
| Vendor-neutral intelligent backend selection | Complete | Bandwidth/headroom/transfer-overhead/workload-amortization + `PerfProfile` history scoring + `CandidateEvaluation` audit trail |
| Apple Metal compute + HydroXL native Metal + `llama.cpp` `GGML_METAL` | Complete & Hardware-Validated | `MetalBackend`, `MetalTensorOps` (MSL `matvec`, `rmsnorm`, `elemwise`, `softmax`), `HydroXLMetalEngineAdapter`, `LlamaCppEngineAdapter("metal")` |
| Multi-GPU & heterogeneous execution foundation | Complete (Unit-Tested; Multi-GPU Hardware Pending) | `MultiGpuPlanner::{plan, planHeterogeneousTasks}`, `LlamaCppEngine` `LLAMA_SPLIT_MODE_LAYER` + `tensor_split`, `HardwareBackend::METAL` routing |
| Unified CLI runtime diagnostics | Complete & Tested | `adaptive-gpu devices [--json]`, `backends [--json]`, `backend info|test [<id>] [--json]`, `benchmark metal`, `infer --backend metal` |
| Compatibility registry & docs updated (`0.36.0`) | Complete | `CapabilityRegistry` (`hydroxl_metal`), `ModelValidator`, `docs/COMPATIBILITY_MATRIX.md`, `README.md`, `docs/SUPPORTED_MODELS_AND_QUANTS.md` |

---

## 2. Files Created & Modified

### Newly Created Source, Test & Benchmark Files
- [`src/hardware/MetalDetector.h`](../../src/hardware/MetalDetector.h), [`MetalDetector.mm`](../../src/hardware/MetalDetector.mm), [`MetalDetectorStub.cpp`](../../src/hardware/MetalDetectorStub.cpp) — Runtime Metal device enumeration via `MTLCopyAllDevices()` (with `MTLCreateSystemDefaultDevice()` fallback), GPU family inspection (`Apple5`–`Apple9`/`Mac2`), unified memory & working set accounting, and non-Apple stub.
- [`src/gpu/MetalBackend.h`](../../src/gpu/MetalBackend.h), [`MetalBackend.mm`](../../src/gpu/MetalBackend.mm), [`MetalBackendStub.cpp`](../../src/gpu/MetalBackendStub.cpp) — `GPUBackend` implementation over Apple Metal using runtime-compiled MSL compute shaders and `MTLResourceStorageModeShared`.
- [`src/hydroxl/MetalTensorOps.h`](../../src/hydroxl/MetalTensorOps.h), [`MetalTensorOps.mm`](../../src/hydroxl/MetalTensorOps.mm), [`MetalTensorOpsStub.cpp`](../../src/hydroxl/MetalTensorOpsStub.cpp) — Native HydroXL Metal tensor kernels (`hydroxl_matvec`, `hydroxl_rmsnorm`, `hydroxl_elemwise` for add/SiLU/SwiGLU/GeGLU, `hydroxl_softmax`, `healthCheck`) with shared unified-memory buffers.
- [`src/orchestration/MultiGpuPlanner.h`](../../src/orchestration/MultiGpuPlanner.h), [`MultiGpuPlanner.cpp`](../../src/orchestration/MultiGpuPlanner.cpp) — Memory-aware `SingleGpu`, `MultiGpuLayerSplit` (proportional VRAM `tensor_split`), `CpuGpuHybrid`, and `CpuOnly` layer placement + per-task heterogeneous device assignment (`planHeterogeneousTasks`).
- [`tests/orchestration/test_p36_universal_gpu_ecosystem.cpp`](../../tests/orchestration/test_p36_universal_gpu_ecosystem.cpp) — 6-suite orchestrator, capability, selection, health, failure/fallback, multi-GPU planner, and collaborative Metal routing test suite.
- [`tests/metal/test_p36_metal_backend.cpp`](../../tests/metal/test_p36_metal_backend.cpp) — Discovery, negative/error guards, `MetalBackend` `vector_add`, `MetalTensorOps` kernel accuracy, `HydroXLMetalEngineAdapter` vs CPU token parity (`Llama F32` & `Qwen2 Q8_0`), and `LlamaCppEngineAdapter("llamacpp_metal", "metal")` GPU layer offload test suite.
- [`docs/benchmarks/p36_apple_m5_pro_synthetic_qwen2_q8.json`](../benchmarks/p36_apple_m5_pro_synthetic_qwen2_q8.json) — Reproducible JSON benchmark output from Apple M5 Pro on a synthetic 5120-vocab 4-layer Qwen2 `Q8_0` fixture.
- [`docs/PHASE_33_34_35_FINALIZATION_REPORT.md`](PHASE_33_34_35_FINALIZATION_REPORT.md) — Independent audit & completion report for Phases 33–35 prior to Phase 36 authorization.

### Modified Files
- Build & Versioning: `CMakeLists.txt` (`VERSION 0.36.0`, `HETEROACCEL_ENABLE_METAL`, `OBJC`/`OBJCXX`, `GGML_METAL`, `GGML_METAL_EMBED_LIBRARY`), `include/heteroaccel/heteroaccel.h`, `src/sdk/HeteroAccelSDK.cpp`, `src/colibri/ColibriEngine.cpp`, `tests/CMakeLists.txt`, `tests/sdk/test_p23_sdk_init.cpp`, `tests/sdk/test_p24_install.cpp`, `tests/cli/test_p25_version.cpp`, `tests/cli/test_p25_release.cpp`.
- Hardware & GPU Interfaces: `src/core/HardwareInfo.h`, `src/hardware/{GPUDetector,HardwareDetector}.cpp`, `src/json/HardwareJson.cpp`, `src/gpu/{GPUBackend,VulkanBackend}.h`, `src/orchestration/HardwareDetector.{h,cpp}`.
- Execution, Orchestration & Engines: `src/orchestration/{BackendCapabilities.h,EngineOrchestrator.{h,cpp},OrchestratorInit.cpp,HydroXLEngineAdapter.{h,cpp},LlamaCppEngineAdapter.{h,cpp}}`, `src/llm/{LlmConfig.h,LlmResult.h,LlamaCppEngine.{h,cpp}}`, `src/execution/ExecutionTypes.h`, `src/collaboration/{CollaborativeTypes.h,WorkloadPartitioner.cpp}`.
- Compatibility, Benchmarking, CLI & Tests: `src/compat/{CapabilityRegistry.{h,cpp},ModelValidator.cpp}`, `src/benchmark/{EndToEndBench.cpp,bench_main.cpp}`, `src/cli/main.cpp`, `tests/orchestration/test_p21_orchestrator.cpp`, `docs/COMPATIBILITY_MATRIX.md`, `docs/SUPPORTED_MODELS_AND_QUANTS.md`, `README.md`.

---

## 3. Architecture & Backend Integration Details

### Unified Backend Interface & Capability Schema
- `agr::GPUBackend` exposes `backendName()`, `isUnifiedMemory()`, `deviceMemoryBytes()`, and `healthCheck(std::string&)` across Vulkan (`VulkanBackend`) and Metal (`MetalBackend`), isolating platform APIs (`VkDevice` vs Objective-C++ `id<MTLDevice>`) cleanly behind C++17 headers.
- `agr::orchestration::BackendCapabilities` standardizes `backend_family`, `engine_family`, `supported_ops`, `supported_dtypes`, `execution_features`, `supports_unified_memory`, `supports_multi_gpu`, `uses_quantized_weights`, `healthy`, `health_status`, and `estimated_transfer_overhead_ms`, plus `supports_ops(...)` constraint filtering.

### Vendor-Neutral Adaptive Selection (`EngineOrchestrator`)
1. Filters registered candidates by live `healthy` flag, hardware availability (`is_available`), required tensor ops (`supports_ops`), quantization type ID, architecture family, and estimated model + KV-cache memory fit against available VRAM / unified working set / RAM.
2. Evaluates each candidate (emitting `SelectionResult::evaluations` audit records and `score_breakdown`) using:
   - Observed `PerfProfile` history when present (`used_benchmark_history = true`),
   - Estimated effective throughput weighted by device memory bandwidth when measurable (`estimated_memory_bandwidth_gbps`),
   - Memory headroom factor, and
   - Init + host/device transfer cost (`estimated_transfer_overhead_ms`) amortized over `workload_tokens` — naturally favoring unified-memory GPUs for short latency-sensitive tasks when throughput is comparable, while favoring high-bandwidth discrete GPUs when large workloads amortize PCIe transfer latency.
3. Falls back safely to `hydroxl_cpu` (or `llamacpp_cpu`) whenever an accelerator fails capability gates or runtime initialization, recording failure causes in `CreationReport::failure_reason`.

### Backend-Specific Audit & Integration Summary
- **Apple Metal (`__APPLE__`)**: Runtime MSL kernel compilation (`MetalBackend` & `MetalTensorOps`) uses `MTLResourceStorageModeShared` so Apple Silicon GPUs access weights without explicit staging copies. `HydroXLMetalEngineAdapter` shares prefill/decode/cancellation/budget logic with `HydroXLCpuEngineAdapter` via `HydroXLScratch` and releases duplicate CPU F32 layer vectors after Metal upload. `LlamaCppEngine` normalizes ggml's `"MTL"` backend registry name (`GGML_METAL_NAME`) to `"metal"`, offloading all model layers to Apple Silicon GPUs.
- **NVIDIA CUDA**: Existing `CudaRuntime`, `CUDAAllocator`, `CUDADetector`, `LLAMA_SPLIT_MODE_LAYER` support (`tensor_split`), and `GGML_CUDA` CMake wiring are preserved intact behind `HETEROACCEL_ENABLE_CUDA`.
- **Vulkan (Intel / AMD)**: Preserves physical-vs-software GPU classification (`llvmpipe`/`lavapipe`/`SwiftShader` excluded) and multi-device `best_vulkan_gpu()` selection behind `HETEROACCEL_ENABLE_VULKAN` / `AGR_HAVE_VULKAN`.
- **CPU Fallback**: `hydroxl_cpu` (13 GGML quant decoders, 7 architectures) and `llamacpp_cpu` remain universally available on Windows, Linux, and macOS.

---

## 4. Test Results & Validation Classification

> Strictly distinguishes the four required validation tiers — no unverified or simulated claims are presented as physical hardware proof.

| Category | Scope & Exact Observed Outcome |
|---|---|
| **1. Unit-Tested Functionality** *(CTest, Sandboxed macOS arm64)* | **`141 / 141` CTest targets passed (`0 failed, 0 skipped`)** including `test_p36_universal_gpu_ecosystem` (6/6 suites: runtime registration/health/unregistration, `supports_ops`, `PerfProfile` override, unified vs PCIe selection, init-failure CPU fallback, `MultiGpuPlanner`, collaborative `HardwareBackend::METAL` routing), `test_p36_metal_backend` (discovery + invalid device/path negative guards), `test_p34_model_compat` (8/8 suites + `COMPATIBILITY_MATRIX.md` drift check), `test_p35_runtime_audit` (82/82 checks), `test_p33_response_quality` (8/8 suites), `test_p23_*`–`test_p29_*`, `test_p31_*`–`test_p32_*`. |
| **2. Successfully Compiled Integrations** | Full Ninja `Release` build on AppleClang `21.0.0`: `libheteroaccel.dylib`, `adaptive-gpu`, `heteroaccel-bench`, `GGML_METAL` (`EMBED_LIBRARY`), `MetalDetector.mm`, `MetalBackend.mm`, `MetalTensorOps.mm`, `MultiGpuPlanner.cpp`, `CapabilityRegistry`, and all 141 test executables. Note: macOS sandbox restricts `MTLCopyAllDevices()`, so sandboxed CTest runs exercise CPU/negative/mocked paths cleanly and skip physical GPU kernels with explicit `[HW-SKIPPED]` logging. |
| **3. Hardware-Validated GPU Execution** | **Apple Silicon (`Apple M5 Pro`, Metal `Apple9`, Unified Memory `18,186 MB` working set / `14,302 MB maxBufferLength`):** Executed natively outside sandbox:<br>- `test_p36_metal_backend`: `MetalBackend::executeVectorAdd` (`N=1024`, `max_err=0`, `0.2197 ms`), `MetalTensorOps::matvecHost` (`64x128`, `max_err=3.54e-8`), `rmsnorm` (`max_err=5.96e-8`), `elemwise` SwiGLU (`<1e-4`), `softmax` (`<1e-5`); `HydroXLMetalEngineAdapter` vs `HydroXLCpuEngineAdapter` **8/8 exact greedy token parity** on tiny Llama F32 and **6/6** on tiny Qwen2 Q8_0; `LlamaCppEngineAdapter("llamacpp_metal", "metal")` offloaded `3/3` layers (`device=Apple M5 Pro`, `gpu_used=true`).<br>- `test_p21_orchestrator`: Auto-selected `metal` (`score=8.60`, `transfer_ms=0.00`).<br>- CLI diagnostics: `adaptive-gpu devices`, `devices --json`, `backends`, `backend info`, `backend test` (`cpu` PASS, `metal` PASS, `vulkan`/`cuda` `UNAVAILABLE_FALLBACK_OK`), `benchmark metal` PASS, and `infer --backend metal` executed `212.89 tok/s` (`8` tokens, no fallback).<br>**Prior Intel Iris Xe Vulkan (Windows 11 i5-1235U):** Previously validated in repository (`docs/benchmarks/p29_after_i5-1235U_IrisXe.json`, `31.34 tok/s` on `llamacpp_vulkan`). |
| **4. Simulated / Unavailable Hardware Scenarios** | - **NVIDIA CUDA (`cuda`)**: No NVIDIA GPU or `libcuda.dylib` on this macOS host (`dlopen(/usr/local/cuda/lib/libcuda.dylib)` missing). Driver-absence detection, CPU fallback (`UNAVAILABLE_FALLBACK_OK`), simulated CUDA discovery, and CUDA capability selection were verified cleanly; physical CUDA execution remains **pending an NVIDIA runner**.<br>- **Intel / AMD Vulkan (`hydroxl_vulkan`, `llamacpp_vulkan`)**: `AGR_HAVE_VULKAN=0` on this macOS build (no MoltenVK/Vulkan SDK installed). Simulated multi-vendor AMD (`RX 7900 XTX`) + Intel (`Arc B580`) Vulkan enumeration and selection are unit-tested; discrete AMD/Intel physical validation on Windows/Linux remains **pending discrete hardware**.<br>- **Multi-GPU (`MultiGpuLayerSplit`)**: Layer partitioning and `tensor_split` math are unit-tested on simulated dual GPUs (`16 GB + 8 GB`); physical multi-GPU tensor split inference via `llama.cpp` remains **pending a multi-GPU host**. |

---

## 5. Benchmark Comparisons

### A. Apple M5 Pro (`macOS 25.5.0`, Synthetic Qwen2 `Q8_0` 4-Layer `5120`-Vocab Model, `15.54 MB`)
Recorded via `./build/heteroaccel-bench --prompt 32 --gen 16 --runs 3 --warmup 1` in [`docs/benchmarks/p36_apple_m5_pro_synthetic_qwen2_q8.json`](../benchmarks/p36_apple_m5_pro_synthetic_qwen2_q8.json).

| Backend | Device | Cold Load (ms) | TTFT (`p=32`) (ms) | TTFT (`p=256`) (ms) | Decode (tok/s) | E2E (tok/s) | Peak RSS (MB) | Peak VRAM (MB) | CPU Util (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydroxl_cpu` | Host CPU (Apple M5 Pro) | 9.86 | 37.90 | 318.36 | 785.47 | 281.59 | 78.11 | — | 25.64% |
| `hydroxl_metal` | Apple M5 Pro (MSL) | 12.90 | 250.95 | 1985.51 | 120.89 | 42.64 | 139.02 | 58.02 | **1.13%** |
| `llama_cpu` | Host CPU (`ggml-cpu`) | 22.80 | 1.23 | 7.25 | **3792.95** | **3048.39** | 94.45 | — | 31.59% |
| `llama_metal` | Apple M5 Pro (`GGML_METAL`) | 19.91 | **1.22** | **1.89** *(-3.84x)* | 2466.48 | 2190.39 | **75.64** | 15.89 | **2.14%** |

- **Token Agreement (`hydroxl_metal_vs_llama_metal`)**: **12 / 12** natural-prompt prefix tokens and **16 / 16** synthetic-prompt greedy tokens matched identically (`100%`). (`hydroxl_cpu_vs_llama_cpu`: 5/12 and 6/16 due to CPU vs Accelerate/ggml accumulation order differences).
- **Host STREAM Triad Bandwidth (`MemoryDetector` / bench probe)**: **125.67 GB/s**.
- **Engineering Analysis of Measurements**:
  - `llama_metal` cuts CPU usage from **31.59% down to 2.14%**, reduces Peak RSS from **94.45 MB to 75.64 MB**, and cuts `p=256` prefill TTFT by **3.84x** (`7.25 ms` → `1.89 ms`). On tiny 15.5 MB synthetic matrices (`n_embd=512`), `llama_cpu`'s L1/SLC-resident SIMD `Q8_0` dot products beat GPU dispatch latency for single-token decode, whereas larger models (>500 MB) exceed CPU cache and become memory-bandwidth bound.
  - `hydroxl_metal` achieves exact numerical parity at `1.13%` CPU usage, but currently encodes and `waitUntilCompleted` synchronizes each per-layer op (`matvec`, `rmsnorm`, `elemwise`, `softmax`) individually, causing ~8 ms per token of Metal command-buffer round-trip overhead vs multi-threaded NEON CPU on small matrices. Batching an entire transformer forward pass into a single `MTLCommandBuffer` is a clear Phase 37 optimization target.

### B. Microbenchmark: `adaptive-gpu benchmark metal` (Vector Add, Apple M5 Pro Shared Memory)
- Verified `PASS` at `1K`, `65.5K`, `1M`, and `16.8M` floats (`16.8M`: Upload `6.985 ms`, Execute `3.843 ms`, Download `4.078 ms` vs NEON CPU single-pass bandwidth-bound `1.610 ms` over already-warm unified RAM).

### C. Historical Repository Real-Model Baseline (Windows 11 `i5-1235U` + Intel Iris Xe, `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`)
- For comparison context only (different OS/hardware/model): `hydroxl_cpu`: `6.80–8.93` tok/s decode; `hydroxl_vulkan`: `3.74–6.65` tok/s; `llamacpp_cpu`: `21.00–27.01` tok/s; `llamacpp_vulkan`: `31.34` tok/s (`docs/benchmarks/p29_after_i5-1235U_IrisXe.json`). Real multi-GB GGUF weights were not stored on the macOS development host, so macOS real-model (`0.5B–7B`) `Q4_K_M` Metal benchmarks remain for future runs with local model files.

---

## 6. Known Limitations & Remaining Work for Phase 37

1. **Per-Op Metal Command Synchronization in `HydroXLMetalEngineAdapter`:** Each `matvec`/`rmsnorm`/`elemwise`/`softmax` call currently commits and waits on its own `MTLCommandBuffer`. Encoding an entire token forward pass (plus GPU-side RoPE & GQA attention) into one `MTLCommandBuffer` will eliminate launch latency.
2. **HydroXL Native GPU Quantized Kernels:** `hydroxl_metal` and `hydroxl_vulkan` expand weights to F32 upon upload (`{0, 1, 7, 8}` quant gate); K-quants (`Q4_K_M`, etc.) automatically route to `metal` (`llama.cpp` `GGML_METAL`) or `hydroxl_cpu`. Native fused `Q4_K`/`Q8_0` MSL kernels would reduce HydroXL's Metal memory footprint by ~4x–6x.
3. **Hardware Runners Pending:** Physical validation on (a) multi-GPU NVIDIA/CUDA nodes (`MultiGpuLayerSplit` + `GGML_CUDA`), (b) discrete AMD RDNA & Intel Arc GPUs (`Vulkan`), and (c) multi-GB real-weight GGUF benchmarks on Apple Silicon.
4. **macOS App Sandbox Restrictions:** Under hardened/sandboxed processes where `MTLCopyAllDevices()` returns 0 devices, `HardwareDetector` accurately reports `has_metal() == false` and falls back to CPU rather than failing.
