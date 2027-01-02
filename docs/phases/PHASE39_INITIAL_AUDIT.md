# Phase 39 — Initial Inference Engine Audit

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Starting Commit:** `cc543f4` (`main`, synced with `origin/main`)  
**Primary Hardware:** Apple M5 Pro (`arm64`), 15 cores (`5` Super + `10` Performance), `128`-byte cache line, `64 KiB` L1D, `8 MiB` L2, `FEAT_DotProd`, `FEAT_I8MM`, `FEAT_FP16`, `24.00 GiB` unified memory, macOS `26.5.1 (25F80)`  
**Compiler:** Apple clang `21.0.0` (`clang-2100.1.1.101`)  
**Target Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`16,458,003,104` B / `15.33 GiB`, SHA-256 `725f2602a224a4d04855eddad13d31d9106da1989625f10f7f59f32e7a0d3f41`, `qwen3moe`, `48` layers, `128` experts, top-`8` routing, `30.53B` total / `~3.3B` active params)  
**Scope Boundary:** Phase 39 targets inference engine performance intelligence and optimization across Metal, Vulkan, and CPU. **Phase 40 (SSD-backed adaptive memory hierarchy) is explicitly out of scope.**

---

## 1. Current Architecture Summary

HeteroAccel executes inference through three runtime paths coordinated by `EngineOrchestrator`:

1. **HydroXL Metal (`hydroxl_metal`)** — `src/hydroxl/MetalTensorOps.mm`, `src/orchestration/HydroXLEngineAdapter.cpp`:
   - Zero-copy quantized mmap path (`quantized_mmap = true` for `file_size >= 128 MiB` or MoE) uses sliding overlapping `newBufferWithBytesNoCopy` views (`384 MiB` overlap) to bypass `[MTLDevice maxBufferLength]`.
   - 100% of Qwen3-30B-A3B transformer ops execute in Metal compute encoders (`0` CPU fallbacks) with single-CB decode and batched prefill (`batch_cap = 32` under `NORMAL` memory pressure, `8` under `WARNING`).
   - Hybrid F32 path (`< 128 MiB` dense F32 models) still runs RoPE, QK-norm, KV writes, attention, and residual norms on CPU with explicit fallback telemetry.
2. **HydroXL CPU (`hydroxl_cpu`)** — `src/hydroxl/HydroXLDequant.cpp`, `src/hydroxl/HydroXLOps.cpp`, `src/hydroxl/HydroXLForwardPass.cpp`:
   - Supports 15 validated quant decoders via scalar float `dot_quant_row` (no SIMD intrinsics, no `Q8_K`/`Q8_0` activation quantization).
   - `ParallelPool` caps worker threads at `min(total, 8u)` (leaving 7 of 15 Apple M5 Pro cores idle) and uses mutex + `condition_variable` wakeup per dispatch.
   - Executes MoE experts sequentially (1 expert at a time) and prefill token-by-token (no `forwardBatch` or `matmul_quant`).
3. **HydroXL Vulkan (`hydroxl_vulkan`)** — `src/gpu/VulkanBackend.cpp`, `src/hydroxl/VulkanTensorOps.cpp`, `shaders/*.comp`:
   - Currently runs F32 weights only with 5 legacy shaders (`hydroxl_matvec.comp`, `hydroxl_rmsnorm.comp`, etc.).
   - Submits ~12 host↔device roundtrips with `vkQueueWaitIdle` and descriptor allocation/reset per layer, no `VkPipelineCache`, and CPU fallback for RoPE and GQA attention.
   - No Vulkan SDK, `vulkaninfo`, `glslc`, or `glslangValidator` are installed on this macOS host, so Vulkan changes can only be audited/implemented structurally here and **must not** be claimed as physically GPU-validated on macOS.
4. **Orchestrated `llama.cpp` (`metal` / `cpu`)** — `src/llm/LlamaCppEngine.cpp`:
   - Wraps `llama.cpp` (`47c786924`) behind the same orchestrator interface with explicit `llama_synchronize(ctx_)` timing barriers added in Phase 38.

---

## 2. Phase 38 Baseline (Re-verified from `docs/benchmarks/phase38_qwen30b_mac.json`)

Prompt: `35` tokens, `max_tokens = 64`, `n_ctx = 2048`, `temperature = 0.0`, 1 cold warmup + 5 warm reps:

| Engine | Load (ms) | Prefill (tok/s) | TTFT (ms) | Decode (tok/s) | Total (ms) | Peak Anon Footprint (MiB) | `mincore()` Resident (MiB) | Swap Delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydroxl_metal` (Phase 38 baseline) | `992.89 ± 56.86` | `124.17 ± 5.94` | `282.42 ± 14.10` | `54.83 ± 0.36` | `1699.4 ± 23.5` | `400.34` | `15,695.57` | `0.0` |
| `metal` (orchestrated `llama.cpp`) | `810.42 ± 21.34` | `285.34 ± 14.23` | `134.77 ± 6.38` | `84.45 ± 3.51` | `882.4 ± 34.1` | `334.41` | `15,716.97` | `0.0` |
| `llama-completion` (standalone `-ngl 999`) | `782.16 ± 22.80` | `324.10 ± 5.62` | `108.02 ± 1.89` | `82.85 ± 6.27` | `880.9 ± 67.7` | `317.48` (mean) | — | `12.81 ± 28.65` |
| `llama-bench` (`-p 64 -n 64 -r 5 -ngl 999`, isolated) | — | `545.43 ± 5.73` (`pp64`) | — | `88.15 ± 2.25` (`tg64`) | — | — | — | — |

**Baseline Ratio vs Orchestrated `llama.cpp` (`metal`):**
- Prefill: `124.17 / 285.34 = 43.5%` (gap: **`-56.5%`**)
- Decode: `54.83 / 84.45 = 64.9%` (gap: **`-35.1%`**)

**Baseline Ratio vs Standalone `llama-completion`:**
- Prefill: `124.17 / 324.10 = 38.3%`
- Decode: `54.83 / 82.85 = 66.2%`

---

## 3. Identified Performance Bottlenecks

### 3.1 Metal GPU (`src/hydroxl/MetalTensorOps.mm`) — Highest ROI

From the Phase 38 `--trace-ops` hardware timestamp breakdown (`35`-tok prefill `[32]+[3]`, `15` decode steps):

- **Decode (`19.20 ms/tok` total GPU HW vs `~11.8 ms/tok` target):**
  1. `moe_decode_down` (`3.623 ms/tok`): missing `IQ4_XS` fast path; falls back to branching `dot_any_row`.
  2. `moe_decode_gate_up_swiglu` (`3.354 ms/tok`): `NR0=1`, byte-by-byte `read_u32`, `constant` LUT bank serialization.
  3. `moe_topk_route` (`2.128 ms/tok`): 8 barriers + thread-0 `8×128` serial top-k selection loop.
  4. `attn_out_proj` (`2.033 ms/tok`): `NR0=1` `Q5_K` matvec.
  5. `attn_q_proj` (`1.420 ms/tok`): `NR0=1` `IQ4_XS` matvec.
  6. `lm_head` (`1.309 ms/tok`): `Q6_K` byte shifts without aligned loads / multi-row reuse.
  7. `gqa_attention_f16kv` (`~1.09 ms/tok`): uncoalesced strided reads + global `scores` buffer traffic.
  8. `moe_router_proj` (`1.007 ms/tok`): generic `uchar` switch F32 matvec.
  9. `attn_k_proj` (`0.884 ms/tok`): 1-byte/lane `Q8_0` loads.
  10. Unfused `rmsnorm + residual` (`~1.48 ms/tok` across attn/ffn norm & residual add).

- **Prefill (`274.78 ms` for `35` tokens, `263.8 ms` in `batch=32`):**
  1. No hardware `simdgroup_matrix` (`8×8` MMA) GEMM kernel (`IQ4_XS`, `Q8_0`, `Q5_K`, `Q4_K`, `Q6_K`, `F16`, `F32`).
  2. `attn_k_matmul_batch` (`32.75 ms`): `Q8_0` falls back to untiled `hydroxl_qmatmul_generic_simd`.
  3. `moe_grouped_gate_up_swiglu` (`79.06 ms`) + `moe_grouped_down` (`52.62 ms`): `tc=4`, byte-by-byte `read_u32`, 1-thread `moe_build_expert_groups` (`2.51 ms`).

### 3.2 CPU Backend (`HydroXLDequant.cpp`, `HydroXLOps.cpp`, `HydroXLForwardPass.cpp`)
1. Scalar F32 `dot_quant_row` without ARM NEON (`vqtbl1q_s8` + `vdotq_s32`) or x86 AVX2+FMA.
2. No `Q8_0` / `Q8_K` input activation quantization (cannot reuse quantized activations across output rows or MoE experts).
3. `ParallelPool` hardcoded to `min(total, 8u)` threads + mutex/`condition_variable` per op.
4. No batched CPU prefill (`forwardBatch` / `matmul_quant`) and sequential single-expert MoE loop.
5. `CPUDetector` lacks ISA feature flags and Apple Silicon `Super`+`Performance` core counts.

### 3.3 Vulkan Backend (`VulkanBackend.cpp`, `VulkanTensorOps.cpp`, `shaders/*.comp`)
1. F32 weight expansion only; missing quantized matvec/matmul, fused QK-norm/RoPE/KV, GQA attention, MoE top-k, and argmax GLSL `#version 450` shaders.
2. Per-layer `vkQueueWaitIdle` + host↔device copies + descriptor pool allocations; no `VkPipelineCache` or persistent command buffer batching.
3. No software-ICD (`llvmpipe`/`lavapipe`/`SwiftShader`) detection wired into execution transparency telemetry.

### 3.4 Kernel Selection & Observability
1. No centralized `KernelSelector` recording which kernel was selected and **why** (hardware ISA, dimensions, batch size, quant type, memory pressure, measured bandwidth).
2. `OpExecutionRecord` lacks `selected_kernel` and `kernel_reason`.

### 3.5 Carryover Windows CI Failure (`cc543f4`)
- `test_p35_runtime_audit` failed with `0xc0000409` on `CPU-only (windows-2022)` and `Vulkan build (Windows)` (`142/143` passed). Root cause candidate: `HydroXLModel::load` keeping `mmap_` open when `!use_quant_mmap` while `test_p35_runtime_audit.cpp` removes the temp file without `std::error_code` (throwing `filesystem_error` on Windows file-lock).

---

## 4. Prioritized Phase 39 Implementation Plan

1. **ISA Detection, `KernelSelector`, Telemetry & Windows Handle Fix** (`HardwareInfo.h`, `CPUDetector.cpp`, `KernelSelector.h/.cpp`, `MetalExecutionTelemetry.h`, `HydroXLModel.cpp`, `test_p35_runtime_audit.cpp`).
2. **CPU Backend Optimization** (ARM NEON dotprod/fp16 + AVX2+FMA gated + Accelerate `cblas_sgemm`, `Q8_0`/`Q8_K` activation quantization, `15`-core spin-yield `ParallelPool`, `forwardBatch`, 2-dispatch parallel MoE decode, expert-grouped CPU MoE prefill).
3. **Metal Backend & MoE Deep Optimization** (`NR0=2/4` decode kernels with `threadgroup float shmem_lut[16]`, warp-32 barrier-free MoE router, `NR0=2` fused MoE gate/up/swiglu & `IQ4_XS` down kernel, parallel 128-thread expert group builder, coalesced online-softmax `half4` GQA, fused `residual_rmsnorm`, `simdgroup_matrix` `64×32` `qmatmul` MMA, dedicated `Q8_0` `TILE_T=8` kernel).
4. **Vulkan Backend Architecture Optimization** (software-ICD detection, `VkPipelineCache`, persistent fence & command buffer batching, descriptor reuse, 6 new GLSL `#version 450` shaders, keeping `OrchestratorInit`/`CapabilityRegistry` quant gates unchanged).
5. **Correctness & Regression Suite** (`tests/hydroxl/test_p39_perf_intelligence.cpp`, full CTest on `METAL=ON` and `METAL=OFF`).
6. **Controlled Benchmarks vs `llama.cpp` & Final Reports** (Metal + CPU, 1 warmup + 5 measured reps, `PHASE39_BENCHMARK_REPORT.md`, `PHASE39_IMPLEMENTATION_REPORT.md`, `docs/benchmarks/phase39_qwen30b_mac.json`, updated `docs/architecture.md`).

### Test Invariants to Preserve
- `HETEROACCEL_VERSION_*` remains `0.36.0`.
- `MemoryTelemetry::assessFeasibility` keeps `recommended_prefill_batch == 32` (`NORMAL`), `8` (`WARNING`), `0` (`CRITICAL`).
- `OrchestratorInit.cpp` default `hydroxl_vulkan` `supported_quant_types` stays `{0, 1, 7, 8}` and `docs/COMPATIBILITY_MATRIX.md` stays in sync with `CapabilityRegistry::renderMarkdown()`.

---

## 5. Cross-Platform Finalization Audit Addendum

During Phase 39 Finalization, the repository was re-audited for strict hardware portability:

1. **Portable Core Confirmed:** `src/hydroxl/` core types/loader/forward pass/KV/sampler/tokenizer, `KernelSelector`, `Tensor`, `HostBuffer`, `MemoryManager`/`CollaborativeResourceManager`, `WorkloadPartitioner`, `ExecutionGraph` DAG scheduler, `CollaborativeExecutionOrchestrator`/`EngineOrchestrator`, and `ResultFusionEngine` contain **zero Apple-only headers or assumptions**.
2. **x86-64 Portability Gaps Fixed:**
   - Windows MSVC `_M_X64` was previously excluded from x86-64 SIMD branches in `HydroXLDequant.cpp` (only `__x86_64__` was checked).
   - AVX2/AVX-512 helpers needed strict `noinline` ISA attributes (`AGR_AVX2_FN`/`AGR_AVX512_FN`) to prevent compiler hoisting of VEX/EVEX instructions onto baseline CPUs.
   - Non-Apple BLAS (`OpenBLAS`/`MKL` via `HETEROACCEL_ENABLE_BLAS`) and `AVX-512BW`/`VNNI` detection were missing.
3. **Vulkan Multi-Config & Quantized Dispatch Gaps Fixed:**
   - Windows multi-config CMake post-build copy in `CMakeLists.txt` hardcoded only 5 legacy shaders (missing the 6 Phase 39 `.spv` shaders).
   - `hydroxl_qmatvec.comp`/`hydroxl_qmatmul.comp` lacked `Q5_1` (`qtype=7`), `hydroxl_gqa_attention.comp` used a serial `if (tid == 0u)` dot product, and `VulkanTensorOps` lacked quantized upload/dispatch wiring.
4. **Honest External Backend Scope:** Native ROCm/HIP is not yet implemented; physical Vulkan, CUDA, and Intel/AMD x86-64 benchmarks remain pending outside macOS (see [PHASE39_CROSS_PLATFORM_MATRIX.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_CROSS_PLATFORM_MATRIX.md)).
