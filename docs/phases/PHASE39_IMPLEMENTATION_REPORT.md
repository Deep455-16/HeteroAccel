# Phase 39 — Implementation Report & Finalization Summary

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Phase Status:** **`PARTIALLY COMPLETE`**  
**Base Commit:** `cc543f4` | **Scope:** Inference Engine Performance Intelligence & Cross-Platform Engineering (Phase 40 SSD hierarchy **NOT** started)  
**Companion Deliverables:** [PHASE39_INITIAL_AUDIT.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_INITIAL_AUDIT.md), [PHASE39_BENCHMARK_REPORT.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_BENCHMARK_REPORT.md), [PHASE39_CROSS_PLATFORM_MATRIX.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_CROSS_PLATFORM_MATRIX.md), [phase39_qwen30b_mac.json](file:///Users/apple/Downloads/HeteroAccel-main/docs/benchmarks/phase39_qwen30b_mac.json), [architecture.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/architecture.md)

---

## 1. Per-Backend Acceptance Scorecard

| Criterion | Target | Measured / Verified Result | Section 7 Tag |
|---|---|---|---|
| **Metal decode (`W-A 35→64`)** | 90–95% of `llama.cpp` | 5-rep mean **`75.47 tok/s`** (med `75.82`, **`+37.63%`** vs P38 `54.83`, **`86.11%`** of orch. `metal` `87.64`); uncontended warm check **`79.19 tok/s` (`90.09%`)** | **Benchmark verified** |
| **Metal decode (`W-B 141→64`)** | 90–95% of `llama.cpp` | 5-rep mean **`71.86 tok/s`** (`82.03%` of orch. `metal` `87.61`); uncontended check `74.57 tok/s` | **Benchmark verified** |
| **Metal prefill (`W-A 35→64`)** | 90–95% of `llama.cpp` | 5-rep mean **`158.23 tok/s`** (med `156.51`, **`+27.44%`** vs P38 `124.17`, **`55.88%`** of orch. `metal` `283.16`); uncontended check `164.52 tok/s` | **Benchmark verified** |
| **Metal prefill (`W-B 141→64`)** | 90–95% of `llama.cpp` | 5-rep mean **`198.21 tok/s`** (med `199.76`, **`24.85%`** of orch. `metal` `797.63`); uncontended check `202.97 tok/s` | **Benchmark verified** |
| **CPU (`hydroxl_cpu`, Apple M5 Pro, `15`t)** | 90–95% of `llama.cpp` | Pass 1: **`54.24` pp / `50.64` tg** (`130.27%` / `121.88%` vs pure-CPU `llama-bench -dev none` `41.64` / `41.55`); Final (post-swap reclaim): `48.82` pp / `42.48` tg (`117.24%` / `102.23%`) | **Benchmark verified** (ARM64 macOS only) |
| **CPU (`x86_64` Intel/AMD)** | Portable SIMD parity | `_M_X64` + GCC/Clang `noinline` AVX2/AVX-512BW + optional CBLAS implemented; unit-tested in `KernelSelector` matrix | **Implemented** (not yet HW benchmarked) |
| **Vulkan (`hydroxl_vulkan`)** | Physical GPU validation | 11 GLSL `#version 450` shaders (`Q5_1`, 128-thread parallel GQA reduction), quantized C++ upload/dispatch, `VkPipelineCache`, persistent CB/fence batching, `SOFTWARE_ICD` tagging, shader contract tests | **Not yet verified** (no Vulkan SDK/GPU on macOS) |
| **CUDA (`LlamaCppEngine` `GGML_CUDA`)** | Physical GPU validation | CI compile configured on Ubuntu 24.04 `nvcc 12.6`; physical validation gated on self-hosted `cuda-gpu` runner | **Not yet verified** |
| **ROCm / HIP (AMD)** | Native backend | Not yet implemented natively (AMD GPUs route via Vulkan/CPU; `IExecutionEngine` provides extension point) | **Not implemented** |
| **Numerical correctness & fallback audit** | `< 1e-3` FP32 diff | `test_p38` `max_logit_diff = 0.000113785 < 1e-3`, greedy `184/184`, `0` Metal fallbacks, bit-for-bit 30B greedy text parity | **Validated** |

Overall Phase 39 status is honestly **`PARTIALLY COMPLETE`**: Metal decode reached `86.1%` mean (`90.1%` uncontended warm check) and ARM64 CPU exceeded pure-CPU `llama-bench`, **but** Metal prefill (`55.9%` / `24.9%`) remains below target and physical Vulkan/CUDA/x86-64 hardware validation requires non-macOS systems.

---

## 2. Completed Implementation (Pass 1 + Finalization)

### 2.1 Portable Core, ISA Detection, `KernelSelector` & CI Fixes
- [HardwareInfo.h](file:///Users/apple/Downloads/HeteroAccel-main/src/core/HardwareInfo.h) & [CPUDetector.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hardware/CPUDetector.cpp): cross-platform detection of `performance_cores` (`15` on M5 Pro), `cache_line_bytes` (`128` B via `int64_t sysctlbyname`), ARM64 (`NEON`, `DotProd`, `I8MM`, `FP16`, `AppleAccelerate`), and x86-64 (`AVX`, `AVX2`, `FMA`, `F16C`, `AVX-512F`, `AVX-512BW`, `AVX-512VNNI`, `has_cblas`) across macOS, Linux, and Windows (CPUID leaf 7 + `zmm_os` XCR0).
- [KernelSelector.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/KernelSelector.h) & [KernelSelector.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/KernelSelector.cpp): 100% portable deterministic selector emitting `selected_kernel` and `kernel_reason` into `OpExecutionRecord` ([MetalExecutionTelemetry.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/MetalExecutionTelemetry.h)), plus EMA measured bandwidth hooks.
- [CMakeLists.txt](file:///Users/apple/Downloads/HeteroAccel-main/CMakeLists.txt): added `HETEROACCEL_ENABLE_BLAS` (`AGR_HAVE_CBLAS=1` when non-Apple system CBLAS exists) and fixed Windows multi-config shader post-build copy (`copy_directory` replaces hardcoded 5-shader copy so all 11 `.spv` shaders are copied).
- Windows CI file-lock fix: [HydroXLModel.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLModel.cpp) clears `*_view` pointers and calls `mmap_.reset()` when `!use_quant_mmap`; [test_p35_runtime_audit.cpp](file:///Users/apple/Downloads/HeteroAccel-main/tests/test_p35_runtime_audit.cpp) uses `std::error_code` with `std::filesystem::remove`.

### 2.2 Cross-Platform CPU Backend
- [HydroXLDequant.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLDequant.h) / [.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLDequant.cpp):
  - `alignas(32)` `BlockQ8_0`/`BlockQ8_K`, vectorized row quantization, and `dot_quant_row_q8{_batch4}` (`IQ4_XS`, `IQ4_NL`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
  - ARM64 NEON+DotProd (`vqtbl1q_s8` + `vdotq_s32`) + `-march=armv8.2-a+dotprod+fp16` on Apple `arm64`.
  - x86-64 MSVC (`_M_X64`) + GCC/Clang (`__x86_64__`) with **strictly `noinline`** `AGR_AVX2_FN` / `AGR_AVX512_FN` helpers (`dot_i8_64_avx512bw`, `quantize_row_q8_0_avx2`, `quantize_row_q8_K_avx2`, runtime-dispatched `dot_i8_32_x86` avoiding `_mm256_set_m128i` portability issues) and portable scalar fallback.
- [HydroXLOps.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLOps.h) / [.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLOps.cpp) & [HydroXLForwardPass.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLForwardPass.h) / [.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLForwardPass.cpp):
  - `ParallelPool` scaled to `performance_cores` (`15`), `QOS_CLASS_USER_INTERACTIVE` on macOS, `alignas(128)` atomics, `~250 µs` spin-yield.
  - Apple Accelerate (`AGR_HAVE_ACCELERATE`) and non-Apple CBLAS (`AGR_HAVE_CBLAS`) `cblas_sgemm` (`batch >= 4`), 4-row cache-blocked fallback with runtime-gated `noinline` `dot_f32_avx2`/`rms_norm_avx2`/`residual_add_avx2`.
  - `matmul_quant`, `forwardBatch`, 2-dispatch parallel MoE decode, and expert-grouped CPU MoE prefill.

### 2.3 Metal Backend (`src/hydroxl/MetalTensorOps.mm`, `src/orchestration/HydroXLEngineAdapter.cpp`)
- **Kept Winners:** `NR0=2` decode matvecs (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), `NR0=4` on `IQ4_XS` (`m >= 2048`) & `F32` router, **branchless `dot_q5k_lane`**, `threadgroup float shmem_lut[16]`, warp-32 barrier-free MoE top-k routing, `NR0=2` fused MoE gate+up+SwiGLU & specialized `IQ4_XS`/K-quant down kernel, parallel 128-thread expert-group builder, `tc8` grouped MoE prefill (with `shmem_lut` init before early return), coalesced online-softmax `half4` GQA (`64` B scores scratch), fused `residual_rmsnorm`, dedicated `Q8_0` `TILE_T=8` prefill matmul, multi-TG parallel `hydroxl_moe_decode_reduce_residual` (`3.88 ms`), and single-buffered `6 KiB` `hydroxl_qmatmul_mma_64x32` with **vectorized `dequant16_to_half`** and **compile-time constant `4u` unrolled `acc[2][4]`** (`batch >= 16`, `batch_cap = 64`).

### 2.4 Vulkan Backend (Structural + Contract-Tested; Not Physically GPU-Validated on macOS)
- [VulkanBackend.h](file:///Users/apple/Downloads/HeteroAccel-main/src/gpu/VulkanBackend.h) / [.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/gpu/VulkanBackend.cpp): `isSoftwareDevice()` / `deviceType()` (`llvmpipe`/`lavapipe`/`SwiftShader`).
- [VulkanTensorOps.h](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/VulkanTensorOps.h) / [.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/VulkanTensorOps.cpp): `VkPipelineCache`, persistent `VkFence` & reusable primary `VkCommandBuffer`, `beginBatch()`/`endBatchAndSubmit()`, `VkQuantBuffer`, `uploadQuantTensor` (4-byte padded), `hasQuantTensor`, `supportsQuantType`, quantized/transformer dispatch helpers (`qmatvecDevice`, `qmatvecHost`, `qmatmulDevice`, `rmsnormDevice`, `elemwiseDevice`, `qkNormRopeKvDevice`, `gqaAttentionDevice`, `moeTopKDevice`, `argmaxDevice`) with `static_assert` push-constant checks and `!AGR_HAVE_VULKAN` stubs.
- Shaders (`shaders/*.comp`): added `Q5_1` (`qtype == 7u`) + `read_u32` in `hydroxl_qmatvec.comp` and `F16`/`Q4_0`/`Q5_1`/`IQ4_NL` in `hydroxl_qmatmul.comp`; replaced serial `if (tid == 0u)` dot product in `hydroxl_gqa_attention.comp` with 128-thread parallel reduction (`shared float red[128]`).
- [HydroXLEngineAdapter.cpp](file:///Users/apple/Downloads/HeteroAccel-main/src/orchestration/HydroXLEngineAdapter.cpp): wired `uploadQuantTensor` and `qmatvecHost` into `HydroXLVulkanEngineAdapter` when `hasQuantShaders()`, plus `SOFTWARE_ICD` transparency (`gpu_used = !is_sw`, `fallback_occurred = is_sw`). Default `OrchestratorInit` quant gate `{0, 1, 7, 8}` and `docs/COMPATIBILITY_MATRIX.md` preserved unchanged.

---

## 3. Empirical Metal A/B Architecture Findings (Negative Results Caught & Reverted)

All candidate Pass 2 optimizations were tested directly on the Apple M5 Pro with `Qwen3-30B-A3B-IQ4_XS.gguf` and per-op hardware timestamps; only measured winners were kept:

| Experiment | Measured Impact | Root Cause | Action |
|---|---|---|---|
| `NR0=4` on MoE gate/up, MoE down, `Q5_K`, `Q4_K`, `Q8_0` (`m>=512`) | Decode regressed `76.02 → 64.81 tok/s` (`-14.7%`); `moe_decode_gate_up` `46.50 → 59.57 ms` | VGPR pressure/spills (`8` rows/simdgroup on fused gate+up) & wave starvation (`32` TGs on `m=512`) | **Reverted** to `NR0=2` (kept `NR0=4` only on `IQ4_XS m>=2048` & `F32` router) |
| `12 KiB` double-buffered `qmatmul_mma_64x32` + `cnt>=2` `moe_grouped_*_mma` | W-A pp `156.96 → 121.79`; W-B pp `199.24 → 181.29 tok/s` | Halved TG/core occupancy (`4 → 2`); sparse MoE `cnt=2..5` wasted 65+ barriers & 75% of MMA columns vs zero-barrier `tc8` | **Reverted** to single-buffered `6 KiB` MMA; gated `moe_grouped_*_mma` on `B >= 256` |
| Single-TG cross-layer `moe_reduce_residual_rmsnorm_simd` | Decode op `3.88 → 27.87 ms` (**`7.18×` slower**); decode dropped `75.5 → 69.3 tok/s` | RMSNorm barrier forced `8×2048` reduction onto 1 GPU core (19 cores idle) | **Disabled** (kept multi-TG `moe_decode_reduce_residual`) |
| `split_tail` (`32+3`) in `encodeQMatmul`/`encodeQMatmulF32` | Added `240` dispatches; W-A pp regressed `+56 ms` | Metal hazard tracker inserted WAW pipeline drains between sequential dispatches targeting `out_buf` | **Reverted** to single MMA dispatch |
| `batch_cap = 256` vs `64` on 24 GiB host | Scratch `9.94 → 37.81 MiB`; cold swap `+3.66 GiB`; W-B regressed | MoE intermediate buffers overflowed SLC cache under `CRITICAL` VM pressure | **Reverted** to `batch_cap = 64` |
| Runtime `n_tiles` loop bound in `qmatmul_mma_64x32` | `attn_q` **`41.16 → 15.57 ms` (`2.64×` faster!)**, `attn_out` **`43.08 → 20.41 ms` (`2.11×`!)** | Runtime loop bound blocked `#pragma unroll` and spilled `simdgroup_float8x8 acc[2][4]` | **Fixed** to compile-time constant `4u` (**`79.19 tok/s` peak**) |

---

## 4. Dual-Build & Regression Test Verification

| Configuration | Build | CTest Suite | Key Assertions |
|---|---|---|---|
| **Release, `HETEROACCEL_ENABLE_METAL=ON`** | Clean (`build/`) | **`144/144` passed (`66.64 s`)** | `test_p38`: `max_logit_diff = 0.000113785 < 1e-3`, greedy `184/184`, `prefill_batch_size_used == 12`, `0` fallbacks. `test_p39`: **`955 passed, 0 failed`** (includes Cross-Platform `KernelSelector` Matrix & 11-shader GLSL contracts). `test_p35_runtime_audit` passed. |
| **Release, `HETEROACCEL_ENABLE_METAL=OFF`** | Clean offline (`build-p39-metal-off/`, deleted) | **`144/144` passed (`69.57 s`)** | Proves zero Metal/Apple-only leakage into portable core and CPU/Vulkan/orchestration targets. |

Preserved invariants: `HETEROACCEL_VERSION_STRING == "0.36.0"`, `MemoryTelemetry::assessFeasibility` (`32`/`8`/`0`), `OrchestratorInit` `hydroxl_vulkan` `{0, 1, 7, 8}`, `docs/COMPATIBILITY_MATRIX.md`, `docs/benchmarks/phase38_qwen30b_mac.json`, and `profiles/` untouched.

---

## 5. Cross-Platform Architecture Risks & Remaining Tasks

### Cross-Platform Risks
1. **Unvalidated x86-64 AVX2/AVX-512BW Execution:** Helpers are compile-safe and strictly `noinline`, but require runtime execution on real Intel and AMD hardware (`windows-2022` / `ubuntu-24.04` runners) to verify zero `SIGILL` traps and measure throughput vs `llama.cpp`.
2. **Vulkan Driver & Alignment Quirks:** Real NVIDIA/AMD/Intel Arc Vulkan ICDs may enforce stricter `storageBufferOffsetAlignment` or subgroup/shared-memory rules than static GLSL contract checks; physical `glslc` + `spirv-val` + GPU runs are required.
3. **24 GiB Unified-Memory Pressure:** Pinning `15.33 GiB` mmap on a `24 GiB` macOS system keeps VM pressure at `CRITICAL` and causes swap-reclamation jitter on sequential CPU benchmarks (visible in `W-D` Final variance).
4. **Single-Backend CPU Routing:** `OrchestratorInit.cpp` registers `hydroxl_cpu` only (no `llama.cpp` CPU backend).

### Exact Remaining Tasks to Close Phase 39
1. **Metal Prefill Gap (`24.85%` on `W-B`, `55.88%` on `W-A`):** Implement Q8/FP16-packed activation MMA or Apple Silicon `simdgroup_matrix` fused grouped MoE (`tc8` currently accounts for `153.03 ms` / `67.2%` of prefill GPU time) without spilling `acc` registers.
2. **Metal Decode Last ~4–10% (`86.11%` mean / `90.09%` uncontended):** Fuse Q/K/V projections where compatible and evaluate vectorized `Q5_K` `attn_out_proj` (`33.16 ms`) and `Q6_K` `lm_head` (`19.69 ms`).
3. **Physical Vulkan & CUDA Validation:** Execute the commands in [PHASE39_CROSS_PLATFORM_MATRIX.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_CROSS_PLATFORM_MATRIX.md) on real NVIDIA, AMD, and Intel Arc GPUs (`glslc` + `spirv-val` + 12-metric `llama.cpp` comparison) and enable the self-hosted `cuda-gpu` CI job.
4. **x86-64 CPU Benchmarking:** Benchmark `hydroxl_cpu` (`AVX2`/`AVX-512BW` + OpenBLAS/MKL) vs pure-CPU `llama.cpp` on physical Intel and AMD CPUs.
5. **AMD ROCm/HIP Backend (Future):** Implement optional `RocmTensorOps` / `GGML_HIP` behind `IExecutionEngine` without altering portable core interfaces.
