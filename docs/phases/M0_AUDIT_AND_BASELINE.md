# M0 Audit, Bandwidth Measurement & Normalized Baseline

> **Historical Milestone Snapshot:** This document records the initial M0 baseline (`76.76 tok/s`). The latest verified M2.5 result is **`95.87 tok/s`** median (`NORMAL` memory pressure, `0.00 MiB` swap delta) — see [M2.5 Results Report](M2_5_90TOKS_RESULTS_REPORT.md) and [M2.5 Memory Pressure Audit](M2_5_MEMORY_PRESSURE_AUDIT.md).

**Project:** HeteroAccel / HydroXL (`Deep455-16/HeteroAccel`)  
**Hardware:** Apple M5 Pro (`arm64`), 15 cores (`5` Super + `10` Performance), `24 GiB` unified memory, Metal (`MTLGPUFamilyApple10` / `Apple9` reported by detector, `simdgroup_matrix=YES`, `recommendedMaxWorkingSetSize=17.76 GiB`)  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`16,458,003,104` B, `15.33 GiB`, `qwen3moe`, `48` layers, `128` experts, top-`8`, exact active weight traffic **`1.8478 GB/token`**)  
**Machine-Readable Baseline:** [m0_baseline_m5pro.json](../benchmarks/m0_baseline_m5pro.json)  
**Raw Logs:** `docs/benchmarks/logs/m0/`

---

## 1. SpareCore Audit & Licensing Assessment

- **Cloned outside workspace** to scratch reference directory (not committed into HeteroAccel).
- **License:** **Apache License 2.0** (both `main` and `ports` branches). SpareCore is a modified, reduced copy of [Colibri](https://github.com/JustVugg/colibri) (Copyright 2026 Vincenzo Fornaro; SpareCore changes Copyright 2026 Avichal Khanna). Apache 2.0 is compatible with MIT when notices/attributions are preserved; for M0–M2 we use **clean-room architectural inspiration** only and copy zero SpareCore source code.
- **Key architectural findings (`main` & `ports`):**
  - **`.mxp` packed expert layout (`mine_mxp_format.h`):** 4096-byte page-aligned contiguous records storing `[gate | up | down]` per `(layer, expert)` so 1 unbuffered read fetches an expert instead of 3 random seeks.
  - **Score/recency-aware eviction (`mine_keep.h`) & heat profiler (`mine_heat.h`):** protects current-step experts and ranks eviction by decayed `sqrt(router_prob)`.
  - **Experimental macOS Metal (`ports` branch: `src/metal/qwen36.metal`, `src/qwen36_metal.m`):** uses `MTLDispatchTypeConcurrent` + `memoryBarrierWithScope:MTLBarrierScopeBuffers` + `q36_keepalive` (preventing GPU clock droop). Upstream README notes its Metal backend has not yet been benchmarked on real Mac hardware by upstream; it targets Colibri's `qwen36` engine rather than HeteroAccel's portable runtime.
- **Safe ideas for M1–M3:** M1 adopts concurrent encoding & buffer barriers; M3 (awaiting user approval) is the right phase for contiguous packed expert layout & popularity-aware expert residency.

---

## 2. `llama.cpp` Metal Source Audit (`47c786924`, MIT)

Directly inspected `build/_deps/llama_cpp-src/ggml/src/ggml-metal/`:
- **Concurrency (`ggml-metal-device.m`, `ggml-metal-ops.cpp`):** creates `MTLDispatchTypeConcurrent` encoder and checks read/write range dependencies via `ggml_metal_op_concurrency_check`, issuing `memoryBarrierWithScope:MTLBarrierScopeBuffers` only on real RAW/WAW boundaries.
- **Quantized matvec ILP (`ggml-metal.metal`, `ggml-metal-impl.h`):**
  - `IQ4_XS`: `N_R0_IQ4_XS=2`, **2 blocks/iter** (`ix = tiisg/16`), `2× uint32_t` (16 weights) per scale decode, `threadgroup` LUT.
  - `Q5_K`: `N_R0_Q5_K=1`, **4 blocks/iter** (`ix = tiisg%4`), 16-bit bitwise scale unpack.
  - `Q6_K`: `N_R0_Q6_K=2`, **2 blocks/iter** (`ix = tiisg%2`).
  - `Q8_0`: `N_R0_Q8_0=2`, multi-block strided across simdgroups (`ib0 = sgitg*8 + ix`).
- **HydroXL gap before M1/M2:** serial `MTLDispatchTypeSerial` encoder (`628` barriers/token), per-op `std::string`/`unordered_map`/`KernelSelector` work in hot decode path, all GPU-only buffers marked `StorageModeShared`, 1-block/iter `IQ4_XS`/`Q5_K`/`Q6_K` kernels, and 8-TG F32 router launch.

---

## 3. Legacy `benchmark llm` Bug Fix (M0.3)

- **Root cause:** `src/cli/main.cpp` parsed `--gpu-layers` without passing it into `GenerationOptions`; `src/inference/HeteroRuntime.cpp` checked only Vulkan and CUDA (ignoring Metal), forcing `n_gpu_layers=0` (CPU-only).
- **Fix:** Forwarded `n_gpu_layers` + `preferred_backend`, added `ExecutionBackendType::METAL`, wired Metal detection in `HeteroRuntime`, and reported actual `backend`, `device_name`, `gpu_used`, `gpu_layers`, `prefill`, and `decode`.
- **Verified result** (`./build/adaptive-gpu benchmark llm --gpu-layers 99 --max-tokens 64`):
  - Before (prior user report): `50.1504`, `57.1013 tok/s` (CPU-only)
  - After: **`89.7408` / `89.4485 tok/s`** (`Backend used: Metal | Device: MTL0 (Apple M5 Pro) | gpu_used=true | gpu_layers=49`)

---

## 4. Measured Apple M5 Pro Metal Memory Bandwidth (M0.4)

Measured via `./hydroxl devices --bandwidth` (`src/hardware/MemoryBandwidthBench.mm`, `StorageModePrivate`, `256 MiB`, Metal GPU HW timestamps, 2 warmups + 10 measured iterations):

| Pattern | Median | Mean | Min | Max |
|---|---:|---:|---:|---:|
| Sequential Read (`1×`) | `219.75 GB/s` | `225.29 GB/s` | `162.82 GB/s` | `295.77 GB/s` |
| Buffer Copy (`2×`) | `274.47 GB/s` | `274.49 GB/s` | `271.47 GB/s` | `276.33 GB/s` |
| STREAM Triad (`3×`) | **`275.85 GB/s`** | `275.13 GB/s` | `272.02 GB/s` | `276.98 GB/s` |

- Theoretical peak: `307.2 GB/s`. Measured sustained Triad: **`275.85 GB/s` (`89.8%` of theoretical)**.
- Exact active model weights per decoded token: **`1.8478 GB/tok`** (`962.59 MB` MoE + `885.24 MB` dense).
- **Hardware ceiling check:** Pure batch=1 decode at **`150 tok/s`** requires **`277.2 GB/s`** of weight reads alone (`100.5%` of measured Triad BW `275.85 GB/s`, before KV cache and activations). Therefore, M1/M2 focus on maximizing single-token efficiency toward the physical DRAM ceiling; surpassing 150 tok/s sustainably will require evaluating M3+ / lossless speculative decoding after M2 approval.

---

## 5. Normalized M0 Baseline (`n_ctx=2048`, `256` tok, greedy, 1 warmup + 5 runs)

Prompt: `"Explain heterogeneous Mixture-of-Experts inference."`

| Backend | Decode Median | Decode Mean ± Stddev | Prefill Median | TTFT Median | Peak RSS | Swap Delta | Effective Weight BW |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`hydroxl_metal`** | **`76.76 tok/s`** | `76.73 ± 0.10` | `110.14 tok/s` | `90.8 ms` | `15.48 GiB` | `0.0 MB` | `141.8 GB/s` (`51.4%` Triad) |
| **`metal`** (orch. `llama.cpp`) | **`90.65 tok/s`** | `90.44 ± 0.55` | `134.18 tok/s` | `85.5 ms` | `15.61 GiB` | `0.0 MB` | `167.5 GB/s` (`60.7%` Triad) |
| **`llama_standalone`** (`llama-cli`) | **`91.70 tok/s`** | `91.64 ± 0.30` | `191.10 tok/s` | N/A (`/dev/tty`) | `15.63 GiB` | `0.0 MB` | `169.4 GB/s` (`61.4%` Triad) |
| **`hydroxl_cpu`** (15-core CPU) | **`64.80 tok/s`** | `64.69 ± 1.92` | `44.92 tok/s` | `222.9 ms` | `10.43 GiB` | `0.0 MB` | `119.7 GB/s` (`43.4%` Triad) |

*(Prior user baselines preserved: legacy `benchmark llm` `50.1504 / 57.1013 tok/s`, SpareCore default `87.2 tok/s` / combined faster kernels `92.2 tok/s`, `llama-cli` user report `92.5 tok/s`.)*

---

## 6. Prioritized M1 & M2 Implementation Plan

- **M1 (Execution Architecture + Interactive CLI):**
  1. Pre-resolve `LayerDispatchPlan` PSOs + zero-alloc decode hot path (preserving `test_p39` telemetry summary records).
  2. `MTLResourceStorageModePrivate` for GPU-only state/KV/MoE scratch buffers.
  3. `MTLDispatchTypeConcurrent` encoder + verified `MTLBarrierScopeBuffers` (concurrent `Q/K/V` and dense `gate/up`).
  4. Host-GPU sync hygiene + full interactive `./hydroxl chat` CLI with all slash commands.
- **M2 (Quantized Metal Kernels, Tests & Dual-Build Validation):**
  1. `IQ4_XS` 2-block-parallel (dense & MoE gate+up / down).
  2. `Q5_K` 4-block-parallel (`NR0=1` vs `NR0=2`).
  3. `Q6_K` 2-block-parallel (`lm_head`).
  4. `Q8_0` vectorized (`char4`).
  5. High-occupancy MoE router (`64–128` TGs).
  6. Fused QKV vs concurrent Q/K/V A/B evaluation.
  7. Automated CLI + Metal kernel tests, `METAL=ON` & `METAL=OFF` clean CTest verification, final M2 normalized benchmark.
