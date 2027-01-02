# HeteroAccel — M1 & M2 Results Report

> **Historical Milestone Snapshot:** This document records the M1 (`77.96 tok/s`) and M2 (`80.91 tok/s`) results. For the latest verified M2.5 result (**`95.87 tok/s`** median, `NORMAL` memory pressure, `0.00 MiB` swap delta), see [M2.5 Results Report](M2_5_90TOKS_RESULTS_REPORT.md) and [M2.5 Memory Pressure Audit](M2_5_MEMORY_PRESSURE_AUDIT.md).

**Date:** 2026-12-30  
**Hardware:** MacBook Pro M5 Pro (`24 GiB` unified memory, 15 CPU cores, Apple M5 Pro GPU, Metal)  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`16.46 GB`, `qwen3moe`, 48 layers, 128 experts / 8 active, 579 tensors)  
**Protocol:** Normalized `scripts/benchmark_unified.py` (`n_ctx=2048`, `256` output tokens, `--raw --greedy`, 1 warm-up + 5 measured runs, prompt `"Explain heterogeneous Mixture-of-Experts inference."`)

---

## 1. M0 → M1 → M2 Throughput Progression (`hydroxl_metal`)

| Phase | Previous Median | New Median | Mean ± Std | Min / Max | % vs Prev | % vs M0 | Latency (ms/tok) | Decode GPU HW (ms) | Host Sync (ms) | Peak RSS (GiB) | Phys Footprint (MiB) | Swap Delta | Correctness | Tests (ON / OFF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **M0 Baseline** | — | **76.76 tok/s** | 76.73 ± 0.10 | 76.57 / 76.83 | — | — | 13.03 | 3209.20 | 112.51 | 15.48 | 398.8 | 0.0 MB | Ref (1325 chars) | Passed |
| **M1 Execution** | 76.76 tok/s | **77.96 tok/s** | 78.00 ± 0.14 | 77.83 / 78.14 | **+1.56%** | +1.56% | 12.83 | 3136.28 (-72.92) | 134.23 | 15.48 | 401.6 | 0.0 MB | **EXACT** (1325/1325), `max|d|=0` | P38/P39/P39.1 PASS |
| **M2 Kernels** | 77.96 tok/s | **80.91 tok/s** | 80.78 ± 0.40 | 80.07 / 81.07 | **+3.78%** | **+5.41%** | **12.36** | **3021.30 (-114.98)** | **129.41** | 15.48 | 401.9 | **0.0 MB** | **EXACT** (1325/1325), `max|d|=4.07e-5` | **147/147 ON & 147/147 OFF** |

> Raw JSON artifacts:
> - `docs/benchmarks/m0_baseline_m5pro.json`
> - `docs/benchmarks/m1_m5pro.json`
> - `docs/benchmarks/m2_m5pro.json`
> - Raw logs: `docs/benchmarks/logs/{m0,m1,m2}/`

### Separate Short CLI Smoke Test (not sustained benchmark)
- `./hydroxl bench --backend metal --runs 1 --warmup 0 --max-tokens 64`: **85.69 tok/s** decode, 96.01 tok/s prefill, 104.16 ms TTFT, peak RSS 15.22 GiB (exit 0; confirmed real `hydroxl_metal`, no silent CPU fallback).
- `./hydroxl bench --backend bogus`: rejected cleanly (exit 1).
- `./hydroxl update --check`: detected dirty tree and refused to mutate git state (exit 0).

---

## 2. Normalized Cross-Engine Comparison (M5 Pro, 256 tok greedy, 1+5 runs)

| Engine / Backend | Median Decode | Mean ± Std | Latency (ms/tok) | Prefill Median | TTFT Median | Peak RSS | Swap Delta | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`hydroxl_cpu` (15-core)** | 64.80 tok/s | 64.69 ± 1.92 | 15.43 ms | 44.92 tok/s | 222.86 ms | 10.43 GiB | 0.0 MB | Native CPU baseline |
| **`hydroxl_metal` (M0)** | 76.76 tok/s | 76.73 ± 0.10 | 13.03 ms | 110.14 tok/s | 90.80 ms | 15.48 GiB | 0.0 MB | Serial encoder, pre-M1 |
| **`hydroxl_metal` (M1)** | 77.96 tok/s | 78.00 ± 0.14 | 12.83 ms | 109.58 tok/s | 91.26 ms | 15.48 GiB | 0.0 MB | Concurrent + Private + zero-alloc plan |
| **`hydroxl_metal` (M2)** | **80.91 tok/s** | 80.78 ± 0.40 | **12.36 ms** | 109.12 tok/s | 91.64 ms | 15.48 GiB | 0.0 MB | + MoE `IQ4_XS` 2-blk + Fused QKV |
| **`metal` (orch. `llama.cpp`)** | 90.65 tok/s | 90.44 ± 0.55 | 11.03 ms | 134.18 tok/s | 85.54 ms | 15.61 GiB | 0.0 MB | HeteroAccel orchestrated `llama.cpp` |
| **`llama_standalone` (`llama-cli -st`)** | **91.70 tok/s** | 91.64 ± 0.30 | 10.91 ms | 191.10 tok/s | N/A | 15.63 GiB | 0.0 MB | Bundled `llama.cpp` `47c786924` |
| **SpareCore** | Not re-run | — | — | — | — | — | — | Audited `main` + `ports` (Apache 2.0); `ports` Metal marked experimental upstream |

### Original User Baselines (retained verbatim, non-normalized)
| Implementation | Prior Reported Result | Qualification |
|---|---:|---|
| HydroXL legacy `benchmark llm` | 50.1504 / **57.1013 tok/s** | Root cause found in M0: `--gpu-layers` was never forwarded (ran CPU-only). Fixed in M0 → `89.7408 / 89.4485 tok/s` (`gpu_used=true`, `Metal`, `gpu_layers=49`). |
| SpareCore | 87.2 default / **92.2 tok/s** optimized | User-supplied M5 Pro measurement; not normalized to this harness. |
| `llama.cpp` Metal | **92.50 tok/s** | User-supplied `llama-cli` run (different prompt/flags/warmup). |

---

## 3. M1 Execution Architecture Changes

1. **Zero-alloc pre-resolved dispatch (`ResolvedMatvecPlan`):** Eliminated per-token heap strings, hash lookups, and repeated kernel selection in the fast decode loop when `!per_op_trace`; summary `op_records` are materialized once inside `consumeTelemetry()` so all Phase 39 contracts pass.
2. **GPU-only scratch via `MTLResourceStorageModePrivate`:** `allocPrivateStateBuf()` allocates state/KV/MoE scratch buffers in private GPU memory (toggle: `HETEROACCEL_METAL_PRIVATE=0`).
3. **Concurrent Metal command encoding:** Switched decode encoder to `MTLDispatchTypeConcurrent` with explicit `MTLBarrierScopeBuffers` only across real read/write dependencies; runs `attn_q/k/v` and dense `ffn_gate/up` concurrently (toggle: `HETEROACCEL_METAL_CONCURRENT=0`).

### M1 Isolation Matrix (256 tok greedy, exact parity)
- M1.1 (`PRIV=0, CONC=0`): `76.46 tok/s` (`host_sync=98.3 ms`)
- M1.1 + M1.2 (`PRIV=1, CONC=0`): `75.38 tok/s` (`host_sync=93.9 ms`)
- M1.1 + M1.3 (`PRIV=0, CONC=1`): `77.81 tok/s` (`host_sync=136.2 ms`)
- M1.1 + M1.2 + M1.3 (`PRIV=1, CONC=1`): **78.04 tok/s** (5-rep median **77.96 tok/s**)

---

## 4. M2 Quantized Metal Kernels & Per-Kernel A/B Sweep

All 11 kernels are implemented in `src/hydroxl/MetalTensorOps.mm` with alignment-safe `packed_uchar4` / `packed_char4` loads (`block_q6_K` = 210 B, `block_q8_0` = 34 B are 2-byte aligned only). `KernelSelector::select()` keeps `KernelContext::prefer_multiblock_ilp = false` by default so Phase 39 contracts remain intact.

| Kernel / Env Flag | Result vs M1 Base | Decision |
|---|---:|---|
| M1 base (`a` / `b`) | `77.77` / `77.75 tok/s` (`3143.3` / `3142.1 ms` decode HW) | Baseline |
| **MoE `IQ4_XS` 2-blk (`gate+up` + `down`)** (`HETEROACCEL_METAL_M2_MOE=1`) | **79.89 tok/s** (`+2.13 tok/s`, `-86.1 ms`) | **KEPT (default ON)** |
| **Fused QKV (`IQ4_XS` Q + `Q8_0 vec NR0=1` K + `Q5_K` V)** (`HETEROACCEL_METAL_M2_FQKV=1`) | **78.39 tok/s** (`+0.63 tok/s`, `-23.2 ms`) | **KEPT (default ON)** |
| Fused QKV K-branch swap to `Q8_0 NR0=2` (`tg_k=(kv_dim+7)/8`) | `79.49 tok/s` median combined (vs `80.72`–`80.91`) | **REVERTED** |
| `Q5_K` 4-blk `NR0=1` (`HETEROACCEL_METAL_M2_Q5K=1`) | `77.81 tok/s` (combined `80.71` vs `80.72`) | Default OFF |
| `IQ4_XS` 2-blk dense (`HETEROACCEL_METAL_M2_IQ4XS=1`) | `77.27 tok/s` | Default OFF (slower) |
| `Q5_K` 4-blk `NR0=2` | `76.96 tok/s` | Default OFF (slower) |
| `Q6_K` 2-blk `SG=8` / `SG=4` (`HETEROACCEL_METAL_M2_Q6K=1`) | `77.09` / `76.48 tok/s` | Default OFF (slower) |
| `Q8_0` vec `NR0=1` standalone (`HETEROACCEL_METAL_M2_Q8=1`) | `75.29 tok/s` | Default OFF (slower) |
| F32 Router hiocc 128-TG (`HETEROACCEL_METAL_M2_ROUTER=1`) | `75.85 tok/s` | Default OFF (slower) |
| **Combined default (`MOE=1`, `FQKV=1` with `Q8_0 vec NR0=1`)** | **80.91 tok/s median** (`81.07` peak, **`+5.41%` vs M0**) | **FINAL M2** |

---

## 5. Memory Bandwidth & 150 tok/s Physics Ceiling

- **Measured M5 Pro Metal BW** (`src/hardware/MemoryBandwidthBench.mm`, `StorageModePrivate`, 256 MiB, Metal HW timestamps, 2+10 iters):
  - Read: median **219.75 GB/s** (mean 225.29, min 162.82, max 295.77)
  - Copy: median **274.47 GB/s** (mean 274.49, min 271.47, max 276.33)
  - Triad: median **275.85 GB/s** (mean 275.13, min 272.02, max 276.98) — **89.8%** of `307.2 GB/s` theoretical peak
- **Active weight traffic per decoded token** (direct GGUF parse of all 579 tensors): **1,847.84 MB (`1.8478 GB/tok`)** — MoE `962.59 MB` (52.1%), Dense `885.24 MB` (47.9%).
- **Effective weight bandwidth achieved:**
  - M0 (`76.76 tok/s`): `141.8 GB/s` (**51.4%** of measured Triad)
  - M1 (`77.96 tok/s`): `144.1 GB/s` (**52.2%** of measured Triad)
  - M2 (`80.91 tok/s`): **`149.5 GB/s`** (**54.2%** of measured Triad)
  - `llama_standalone` (`91.70 tok/s`): `169.4 GB/s` (**61.4%** of measured Triad)
- **Hardware ceiling for pure batch=1 autoregressive decode:** `150 tok/s × 1.8478 GB/tok = 277.2 GB/s` (**100.5%** of measured Triad BW, excluding KV cache reads, activations, and synchronization). Reaching **150 sustained tok/s** therefore requires post-M2 techniques beyond pure batch=1 kernel tuning (e.g., lossless speculative decoding / multi-token verification that amortizes weight reads across accepted tokens).

---

## 6. Correctness & Cross-Platform Verification

- **Synthetic Metal logit parity (`test_m1_m2_metal_kernels`, 99 assertions, live M5 Pro GPU):**
  - `M1 vs Serial max|d| = 0` (`< 1e-3` PASS)
  - `M2 (all kernels enabled) vs Serial max|d| = 4.06504e-05` (`< 1e-3` PASS)
- **256-token real-model greedy parity (`Qwen3-30B-A3B-IQ4_XS`):**
  - `M0_hydroxl_metal` vs `M1_hydroxl_metal`: **exact match** (`1325 / 1325` chars)
  - `M0_hydroxl_metal` vs `M2_hydroxl_metal`: **exact match** (`1325 / 1325` chars)
  - `M1_hydroxl_metal` vs `M2_hydroxl_metal`: **exact match** (`1325 / 1325` chars)
  - `M2_hydroxl_metal` vs `M0_llama_metal`: diverges after 59 chars (`" What are the advantages and disadvantages of this approach?"`) — expected from accumulated FP16/F32 vs Q8_1 rounding across 48 MoE top-k layers during long greedy rollouts (unchanged from M0).
  - `M2_hydroxl_metal` vs `M0_hydroxl_cpu`: diverges after 5 chars (pre-existing F32 CPU vs Metal FP16-KV/fast-math rollout difference).
- **Full CTest regression matrix:**
  - `HETEROACCEL_ENABLE_METAL=ON` (live M5 Pro GPU): **147/147 passed (100%, 96.89 s)**
  - `HETEROACCEL_ENABLE_METAL=OFF` (clean portable build `build-metal-off/`, subsequently removed): **147/147 passed (100%, 97.63 s)**
  - Zero Apple/Metal header leakage into portable core or CLI.

---

## 7. Remaining Bottlenecks (~10.8 tok/s Gap vs `llama_standalone`)

1. **Dense `Q5_K`/`Q6_K` & `IQ4_XS` read efficiency (`885 MB/tok`):** `llama.cpp` uses wider simdgroup cooperative reductions / F16-or-Q8_1 activation caching in threadgroup memory (`shmem`) to reduce redundant global reads and instruction overhead.
2. **Command-buffer submission & `host_sync` (`129.4 ms / 256 tok ≈ 0.51 ms/tok`):** CPU waits once per token; overlapping command-buffer encoding for token `t+1` or using GPU-side argmax pipelining can shave sync latency.
3. **Barrier count & MoE launch overhead:** 48 layers × multiple `MTLBarrierScopeBuffers` + separate router/topk/gate-up/down dispatches remain (`136,336` dispatches / 256 tok = `532` dispatches/tok).
4. **Activation precision / `Q8_1` dot products:** `llama.cpp` quantizes activations once to `Q8_1` per layer/op to cut activation BW and enable integer dot-product instructions on Metal.

### Regression Risks
- M2 kernel speedups are tuned on Apple M5 Pro (`simdgroup` width 32); behavior on M1–M4 or discrete GPUs requires validation before enabling `prefer_multiblock_ilp` globally.
- `Q6_K`/`Q8_0` alignment requires `packed_uchar4`/`packed_char4`; any future refactor must preserve 2-byte alignment safety.
- macOS reports `WARNING`/`CRITICAL` memory pressure while mapping the 15.33 GiB model on a 24 GiB machine, though swap delta remained `0.0 MB` across all M0–M2 runs.

---

## 8. Updated Execution Flow

```text
./hydroxl [chat|bench|models|devices|speed|memory|storage|update]
        │
        ▼
HeteroRuntime / Orchestrator ──► HardwareDetector + MemoryBandwidthBench (portable API)
        │
        ├──► HydroXLMetalEngineAdapter (Metal-only behind AGR_HAVE_METAL)
        │       ├── Zero-copy mmap weights (15.33 GiB, single allocation)
        │       ├── ResolvedMatvecPlan (zero-alloc hot decode loop)
        │       ├── MTLResourceStorageModePrivate state/KV/MoE scratch
        │       ├── MTLDispatchTypeConcurrent encoder + MTLBarrierScopeBuffers
        │       │     ├── Fused QKV (IQ4_XS Q + Q8_0 vec NR0=1 K + Q5_K V)
        │       │     ├── QK-Norm + RoPE + F16 KV write + GQA online attention
        │       │     ├── MoE router + top-k
        │       │     └── MoE IQ4_XS 2-blk (fused gate+up+SwiGLU, down)
        │       └── Metal GPU HW timestamps + single summary consumeTelemetry()
        │
        ├──► HydroXLCpuEngineAdapter (portable CPU, 64.80 tok/s)
        └──► LlamaCppExecutionEngine (portable llama.cpp backend, 90.65 tok/s Metal)
```

---

## 9. Recommended Next Steps (Awaiting Approval — Do NOT Start Without Sign-Off)

1. **M2.5 (optional, low-risk Metal compute parity toward ~90–92 tok/s):**
   - `Q8_1` activation quantization + integer `dot` kernels (match `llama.cpp` `ggml-metal` decode path).
   - Command-buffer pipelining & fused RMSNorm+quantize / residual+RMSNorm to cut `host_sync` (`0.51 ms/tok`) and dispatch count (`532/tok`).
2. **M3 (SpareCore-inspired MoE memory tiering — for RAM/SSD-constrained models):**
   - Clean-room 4096-B aligned packed `[gate|up|down]` expert layout + score/recency expert cache + prefetching behind portable interfaces.
   - Note: on 24 GiB M5 Pro where Qwen3-30B-A3B already fits fully resident (`0.0 MB` swap), M3 primarily unlocks **larger-than-RAM MoE models** rather than pushing batch=1 past `275.85 GB/s`.
3. **Path toward 150 sustained tok/s:**
   - Because pure batch=1 decode requires `277.2 GB/s` (100.5% of measured Triad BW), evaluate **lossless speculative decoding** (small draft model or MTP head verified in batched MMA on the target model) once explicitly approved.
