# HeteroAccel / HydroXL — M2.5 90+ tok/s Results Report

**Date:** 2026-12-31  
**Hardware:** MacBook Pro M5 Pro (`24 GiB` unified memory, 15 CPU cores, Apple M5 Pro GPU, Metal)  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`16.46 GB`, `qwen3moe`, 48 layers, 128 experts / 8 active, unchanged weights & quantization)  
**Backend Identity:** `hydroxl_metal` (native HydroXL Metal engine, **NOT** `llama.cpp`; `gpu_used=true`, `allow_cpu_fallback=false`)

---

## 0. Latest Post-Memory-Fix Verification (`470c692` — Authoritative M2.5 Result)

After the M2.5 memory-pressure audit fixes (`470c692`), the authoritative 5-run benchmark achieved:

- **Command:** `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256`
- **Artifact:** [`docs/benchmarks/hydroxl_bench_20261231_003638.json`](../benchmarks/hydroxl_bench_20261231_003638.json) | Raw log: [`.hydroxl/logs/bench_hydroxl_metal_20261231_003638.log`](../../.hydroxl/logs/bench_hydroxl_metal_20261231_003638.log)
- **Warmup:** prefill `105.30 tok/s`, decode `95.76 tok/s`, TTFT `94.97 ms`, `NORMAL`, `0.00 MiB` swap delta
- **Measured runs:** `95.64`, `95.89`, `95.87`, `95.89`, `95.86 tok/s` (prefill `112.14`, `112.41`, `112.87`, `112.04`, `112.09 tok/s`; TTFT `89.18`, `88.96`, `88.60`, `89.25`, `89.21 ms`)
- **Summary:** decode median **`95.87 tok/s`** (`95.83 ± 0.11`, min `95.64`, max `95.89`, `10.43 ms/tok`), prefill median `112.14 tok/s`, TTFT median `89.18 ms`, peak RSS `15.33 GiB`, **`NORMAL` macOS memory pressure throughout**, **`0.00 MiB` swap delta**, zero Metal OOM errors.
- **Improvement vs M0 (`76.76 tok/s`):** **`+19.11 tok/s` (`+24.90%`)**.
- See [M2.5 Memory Pressure Audit](M2_5_MEMORY_PRESSURE_AUDIT.md) for full details including the earlier pre-fix `kIOGPUCommandBufferCallbackErrorOutOfMemory` incident.

---

## 1. Initial M2.5 Acceptance Benchmark — 3 Independent Sessions (`06af2ac`, Pre-Memory-Fix)

Command: `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256`

| Session | JSON Artifact | Decode Median | Mean ± Std | Min / Max | Prefill Median | TTFT Median | Peak RSS | Pressure *(pre-fix heuristic)* | Swap Δ | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **Session 1** | `docs/benchmarks/hydroxl_bench_20261231_001715.json` | **94.59 tok/s** | 94.47 ± 0.72 | 93.37 / 95.14 | 112.57 tok/s | 88.83 ms | 14.48 GiB | CRITICAL *(pre-fix heur.)* | 0.00 MiB | **PASS** |
| **Session 2** | `docs/benchmarks/hydroxl_bench_20261231_001737.json` | **95.55 tok/s** | 95.23 ± 0.62 | 94.20 / 95.66 | 113.07 tok/s | 88.44 ms | 15.48 GiB | WARNING | 0.00 MiB | **PASS** |
| **Session 3** | `docs/benchmarks/hydroxl_bench_20261231_001756.json` | **94.73 tok/s** | 94.58 ± 0.53 | 93.96 / 95.20 | 112.46 tok/s | 88.92 ms | 15.48 GiB | CRITICAL *(pre-fix heur.)* | 0.00 MiB | **PASS** |

- **All 3 independent sessions exceeded 90 tok/s (and 15/15 individual runs landed between 93.37 and 95.66 tok/s).**
- Raw logs preserved in `.hydroxl/logs/bench_hydroxl_metal_20261231_*.log`.
- Note: The `CRITICAL` labels in Sessions 1 & 3 were elevated by the pre-fix `MemoryTelemetry` `< 8%` heuristic; fixed in `470c692` to report macOS's authoritative `kern.memorystatus_vm_pressure_level`.

---

## 2. Normalized Progression (`scripts/benchmark_unified.py`, 256 tok greedy, 1+5 runs)

| Engine / Stage | Median Decode | Mean ± Std | Min / Max | Latency (ms/tok) | Decode GPU HW (ms) | Host Sync (ms) | Eff. Weight BW (% Triad) | Swap Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydroxl_cpu` (15-core) | 64.80 tok/s | 64.69 ± 1.92 | 61.63 / 66.36 | 15.43 | — | — | — | 0.0 MB |
| `hydroxl_metal` **M0** | 76.76 tok/s | 76.73 ± 0.10 | 76.57 / 76.83 | 13.03 | 3209.20 | 112.51 | 141.8 GB/s (51.4%) | 0.0 MB |
| `hydroxl_metal` **M1** | 77.96 tok/s | 78.00 ± 0.14 | 77.83 / 78.14 | 12.83 | 3136.28 | 134.23 | 144.1 GB/s (52.2%) | 0.0 MB |
| `hydroxl_metal` **M2** | 80.91 tok/s | 80.78 ± 0.40 | 80.07 / 81.07 | 12.36 | 3021.30 | 129.41 | 149.5 GB/s (54.2%) | 0.0 MB |
| `metal` (orch. `llama.cpp`) | 90.65 tok/s | 90.44 ± 0.55 | 89.61 / 90.98 | 11.03 | — | — | 167.5 GB/s (60.7%) | 0.0 MB |
| `llama_standalone` (`-st`) | 91.70 tok/s | 91.64 ± 0.30 | 91.20 / 92.00 | 10.91 | — | — | 169.4 GB/s (61.4%) | 0.0 MB |
| **`hydroxl_metal` M2.5** | **95.03 tok/s** | **94.71 ± 0.78** | **93.49 / 95.39** | **10.52** | **2618.12** | **75.52** | **175.6 GB/s (63.7%)** | **0.0 MB** |

- **vs M2:** **`+14.12 tok/s` (`+17.45%`)**, decode GPU HW **`-403.18 ms`**, host sync **`-53.89 ms`**.
- **vs M0:** **`+18.27 tok/s` (`+23.80%`)**, decode GPU HW **`-591.08 ms`**.
- **vs `llama_standalone` (`91.70 tok/s`):** **`+3.33 tok/s` (`+3.63%`) faster** on HydroXL's native Metal engine.
- **vs SpareCore user baseline (`92.20 tok/s` non-normalized):** **`+2.83 tok/s` faster** (out-of-process) / **`+3.35 tok/s`** (Session 2 median).
- Artifact: `docs/benchmarks/m25_m5pro.json`, logs in `docs/benchmarks/logs/m25/`.
- Effective weight BW computed from verified active weights (`1.8478 GB/tok`) vs measured M5 Pro Metal Triad BW (`275.85 GB/s`).

---

## 3. Winning Changes Enabled by Default (`src/hydroxl/MetalTensorOps.mm`)

1. **Bug fix — env flag ordering:** Moved all `HETEROACCEL_METAL_*` env toggle parsing **before** `resolveMatvecPlan()` / `resolveF32MatvecPlan()` inside `prepareTransformerState()` so pre-resolved plans always honor runtime overrides.
2. **Unretained CBs + 2-CB early-commit pipelining (`HETEROACCEL_METAL_UNRETAINED=1`, `SPLIT_CB=1`, `SPLIT_LAYER=6`):** Uses `commandBufferWithUnretainedReferences`, commits `cb0` (layers `0..5`) immediately so GPU executes while CPU encodes `cb1` (layers `6..47` + head + argmax). Cut `host_sync` from **`129.41 ms → 75.52 ms` (`-53.89 ms`)**.
3. **2-stage parallel `argmax_f32` (`HETEROACCEL_METAL_PAR_ARGMAX=1`):** `128 TGs × 256 threads` stage-1 + `1 TG × 128 threads` stage-2 with bit-identical lowest-index tie-breaking (`-58 ms` in isolation).
4. **Split-K `F32` MoE router (`HETEROACCEL_METAL_M25_ROUTER=1`):** `NSG=4, NR0=2` splitting K across `64 TGs` (vs `8 TGs`), eliminating severe GPU under-occupancy (`-161 ms` in isolation).
5. **Split-K `Q8_0` (`HETEROACCEL_METAL_M25_Q8=1`):** `NSG=4, NR0=2` (`256 TGs`, alignment-safe `packed_char4`) matching `ggml-metal` (`+1.13 tok/s` combined).
6. **`NSG=2` (64 threads/TG) low-register quantized kernels:**
   - `Q5_K` 4-blk `NR0=1` (`M25_Q5K=1`, `1024 TGs` on `attn_out`, deferred `* 0.0625f`, `#pragma unroll`): **`-199 ms` in isolation**.
   - `Q6_K` 2-blk `NR0=2` (`M25_Q6K=1`, `packed_uchar4`, `lm_head`): **`-93 ms` in isolation**.
   - `IQ4_XS` 2-blk `NR0=2` (`M25_IQ4XS=1`, `1024 TGs` on `attn_q`).
7. **Concurrent specialized Q/K/V dispatches (`HETEROACCEL_METAL_M2_FQKV=0`):** Replacing the mixed-quant fused QKV kernel eliminated worst-case register inflation across Q/K/V branches, adding **`+1.90 tok/s`** combined (`95.33` vs `93.43`).
8. **M2 MoE `IQ4_XS` 2-blk kernels retained (`M2_MOE=1`):** Faster combined than `M25_MOE_SG2` / `nb=3` / fused `down+reduce`.

### Measured & Rejected (Kept Default OFF)
- `Q8_1` activation quantization + integer `dp4a`: **Not implemented** — verified absent from `llama.cpp`'s `ggml-metal` backend (Apple Silicon GPUs lack native `int8x4 dp4a`).
- `HETEROACCEL_METAL_FUSE_MOE_RMS=1`: `78.18 tok/s` (slower — single TG serializing `k_used=8`).
- `HETEROACCEL_METAL_M25_MOE_DOWN_RED=1`: `79.75 tok/s` (slower than separate `down + reduce`).
- `HETEROACCEL_METAL_M25_MOE_SG2=1` (`95.27`) / `MOE_DOWN_NB3=1` (`95.15`): slightly slower than `M2_MOE=1` (`95.33`) combined.
- `HETEROACCEL_METAL_M25_IQ4XS_NR=4`: `79.77` vs `80.94` (`NR=2`) in isolation.

---

## 4. Correctness, Regression & Portability Verification

- **Synthetic Metal logit parity (`test_m1_m2_metal_kernels`, 130 passed, 0 failed):**
  - `M1   vs Serial max|d| = 0` (`< 1e-3`)
  - `M2   vs Serial max|d| = 4.66108e-05` (`< 1e-3`)
  - `M2.5 vs Serial max|d| = 4.66108e-05` (`< 1e-3`)
- **256-token real-model greedy parity (`Qwen3-30B-A3B-IQ4_XS`):**
  - `M0 vs M2.5`: **EXACT** (`1325 / 1325` chars)
  - `M2 vs M2.5`: **EXACT** (`1325 / 1325` chars)
- **Full CTest suite:**
  - `HETEROACCEL_ENABLE_METAL=ON` (live M5 Pro GPU): **147/147 passed (100%, 78.17 s)**
  - `HETEROACCEL_ENABLE_METAL=OFF` (clean portable build `build-metal-off/`, removed after check): **147/147 passed (100%, 71.09 s)**
- **Cross-platform portability:** `apps/hydroxl-cli/src/benchmark.cpp` uses only portable `MemoryTelemetry.h` / `HardwareDetector.h`; all Metal kernels remain strictly behind `AGR_HAVE_METAL`.

---

## 5. Next Horizon (100–150 tok/s — Not Started)

- **Toward 100 tok/s:** Measured Triad BW is `275.85 GB/s`, and M2.5 sits at **`175.6 GB/s` (63.7% Triad)**. Remaining pure batch=1 headroom (~`95 → 100–110 tok/s`) lives in deeper Metal occupancy/cache tuning (`moe_decode_gate_up`/`down`, `qk_norm_rope_kv_write`, `gqa_attention_f16kv`, and multi-CB pipelining).
- **Toward 150 sustained tok/s:** Requires `277.2 GB/s` weight reads alone (`100.5%` of measured Triad BW) under pure batch=1 decode. Exceeding that hardware ceiling requires **lossless speculative decoding** (batched MMA verification) — deferred until explicitly approved.
