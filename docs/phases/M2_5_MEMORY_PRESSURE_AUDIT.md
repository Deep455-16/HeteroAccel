# HydroXL M2.5 — Memory Pressure Investigation & Audit

**Date:** 2026-12-31  
**Base Commit:** `06af2ac` (M2.5, `~95 tok/s`)  
**Hardware:** MacBook Pro M5 Pro (`24 GiB` unified memory, Metal `recommendedMaxWorkingSetSize = 17.76 GiB`)  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB` mmap / `~16.46 GB` decimal)  
**Scope:** Investigation, root-cause classification, and minimal non-kernel fixes only. **No compute kernels changed. M3 not started.**

---

## Executive Summary

- **Confirmed memory leak:** **NONE.** Both RSS (`14.28 → 14.30 → 14.28 GiB`) and physical footprint (`403.40 MiB`) stay completely flat across 5 repeated generations in a persistent session, and macOS immediately returns to `os_lvl=1`, `mp_free=78–80%`, `avail=17.3–17.8 GiB` within 1.5 s of model unload/exit.
- **Why `CRITICAL` appeared:** **Bug in `MemoryTelemetry::captureSystem()`** (`src/hardware/MemoryTelemetry.cpp`). It overrode macOS's authoritative `kern.memorystatus_vm_pressure_level` (`1 = NORMAL` or `2 = WARNING`) with a percentage-of-RAM heuristic (`avail_ratio < 0.08 -> CRITICAL`). In a side-by-side run on the same host, **both HydroXL Metal and `llama.cpp` Metal hit the exact same `os_lvl=2` (`WARNING`), `18.30 vs 18.56 GiB` wired, and `1.63–1.78 GiB` remaining** — because `15.33 GiB` model weights + `~2.5 GiB` macOS wired/system + `~2.0–2.4 GiB` background apps leaves only `~1.7–2.0 GiB` on a 24 GiB Mac.
- **Why `WARNING` IS real (and zero swap ≠ harmless):** While mapping `15.33 GiB` on 24 GiB unified memory, macOS is operating with ~`1.7–2.0 GiB` free headroom. In the after-fix verification run (when background apps had pushed system `avail` down to `15.33 GiB`), macOS pushed **`305.19 MiB` of background pages to swap once during `warmup`**, then added **`0.00 MiB` across all 5 measured runs**.
- **Real duplicate retention found & fixed:** `48.80 MiB` of CPU-side F32 norm/bias/router vectors were kept alive after uploading to Metal buffers (plus 12 M2.5 PSO pointers omitted from `MetalTensorOps::shutdown()`). Releasing them reduced `phys_footprint` from **`403.37 → 361.25 MiB` (`-42.12 MiB`)** with **zero throughput regression** (`95.62 tok/s` median vs `95.55 tok/s` before) and **exact `1325/1325` greedy parity**.

---

## Phase 1 — Baseline & Allocation Inventory

All allocations during `HydroXLMetalEngineAdapter::initialize()`, prefill, decode, and shutdown (`Qwen3-30B-A3B-IQ4_XS.gguf`, `n_ctx=2048`):

| Allocation | Size | Storage / Mode | Lifetime | Notes |
|---|---:|---|---|---|
| Quantized GGUF weights (`mmap`) | **`15,695.57 MiB` (`15.33 GiB`)** | `PROT_READ \| MAP_SHARED` + Metal `newBufferWithBytesNoCopy` (`StorageModeShared`) | Model load → `shutdown()` | Single mapping; zero duplicate weight copy. On macOS, `newBufferWithBytesNoCopy` slices large files with `384 MiB` virtual overlap (`maxBufferLength`), which inflates `driver_alloc` slightly without duplicating physical RAM. |
| Uploaded F32 norm/bias/router weights (Metal) | `48.80 MiB` | `newBufferWithBytes` (`StorageModeShared`) | Model load → `shutdown()` | Used on GPU by norms & router. |
| Host F32 norm/bias/router vectors (CPU) | **`48.80 MiB` (duplicate)** | `std::vector<float>` on `HydroXLModel` | Previously retained until unload; **now freed after upload** | Never read on CPU by `forwardTokenGpu` / `forwardBatchGpu`. |
| Metal F16 KV cache (`K` + `V`) | **`192.00 MiB`** | `MTLResourceStorageModePrivate` (M1.2) | Model load → `shutdown()` | `2 × 48 × 8 × 2048 × 128 × 2 B`. Fixed size for `n_ctx=2048`; does not grow per token. |
| Metal prefill/decode scratch (`state*`, `stateBatch*`, `stateMoe*`) | `5.30–9.94 MiB` | Mostly `MTLResourceStorageModePrivate` (`stateLogits`/`stateBestToken`/`stateBatchTokens` Shared) | Model load → `shutdown()` | `batch_cap=64` → `9.94 MiB`; `batch_cap=32` → `5.30 MiB`. |
| `stateLogits` + `stateBestToken` + `stateArgmax*` | `0.59 MiB` + `1 KiB` | Shared / Private | Model load → `shutdown()` | Constant size. |
| CPU `HydroXLScratch` | `< 4 MiB` | `std::vector<float>` | Adapter lifetime | Unused by Metal quant fast path (minor). |
| Per-token command buffers (`cb0`, `cb1`) | Transient | `commandBufferWithUnretainedReferences` inside `@autoreleasepool` | Single token | Reclaimed every token. |

**Unified memory note:** Metal `driver_alloc` (`16,327–16,332 MiB`) and process `RSS` (`14.3–15.5 GiB`) overlap on Apple unified memory and **must not be added together**. The `~632 MiB` difference between `driver_alloc` and `mmap_virt` is `48.8 MiB` F32 + `192 MiB` KV + `5–10 MiB` scratch + `384 MiB` virtual sliding-window overlap from `registerMappedRegion()`.

---

## Phase 2 — Allocation Audit Summary

| Check | Result |
|---|---|
| Model weight duplication | **NONE** (single `MAP_SHARED` mmap wrapped zero-copy by Metal). |
| KV-cache growth over runs | **NONE** (pre-allocated `192.00 MiB` ring buffer, reset on `kv_cache.reset()`). |
| MoE scratch duplication/growth | **NONE** (static allocation bounded by `batch_cap`). |
| Command-buffer / encoder retention | **NONE** (`commandBufferWithUnretainedReferences` inside `@autoreleasepool`). |
| Host-side F32 weight duplication | **FOUND (`48.80 MiB`)** — fixed via `HydroXLModel::releaseUploadedF32Weights()`. |
| `MetalTensorOps::shutdown()` PSO cleanup | **FOUND (12 M2.5 PSO pointers omitted)** — fixed by explicitly nilling them out. |
| Persistent leak across repeated runs | **NONE** (RSS flat within `0.02 GiB` across 5 runs; full reclamation on exit). |

---

## Phase 3 — Controlled Experiments (A–F, Live M5 Pro)

### Persistent HydroXL Session (`./hydroxl-cli chat --backend metal`) vs `llama.cpp` Metal

| Phase | OS `lvl` | `memory_pressure -Q` | HydroXL Status | Wired | Comp | Anon | File | Avail (`%`) | Swap Used | Process RSS |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **A. Clean baseline (no HydroXL)** | `1` (NORMAL) | 78% | NORMAL | 2.81 G | 2.01 G | 2.37 G | 15.83 G | 16.83 G (70.1%) | 2048.31 M | — |
| **B. HydroXL loaded (before infer)** | `1` (NORMAL) | 10% | `CRITICAL` *(heur)* | 18.30 G | 2.37 G | 1.66 G | 0.69 G | 1.67 G (7.0%) | 2048.31 M | 14.28 GiB |
| **D. HydroXL mid-decode (run 1)** | `2` (WARNING) | 10% | `CRITICAL` *(heur)* | 18.30 G | 2.32 G | 1.70 G | 0.70 G | 1.68 G (7.0%) | 2048.31 M | 14.29 GiB |
| **E. HydroXL after run 1** | `2` | 11% | `CRITICAL` *(heur)* | 17.98 G | 2.31 G | 1.98 G | 0.70 G | 1.89 G (7.9%) | 2048.31 M | 14.29 GiB |
| **E. HydroXL after run 2** | `2` | 11% | `CRITICAL` *(heur)* | 18.21 G | 2.27 G | 1.84 G | 0.69 G | 1.68 G (7.0%) | 2048.31 M | 14.30 GiB |
| **E. HydroXL after run 3** | `2` | 10% | `CRITICAL` *(heur)* | 18.21 G | 2.33 G | 1.80 G | 0.67 G | 1.67 G (6.9%) | 2048.31 M | 14.30 GiB |
| **E. HydroXL after run 4** | `2` | 11% | `CRITICAL` *(heur)* | 18.11 G | 2.24 G | 1.98 G | 0.68 G | 1.71 G (7.1%) | 2048.31 M | 14.30 GiB |
| **E. HydroXL after run 5** | `2` | 10% | `CRITICAL` *(heur)* | 18.32 G | 2.31 G | 1.67 G | 0.72 G | 1.70 G (7.1%) | 2048.31 M | 14.28 GiB |
| **F. After HydroXL exit (+1.5 s)** | **`1`** | **78%** | **NORMAL** | **2.58 G** | 2.21 G | 1.90 G | **16.05 G** | **17.37 G (72.4%)** | 2048.31 M | — |
| **Ref: `llama.cpp` Metal (89.76 tok/s)** | `2` | 8–9% | `CRITICAL` *(heur)* | **18.56 G** | 2.46 G | 1.26 G | 0.74 G | 1.72 G (7.2%) | 2048.31 M | 15.57 GiB |
| **F. After `llama.cpp` exit (+1.5 s)** | **`1`** | **79%** | **NORMAL** | **2.38 G** | 2.38 G | 1.54 G | **16.09 G** | **17.75 G (74.0%)** | 2048.31 M | — |

### Single-Shot Prefill vs Decode (`adaptive-gpu infer --backend hydroxl_metal`)
- **C. Prefill-only (`max_tokens=1`):** `driver_alloc=16331.92 MiB`, `phys=399.93 MiB`, `avail=2.01 GiB`, `os_lvl=1/2`, `swap_delta=0.00 MiB` → post-exit `avail=17.30 GiB (72.1%)`, `os_lvl=1`.
- **D. Decode (`max_tokens=256`):** `driver_alloc=16331.92 MiB`, `phys=403.37 MiB`, `avail=1.64 GiB`, `os_lvl=1`, `swap_delta=0.00 MiB` → post-exit `avail=17.41 GiB (72.5%)`, `os_lvl=1`.

---

## Phase 4 — Root-Cause Classification

| Finding | Classification | Evidence |
|---|---|---|
| `15.33 GiB` model weights wired by Metal (`18.30 GiB` total wired) leaving `~1.7 GiB` free on 24 GiB host | **Necessary model residency** | Identical to `llama.cpp` Metal (`18.56 GiB` wired, `1.72 GiB` avail); drops back to `2.58 GiB` wired immediately on exit. |
| `CRITICAL` reported while macOS `kern.memorystatus_vm_pressure_level` returned `1` (`NORMAL`) or `2` (`WARNING`) | **macOS memory-accounting / telemetry-heuristic behavior** | `MemoryTelemetry.cpp` elevated OS `NORMAL`/`WARNING` via `avail_ratio < 0.08`. |
| `WARNING` (`os_lvl=2`) + occasional background swap during cold start | **Necessary model residency + background system processes** | Background desktop/IDE/browser processes use `~2.0–2.4 GiB` anon + `~2.0–2.7 GiB` compressed before HydroXL even starts. |
| `48.80 MiB` CPU-side F32 norm/bias/router vectors kept after GPU upload | **Excessive buffer retention** | Never read on CPU in `use_quant_gpu_` mode. |
| 12 M2.5 PSO pointers omitted from `MetalTensorOps::shutdown()` | **Excessive buffer retention (teardown hygiene)** | Fixed by explicitly setting to `nil`. |
| RSS / footprint growth across repeated runs | **Confirmed memory leak: NONE** | Flat `14.28 → 14.30 → 14.28 GiB` across 5 runs. |

---

## Phase 5 — Safe Targeted Fixes & Verification

### Changes Made (Zero Kernel Changes)
1. **`src/hardware/MemoryTelemetry.{h,cpp}` & `apps/hydroxl-cli/src/monitor.cpp`:**
   - Added `os_pressure` and `pressure_from_heuristic` to `SystemMemorySnapshot`.
   - On macOS, `kern.memorystatus_vm_pressure_level` is now authoritative; the `< 8% / < 16%` heuristic runs **only** when `!s.os_pressure_queried`.
   - `./hydroxl memory` now displays `System Wired`, `System Compressed`, and `(os)` / `(heuristic)` pressure source.
2. **`src/hydroxl/HydroXLModel.{h,cpp}` & `src/orchestration/HydroXLEngineAdapter.cpp`:**
   - Added `HydroXLModel::releaseUploadedF32Weights()` and called it after `prepareTransformerState()` succeeds in `use_quant_gpu_` mode.
3. **`src/hydroxl/MetalTensorOps.mm`:**
   - Explicitly nil'd all 12 M2.5 PSO pointers inside `MetalTensorOps::shutdown()`.

### Before vs After Measurements (Initial Post-Fix Check `20261231_003220`)

| Metric | Before (`06af2ac`) | After Fix (`470c692`) | Delta |
|---|---:|---:|---:|
| Process `phys_footprint` (256-tok run) | `403.37 MiB` | **`361.25 MiB`** | **`-42.12 MiB` (-10.4%)** |
| `driver_alloc` (256-tok run) | `16,331.92 MiB` | **`16,327.28 MiB`** | `-4.64 MiB` |
| `Engine mem` (256-tok run) | `15,946.32 MiB` | **`15,941.68 MiB`** | `-4.64 MiB` |
| Reported pressure (when OS `lvl=1/2`) | `CRITICAL` *(false heuristic)* | **`NORMAL (os)` / `WARNING`** | Matches macOS kernel |
| `./hydroxl bench` (5 warm runs, 256 tok) | `94.59–95.55 tok/s` median | **`95.62 tok/s` median** (`95.39 ± 0.56`, `94.40–95.73`) | **No regression (+0.07 to +1.03 tok/s)** |
| Swap Δ across measured runs 1–5 | `0.00 MiB` | **`0.00 MiB`** *(305.19 MiB pushed once during cold warmup under background load)* | Flat during decode |
| 256-tok greedy parity | `1325 / 1325` chars | **`1325 / 1325` chars (EXACT)** | Unchanged |
| CTest (`HETEROACCEL_ENABLE_METAL=ON`) | `147/147` | **`147/147` (72.74 s)** | **100% PASS** |
| CTest (`HETEROACCEL_ENABLE_METAL=OFF`) | `147/147` | **`147/147` (69.37 s)** | **100% PASS** |

---

## Observed Pre-Fix Metal OOM Incident (`06af2ac`, Transparency Record)

During a pre-fix M2.5 benchmark session (partial log preserved at `.hydroxl/logs/bench_hydroxl_metal_20261231_002451.log`, interrupted after measured run 2), macOS / Metal reported:

```text
Metal command buffer error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
```

Reported host state around the incident on 24 GiB unified memory:
- Approximately `10%` system-wide free memory
- `1,199,117` wired pages (`~18.30 GiB` at 16 KiB/page)
- `152,290` compressed pages (`~2.32 GiB` at 16 KiB/page)
- `WARNING` and `CRITICAL` memory pressure labels reported during the run

### What Is Confirmed vs. What Remains Unverified

- **Confirmed:**
  - HydroXL does not leak memory across repeated runs (flat `14.28 → 14.30 → 14.28 GiB` RSS; immediate return to `~17.3–17.8 GiB` available on exit).
  - Both HydroXL Metal (`18.30 GiB` wired) and `llama.cpp` Metal (`18.56 GiB` wired) leave only `~1.7–2.0 GiB` free on a 24 GiB Mac when running `Qwen3-30B-A3B-IQ4_XS.gguf` alongside normal desktop apps.
  - Pre-fix `MemoryTelemetry.cpp` elevated OS `NORMAL`/`WARNING` pressure to `CRITICAL` via its `< 8%` heuristic (fixed in `470c692`).
  - `48.80 MiB` of duplicate CPU-side F32 vectors were retained unnecessarily in zero-copy Metal mode (fixed in `470c692`).
  - **Zero swap growth in a single run does NOT prove memory headroom is safe.**
- **Unverified / Open Investigation Areas:**
  - Whether intermittent `kIOGPUCommandBufferCallbackErrorOutOfMemory` can still recur under sustained multi-app contention (browsers, IDEs, screen sharing, or heavier Metal workloads) on 24 GiB unified memory.
  - Exact XNU/IOGPU wired-page reclaim thresholds when macOS hits `10%` system-wide free memory with concurrent Metal allocations.
  - Effect of `MTLResidencySet` pinning vs dynamic unpinned residency under tight background RAM conditions.

### Reproduction & Safe Troubleshooting

1. **Inspect before launching:** `./hydroxl memory` (check `System Available`, `System Wired`, `System Compressed`, and `Memory Pressure (<source>)`).
2. **Reduce contention:** Close memory-heavy browser tabs or background apps before loading a `15.33 GiB` model on a 24 GiB machine.
3. **Lower context footprint:** Use `--n-ctx 1024` or smaller if running concurrently with other GPU apps (reduces KV cache proportionally from `192 MiB` at `n_ctx=2048`).
4. **Reproduce safely:** Run `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256` while monitoring `vm_stat` and `sysctl kern.memorystatus_vm_pressure_level` in a separate terminal; stop immediately if `kIOGPUCommandBufferCallbackErrorOutOfMemory` appears rather than looping retries.

---

## Final Post-Memory-Fix Verification (`470c692`, `20261231_003638`)

After applying the `470c692` memory-pressure fixes, the authoritative 5-run verification session completed cleanly with zero Metal OOM errors:

- **Command:** `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256`
- **Hardware / Model:** Apple M5 Pro (24 GiB unified memory), `Qwen3-30B-A3B-IQ4_XS.gguf`, `n_ctx=2048`, `256` tokens, greedy (`temp=0`), `backend=hydroxl_metal`, `gpu_used=true`
- **JSON Artifact:** [`docs/benchmarks/hydroxl_bench_20261231_003638.json`](../benchmarks/hydroxl_bench_20261231_003638.json)
- **Raw Log:** [`.hydroxl/logs/bench_hydroxl_metal_20261231_003638.log`](../../.hydroxl/logs/bench_hydroxl_metal_20261231_003638.log)

| Run | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Pressure | Swap Δ |
|---|---:|---:|---:|---|---:|
| Warmup | 95.76 | 105.30 | 94.97 | NORMAL | 0.00 MiB |
| 1 | 95.64 | 112.14 | 89.18 | NORMAL | 0.00 MiB |
| 2 | 95.89 | 112.41 | 88.96 | NORMAL | 0.00 MiB |
| 3 | 95.87 | 112.87 | 88.60 | NORMAL | 0.00 MiB |
| 4 | 95.89 | 112.04 | 89.25 | NORMAL | 0.00 MiB |
| 5 | 95.86 | 112.09 | 89.21 | NORMAL | 0.00 MiB |

- **Summary:** decode median **`95.87 tok/s`** (`95.83 ± 0.11`, min `95.64`, max `95.89`), prefill median `112.14 tok/s`, TTFT median `89.18 ms`, peak RSS **`15.33 GiB`**, macOS memory pressure **`NORMAL` throughout**, swap delta **`0.00 MiB`**, **no Metal OOM error**.
- **Important accounting distinction:** Process RSS (`15.33 GiB`), physical footprint (`~361 MiB` anonymous), Metal driver allocation (`~16,327 MiB`, including `384 MiB` virtual sliding-window overlap), and total system memory (`24 GiB` shared by macOS, Metal, and user apps) measure different things and **must not be added together**. A `15.33 GiB` process RSS does **not** mean the remaining `~8.67 GiB` of the 24 GiB system is idle.

---

## M3 Readiness Verdict

**SAFE to proceed to M3 — with mandatory 24 GiB memory-budget guardrails and continued monitoring of transient Metal OOM risk.**

- There is **no HydroXL memory leak**, no model weight duplication, and HydroXL uses slightly *less* wired memory than `llama.cpp` Metal (`18.30` vs `18.56 GiB`).
- Because `Qwen3-30B-A3B` (`15.33 GiB`) leaves limited free RAM on a 24 GiB M5 Pro alongside desktop apps (and a pre-fix session encountered `kIOGPUCommandBufferCallbackErrorOutOfMemory`), **M3 must NOT allocate a large separate resident expert cache on top of a fully mapped 15.33 GiB model**. M3's SpareCore-inspired packed expert cache should target models exceeding RAM (streaming/SSD tiering) or reuse existing mapped memory with strict `MemoryTelemetry` headroom checks.
