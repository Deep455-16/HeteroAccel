# HydroXL M2.5 — Consistent 90+ tok/s Throughput Report

**Date:** 2026-12-31  
**Device:** Apple MacBook Pro M5 Pro (`24 GiB` unified memory, 15 CPU cores, Apple Metal)  
**Backend:** `hydroxl_metal`  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`qwen3moe`, `IQ4_XS`, `15.33 GiB` / `16.46 GB`)  
**Baseline Commit:** `0326537` (universal conversational intelligence stack preserved intact)

---

## 1. Root-Cause Profiling Report

Before modifying any code, we ran controlled pure-greedy benchmarks (`256` vs `1024` tokens, `NORMAL` memory pressure, `0.00 MiB` swap delta) and windowed interactive chat profiling (`temp=0.6` vs `temp=0.0` over `1000` tokens):

1. **Long-context attention bandwidth bottleneck (`+6.98 µs / KV token` = `+7.15 ms/tok` at `seq_len = 1024`):**
   - Pure greedy `./hydroxl bench` dropped from **`95.53 tok/s` (`10.47 ms/tok`) at 256 tokens** (`avg seq_len = 138`) to **`76.05 tok/s` (`13.15 ms/tok`) at 1024 tokens** (`avg seq_len = 522`). Extrapolated intercept at `seq_len = 0` is `9.51 ms/tok` (`105.2 tok/s`).
   - `hydroxl_gqa_attention_f16kv_online` launched only `32` threadgroups (`1` per Q head, `4` SGs each), causing the `8` Q heads sharing each KV head (`n_heads=32, n_kv_heads=4`) to redundantly read the entire F16 KV cache **8×** (`786 MB/tok` vs `98.3 MB/tok` unique at `seq_len = 1024`), while stalling on serial `load K → simd_sum → exp → exp → load V` every timestep.
   - Windowed profiling of `temp=0.6` interactive `1000`-token generation confirmed progressive decay from **`~530 chars/s` (chars 400–800)** down to **`~320 chars/s` (chars 3600–4400)**, averaging **`70.99 tok/s` (`14.09 ms/tok`)**.
2. **Sampled chat logits copy & CPU sampling overhead (`~0.55–0.85 ms/tok`):**
   - Default interactive chat (`temperature=0.6, top_k=20, top_p=0.9, repeat_penalty=1.05`) bypassed `use_gpu_greedy`. Every decode token copied `607.7 KB` (`151,936 × 4`) from `stateLogits` to CPU, copied it again into `HydroXLSampler::scores_`, allocated a fresh `std::unordered_set<TokenID>` for `repeat_penalty`, and scanned all `151,936` logits on CPU.
3. **Short EOS-terminated response throughput under-reporting (`-11.1%` at 9 tokens):**
   - `HydroXLEngineAdapter.cpp` divided by `(output_tokens - 1)` even when generation ended on EOS (`<|im_end|>`), which actually executed `output_tokens` decode `fwd_tok` passes (e.g., `9` decode passes for a `9`-token reply, reporting `95 tok/s` as `~84.4 tok/s`).

---

## 2. Source Files & Functions Modified

| File | Key Changes |
|---|---|
| [`src/hydroxl/MetalTensorOps.h`](../../src/hydroxl/MetalTensorOps.h) | Added portable plain-C++ `GpuSampleFilter` struct (zero Apple headers) and optional `GpuSampleFilter* sample_filter = nullptr` parameter to `forwardTokenGpu` and `forwardBatchGpu`. |
| [`src/hydroxl/MetalTensorOps.mm`](../../src/hydroxl/MetalTensorOps.mm) | Added `AttnF16FlashPC`, `RepeatPenaltyPC`, `FilterLogitsPC`; MSL kernels `hydroxl_gqa_attention_f16kv_flash_s1`, `hydroxl_gqa_attention_f16kv_flash_s2`, `hydroxl_apply_repeat_penalty_f32`, `hydroxl_argmax_val_stage2`, `hydroxl_filter_logits_f32`; private scratch buffers (`stateFlash{M,L,O}`), shared filter buffers (`stateBestVal`, `stateCand{Count,Vals,Idxs}`, `stateRecentTokens`); env toggles `HETEROACCEL_METAL_FLASH_GQA` and `HETEROACCEL_METAL_GPU_SAMPLE_FILTER` (default ON); dispatch in `forwardTokenGpu()` and `forwardBatchGpu()`. |
| [`src/hydroxl/MetalTensorOpsStub.cpp`](../../src/hydroxl/MetalTensorOpsStub.cpp) | Matched optional `GpuSampleFilter*` parameter on non-Metal stub definitions for portable `HETEROACCEL_ENABLE_METAL=OFF` builds. |
| [`src/hydroxl/HydroXLSampler.h`](../../src/hydroxl/HydroXLSampler.h) / [`.cpp`](../../src/hydroxl/HydroXLSampler.cpp) | Eliminated per-token `std::unordered_set<TokenID>` allocation (replaced with reusable sorted `seen_tokens_` vector); added `HydroXLSampler::sampleCandidates()` for zero-vocab-scan sampling on pre-filtered GPU candidates. |
| [`src/orchestration/HydroXLEngineAdapter.h`](../../src/orchestration/HydroXLEngineAdapter.h) / [`.cpp`](../../src/orchestration/HydroXLEngineAdapter.cpp) | Wired `GpuSampleFilter` into `HydroXLMetalEngineAdapter::run_stream()` and `runHydroXLStreamLoopEx()` with lossless CPU fallback; fixed exact `decode_steps` throughput denominator across CPU, Vulkan, and Metal adapters. |
| [`tests/metal/test_m1_m2_metal_kernels.cpp`](../../tests/metal/test_m1_m2_metal_kernels.cpp) | Added multi-step `pos = 0..70` FlashDecoding GQA parity (`n_splits=1` and `n_splits>1`), bit-identical `GpuSampleFilter` (`temp=0.6`) parity, and penalized greedy (`temp=0.0, repeat_penalty=1.05`) parity tests. |
| [`tests/generation/test_conversational_intelligence.cpp`](../../tests/generation/test_conversational_intelligence.cpp) | Added `HydroXLSampler::sampleCandidates()` bit-identical parity tests across 5 seeds × 3 temperatures. |

---

## 3. Explanation of Each Optimization

1. **GQA-Grouped Split-KV FlashDecoding (`hydroxl_gqa_attention_f16kv_flash_s1`/`s2`):**
   - Groups all `gqa_ratio = n_heads / n_kv_heads` Q heads (`8` on Qwen3-30B-A3B) into one threadgroup per `(kv_h, split_idx)`.
   - Cooperatively loads a tile of `gqa_ratio` K and V rows **once** into `4 KB` threadgroup SRAM (`half4 k_tile[8][32]`, `half4 v_tile[8][32]`), eliminating the **8× redundant KV cache reads**.
   - Replaces per-timestep online softmax rescales with block-wise online softmax using `fast::exp2((x) * log2(e))` (1 rescale per 8 timesteps, guarded against `-INFINITY - (-INFINITY) = NaN`).
   - Splits KV sequence across up to `32` splits (`128` TGs × `8` SGs = `1024` SGs for `seq_len = 1024`), skipping Stage 2 completely when `active_len <= 32`.
   - Total scratch memory overhead: ~`520 KB` (`stateFlashM` 4 KB, `stateFlashL` 4 KB, `stateFlashO` 512 KB).
   - Preserves fallback to `hydroxl_gqa_attention_f16kv_online` / `hydroxl_gqa_attention_f16kv` for `hd > 128` or `gqa_ratio == 1`.

2. **GPU Repeat-Penalty + Exact Logit Candidate Pre-Filter (`GpuSampleFilter`):**
   - Runs `hydroxl_apply_repeat_penalty_f32` in-place on `stateLogits` for the deduplicated last-64 token window (`256 B` buffer).
   - For penalized greedy (`temperature <= 0, repeat_penalty > 1.0`): stays completely on GPU (reads back 4-byte token ID instead of `607.7 KB`).
   - For sampled chat (`temperature > 0, top_k <= 256`): finds global `max_val` via parallel 2-stage argmax, then scans `stateLogits` in parallel to collect only entries with `v >= max_val - max(18 * temperature, 12)` into a `1024`-entry buffer. Copies only a few hundred bytes to CPU for `HydroXLSampler::sampleCandidates()`.
   - **100% lossless fallback:** if `cand_count < top_k || cand_count > 1024`, transparently copies `stateLogits` to CPU and passes empty `recent_tokens` so repeat penalty is never applied twice.

3. **Exact `decode_steps` Throughput Accounting & Zero-Alloc Sampler:**
   - Counts actual `fwd_tok` decode steps executed in CPU, Vulkan, and Metal stream loops. Matches `output_tokens - 1` identically on `max_tokens`-terminated benchmarks while fixing `-11.1%` under-reporting on EOS-terminated short chat replies.
   - Replaces per-token `std::unordered_set<TokenID>` allocation in `HydroXLSampler::sample()` with a reusable sorted `seen_tokens_` vector.

---

## 4. Before-and-After Benchmark Results

### A. Latest Verified Idle (`NORMAL` Pressure) 5-Run Baselines (`./hydroxl bench --backend metal`, commit `bf6c48a`)

| Benchmark | Command | Decode Median | Decode Mean ± Std | Min / Max | Prefill Median | TTFT Median | Peak RSS | Pressure | Swap Δ | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **256-token** | `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256` | **`100.97 tok/s`** (`100.9750`) | `100.94 ± 0.07` | `100.86 / 100.99` | `112.38 tok/s` | `88.99 ms` | `15.20 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_120932.json`](../benchmarks/hydroxl_bench_20261231_120932.json) |
| **1024-token** | `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 1024` | **`95.37 tok/s`** (`95.3723`) | `95.22 ± 0.28` | `94.78 / 95.44` | `112.07 tok/s` | `89.23 ms` | `15.07 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_121026.json`](../benchmarks/hydroxl_bench_20261231_121026.json) |

*Individual measured runs (`hydroxl_bench_20261231_120932.json` — 256 tokens, `NORMAL` pressure, `0 MiB` swap Δ):*

| Phase / Run | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Pressure | Swap Δ |
|---|---:|---:|---:|---|---:|
| Warmup *(excluded)* | `100.67` | `100.89` | `99.12` | `NORMAL` | `0 MiB` |
| Run 1 | `100.98` (`100.975`) | `112.06` | `89.24` | `NORMAL` | `0 MiB` |
| Run 2 | `100.98` (`100.981`) | `115.24` | `86.78` | `NORMAL` | `0 MiB` |
| Run 3 | `100.99` (`100.994`) | `111.94` | `89.34` | `NORMAL` | `0 MiB` |
| Run 4 | `100.86` (`100.855`) | `112.42` | `88.95` | `NORMAL` | `0 MiB` |
| Run 5 | `100.87` (`100.872`) | `112.38` | `88.99` | `NORMAL` | `0 MiB` |

*Individual measured runs (`hydroxl_bench_20261231_121026.json` — 1024 tokens, `NORMAL` pressure, `0 MiB` swap Δ):*

| Phase / Run | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Pressure | Swap Δ |
|---|---:|---:|---:|---|---:|
| Warmup *(excluded)* | `95.24` | `96.00` | `104.17` | `NORMAL` | `0 MiB` |
| Run 1 | `95.44` (`95.439`) | `111.49` | `89.70` | `NORMAL` | `0 MiB` |
| Run 2 | `95.37` (`95.372`) | `112.00` | `89.29` | `NORMAL` | `0 MiB` |
| Run 3 | `95.40` (`95.403`) | `112.07` | `89.23` | `NORMAL` | `0 MiB` |
| Run 4 | `94.78` (`94.780`) | `114.21` | `87.56` | `NORMAL` | `0 MiB` |
| Run 5 | `95.10` (`95.101`) | `112.29` | `89.06` | `NORMAL` | `0 MiB` |

*Improvement vs pre-change baselines:* `+5.44 tok/s` (`+5.69%`) over pre-change 256-tok (`95.53 tok/s`, and `+5.10 tok/s` / `+5.32%` over prior M2.5 best `95.87 tok/s`), and **`+19.32 tok/s` (`+25.40%`)** over pre-change 1024-tok (`76.05 tok/s`).

### B. Earlier Post-Change Benchmarks (`WARNING` Pressure, Background Browser Active — Preserved History)

| Benchmark | Before | Earlier Post-Change (`WARNING`) | Improvement | Artifact |
|---|---:|---:|---:|---|
| 256-tok 5-run median | `95.53 tok/s` (`95.87` prior M2.5 best) | `99.77 tok/s` (`mean=99.77 ± 0.51`, min `98.95`, max `100.23`) | +4.24 tok/s (+4.4%) | [`hydroxl_bench_20261231_115829.json`](../benchmarks/hydroxl_bench_20261231_115829.json) |
| 256-tok prefill / TTFT | `112.92 tok/s` / `88.56 ms` | `113.24 tok/s` / `88.31 ms` | Preserved | [`hydroxl_bench_20261231_115829.json`](../benchmarks/hydroxl_bench_20261231_115829.json) |
| 1024-tok greedy | `76.05 tok/s` (`13.15 ms/tok`) | `94.52 tok/s` (`10.58 ms/tok`) | +18.47 tok/s (+24.3%) | [`hydroxl_bench_20261231_115851.json`](../benchmarks/hydroxl_bench_20261231_115851.json) |

*Memory telemetry (historical `WARNING`-pressure runs):* Active background browser processes caused `pressure=WARNING` on the 24 GiB host (256-tok peak RSS `12.96 GiB`, `swap_d=+9.19 MiB` / `-6.81 MiB` across runs; 1024-tok peak RSS `160.08 MiB`, `swap_d=+161.19 MiB`). Those figures were subsequently surpassed on an idle host (`NORMAL` pressure, `0 MiB` swap Δ) in Section 4A above.

### C. Latest Observed Interactive Conversational Validation (`./hydroxl chat`)

Observed during live interactive chat covering greetings, GPU explanation, ~1000-word GPU explanation, HydroXL inference engine explanation, 500-word follow-up, assistant identity/capability questions, and long-form responses:
- Short responses: approximately `95–98 tok/s`
- Long responses: approximately `91–97 tok/s`
- 1000-word GPU response: `91.39 tok/s`
- 1000-word identity response: `91.15 tok/s`

*Note: These are single-session interactive measurements, not five-run statistical benchmark medians.*

### D. Interactive `temp=0.6` 1000-Token Windowed Profile (`"Explain GPU architecture and parallel computing in detail, around 1000 words."`)

- **Overall:** Before **`70.99 tok/s` (`14.09 ms/tok`)** → After **`92.96 tok/s` (`10.76 ms/tok`)** (**+21.97 tok/s / +30.9%**)

| Char Window | Before (`chars/s` / `~tok/s`) | After (`chars/s` / `~tok/s`) | Gain |
|---|---:|---:|---:|
| `400..800` | `530.6` (~132.7) | **`587.2`** (~146.8) | +10.7% |
| `1200..1600` | `421.9` (~105.5) | **`501.4`** (~125.3) | +18.8% |
| `2000..2400` | `348.7` (~87.2) | **`437.3`** (~109.3) | +25.4% |
| `2800..3200` | `338.2` (~84.6) | **`473.3`** (~118.3) | +39.9% |
| `3600..4000` | `322.1` (~80.5) | **`532.3`** (~133.1) | +65.3% |
| `4400..4800` | `326.7` (~81.7) | **`500.2`** (~125.1) | +53.1% |
| `4800..5200` | `339.5` (~84.9) | **`526.1`** (~131.5) | +55.0% |

### E. All 7 User Interactive Prompts (`./hydroxl chat --backend metal`)

| # | Prompt | Before TG | After TG | Tokens | Improvement | Prefill / TTFT |
|---|---|---:|---:|---:|---:|---|
| 1 | `hi` | `84.30 tok/s` | **`99.21 tok/s`** | `9` | **+17.7%** | `205.46 tok/s` / `598.78 ms` |
| 2 | `what is GPU?` | `90.46 tok/s` | **`98.89 tok/s`** | `79` | **+9.3%** | **`868.68 tok/s` / `168.18 ms`** |
| 3 | `CPU vs GPU` | `83.04 tok/s` | **`96.58 tok/s`** | `174` | **+16.3%** | `483.83 tok/s` / `492.00 ms` |
| 4 | `GPU, give more theory` | `68.14 tok/s` | **`91.32 tok/s`** | `586` | **+34.0%** | `457.05 tok/s` / `934.36 ms` |
| 5 | `who are you?` | `84.59 tok/s` | **`98.07 tok/s`** | `45` | **+15.9%** | `375.22 tok/s` / `634.41 ms` |
| 6 | `Elaborate in about 500 words` | `76.88 tok/s` | **`94.86 tok/s`** | `322` | **+23.4%** | **`849.03 tok/s` / `356.99 ms`** |
| 7 | `GPU in 1000 words` | `66.30 tok/s` | **`91.57 tok/s`** | `832` | **+38.1%** | `643.09 tok/s` / `485.27 ms` |

**Transcript leak audit (`after_90plus_7prompts.txt`, `12,238` chars):**
- `<think>`: `0`, `</think>`: `0`, `[THINK]`: `0`, `[/THINK]`: `0`, `\nUser:`: `0`, `<|im_end|>`: `0`, `<|im_start|>`: `0`.

---

## 5. Regression Test Results

- **Live M5 Pro Metal GPU / parity / sampler suite (`6/6 passed in 5.34 s`):**
  - `M1 vs Serial max|d| = 0`
  - `M2 vs Serial max|d| = 4.66108e-05`
  - `M2.5 vs Serial max|d| = 4.66108e-05`
  - `FlashGQA (pos=15, n_splits=1) max|d| = 3.19481e-05`
  - `FlashGQA (pos=70, n_splits>1) max|d| = 8.53837e-06`
  - `test_m1_m2_metal_kernels`: **282 passed, 0 failed** (including bit-identical `GpuSampleFilter` `temp=0.6` and penalized greedy `temp=0.0, repeat_penalty=1.05`).
  - `test_conversational_intelligence`: **117 passed, 0 failed** (including `sampleCandidates()` bit-identical parity across 15 seed/temp combinations).
  - `test_p17_sampler`, `test_p38_metal_audit_perf_and_sdk`, `test_p39_1_inference_correctness`, `test_hydroxl_cli`: all passed.
- **Full CTest (`HETEROACCEL_ENABLE_METAL=ON`, `build/`):** **148/148 passed (100%) in 88.58 s**.
- **Full CTest (`HETEROACCEL_ENABLE_METAL=OFF`, `build-metal-off/`, removed after run):** **148/148 passed (100%) in 99.34 s** (updated `MetalTensorOpsStub.cpp` to match `GpuSampleFilter*`).

---

## 6. Remaining Limitations

1. **Multi-turn context above 1500–2048 tokens:** Even with 8× KV bandwidth reduction, KV cache reads still grow linearly with `seq_len` (just 8× slower), so at `seq_len = 2048–4096+` decode throughput will gradually drift below `90 tok/s` without further attention tiling or quantized KV cache (`Q8_0`/`Q4_0` KV).
2. **`head_dim > 128` or `gqa_ratio == 1`:** Falls back cleanly to `hydroxl_gqa_attention_f16kv_online` / `hydroxl_gqa_attention_f16kv`.
3. **Host memory pressure:** The earlier Section 4B runs (`115829` / `115851`) reported `pressure=WARNING` due to active background browser apps on the `24 GiB` unified-memory MacBook Pro; the subsequent idle re-runs in Section 4A (`120932` / `121026`) completed with `NORMAL` pressure and `0 MiB` swap Δ.
4. **Prompt 5 identity phrasing (`"who are you?"`):** Replied cleanly as a helpful AI assistant without mentioning HydroXL unprompted (matches the opt-in runtime note instruction `"Mention this only when asked or directly relevant."`).
