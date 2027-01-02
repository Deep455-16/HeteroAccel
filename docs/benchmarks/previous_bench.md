# Previous benchmark results

How the speed developed, and every result that is no longer the current one. **Current results are in [README.md](README.md).**
Nothing here was deleted or measured again for this page. All speeds are tokens per second.

| Symbol | Meaning |
|---|---|
| 🏁 | start: the first result of this kind |
| 📈 | improved: the program became faster |
| 🔁 | repeated: the same program measured again |
| 🆚 | another engine, for comparison |
| ⚠️ | not comparable with its neighbours, for the reason given |

`pp32` is reading a prompt of 32 tokens, `tg128` is writing 128 tokens ([how we measure](../guides/BENCHMARKING.md)).

## Apple M5 Pro, 24 GB: `hydroxl bench --standard`

Three runs each, January 2027. The last line of every table is the current result.

### Qwen3 30B-A3B IQ4_XS on the GPU

| | When | What changed | pp32 | pp128 | pp512 | pp1024 | tg128 | |
|---|---|---|---:|---:|---:|---:|---:|---|
| 🏁 | 1 Jan, 13:17 | one small batch after the other | 171 | 214 | 210 | 200 | 101 | [record](hydroxl_standard_20270101_131721.json) |
| 📈 | 1 Jan, 13:49 | prompts on the GPU's matrix units | 494 | 1,193 | 2,122 | 2,305 | 101 | [record](hydroxl_standard_20270101_134932.json) |
| 📈 | 1 Jan, 14:08 | small improvements after it | 514 | 1,187 | 2,169 | 2,372 | 101 | [record](hydroxl_standard_20270101_140852.json) |
| 📈 | 1 Jan, 16:43 | one attention pass per layer, next token queued early | 531 | 1,266 | 2,231 | 2,521 | 118 | [record](hydroxl_standard_20270101_164346.json) |
| 🔁 | 2 Jan, 11:57 | the same, after the work on the CPU | 525 | 1,278 | 2,211 | 2,506 | 117 | [record](hydroxl_standard_20270102_115702.json) |

### Qwen3 30B-A3B IQ4_XS on the CPU

| | When | What changed | pp32 | pp128 | pp512 | pp1024 | tg128 | |
|---|---|---|---:|---:|---:|---:|---:|---|
| 🏁 | 2 Jan, 11:53 | matrix instructions, 512 tokens per pass | 223 | 396 | 412 | 385 | 76.6 | [record](hydroxl_standard_20270102_115331.json) |
| 🔁 | 2 Jan, 11:55 | second session | 248 | 374 | 403 | 382 | 77.2 | [record](hydroxl_standard_20270102_115526.json) |

The two sessions differ by up to 11% for 32 tokens. Older pages showed their mean (236, 385, 407, 384 and 76.9).

### Qwen3-Coder-Next 80B Q4_1 on the GPU

| | When | What changed | pp32 | pp128 | pp512 | pp1024 | tg128 | |
|---|---|---|---:|---:|---:|---:|---:|---|
| 🏁 | 1 Jan, 13:59 | experts in a cache on the GPU | 83.4 | 99.3 | 104 | 104 | 48.0 | [record](hydroxl_standard_20270101_135958.json) |
| 🔁 | 1 Jan, 14:09 | second session | 78.9 | 94.1 | 92.2 | 98.5 | 52.3 | [record](hydroxl_standard_20270101_140906.json) |
| 🔁 | 1 Jan, 16:29 | before prompts used the matrix units | 76.2 | 94.0 | 98.4 | 98.7 | 52.1 | [record](hydroxl_standard_20270101_162916.json) |
| 📈 | 1 Jan, 16:33 | prompts on the matrix units, up to 1,024 tokens per pass | 82.2 | 198 | 398 | 600 | 52.3 | [record](hydroxl_standard_20270101_163336.json) |
| 🔁 | 2 Jan, 12:11 | the same, after the work on the CPU | 84.2 | 197 | 398 | 595 | 52.0 | [record](hydroxl_standard_20270102_121153.json) |

### Qwen3-Coder-Next 80B Q4_1 on the CPU

| | When | What changed | pp32 | pp128 | pp512 | pp1024 | tg128 | |
|---|---|---|---:|---:|---:|---:|---:|---|
| 🏁 | 1 Jan, 14:01 | before the matrix instructions | 60.1 | 62.1 | 59.1 | 52.2 | 26.4 | [record](hydroxl_standard_20270101_140116.json) |
| 📈 | 2 Jan, 11:55 | matrix instructions, 512 tokens per pass | 70.2 | 93.5 | 148 | 149 | 32.1 | [record](hydroxl_standard_20270102_115552.json) |

### Normal prompts before and after

With `hydroxl bench`, not `--standard`. GPU before, GPU now.

| Model | Test | Before | Now |
|---|---|---:|---:|
| Qwen3-Coder-Next 80B `Q4_1` | prompt of 1,024 tokens | `98 tok/s` (Metal) | **`600 tok/s`** (random tokens), `357–480 tok/s` (real text) |
| Qwen3-30B-A3B `IQ4_XS` | decode, new prompts, 256 tok ([3 runs](hydroxl_bench_20270101_165109.json)) | `100.4 tok/s` | **`117.1 tok/s`** |
| Qwen3-30B-A3B `IQ4_XS` | decode, new prompts, 1,024 tok ([2 runs](hydroxl_bench_20270101_165122.json)) | `95.0 tok/s` | **`114.3 tok/s`** |
| Qwen3-30B-A3B `IQ4_XS` | prompt of 512 tokens | `210 tok/s` | **`2,231 tok/s`** |

## Apple M5 Pro: the way from 77 to 120 tokens per second

Qwen3 30B-A3B IQ4_XS on the GPU, 256 tokens, always the most likely token (greedy).

| | When | Result | Speed | Program | |
|---|---|---|---:|---|---|
| 🏁 | 30 Dec 2026 | M0, the first baseline | 76.76 | `benchmark_unified.py` | [record](m0_baseline_m5pro.json) |
| 🆚 | 30 Dec 2026 | llama.cpp inside HeteroAccel | 90.65 | `benchmark_unified.py` | [record](m0_baseline_m5pro.json) |
| 🆚 | 30 Dec 2026 | llama.cpp on its own | 91.70 | `benchmark_unified.py` | [record](m0_baseline_m5pro.json) |
| 📈 | 30 Dec 2026 | M1, execution | 77.96 | `benchmark_unified.py` | [record](m1_m5pro.json) |
| 📈 | 30 Dec 2026 | M2, kernels | 80.91 | `benchmark_unified.py` | [record](m2_m5pro.json) |
| 📈 | 31 Dec 2026 | M2.5 | 95.03 | `benchmark_unified.py` | [record](m25_m5pro.json) |
| ⚠️ | 31 Dec 2026 | M2.5, another program | 95.87 | `hydroxl bench` | [record](hydroxl_bench_20261231_003638.json) |
| 📈 | 31 Dec 2026 | grouped attention, filter on the GPU | 100.97 | `hydroxl bench` | [record](hydroxl_bench_20261231_120932.json) |
| 🔁 | 1 Jan 2027 | the same | 100.57 | `hydroxl bench` | [record](hydroxl_bench_20270101_005814.json) |
| 📈 | 1 Jan 2027 | next token queued early | 120.4 | `hydroxl bench` | [record](hydroxl_bench_20270101_165307.json) |
| 🔁 | 2 Jan 2027 | the same | 120.0 | `hydroxl bench` | [record](hydroxl_bench_20270102_121502.json) |

⚠️ `benchmark_unified.py` starts the program anew for every run, `hydroxl bench` loads the model once. Compare only lines of the same program.

<details>
<summary>All figures of these milestones</summary>

| Milestone | Harness | Decode Median | Mean ± Std | Min / Max | % vs M0 | Latency (ms/tok) | Artifact |
|---|---|---:|---:|---:|---:|---:|---|
| **M0 Baseline** | `benchmark_unified.py` | 76.76 tok/s | 76.73 ± 0.10 | 76.57 / 76.83 | — | 13.03 | [`m0_baseline_m5pro.json`](m0_baseline_m5pro.json) |
| **M1 Execution** | `benchmark_unified.py` | 77.96 tok/s | 78.00 ± 0.14 | 77.83 / 78.14 | +1.56% | 12.83 | [`m1_m5pro.json`](m1_m5pro.json) |
| **M2 Kernels** | `benchmark_unified.py` | 80.91 tok/s | 80.78 ± 0.40 | 80.07 / 81.07 | +5.41% | 12.36 | [`m2_m5pro.json`](m2_m5pro.json) |
| **M2.5 previous baseline** (`06af2ac`) | `benchmark_unified.py` | 95.03 tok/s | 94.71 ± 0.78 | 93.49 / 95.39 | +23.80% | 10.52 | [`m25_m5pro.json`](m25_m5pro.json) |
| **M2.5 post-memory-fix** (`470c692`) | `./hydroxl bench` | 95.87 tok/s | 95.83 ± 0.11 | 95.64 / 95.89 | +24.90% | 10.43 | [`hydroxl_bench_20261231_003638.json`](hydroxl_bench_20261231_003638.json) |
| **M2.5 FlashDecoding + GPU filter (256-tok)** (`bf6c48a`) | `./hydroxl bench` | **100.97 tok/s** | **100.94 ± 0.07** | **100.86 / 100.99** | **+31.54%** | **9.90** | [`hydroxl_bench_20261231_120932.json`](hydroxl_bench_20261231_120932.json) |
| **M2.5 FlashDecoding + GPU filter (1024-tok)** (`bf6c48a`) | `./hydroxl bench` | **95.37 tok/s** | **95.22 ± 0.28** | **94.78 / 95.44** | — | **10.49** | [`hydroxl_bench_20261231_121026.json`](hydroxl_bench_20261231_121026.json) |

Other engines and the CPU in the same session as M0:

| Engine / Backend | Decode Median | Mean ± Std | Prefill Median | Peak RSS | Swap Δ | Notes |
|---|---:|---:|---:|---:|---:|---|
| `hydroxl_cpu` (15-core CPU) | 64.80 tok/s | 64.69 ± 1.92 | 44.92 tok/s | 10.43 GiB | 0.0 MB | Native CPU |
| `metal` (orch. `llama.cpp`) | **90.65 tok/s** | 90.44 ± 0.55 | 134.18 tok/s | 15.61 GiB | 0.0 MB | Bundled `llama.cpp` `47c786924` |
| `llama_standalone` (`llama-cli -st`) | **91.70 tok/s** | 91.64 ± 0.30 | 191.10 tok/s | 15.63 GiB | 0.0 MB | Standalone `llama.cpp` Metal |

> **Methodology note:** `scripts/benchmark_unified.py` spawns a fresh OS process per run (cold mmap bind), whereas `./hydroxl bench` keeps one model instance loaded across warm-up + 5 measured runs. Do not conflate cross-harness deltas without noting this difference.

</details>

<details>
<summary>M2.5 in detail, 31 December 2026</summary>

- **Hardware:** MacBook Pro M5 Pro (`arm64`, 15 cores, 24 GiB unified memory, Metal `Apple9`, `recommendedMaxWorkingSetSize=17.76 GiB`)
- **Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB`, `qwen3moe`, 48 layers, 128 experts / 8 active, `1.8478 GB/tok` active weights)
- **Settings:** `backend=hydroxl_metal`, `gpu_used=true`, `n_ctx=2048`, greedy (`temp=0`), 1 warm-up + 5 measured runs

| Config | Command | Decode Median | Mean ± Std | Min / Max | Prefill Median | TTFT Median | Peak RSS | Pressure | Swap Δ | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **256-token** | `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256` | **`100.97 tok/s`** | `100.94 ± 0.07` | `100.86 / 100.99` | `112.38 tok/s` | `88.99 ms` | `15.20 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_120932.json`](hydroxl_bench_20261231_120932.json) |
| **1024-token** | `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 1024` | **`95.37 tok/s`** | `95.22 ± 0.28` | `94.78 / 95.44` | `112.07 tok/s` | `89.23 ms` | `15.07 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_121026.json`](hydroxl_bench_20261231_121026.json) |

### Prior Authoritative Post-Memory-Fix Verification (`470c692` — `20261231_003638`)

| Phase / Run | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Pressure | Swap Δ |
|---|---:|---:|---:|---|---:|
| Warmup | 95.76 | 105.30 | 94.97 | NORMAL | 0.00 MiB |
| **Run 1** | **95.64** | 112.14 | 89.18 | NORMAL | 0.00 MiB |
| **Run 2** | **95.89** | 112.41 | 88.96 | NORMAL | 0.00 MiB |
| **Run 3** | **95.87** | 112.87 | 88.60 | NORMAL | 0.00 MiB |
| **Run 4** | **95.89** | 112.04 | 89.25 | NORMAL | 0.00 MiB |
| **Run 5** | **95.86** | 112.09 | 89.21 | NORMAL | 0.00 MiB |

- **Summary:** decode median **`95.87 tok/s`** (`mean = 95.83 ± 0.11`, `min = 95.64`, `max = 95.89`, `10.43 ms/tok`), prefill median `112.14 tok/s`, TTFT median `89.18 ms`, peak RSS `15.33 GiB`, macOS pressure `NORMAL`, swap delta `0.00 MiB`.

### Re-check at `b1c4b12` (1 January 2027)

| Config | Decode Median | Mean ± Std | Prefill Median | TTFT Median | Pressure | Swap Δ | Artifact |
|---|---:|---:|---:|---:|---|---:|---|
| 256-token, 1 + 5 runs | `100.57 tok/s` | `100.57 ± 0.02` | `113.00 tok/s` | `88.49 ms` | `NORMAL` | `0 MiB` | [`20270101_005814`](hydroxl_bench_20270101_005814.json) |
| 1024-token, one run, no warm-up | `95.16 tok/s` | — | `109.21 tok/s` | `91.57 ms` | `NORMAL` | `0 MiB` | [`20270101_005834`](hydroxl_bench_20270101_005834.json) |

### Measured M5 Pro Metal Memory Bandwidth (`./hydroxl devices --bandwidth`)
- **Read:** median `219.75 GB/s` (min `162.82`, max `295.77`)
- **Copy:** median `274.47 GB/s` (min `271.47`, max `276.33`)
- **Triad:** median **`275.85 GB/s`** (`89.8%` of `307.2 GB/s` theoretical peak)
- Active weight traffic for `Qwen3-30B-A3B-IQ4_XS.gguf`: **`1.8478 GB/tok`** → at `95.87 tok/s`, HydroXL achieves **`177.2 GB/s` effective weight BW (`64.2%` of measured Triad)**.

</details>

<details>
<summary>Results of 1 January 2027 with normal prompts</summary>

| Model | Backend | Test | Overall | Per run | Artifact |
|---|---|---|---:|---:|---|
| Coder-Next 80B | Metal | new prompts, 128 tok, 9 runs | `53.60` / `51.07` | 41.8–62.0 | [`123233`](hydroxl_bench_20270101_123233.json) [`141259`](hydroxl_bench_20270101_141259.json) |
| Coder-Next 80B | Metal | new prompts, 512 tok | `52.57` | 43.9–60.9 | [`123334`](hydroxl_bench_20270101_123334.json) |
| Coder-Next 80B | CPU | new prompts, 128 tok | `32.95` / `32.24` | 28.8–35.7 | [`124112`](hydroxl_bench_20270101_124112.json) [`141329`](hydroxl_bench_20270101_141329.json) |
| 30B-A3B | Metal | repeated prompt, 256 tok | `99.99` / `100.42` | 99.9–100.5 | [`124138`](hydroxl_bench_20270101_124138.json) [`141215`](hydroxl_bench_20270101_141215.json) |
| 30B-A3B | Metal | repeated prompt, 1024 tok | `94.97` | 94.9–95.0 | [`124159`](hydroxl_bench_20270101_124159.json) |
| 30B-A3B | Metal | repeated prompt, 128 tok, after M24, 2 runs | `117.67` | 117.7 | [`145059`](hydroxl_bench_20270101_145059.json) |
| 30B-A3B | CPU | new prompts, 256 tok | `63.06` / `71.17` | 60.3–75.8 | [`125056`](hydroxl_bench_20270101_125056.json) [`141236`](hydroxl_bench_20270101_141236.json) |

</details>

<details>
<summary>Speeds seen in the chat</summary>

Interactive end-to-end testing via `./hydroxl chat` (`temperature=0.6`, streaming, universal chat template + reasoning suppression) exercised:
- Greetings and short conversational responses
- A concise GPU explanation and a ~1000-word GPU explanation
- An explanation of the HydroXL inference engine
- A follow-up request for a 500-word explanation
- Assistant identity and capability questions
- Long-form responses

Observed interactive decode throughput:
- **Short responses:** approximately `95–98 tok/s`
- **Long responses:** approximately `91–97 tok/s`
- **1000-word GPU response:** `91.39 tok/s`
- **1000-word identity response:** `91.15 tok/s`

*Note: These figures are observed single-session interactive measurements, not five-run statistical benchmark medians.*

</details>

## 80B model on the CPU before the expert cache

| Test | Tokens | Runs | Before (`f40fd8e`) | After (`b1c4b12`) | Artifacts |
|---|---:|---|---:|---:|---|
| **Four new prompts** (harmonic mean) | 64 | 1 per prompt, no warm-up; two passes after | `3.40 tok/s` | **`19.32` / `19.57 tok/s`** | Before: [`20270101_005847`](hydroxl_bench_20270101_005847.json) [`20270101_005915`](hydroxl_bench_20270101_005915.json) [`20270101_005936`](hydroxl_bench_20270101_005936.json) [`20270101_010000`](hydroxl_bench_20270101_010000.json)<br>After: [`20270101_010023`](hydroxl_bench_20270101_010023.json) [`20270101_010027`](hydroxl_bench_20270101_010027.json) [`20270101_010031`](hydroxl_bench_20270101_010031.json) [`20270101_010036`](hydroxl_bench_20270101_010036.json) and [`20270101_010041`](hydroxl_bench_20270101_010041.json) [`20270101_010045`](hydroxl_bench_20270101_010045.json) [`20270101_010049`](hydroxl_bench_20270101_010049.json) [`20270101_010054`](hydroxl_bench_20270101_010054.json) |
| Repeated prompt (median) | 32 | 1 warm-up + 3 before, + 5 after | `5.32 tok/s` | `42.01 tok/s` | [`20270101_010058`](hydroxl_bench_20270101_010058.json) → [`20270101_010134`](hydroxl_bench_20270101_010134.json) |
| Repeated prompt, longer answer (median) | 256 | 1 warm-up + 3 | not measured | `25.33 tok/s` | [`20270101_011935`](hydroxl_bench_20270101_011935.json) |

Expect the *new prompts* figure in use. With a repeated prompt the experts it needs are mostly in memory already. All runs: `NORMAL` pressure, `0 MiB` swap, no GPU. Peak RSS was 11.6–15.2 GiB, and 17.5 GiB for the 256-token test.

⚠️ "New prompts" and "repeated prompt" are not comparable: with a repeated prompt most of the model's parts are already in memory.

## Apple M5 Pro: phases 37 and 38

⚠️ 64 tokens only and an old version. Measured on **Apple M5 Pro (`arm64`, 24.00 GiB Unified Memory, macOS 26.5.1)** with `n_ctx = 2048`, `max_tokens = 64`, `temperature = 0.0`, identical 35-token ChatML `--no-think` prompt, 5 sequential warm repetitions (mean ± stddev). Raw per-run telemetry is saved in [`docs/benchmarks/phase38_qwen30b_mac.json`](phase38_qwen30b_mac.json).

| Engine / Revision | Cold Load (ms) | Prompt Eval (tok/s) | TTFT (ms) | Decode Speed (tok/s) | Total Inference (ms) | OS Peak Anon Footprint | OS Swap Delta | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydroxl_metal` *(Phase 37 baseline)* | `119.74` | `9.06` | `3864.48` | `47.99` | `5179` | `392.4 MiB` | `0.0 MiB` | *Unmeasured* |
| **`hydroxl_metal` *(Phase 38 Optimized)*** | `992.89 ± 56.86` | **`124.17 ± 5.94`** *(`13.70x`)* | **`282.42 ± 14.10`** *(`13.68x`)* | **`54.83 ± 0.36`** *(`+14.25%`)* | **`1699.4 ± 23.5`** *(`3.05x`)* | `400.3 MiB` | **`0.0 MiB`** | **`0`** (`44,033` GPU ops) |
| **`metal`** *(Orchestrated `llama.cpp` + `llama_synchronize`)* | `810.42 ± 21.34` | `285.34 ± 14.23` | `134.77 ± 6.38` | `84.45 ± 3.51` | `882.4 ± 34.1` | `334.4 MiB` | `0.0 MiB` | — |
| `llama-completion` *(Standalone `llama.cpp` Metal)* | `782.16 ± 22.80` | `324.10 ± 5.62` | `108.02 ± 1.89` | `82.85 ± 6.27` | `880.9 ± 67.7` | `317.5 MiB` | `0.0 MiB` *(median)* | — |

*Isolated microbenchmark reference (`llama-bench -p 64 -n 64 -r 5 -ngl 999`, not directly 1:1 comparable to end-to-end chat): `pp64 = 545.43 ± 5.73 tok/s`, `tg64 = 88.15 ± 2.25 tok/s`.*

More: [phase 37](phase37_qwen30b_mac.json), [phase 38](phase38_qwen30b_mac.json), [phase 39](phase39_qwen30b_mac.json),
[phase 36 with a made-up small model](p36_apple_m5_pro_synthetic_qwen2_q8.json).

## Intel Core i5-1235U, Iris Xe, 16 GB, Windows

Qwen2.5 0.5B Instruct Q4_K_M, **November 2026, version 0.24 to 0.32**. Nothing newer exists for this computer, and no other model was measured.

| | Result | HydroXL, CPU | 🆚 llama.cpp, CPU | HydroXL, GPU (Vulkan) | 🆚 llama.cpp, GPU (Vulkan) |
|---|---|---:|---:|---:|---:|
| 🏁 | 13 Nov, [before](p29_before_i5-1235U_IrisXe.json) the thread pool | 4.3 | 59.2 | 5.5 | 37.9 |
| 📈 | 13 Nov, [after](p29_after_i5-1235U_IrisXe.json) it | 5.7 | 61.0 | 5.8 | 48.9 |
| ⚠️ | 15 Nov, from [reports](../history/PHASE_32_FINAL_ENGINEERING_REPORT.md), no record kept | 6.8–8.9 | 21.0–27.0 | 3.7–6.7 | 31.3 |

⚠️ **The two sets disagree, most of all for llama.cpp (61 and 21–27 on the CPU).** They come from different programs and prompts: the first from
`heteroaccel-bench` (32 tokens read, 32 written, 3 runs, every engine in its own process), the second from single answers of the
command line with short questions. The second set has no record, so its exact conditions cannot be checked any more. **Use the first set**, and
measure again before you draw conclusions. What is different on this computer: [Intel handover](../development/INTEL_HANDOVER.md).

<details>
<summary>All figures of the second set</summary>

| Engine / Backend | Cold Load (ms) | TTFT (ms) | Decode (tok/s) | E2E (tok/s) | Peak RSS (MB) | Effective BW (GB/s) | Validation Status |
|---|---|---|---|---|---|---|---|
| `hydroxl_cpu` *(Phase 28 baseline, single-thread matvec)* | 5232.9 | 3199.6 | 1.56 | 1.19 | 2663.5 | 2.91 | Baseline |
| **`hydroxl_cpu` *(Thread-pool matvec)*** | **1758.5** | **796.9** | **6.80–8.93** | **5.24** | **2662.2** | **12.69** | **`PHYSICALLY HARDWARE-VALIDATED`** |
| `hydroxl_vulkan` *(Intel Iris Xe hybrid GPU/CPU)* | 2691.4 | 1323.1 | 3.74–6.65 | 2.96 | 2536.6 | 6.98 | **`PHYSICALLY HARDWARE-VALIDATED` (`gpu_used: true`)** |
| `llamacpp_cpu` *(llama.cpp b9999 CPU)* | 1087.1 | 190.4 | 21.00–27.01 | 16.87 | 3128.4 | 7.93 | **`PHYSICALLY HARDWARE-VALIDATED`** |
| `llamacpp_vulkan` *(llama.cpp b9999 Intel Iris Xe)* | 1300.9 | 127.0 | 31.34 | 26.78 | 3129.0 | 11.83 | **`PHYSICALLY HARDWARE-VALIDATED` (`gpu_used: true`)** |
| `colibri_cpu` *(Deterministic structural/metadata engine)* | < 1.0 | < 5.0 | Deterministic | N/A (`85–196 ms` total) | 82.0 | N/A | **`PHYSICALLY HARDWARE-VALIDATED`** |

Several engines working on one question, 24 tokens:

| Collaborative Mode | Active Engines & Backends | Waves / Parallel | Total Time (ms) | HydroXL Time (ms) | llama.cpp Time (ms) | Colibri Time (ms) | Actual RSS (MB) | Peak RSS (MB) | Evictions |
|---|---|---|---|---|---|---|---|---|---|
| **3-Engine Parallel Collaboration** | `HydroXL (CPU)` + `llama.cpp (Vulkan)` + `Colibri (CPU)` | 2 waves (`ConcurrentWave=YES`) | **17,195.60** | 12,204.54 | 16,902.74 | 190.98 | 3,732 | 3,746 | 0 |
| **3-Engine Sequential (`--sequential`)** | `HydroXL (CPU)` → `llama.cpp (Vulkan)` → `Colibri (CPU)` | 3 waves (`ConcurrentWave=NO`) | **27,826.13** | 14,859.10 | 12,741.47 | 181.29 | 3,732 | 3,746 | 0 |
| **3-Engine Memory-Constrained (`--memory-budget-mb 2500`)** | `HydroXL (CPU)` → *evict* → `llama.cpp (Vulkan)` → `Colibri (CPU)` | 3 waves (`MemoryConstrainedSwap=YES`) | **24,906.51** | 12,159.44 | 12,515.34 | 196.62 | **1,244** *(-66.7%)* | **2,601** *(-30.6%)* | **1** |
| **Selective 1-Engine (`SIMPLE_FACTUAL_QA`)** | `HydroXL (CPU)` only | 1 wave (`1` task) | **2,792.11–3,736.33** | 3,662.28 | *Skipped* | *Skipped* | 2,537 | 2,601 | 0 |
| **Selective 1-Engine (`MODEL_METADATA_INSPECTION`)** | `Colibri (CPU)` only | 1 wave (`1` task) | **119.38** | *Skipped* | *Skipped* | 85.20 | **82** | **97** | 0 |

</details>

## Oldest charts

<details>
<summary>Phase 20 and 22</summary>

<img src="../history/perf-cpu-vs-vulkan.svg" alt="Bar chart: HydroXL on the CPU and with Vulkan, phase 22" width="100%">

<img src="../history/phase20-before-after.svg" alt="Before and after phase 20: load time, speed, time to the first token and memory" width="100%">

</details>
