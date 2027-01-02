# HeteroAccel Benchmark Artifacts & Results Index

This directory preserves machine-readable JSON benchmark evidence for every validated milestone. Results collected with different harnesses, prompts, context lengths, or token counts are **labeled separately** and must not be compared as if identical.

---

## Latest: M18–M24 (1 January 2027) and CPU prompts (2 January 2027)

Current figures, targets and the comparison with llama.cpp are in [MODEL_PERFORMANCE.md](../MODEL_PERFORMANCE.md). Overall speed is all
tokens divided by all the time.

| Model | Backend | Test | Overall | Per run | Artifact |
|---|---|---|---:|---:|---|
| Coder-Next 80B | Metal | new prompts, 128 tok, 9 runs | `53.60` / `51.07` | 41.8–62.0 | [`123233`](hydroxl_bench_20270101_123233.json) [`141259`](hydroxl_bench_20270101_141259.json) |
| Coder-Next 80B | Metal | new prompts, 512 tok | `52.57` | 43.9–60.9 | [`123334`](hydroxl_bench_20270101_123334.json) |
| Coder-Next 80B | CPU | new prompts, 128 tok | `32.95` / `32.24` | 28.8–35.7 | [`124112`](hydroxl_bench_20270101_124112.json) [`141329`](hydroxl_bench_20270101_141329.json) |
| 30B-A3B | Metal | repeated prompt, 256 tok | `99.99` / `100.42` | 99.9–100.5 | [`124138`](hydroxl_bench_20270101_124138.json) [`141215`](hydroxl_bench_20270101_141215.json) |
| 30B-A3B | Metal | repeated prompt, 1024 tok | `94.97` | 94.9–95.0 | [`124159`](hydroxl_bench_20270101_124159.json) |
| 30B-A3B | Metal | repeated prompt, 128 tok, after M24, 2 runs | `117.67` | 117.7 | [`145059`](hydroxl_bench_20270101_145059.json) |
| 30B-A3B | CPU | new prompts, 256 tok | `63.06` / `71.17` | 60.3–75.8 | [`125056`](hydroxl_bench_20270101_125056.json) [`141236`](hydroxl_bench_20270101_141236.json) |

---

## 1. Latest Authoritative M2.5 Verification (Apple M5 Pro, `bf6c48a` — Idle `NORMAL` Pressure)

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

### Qwen3-Coder-Next 80B `Q4_1` on the CPU (`hydroxl_cpu`)

| Test | Tokens | Runs | Before (`f40fd8e`) | After (`b1c4b12`) | Artifacts |
|---|---:|---|---:|---:|---|
| **Four new prompts** (harmonic mean) | 64 | 1 per prompt, no warm-up; two passes after | `3.40 tok/s` | **`19.32` / `19.57 tok/s`** | Before: [`20270101_005847`](hydroxl_bench_20270101_005847.json) [`20270101_005915`](hydroxl_bench_20270101_005915.json) [`20270101_005936`](hydroxl_bench_20270101_005936.json) [`20270101_010000`](hydroxl_bench_20270101_010000.json)<br>After: [`20270101_010023`](hydroxl_bench_20270101_010023.json) [`20270101_010027`](hydroxl_bench_20270101_010027.json) [`20270101_010031`](hydroxl_bench_20270101_010031.json) [`20270101_010036`](hydroxl_bench_20270101_010036.json) and [`20270101_010041`](hydroxl_bench_20270101_010041.json) [`20270101_010045`](hydroxl_bench_20270101_010045.json) [`20270101_010049`](hydroxl_bench_20270101_010049.json) [`20270101_010054`](hydroxl_bench_20270101_010054.json) |
| Repeated prompt (median) | 32 | 1 warm-up + 3 before, + 5 after | `5.32 tok/s` | `42.01 tok/s` | [`20270101_010058`](hydroxl_bench_20270101_010058.json) → [`20270101_010134`](hydroxl_bench_20270101_010134.json) |
| Repeated prompt, longer answer (median) | 256 | 1 warm-up + 3 | not measured | `25.33 tok/s` | [`20270101_011935`](hydroxl_bench_20270101_011935.json) |

Expect the *new prompts* figure in use. With a repeated prompt the experts it needs are mostly in memory already. All runs: `NORMAL` pressure, `0 MiB` swap, no GPU. Peak RSS was 11.6–15.2 GiB, and 17.5 GiB for the 256-token test.

---

## 2. M0 → M2.5 Milestone Progression (`hydroxl_metal`, M5 Pro)

| Milestone | Harness | Decode Median | Mean ± Std | Min / Max | % vs M0 | Latency (ms/tok) | Artifact |
|---|---|---:|---:|---:|---:|---:|---|
| **M0 Baseline** | `benchmark_unified.py` | 76.76 tok/s | 76.73 ± 0.10 | 76.57 / 76.83 | — | 13.03 | [`m0_baseline_m5pro.json`](m0_baseline_m5pro.json) |
| **M1 Execution** | `benchmark_unified.py` | 77.96 tok/s | 78.00 ± 0.14 | 77.83 / 78.14 | +1.56% | 12.83 | [`m1_m5pro.json`](m1_m5pro.json) |
| **M2 Kernels** | `benchmark_unified.py` | 80.91 tok/s | 80.78 ± 0.40 | 80.07 / 81.07 | +5.41% | 12.36 | [`m2_m5pro.json`](m2_m5pro.json) |
| **M2.5 previous baseline** (`06af2ac`) | `benchmark_unified.py` | 95.03 tok/s | 94.71 ± 0.78 | 93.49 / 95.39 | +23.80% | 10.52 | [`m25_m5pro.json`](m25_m5pro.json) |
| **M2.5 post-memory-fix** (`470c692`) | `./hydroxl bench` | 95.87 tok/s | 95.83 ± 0.11 | 95.64 / 95.89 | +24.90% | 10.43 | [`hydroxl_bench_20261231_003638.json`](hydroxl_bench_20261231_003638.json) |
| **M2.5 FlashDecoding + GPU filter (256-tok)** (`bf6c48a`) | `./hydroxl bench` | **100.97 tok/s** | **100.94 ± 0.07** | **100.86 / 100.99** | **+31.54%** | **9.90** | [`hydroxl_bench_20261231_120932.json`](hydroxl_bench_20261231_120932.json) |
| **M2.5 FlashDecoding + GPU filter (1024-tok)** (`bf6c48a`) | `./hydroxl bench` | **95.37 tok/s** | **95.22 ± 0.28** | **94.78 / 95.44** | — | **10.49** | [`hydroxl_bench_20261231_121026.json`](hydroxl_bench_20261231_121026.json) |

### Reference Engines (Normalized M0 Session, `benchmark_unified.py`, 256 tok greedy, 1+5 runs)

| Engine / Backend | Decode Median | Mean ± Std | Prefill Median | Peak RSS | Swap Δ | Notes |
|---|---:|---:|---:|---:|---:|---|
| `hydroxl_cpu` (15-core CPU) | 64.80 tok/s | 64.69 ± 1.92 | 44.92 tok/s | 10.43 GiB | 0.0 MB | Native CPU |
| `metal` (orch. `llama.cpp`) | **90.65 tok/s** | 90.44 ± 0.55 | 134.18 tok/s | 15.61 GiB | 0.0 MB | Bundled `llama.cpp` `47c786924` |
| `llama_standalone` (`llama-cli -st`) | **91.70 tok/s** | 91.64 ± 0.30 | 191.10 tok/s | 15.63 GiB | 0.0 MB | Standalone `llama.cpp` Metal |

> **Methodology note:** `scripts/benchmark_unified.py` spawns a fresh OS process per run (cold mmap bind), whereas `./hydroxl bench` keeps one model instance loaded across warm-up + 5 measured runs. Do not conflate cross-harness deltas without noting this difference.

### Measured M5 Pro Metal Memory Bandwidth (`./hydroxl devices --bandwidth`)
- **Read:** median `219.75 GB/s` (min `162.82`, max `295.77`)
- **Copy:** median `274.47 GB/s` (min `271.47`, max `276.33`)
- **Triad:** median **`275.85 GB/s`** (`89.8%` of `307.2 GB/s` theoretical peak)
- Active weight traffic for `Qwen3-30B-A3B-IQ4_XS.gguf`: **`1.8478 GB/tok`** → at `95.87 tok/s`, HydroXL achieves **`177.2 GB/s` effective weight BW (`64.2%` of measured Triad)**.

---

## 3. All Preserved Artifacts

| File | Description |
|---|---|
| [`baselines.json`](baselines.json) | Speeds that `hydroxl bench --check` repeats and protects |
| [`targets.json`](targets.json) | Targets per model and the memory bandwidth of the machine |
| [`llama_cpp_reference.json`](llama_cpp_reference.json) | `llama-bench` on this Mac: 30B and small models on Metal and on the CPU, 80B on the CPU |
| [`hydroxl_bench_20270102_121612.json`](hydroxl_bench_20270102_121612.json) | Coder-Next 80B, `hydroxl_cpu`, new prompts, 128 tok, from `bench --check`: `31.8 tok/s` overall |
| [`hydroxl_bench_20270102_121542.json`](hydroxl_bench_20270102_121542.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 128 tok, from `bench --check`: `50.5 tok/s` overall |
| [`hydroxl_bench_20270102_121523.json`](hydroxl_bench_20270102_121523.json) | 30B-A3B, `hydroxl_cpu`, new prompts, 256 tok, from `bench --check`: `87.1 tok/s` overall |
| [`hydroxl_bench_20270102_121502.json`](hydroxl_bench_20270102_121502.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 256 tok, from `bench --check`: `120.0 tok/s` overall |
| [`hydroxl_standard_20270102_121153.json`](hydroxl_standard_20270102_121153.json) | Coder-Next 80B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `84.2`, pp128 `197.2`, pp512 `398.0`, pp1024 `595.2`, tg128 `52.0` |
| [`hydroxl_standard_20270102_120025.json`](hydroxl_standard_20270102_120025.json) | Qwen3 1.7B Q4_K_M, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `791.5`, pp128 `915.9`, pp512 `982.2`, pp1024 `959.5`, tg128 `160.9` |
| [`hydroxl_standard_20270102_120003.json`](hydroxl_standard_20270102_120003.json) | Qwen3 0.6B Q8_0, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `1814.7`, pp128 `2384.2`, pp512 `2511.6`, pp1024 `2485.0`, tg128 `254.7` |
| [`hydroxl_standard_20270102_115939.json`](hydroxl_standard_20270102_115939.json) | Qwen3 0.6B Q4_K_M, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `1805.0`, pp128 `2344.9`, pp512 `2554.1`, pp1024 `2510.1`, tg128 `335.5` |
| [`hydroxl_standard_20270102_115803.json`](hydroxl_standard_20270102_115803.json) | Llama 3.2 3B Q4_K_M, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `451.1`, pp128 `519.1`, pp512 `529.4`, pp1024 `502.5`, tg128 `98.7` |
| [`hydroxl_standard_20270102_115728.json`](hydroxl_standard_20270102_115728.json) | Llama 3.2 1B Q4_K_M, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `1353.1`, pp128 `1646.7`, pp512 `1612.3`, pp1024 `1375.3`, tg128 `224.3` |
| [`hydroxl_standard_20270102_115702.json`](hydroxl_standard_20270102_115702.json) | 30B-A3B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `524.9`, pp128 `1277.7`, pp512 `2211.3`, pp1024 `2506.4`, tg128 `117.1` |
| [`hydroxl_standard_20270102_115552.json`](hydroxl_standard_20270102_115552.json) | Coder-Next 80B, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `70.2`, pp128 `93.5`, pp512 `147.9`, pp1024 `148.6`, tg128 `32.1` |
| [`hydroxl_standard_20270102_115526.json`](hydroxl_standard_20270102_115526.json) | 30B-A3B, second session, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `248.2`, pp128 `374.4`, pp512 `402.9`, pp1024 `381.9`, tg128 `77.2` |
| [`hydroxl_standard_20270102_115331.json`](hydroxl_standard_20270102_115331.json) | 30B-A3B, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `223.1`, pp128 `396.4`, pp512 `411.5`, pp1024 `385.4`, tg128 `76.6` |
| [`llama_bench_cpu_30b_20270102.json`](llama_bench_cpu_30b_20270102.json) | `llama-bench` with the 30B-A3B on the CPU, 10 and 15 threads |
| [`llama_bench_small_models_20270101.json`](llama_bench_small_models_20270101.json) | Full `llama-bench` output for the five small models, without and with flash attention |
| [`hydroxl_bench_20270101_165307.json`](hydroxl_bench_20270101_165307.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `120.36 tok/s` overall, 120.2–120.4 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_165122.json`](hydroxl_bench_20270101_165122.json) | 30B-A3B, `hydroxl_metal`, new prompts, 1,024 tok, 1+2 runs: `114.26 tok/s` overall, 113.4–115.2 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_165109.json`](hydroxl_bench_20270101_165109.json) | 30B-A3B, `hydroxl_metal`, new prompts, 256 tok, 1+3 runs: `117.08 tok/s` overall, 115.8–118.4 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_164634.json`](hydroxl_bench_20270101_164634.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 256 tok, 1+4 runs: `50.35 tok/s` overall, 42.0–59.4 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_164605.json`](hydroxl_bench_20270101_164605.json) | The same with `HYDROXL_MATRIX_UNITS=0`: `50.75 tok/s` overall, 42.4–59.7 per run |
| [`hydroxl_bench_20270101_164524.json`](hydroxl_bench_20270101_164524.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 256 tok, 1+4 runs: `49.98 tok/s` overall, 41.5–59.3 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_standard_20270101_164346.json`](hydroxl_standard_20270101_164346.json) | 30B-A3B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `531.2`, pp128 `1266.0`, pp512 `2230.8`, pp1024 `2521.5`, tg128 `117.5` |
| [`hydroxl_standard_20270101_163336.json`](hydroxl_standard_20270101_163336.json) | Coder-Next 80B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `82.2`, pp128 `197.7`, pp512 `397.5`, pp1024 `599.8`, tg128 `52.3` |
| [`hydroxl_standard_20270101_162916.json`](hydroxl_standard_20270101_162916.json) | Coder-Next 80B, the same before prompts used the matrix units: pp32 `76.2`, pp128 `94.0`, pp512 `98.4`, pp1024 `98.7`, tg128 `52.1` |
| [`hydroxl_bench_20270101_160634.json`](hydroxl_bench_20270101_160634.json) | Llama 3.2 3B Q4_K_M, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `124.68 tok/s` overall, 124.1–125.1 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_160629.json`](hydroxl_bench_20270101_160629.json) | Llama 3.2 1B Q4_K_M, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `302.35 tok/s` overall, 301.5–303.5 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_160621.json`](hydroxl_bench_20270101_160621.json) | Qwen3 1.7B Q4_K_M, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `210.46 tok/s` overall, 209.9–211.0 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_160617.json`](hydroxl_bench_20270101_160617.json) | Qwen3 0.6B Q8_0, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `367.34 tok/s` overall, 365.2–368.2 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_160613.json`](hydroxl_bench_20270101_160613.json) | Qwen3 0.6B Q4_K_M, `hydroxl_metal`, repeated prompt, 256 tok, 1+5 runs: `485.06 tok/s` overall, 483.1–486.1 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_standard_20270101_160513.json`](hydroxl_standard_20270101_160513.json) | Llama 3.2 3B Q4_K_M, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `1557.3`, pp128 `2558.8`, pp512 `3231.5`, pp1024 `3489.8`, tg128 `122.3` |
| [`hydroxl_standard_20270101_160510.json`](hydroxl_standard_20270101_160510.json) | Llama 3.2 1B Q4_K_M, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `3527.0`, pp128 `7133.6`, pp512 `8971.9`, pp1024 `9582.5`, tg128 `284.8` |
| [`hydroxl_standard_20270101_160506.json`](hydroxl_standard_20270101_160506.json) | Qwen3 1.7B Q4_K_M, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `2446.5`, pp128 `4957.4`, pp512 `6117.6`, pp1024 `6619.7`, tg128 `201.8` |
| [`hydroxl_standard_20270101_160503.json`](hydroxl_standard_20270101_160503.json) | Qwen3 0.6B Q8_0, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `4590.5`, pp128 `11852.3`, pp512 `16501.6`, pp1024 `15913.3`, tg128 `343.5` |
| [`hydroxl_standard_20270101_160502.json`](hydroxl_standard_20270101_160502.json) | Qwen3 0.6B Q4_K_M, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `4460.5`, pp128 `10730.4`, pp512 `16183.5`, pp1024 `15638.1`, tg128 `445.4` |
| [`hydroxl_bench_20270101_145230.json`](hydroxl_bench_20270101_145230.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 1024 tok, 1 run(s), taken while tuning `f4c1fbd`: `110.96 tok/s`, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_145059.json`](hydroxl_bench_20270101_145059.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 128 tok, 2 run(s), taken while tuning `f4c1fbd`: `117.67 tok/s`, `NORMAL`, `0 MiB` swap |
| [`hydroxl_standard_20270101_140906.json`](hydroxl_standard_20270101_140906.json) | Coder-Next 80B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `78.9`, pp128 `94.1`, pp512 `92.2`, pp1024 `98.5`, tg128 `52.3` |
| [`hydroxl_standard_20270101_140852.json`](hydroxl_standard_20270101_140852.json) | 30B-A3B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `513.6`, pp128 `1187.3`, pp512 `2169.1`, pp1024 `2372.2`, tg128 `101.5` |
| [`hydroxl_standard_20270101_140116.json`](hydroxl_standard_20270101_140116.json) | Coder-Next 80B, `hydroxl_cpu`, `bench --standard`, 3 runs, tok/s: pp32 `60.1`, pp128 `62.1`, pp512 `59.1`, pp1024 `52.2`, tg128 `26.4` |
| [`hydroxl_standard_20270101_135958.json`](hydroxl_standard_20270101_135958.json) | Coder-Next 80B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `83.4`, pp128 `99.3`, pp512 `104.4`, pp1024 `103.9`, tg128 `48.0` |
| [`hydroxl_standard_20270101_134932.json`](hydroxl_standard_20270101_134932.json) | 30B-A3B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `494.4`, pp128 `1193.3`, pp512 `2121.6`, pp1024 `2305.2`, tg128 `101.4` |
| [`hydroxl_standard_20270101_131721.json`](hydroxl_standard_20270101_131721.json) | 30B-A3B, `hydroxl_metal`, `bench --standard`, 3 runs, tok/s: pp32 `170.7`, pp128 `213.9`, pp512 `210.5`, pp1024 `200.2`, tg128 `101.3` |
| [`hydroxl_bench_20270101_141329.json`](hydroxl_bench_20270101_141329.json) | Coder-Next 80B, `hydroxl_cpu`, new prompts, 128 tok: `32.24 tok/s` overall, 28.8–35.1 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_141259.json`](hydroxl_bench_20270101_141259.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 128 tok: `51.07 tok/s` overall, 41.8–60.6 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_141236.json`](hydroxl_bench_20270101_141236.json) | 30B-A3B, `hydroxl_cpu`, new prompts, 256 tok: `71.17 tok/s` overall, 67.7–75.8 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_141215.json`](hydroxl_bench_20270101_141215.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 256 tok: `100.42 tok/s` overall, 100.4–100.5 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_125056.json`](hydroxl_bench_20270101_125056.json) | 30B-A3B, `hydroxl_cpu`, new prompts, 256 tok: `63.06 tok/s` overall, 60.3–64.2 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_124159.json`](hydroxl_bench_20270101_124159.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 1024 tok: `94.97 tok/s` overall, 94.9–95.0 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_124138.json`](hydroxl_bench_20270101_124138.json) | 30B-A3B, `hydroxl_metal`, repeated prompt, 256 tok: `99.99 tok/s` overall, 99.9–100.1 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_124112.json`](hydroxl_bench_20270101_124112.json) | Coder-Next 80B, `hydroxl_cpu`, new prompts, 128 tok: `32.95 tok/s` overall, 29.7–35.7 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_124052.json`](hydroxl_bench_20270101_124052.json) | Coder-Next 80B, `hydroxl_metal`, repeated prompt, 256 tok: `60.61 tok/s` overall, 60.6–60.7 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123757.json`](hydroxl_bench_20270101_123757.json) | 30B-A3B, `hydroxl_metal`, new prompts, 256 tok: `100.07 tok/s` overall, 100.0–100.1 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123433.json`](hydroxl_bench_20270101_123433.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 128 tok: `49.49 tok/s` overall, 49.5–49.5 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123334.json`](hydroxl_bench_20270101_123334.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 512 tok: `52.57 tok/s` overall, 43.9–60.9 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123301.json`](hydroxl_bench_20270101_123301.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 256 tok: `53.98 tok/s` overall, 45.1–61.3 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123233.json`](hydroxl_bench_20270101_123233.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 128 tok: `53.60 tok/s` overall, 44.7–62.0 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_123222.json`](hydroxl_bench_20270101_123222.json) | Coder-Next 80B, `hydroxl_metal`, new prompts, 32 tok: `50.35 tok/s` overall, 45.7–55.9 per run, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_011935.json`](hydroxl_bench_20270101_011935.json) | Coder-Next 80B, `hydroxl_cpu`, 256 tok, 1+3 runs: `25.33 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010134.json`](hydroxl_bench_20270101_010134.json) | Coder-Next 80B, `hydroxl_cpu`, 32 tok, 1+5 runs: `42.01 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010058.json`](hydroxl_bench_20270101_010058.json) | Coder-Next 80B, `hydroxl_cpu`, 32 tok, 1+3 runs: `5.32 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010054.json`](hydroxl_bench_20270101_010054.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `19.06 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010049.json`](hydroxl_bench_20270101_010049.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `15.79 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010045.json`](hydroxl_bench_20270101_010045.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `25.21 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010041.json`](hydroxl_bench_20270101_010041.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `20.44 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010036.json`](hydroxl_bench_20270101_010036.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `17.57 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010031.json`](hydroxl_bench_20270101_010031.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `16.63 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010027.json`](hydroxl_bench_20270101_010027.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `25.86 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010023.json`](hydroxl_bench_20270101_010023.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `19.50 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_010000.json`](hydroxl_bench_20270101_010000.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `3.57 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_005936.json`](hydroxl_bench_20270101_005936.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `3.01 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_005915.json`](hydroxl_bench_20270101_005915.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `4.08 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_005847.json`](hydroxl_bench_20270101_005847.json) | Coder-Next 80B, `hydroxl_cpu`, 64 tok, 0+1 runs: `3.15 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_005834.json`](hydroxl_bench_20270101_005834.json) | 30B-A3B, `hydroxl_metal`, 1024 tok, 0+1 runs: `95.16 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_005814.json`](hydroxl_bench_20270101_005814.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.57 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_002743.json`](hydroxl_bench_20270101_002743.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.34 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20270101_002716.json`](hydroxl_bench_20270101_002716.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.08 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_225644.json`](hydroxl_bench_20261231_225644.json) | Coder-Next 80B, `hydroxl_cpu`, 32 tok, 0+1 runs: `3.68 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_220141.json`](hydroxl_bench_20261231_220141.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.74 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_165811.json`](hydroxl_bench_20261231_165811.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `98.61 tok/s` median, `WARNING`, `206 MiB` swap |
| [`hydroxl_bench_20261231_150046.json`](hydroxl_bench_20261231_150046.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `98.89 tok/s` median, `WARNING`, `0 MiB` swap |
| [`hydroxl_bench_20261231_150018.json`](hydroxl_bench_20261231_150018.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `98.68 tok/s` median, `WARNING`, `41 MiB` swap |
| [`hydroxl_bench_20261231_140254.json`](hydroxl_bench_20261231_140254.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.45 tok/s` median, `WARNING`, `140 MiB` swap |
| [`hydroxl_bench_20261231_132817.json`](hydroxl_bench_20261231_132817.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.61 tok/s` median, `WARNING`, `0 MiB` swap |
| [`hydroxl_bench_20261231_132735.json`](hydroxl_bench_20261231_132735.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.18 tok/s` median, `WARNING`, `156 MiB` swap |
| [`hydroxl_bench_20261231_120853.json`](hydroxl_bench_20261231_120853.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `100.58 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_115045.json`](hydroxl_bench_20261231_115045.json) | 30B-A3B, `hydroxl_metal`, 1024 tok, 0+1 runs: `76.05 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_115034.json`](hydroxl_bench_20261231_115034.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+2 runs: `95.53 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_113246.json`](hydroxl_bench_20261231_113246.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `95.90 tok/s` median, `NORMAL`, `0 MiB` swap |
| [`hydroxl_bench_20261231_103054.json`](hydroxl_bench_20261231_103054.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `96.14 tok/s` median, `WARNING`, `256 MiB` swap |
| [`hydroxl_bench_20261231_004135.json`](hydroxl_bench_20261231_004135.json) | 30B-A3B, `hydroxl_metal`, 256 tok, 1+5 runs: `95.39 tok/s` median, `WARNING`, `0 MiB` swap |
| [`hydroxl_bench_20261231_120932.json`](hydroxl_bench_20261231_120932.json) | **Latest verified M2.5 256-tok 5-run baseline (`100.97 tok/s`, `NORMAL`, `0 MiB` swap Δ)** |
| [`hydroxl_bench_20261231_121026.json`](hydroxl_bench_20261231_121026.json) | **Latest verified M2.5 1024-tok 5-run baseline (`95.37 tok/s`, `NORMAL`, `0 MiB` swap Δ)** |
| [`hydroxl_bench_20261231_115829.json`](hydroxl_bench_20261231_115829.json) | Post-change FlashDecoding 256-tok run under `WARNING` pressure (`99.77 tok/s`) |
| [`hydroxl_bench_20261231_115851.json`](hydroxl_bench_20261231_115851.json) | Post-change FlashDecoding 1024-tok run under `WARNING` pressure (`94.52 tok/s`) |
| [`hydroxl_bench_20261231_112914.json`](hydroxl_bench_20261231_112914.json) | Post-`0326537` contended host check (`89.37 tok/s`, `WARNING`) |
| [`hydroxl_bench_20261231_003638.json`](hydroxl_bench_20261231_003638.json) | Prior authoritative M2.5 post-memory-fix verification (`95.87 tok/s`, `NORMAL`) |
| [`hydroxl_bench_20261231_003220.json`](hydroxl_bench_20261231_003220.json) | Post-memory-fix verification run (`95.62 tok/s`, `WARNING`, 305.19 MiB warmup swap) |
| [`hydroxl_bench_20261231_002052.json`](hydroxl_bench_20261231_002052.json) | Pre-fix M2.5 `./hydroxl bench` run (`95.67 tok/s`, `WARNING`, 0 swap) |
| [`hydroxl_bench_20261231_001715.json`](hydroxl_bench_20261231_001715.json) | M2.5 acceptance Session 1 (`94.59 tok/s`, pre-fix heuristic `CRITICAL`) |
| [`hydroxl_bench_20261231_001737.json`](hydroxl_bench_20261231_001737.json) | M2.5 acceptance Session 2 (`95.55 tok/s`, `WARNING`) |
| [`hydroxl_bench_20261231_001756.json`](hydroxl_bench_20261231_001756.json) | M2.5 acceptance Session 3 (`94.73 tok/s`, pre-fix heuristic `CRITICAL`) |
| [`m25_m5pro.json`](m25_m5pro.json) | M2.5 out-of-process baseline (`95.03 tok/s` median, `1325/1325` parity vs M0/M2) |
| [`m2_m5pro.json`](m2_m5pro.json) | M2 out-of-process milestone (`80.91 tok/s` median) |
| [`m1_m5pro.json`](m1_m5pro.json) | M1 out-of-process milestone (`77.96 tok/s` median) |
| [`m0_baseline_m5pro.json`](m0_baseline_m5pro.json) | M0 normalized baseline (`hydroxl_metal`, `hydroxl_cpu`, `metal`, `llama_standalone`) |
| [`phase39_qwen30b_mac.json`](phase39_qwen30b_mac.json) | Historical Phase 39 Qwen3-30B-A3B Mac benchmark |
| [`phase38_qwen30b_mac.json`](phase38_qwen30b_mac.json) | Historical Phase 38 Qwen3-30B-A3B Mac benchmark |
| [`phase37_qwen30b_mac.json`](phase37_qwen30b_mac.json) | Historical Phase 37 Qwen3-30B-A3B Mac benchmark |
| [`p36_apple_m5_pro_synthetic_qwen2_q8.json`](p36_apple_m5_pro_synthetic_qwen2_q8.json) | Historical Phase 36 synthetic Qwen2 Q8_0 Metal parity/perf |
| [`p29_before_i5-1235U_IrisXe.json`](p29_before_i5-1235U_IrisXe.json) | Historical Phase 29 Windows Intel i5-1235U / Iris Xe baseline |
| [`p29_after_i5-1235U_IrisXe.json`](p29_after_i5-1235U_IrisXe.json) | Historical Phase 29 Windows Intel i5-1235U / Iris Xe after thread-pool fix |

> **Pre-fix OOM evidence preserved:** [`.hydroxl/logs/bench_hydroxl_metal_20261231_002451.log`](../../.hydroxl/logs/bench_hydroxl_metal_20261231_002451.log) captures an interrupted pre-fix run (stopped after run 2) associated with `kIOGPUCommandBufferCallbackErrorOutOfMemory`. See [M2.5 Memory Pressure Audit](../phases/M2_5_MEMORY_PRESSURE_AUDIT.md).
