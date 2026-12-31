# HeteroAccel Benchmark Artifacts & Results Index

This directory preserves machine-readable JSON benchmark evidence for every validated milestone. Results collected with different harnesses, prompts, context lengths, or token counts are **labeled separately** and must not be compared as if identical.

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
