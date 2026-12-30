# Phase 39 — Benchmark Report (`Qwen3-30B-A3B` `IQ4_XS` on Apple M5 Pro)

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Machine-Readable Artifact:** [phase39_qwen30b_mac.json](file:///Users/apple/Downloads/HeteroAccel-main/docs/benchmarks/phase39_qwen30b_mac.json)  
**Prior Baseline:** [phase38_qwen30b_mac.json](file:///Users/apple/Downloads/HeteroAccel-main/docs/benchmarks/phase38_qwen30b_mac.json)  
**Cross-Platform Matrix:** [PHASE39_CROSS_PLATFORM_MATRIX.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_CROSS_PLATFORM_MATRIX.md)  
**Git Base Commit:** `cc543f4` | **Bundled `llama.cpp` Commit:** `47c786924`

---

## 1. Test Environment & Methodology

| Field | Value |
|---|---|
| Hardware | Apple M5 Pro (`arm64`), 15 cores (`5` Super + `10` Performance), `128`-byte cache line, `NEON`, `FEAT_DotProd`, `FEAT_I8MM`, `FEAT_FP16`, `SME`, Apple Accelerate |
| GPU | Apple M5 Pro (`MTL0`), `MTLGPUFamilyApple10`, `MTLGPUFamilyCommon3`, `MTLGPUFamilyMetal4`, `recommendedMaxWorkingSetSize = 19,069.67 MiB` |
| Memory | `25,769,803,776` B (`24.00 GiB`) unified memory |
| OS / Compiler | macOS `26.5.1` (`25F80`), Apple clang `21.0.0` (`clang-2100.1.1.101`) |
| Model | `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` |
| Model Fingerprint | `16,458,003,104` B (`15.33 GiB`), SHA-256 `725f2602a224a4d04855eddad13d31d9106da1989625f10f7f59f32e7a0d3f41` |
| Architecture | `qwen3moe`, `48` layers, `128` experts, top-`8` active, `30,532,122,624` params (`IQ4_XS` 4.25 bpw + mixed `Q5_K`/`Q6_K`/`Q8_0`/`F32`, `~1.623 GB` active weights/token) |
| Sampling / Context | `n_ctx = 2048`, `temperature = 0.0` (greedy), `--chat --no-think` Qwen3 template |
| Repetitions | `1` cold warmup + `5` measured warm runs per workload (`llama-bench`: `-r 5`) |

All Metal runs used identical weights, prompt tokens, context length, output limit, and greedy sampling. Every workload verified `deterministic_text_match = true` across all 5 warm runs and bit-for-bit greedy parity between `hydroxl_metal`, orchestrated `metal`, standalone `llama-completion`, and Phase 38.

---

## 2. Progression Summary — Phase 38 → Phase 39 Pass 1 → Phase 39 Final

| Workload / Metric | Phase 38 Baseline | Phase 39 Pass 1 | Phase 39 Final (5-rep mean) | Phase 39 Final (Peak Warm) | Final vs P38 |
|---|---:|---:|---:|---:|---:|
| **Metal W-A Prefill (`35→64`)** | `124.17 ± 5.94` | `156.96 ± 11.29` | **`158.23 ± 8.51 tok/s`** | `171.58` (suite) / `164.52` (chk) | **`+27.44%`** |
| **Metal W-A Decode (`35→64`)** | `54.83 ± 0.36` | `76.02 ± 0.96` | **`75.47 ± 2.22 tok/s`** (med `75.82`) | `77.83` (suite) / **`79.19`** (chk, **`90.09%`**) | **`+37.63%`** |
| **Metal W-A TTFT (ms)** | `282.42 ± 14.10` | `223.97 ± 16.99` | **`221.69 ± 11.55 ms`** | — | **`-21.50%`** |
| **Metal W-A E2E Total (ms)** | `1699.40 ± 23.54` | `1353.60 ± 25.07` | **`1361.00 ± 36.08 ms`** (med `1336`) | — | **`-19.91%`** |
| **Metal W-B Prefill (`141→64`)** | — | `199.24 ± 3.21` | **`198.21 ± 3.40 tok/s`** (med `199.76`) | `204.65` (warmup) / `202.97` (chk) | — |
| **Metal W-B Decode (`141→64`)** | — | `73.60 ± 0.82` | **`71.86 ± 1.30 tok/s`** (med `71.40`) | `74.57` (chk) | — |
| **CPU W-D Prefill (`15`t, `35→16`)** | — | `54.24 ± 7.02` | `48.82 ± 12.47` (med `51.84`) | `63.08` (suite) / `65.27` (prev) | — |
| **CPU W-D Decode (`15`t, `35→16`)** | — | `50.64 ± 4.65` | `42.48 ± 8.16` (med `42.64`) | `65.79` (warmup) | — |

---

## 3. Metal Benchmarks — Workload A (`35` prompt tok → `64` gen tok, 12 Metrics)

| Metric | `hydroxl_metal` (P39 Final) | `metal` (orch. `llama.cpp`) | `llama-completion` (standalone `-ngl 999`) |
|---|---:|---:|---:|
| 1. Model load time (ms) | `1361.56 ± 406.95` (med `1199.80`) | `956.64 ± 21.70` (med `957.59`) | `917.28 ± 27.51` (med `906.33`) |
| 2. Prompt prefill (tok/s) | **`158.23 ± 8.51`** (med `156.51`) | `283.16 ± 9.62` (med `282.67`) | `324.52 ± 0.78` (med `324.32`) |
| 3. Decode throughput (tok/s) | **`75.47 ± 2.22`** (med `75.82`) | `87.64 ± 1.29` (med `87.46`) | `88.12 ± 0.43` (med `88.10`) |
| 4. TTFT (ms) | **`221.69 ± 11.55`** (med `223.63`) | `135.13 ± 4.16` (med `135.05`) | `107.85 ± 0.26` |
| 5. E2E generation latency (ms) | **`1361.00 ± 36.08`** (med `1336.00`) | `856.40 ± 10.06` (med `852.00`) | `830.11 ± 3.42` |
| 6. Peak RSS (`os_max_rss`, GiB) | `15.41` (`16,544,242,074` B) | `15.61` (`16,761,038,438` B) | `15.62` (`16,769,161,626` B) |
| 7. Peak GPU / driver memory | `16,332.05 MiB` driver (`399.01 MiB` anon footprint) | `334.53 MiB` anon footprint | `331.15 MiB` anon footprint |
| 8. CPU utilization (%) | `59.38 ± 3.15%` | `56.74 ± 0.84%` | `113.43 ± 1.64%` |
| 9. GPU HW utilization (%) | **`95.80 ± 0.82%`** (`1012.46 ms` HW: `208.84` pp + `803.63` tg) | n/r (opaque `llama.cpp`) | n/r |
| 10. Effective decode BW (`1.623 GB/tok`) | **`127.23 GB/s`** mean (`127.38 GB/s` med; `133.4 GB/s` at `79.19 tok/s`) | ~`142 GB/s` est. | ~`143 GB/s` est. |
| 11. Backend fallback frequency | **`0`** (`cpu_ops = 2`: tokenize + detok) | `0` (`cpu_ops = 1`) | n/r |
| 12. Kernel dispatch overhead | `66` CBs, `40,240` dispatches, `host_sync = 42.16 ± 9.33 ms` | n/r | n/r |
| Swap delta (MiB) / Pressure | `+17.54 ± 105.41` (med **`-16.0`**) / `CRITICAL` | `+2.10 ± 18.00` (med `+7.38`) / `CRITICAL` | `+4.37 ± 20.13` (med `0.0`) |

**Parity vs `llama.cpp` (Workload A Final 5-rep mean):**
- Decode: **`86.11%`** of orchestrated `metal` (`87.64 tok/s`), **`85.64%`** of standalone `llama-completion` (`88.12 tok/s`). In the uncontended quick check immediately before the suite, `hydroxl_metal` reached **`79.19 tok/s` (`90.09%` of orchestrated `metal`)**.
- Prefill: **`55.88%`** of orchestrated `metal` (`283.16 tok/s`), **`48.76%`** of standalone `llama-completion` (`324.52 tok/s`).

---

## 4. Metal Benchmarks — Workload B (`141` prompt tok → `64` gen tok)

| Metric | `hydroxl_metal` (P39 Final) | `metal` (orch. `llama.cpp`) | `llama-completion` (standalone `-ngl 999`) |
|---|---:|---:|---:|
| Load time (ms) | `1303.24 ± 256.29` (med `1157.70`) | `954.08 ± 20.27` | `930.69 ± 32.58` |
| Prompt prefill (tok/s) | **`198.21 ± 3.40`** (med `199.76`) | `797.63 ± 39.58` (med `818.59`) | `858.64 ± 4.00` (med `859.46`) |
| TTFT (ms) | `711.53 ± 12.32` | `188.55 ± 8.78` | `164.22 ± 0.77` |
| Decode speed (tok/s) | **`71.86 ± 1.30`** (med `71.40`) | `87.61 ± 1.44` (med `88.20`) | `87.92 ± 0.31` (med `87.98`) |
| E2E total time (ms) | `1893.00 ± 14.61` | `909.80 ± 6.22` | `888.95 ± 3.78` |
| GPU HW time (ms) | `1546.36 ± 6.32` (`698.21` pp + `848.15` tg) | n/r | n/r |
| GPU HW util (%) | **`97.35 ± 0.29%`** | n/r | n/r |
| Host sync / CBs / dispatches | `40.18 ± 4.48 ms` / `72` CBs / `41,586` dispatches | n/r | n/r |
| Swap delta (MiB) | `-38.76 ± 78.02` (med **`-40.0`**) | `-9.76 ± 26.80` | `-2.12 ± 24.75` |

**Parity vs `llama.cpp` (Workload B):**
- Decode: **`82.03%`** of orchestrated `metal` (`87.61 tok/s`), **`81.74%`** of standalone `llama-completion` (`87.92 tok/s`).
- Prefill: **`24.85%`** of orchestrated `metal` (`797.63 tok/s`), **`23.08%`** of standalone `llama-completion` (`858.64 tok/s`). This remains the **single largest Metal gap** because sparse grouped MoE prefill (`cnt` ~ `4–8` tokens/expert at `batch_cap = 64`) is still executed in barrier-free FP32 SIMD (`tc8`) rather than fused Q8/FP16 MMA.

---

## 5. Isolated Reference — Workload C (`llama-bench -ngl 999 -r 5`)

| Test | Mean ± Stddev (tok/s) | `hydroxl_metal` Final Comparison |
|---|---|---|
| `pp64` | `590.52 ± 9.89` | Reference ceiling |
| `pp128` | `908.89 ± 22.13` | `hydroxl_metal` `141`-tok prefill = `198.21` (`21.81%` of `pp128`) |
| `tg64` | `90.50 ± 1.74` | `hydroxl_metal` W-A decode = `75.47` (`83.39%` of `tg64`; `87.5%` at `79.19`) |

---

## 6. CPU Benchmarks — Workload D (`15` threads, `35` prompt tok → `16` gen tok)

Because `OrchestratorInit.cpp` registers `hydroxl_cpu` as the sole CPU backend, standalone `llama.cpp` with `-dev none -ngl 0 -t 15` is the pure-CPU Accelerate baseline (without `-dev none`, `-DGGML_METAL=ON` leaves Metal op-offload active).

| Engine / Configuration | Load (ms) | Prefill (tok/s) | Decode (tok/s) | CPU Util (%) | Peak RSS (GiB) | Swap Delta (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **`hydroxl_cpu` Pass 1 (`15`t, `NORMAL`)** | `74.58 ± 2.87` | **`54.24 ± 7.02`** | **`50.64 ± 4.65`** | `1203.4%` | `10.11` | `0.0` |
| **`hydroxl_cpu` Final (`15`t, `NORMAL`)** | `79.67 ± 11.25` | `48.82 ± 12.47` (med `51.84`) | `42.48 ± 8.16` (med `42.64`) | `1171.4%` | `10.08` | `-17.6` |
| `llama-bench -dev none -ngl 0 -t 15` (pure CPU) | — | `41.64 ± 9.12` | `41.55 ± 7.08` | — | — | — |
| `llama-completion -dev none -ngl 0 -t 15` (pure CPU) | `4907.30 ± 578.75` | `8.96 ± 2.09` | `13.18 ± 1.76` | `343.5%` | `12.02` | `-271.41` |
| `llama-bench -ngl 0 -t 15` (`devices="auto"`, op-offload) | — | `17.74 ± 2.97` | `58.79 ± 5.79` | — | — | — |

**Note on Final CPU Variance:** In the Final suite run, `hydroxl_cpu` executed immediately after 24 Metal 30B runs while macOS was actively reclaiming swap (`swap_d = -16 to -32 MiB/run`), lowering reps 3–4 (`36.34 / 29.98 tok/s`) despite `65.79 tok/s` decode warmup. Even including that variance, `hydroxl_cpu` Final averaged **`117.24%`** of `llama-bench -dev none` `pp32` and **`102.23%`** of `tg16` (Pass 1 under quieter memory: `130.27%` / `121.88%`).

---

## 7. Final Metal Op-Level Trace (`p39_op_trace_final.json`, `0.00 MiB` Swap Delta)

Captured with `10,096` serialized CBs (`fallback_count = 0`, `prefill_batch_size_used = 35`, `prefill = 227.89 ms`, `decode = 256.69 ms`).

| Stage | Op | Dtype | Calls | Exec (ms) | Selected Kernel |
|---|---|---|---:|---:|---|
| Prefill | `moe_grouped_gate_up_swiglu` | `IQ4_XS` | `48` | `96.61` | `hydroxl_moe_grouped_gate_up_swiglu_tc8` |
| Prefill | `moe_grouped_down` | `IQ4_XS` | `48` | `56.42` | `hydroxl_moe_grouped_down_tc8` |
| Prefill | `attn_out_matmul_batch` | `Q5_K` | `48` | **`20.41`** | `hydroxl_qmatmul_mma_64x32` (down from `43.08 ms` w/ dynamic `n_tiles`) |
| Prefill | `attn_q_matmul_batch` | `IQ4_XS` | `48` | **`15.57`** | `hydroxl_qmatmul_mma_64x32` (down from `41.16 ms` w/ dynamic `n_tiles`) |
| Prefill | `attn_v_matmul_batch` | `Q5_K` | `48` | **`10.35`** | `hydroxl_qmatmul_mma_64x32` |
| Prefill | `attn_k_matmul_batch` | `Q8_0` | `48` | **`10.20`** | `hydroxl_qmatmul_mma_64x32` |
| Prefill | `moe_router_matmul_batch` | `F32` | `48` | **`9.96`** | `hydroxl_qmatmul_mma_64x32` |
| Prefill | `qk_norm_rope_kv_write_batch` | `F16` | `48` | `2.34` | `hydroxl_qk_norm_rope_kvwrite_batch` |
| Prefill | `gqa_attention_f16kv_batch` | `F16` | `48` | `1.35` | `hydroxl_gqa_attention_f16kv_online_batch` |
| Decode | `moe_decode_gate_up_swiglu` | `IQ4_XS` | `720` | `53.26` | `hydroxl_moe_decode_gate_up_swiglu_nr2` |
| Decode | `attn_out_proj` | `Q5_K` | `720` | `33.16` | `hydroxl_qmatvec_q5k_nr2_simd` |
| Decode | `moe_decode_down` | `IQ4_XS` | `720` | `32.34` | `hydroxl_moe_decode_down_nr2` |
| Decode | `attn_q_proj` | `IQ4_XS` | `720` | `22.36` | `hydroxl_qmatvec_iq4xs_nr4_simd` |
| Decode | `lm_head` | `Q6_K` | `15` | `19.69` | `hydroxl_qmatvec_q6k_nr2_simd` |
| Decode | `moe_router_proj` | `F32` | `720` | `15.58` | `hydroxl_matvec_f32_nr4_simd` |
| Decode | `gqa_attention_f16kv` | `F16` | `720` | `12.56` | `hydroxl_gqa_attention_f16kv_online` |
| Decode | `attn_v_proj` | `Q5_K` | `720` | `12.35` | `hydroxl_qmatvec_q5k_nr2_simd` |
| Decode | `residual_add_ffn_rmsnorm` | `F32` | `720` | `11.88` | `hydroxl_residual_rmsnorm_simd` |
| Decode | `attn_k_proj` | `Q8_0` | `720` | `11.68` | `hydroxl_qmatvec_q8_0_nr2_simd` |
| Decode | `attn_rmsnorm` | `F32` | `720` | `10.31` | `hydroxl_rmsnorm_simd` |
| Decode | `moe_topk_route` | `F32` | `720` | `9.06` | `hydroxl_moe_route_topk_warp32` |
| Decode | `moe_decode_reduce_residual` | `F32` | `720` | **`3.88`** | `hydroxl_moe_decode_reduce_residual` (vs `27.87 ms` single-TG fused!) |

---

## 8. Cross-Platform Benchmark Status

- **Vulkan:** **Not physically benchmarked on macOS** (no Vulkan SDK/`glslc`/`vulkaninfo`). See [PHASE39_CROSS_PLATFORM_MATRIX.md](file:///Users/apple/Downloads/HeteroAccel-main/docs/phases/PHASE39_CROSS_PLATFORM_MATRIX.md) for Linux/Windows physical GPU validation & 12-metric benchmark commands.
- **CUDA:** Not physically benchmarked on macOS; CI compilation verified via `ubuntu-24.04` `nvcc 12.6`.
- **x86-64 CPU (Intel/AMD):** Runtime-dispatched `noinline` AVX2 / AVX-512BW + optional CBLAS implemented; physical benchmarks pending on Linux/Windows hardware.
