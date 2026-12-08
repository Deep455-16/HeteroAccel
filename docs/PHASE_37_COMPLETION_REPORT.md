# Phase 37 Completion Report — HeteroAccel Large-Model Execution, Qwen 30B Validation & 744B Scalability

**Starting Git Commit:** `e507d396c8a89eaa3acf8f059df1afbe51e96a15`
**Hardware Validation Host:** Apple M5 Pro (`arm64-apple-darwin25.5.0`), 15 CPU cores, 24.00 GiB unified memory (`25,769,803,776` bytes), `macOS 26.5.1 (25F80)`, `Apple clang version 21.0.0 (clang-2100.1.1.101)`, Metal GPU family `Apple9 / MTLGPUFamilyApple10` (`18,186 MiB` recommended working set)
**Machine-Readable Telemetry:** [phase37_qwen30b_mac.json](file:///Users/apple/Downloads/HeteroAccel-main/docs/benchmarks/phase37_qwen30b_mac.json)

---

## 1. Executive Summary

HeteroAccel Phase 37 is **complete and hardware-validated on Apple M5 Pro**. Both HeteroAccel's native `hydroxl_metal` engine (zero-copy `mmap` + Metal `newBufferWithBytesNoCopy:` + single-`MTLCommandBuffer` vectorized `simd_sum` MSL kernels + FP16 GPU KV cache + GPU MoE top-k routing/SwiGLU dispatch) and the orchestrated `metal` adapter (`LlamaCppEngineAdapter`) natively load and execute real **`Qwen3-30B-A3B`** (`qwen3moe`, `IQ4_XS`, 15.33 GiB, 579 tensors) inside 24 GiB unified memory with zero swap thrashing and byte-for-byte deterministic token agreement on greedy decoding.

On identical prompts (`ChatML`, `n_ctx=2048`, `max_new_tokens=64`, `temp=0.0`, 5 sequential runs):
- **`hydroxl_metal` (Optimized, After):** **49.01 tok/s** median decode (`49.21 tok/s` warm median), **119.82 ms** median load time, **388.31 MiB** median process physical footprint (`ri_phys_footprint`), **10.01 tok/s** prompt eval (`3496.31 ms` TTFT due to token-by-token prefill + first-touch kernel IOMMU `mmap` wiring of `~1.7 s` sys time), `0.0 MiB` swap delta.
- **`hydroxl_metal` (Unbatched Baseline, Before):** **2.59 tok/s** median decode, **2.19 tok/s** prompt eval (`15,995.4 ms` TTFT), **40.52 s** wall time, **775.92 MiB** peak footprint -> single-command-buffer batching + `simd_sum` MSL kernels + FP16 GPU KV + GPU MoE routing delivered an **18.92x decode speedup** (`2.59` -> `49.01 tok/s`), **4.58x TTFT speedup**, **8.06x end-to-end wall speedup**, and **2.00x lower process physical footprint**.
- **Standalone `llama.cpp` (`llama-completion` / `llama-bench` Metal baseline):** `88.21 tok/s` decode (`89.42 tok/s` in `llama-bench -n 64`), `328.81 tok/s` batched prompt eval (`584.86 tok/s` in `llama-bench -p 64`), `588.09 ms` load, `312.37 MiB` physical footprint (`15,996.84 MiB` max RSS). Native `hydroxl_metal` achieves **55.6%** of `llama.cpp` Metal decode throughput without using `llama.cpp` compute primitives.

---

## 2. Downloaded Model Provenance & Verification

| Field | Verified Value |
| :--- | :--- |
| Hugging Face Repository | [`bartowski/Qwen_Qwen3-30B-A3B-GGUF`](https://huggingface.co/bartowski/Qwen_Qwen3-30B-A3B-GGUF) |
| Verified Commit Revision | `46f17e079cba70b04390bef39b57d2783e9fd015` |
| Local Path (gitignored) | `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` |
| License | `Apache-2.0` |
| Exact File Size | `16,458,003,104` bytes (`15.33 GiB`) |
| SHA-256 Digest | `725f2602a224a4d04855eddad13d31d9106da1989625f10f7f59f32e7a0d3f41` (matches HF LFS metadata) |
| GGUF Metadata | `general.architecture = qwen3moe`, `41` KV entries, `579` tensors |
| Architecture Geometry | `48` layers, `embd=2048`, `heads=32`, `kv_heads=4`, `head_dim=128`, `ctx=32768`, `vocab=151936`, `128` experts (`8` active/token), `expert_ffn_length=768`, `rope.freq_base=1e6`, ChatML template, `eos_token_id=151645` |
| Tensor Type Histogram | `F32` × 241, `Q8_0` × 48, `Q5_K` × 96, `Q6_K` × 1, `IQ4_XS` × 193 |
| Git Ignore Verification | `/models/`, `build-metal-on/`, `build-metal-off/` excluded in `.gitignore`; zero weights tracked in `git status` |

---

## 3. Architecture & Integration Boundaries

### 3.1 Native `hydroxl_metal` vs Orchestrated `metal` (`LlamaCppEngineAdapter`) vs Standalone `llama.cpp`

HeteroAccel strictly separates engine execution paths and never hides `llama.cpp` behind `hydroxl_metal` or silently falls back to CPU when a GPU backend is selected:

| Backend ID | Engine Family | Execution Path & Contributions |
| :--- | :--- | :--- |
| `hydroxl_metal` | **HeteroAccel Native HydroXL** | Pure HeteroAccel GGUF loader (`GGUFLoader`), cross-platform zero-copy `mmap` (`MmapRegion`), chunked Apple Metal `newBufferWithBytesNoCopy:` unified-memory mapping, native MSL kernels (`MetalTensorOps.mm`), FP16 GPU KV cache, per-head QK RMSNorm + RoPE, GPU top-8 MoE router + active-expert SwiGLU dispatch in a single encoded `MTLCommandBuffer` per forward step. Does **not** call `libllama` / `ggml` during inference. |
| `hydroxl_cpu` | **HeteroAccel Native HydroXL CPU** | Pure HeteroAccel multi-threaded CPU kernels (`HydroXLOps`, `HydroXLDequant`) with direct `QuantTensorView` zero-copy `mmap` matvec (`IQ4_XS`, `IQ4_NL`, `Q5_K`, `Q6_K`, `Q4_K`, `Q8_0`, etc.). |
| `metal` | **Orchestrated `LlamaCppEngineAdapter`** | HeteroAccel orchestrates hardware discovery (`HardwareDetector`), memory preflight, backend scoring (`EngineOrchestrator`), ChatML/budget enforcement (`GenerationBudget`), and lifecycle management, then delegates tensor compute to bundled `llama.cpp` with `-ngl 999`. Refuses GPU claim if `gpuLayersActual() <= 0`. |
| `llama-completion` / `llama-bench` | **Standalone `llama.cpp` Baseline** | Independent upstream Metal Release binaries built directly from `build/_deps/llama_cpp-src` with `-DGGML_METAL=ON`, completely bypassing HeteroAccel runtime/orchestrator code. |

### 3.2 Phase 37 Engineering Contributions

1. **GGUF & Type System (`HydroXLTypes.h`, `GGUFLoader.cpp`, `HydroXLDequant.h/.cpp`):**
   - Added `GGMLType::IQ4_NL` (id `20`, block 32/18 B), `GGMLType::IQ4_XS` (id `23`, super-block 256/136 B), `ModelArch::QWEN3`, `ModelArch::QWEN3MOE`, and Qwen3/MoE hyperparameters (`n_experts`, `n_experts_used`, `expert_ffn_length`, `key_length`, `value_length`, `norm_rms_eps`).
   - Implemented exact GGML-compatible non-linear lookup dequantizers (`dequant_iq4_nl`, `dequant_iq4_xs`, verified `< 1e-6` max abs diff against `libggml`) and stack-free fused dot-product paths (`dot_quant_row`).
2. **Zero-Copy Quantized `mmap` & Qwen3/MoE Forward Pass (`HydroXLModel.h/.cpp`, `HydroXLForwardPass.h/.cpp`, `HydroXLOps.h/.cpp`, `HydroXLKVCache.h/.cpp`):**
   - Added `MmapRegion` and `QuantTensorView` so large/MoE models remain in-place quantized (no F32 expansion explosion from 15.3 GiB -> ~120 GiB).
   - Implemented `head_dim != n_embd / n_heads` support (`128` vs `64` on Qwen3-30B-A3B), per-head QK RMSNorm before RoPE, and MoE top-k softmax routing + active-expert SwiGLU accumulation.
3. **Native Apple Metal Backend (`MetalTensorOps.h/.mm`, `MetalTensorOpsStub.cpp`):**
   - Zero-copy page-aligned `newBufferWithBytesNoCopy:` windows spanning the 15.33 GiB `mmap` region within Apple Metal `maxBufferLength`.
   - Single-`MTLCommandBuffer` encoding per transformer forward step with `simd_sum` MSL kernels (`iq4_xs`, `q5_k`, `q4_k`, `q6_k`, `q8_0`, `q4_0`/`iq4_nl`), GPU FP16 KV cache (`gqa_attention_f16kv`), and GPU MoE routing (`moe_route_topk`, `moe_accum`), plus `HETEROACCEL_METAL_UNBATCHED=1` toggle for before/after profiling.
4. **Compatibility, XNU Memory Accounting & Orchestration (`CapabilityRegistry.cpp`, `ModelValidator.cpp`, `MemoryDetector.cpp`, `EngineOrchestrator.cpp`, `OrchestratorInit.cpp`, `CollaborativeResourceManager.cpp`, `WorkloadPartitioner.cpp`, `src/cli/main.cpp`):**
   - Regenerated `docs/COMPATIBILITY_MATRIX.md` (`8` architectures, `16` quant formats) guarded by `test_p34_model_compat`.
   - Fixed macOS `MemoryDetector::detect()` XNU virtual memory accounting so reclaimable page-cache/purgeable pages (`total - wired - compressor - (internal - purgeable)`) are reflected (`19,132 MiB` available vs stale `9,910 MiB` free+inactive), allowing `adaptive-gpu model validate` to pass on 24 GiB M5 Pro.
   - Added `context_size_override` to `EngineOrchestrator::SelectionRequest` so explicit `--n-ctx` overrides propagate cleanly without truncating default 2048 collaborative contexts.
   - Added `--n-ctx`, `--temp`, `--top-p`, `--chat`, `--no-think`, `--system`, `--greedy`, TTFT/load/eval telemetry, and `TASK_VM_INFO` `phys_footprint` reporting to `adaptive-gpu infer`.

---

## 4. Clean Dual-Build & Full Test Suite Results

| Build Configuration | CMake Flags | Clean Configure | Clean Build | CTest Passed | Failed / Skipped | CTest Elapsed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Metal-ENABLED** (`build-metal-on`) | `-DCMAKE_BUILD_TYPE=Release -DHETEROACCEL_ENABLE_METAL=ON` | `4.66 s` | `30.13 s` | **142 / 142** | `0 / 0` | `128.86 s` |
| **Metal-DISABLED** (`build-metal-off`) | `-DCMAKE_BUILD_TYPE=Release -DHETEROACCEL_ENABLE_METAL=OFF -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=OFF` | `5.24 s` | `30.28 s` | **142 / 142** | `0 / 0` | `129.45 s` |

Both `build-metal-on/adaptive-gpu model validate` and `build-metal-off/adaptive-gpu model validate` exited **`0`** on `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf`, reporting `hydroxl_metal: usable [generates-correctly]` with `[warning] MEMORY_TIGHT (hydroxl): HydroXL needs about 15.69 GiB of 19.20 GiB available`.

---

## 5. Hardware-Validated `Qwen3-30B-A3B` Inference Scenarios (Apple M5 Pro)

All runs executed strictly sequentially on Apple M5 Pro (`hydroxl_metal`, `--chat --no-think --temp 0`, `gpu_used=true`, `fallback=false`, `0.0 MiB` positive swap growth).

### Scenario Telemetry Summary

| Scenario | Backend | `n_ctx` | Prompt / Gen Tokens (Finish) | Load (ms) | Prompt Eval (tok/s) | Decode (tok/s) | Peak Footprint / Engine Mem (MiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Factual QA | `hydroxl_metal` | 2048 | 38 / 89 (`eos`) | `85.70` | `11.13` | `47.62` | `392.27 / 15937.29` |
| 1b. Factual QA (Parity Check) | `metal` (`llama.cpp`) | 2048 | 38 / 89 (`eos`) | `2352.21` | host async* | `77.48` | `334.37 / 15933.78` (`rss 15758.02`) |
| 2. Math Reasoning | `hydroxl_metal` | 2048 | 58 / 364 (`eos`) | `122.29` | `14.42` | `43.22` | `391.30 / 15937.29` |
| 3. Code Generation (C++17) | `hydroxl_metal` | 2048 | 57 / 256 (`max_tokens`) | `117.00` | `14.48` | `45.18` | `388.84 / 15937.29` |
| 4. Long-Form MoE Explanation | `hydroxl_metal` | 2048 | 55 / 320 (`max_tokens`) | `117.59` | `14.31` | `44.31` | `389.28 / 15937.29` |
| 5a. Repeated Identical (Run 1) | `hydroxl_metal` | 2048 | 27 / 46 (`eos`) | `118.15` | `8.10` | `48.05` | `387.31 / 15937.29` |
| 5b. Repeated Identical (Run 2) | `hydroxl_metal` | 2048 | 27 / 46 (`eos`) | `118.79` | `7.77` | `49.42` | `392.86 / 15937.29` |

### Verbatim Generated Responses

- **Scenario 1 — Factual QA** (*"What is the capital of Japan, what island is it on, and what was its historical name before 1868?"*):
  > The capital of Japan is **Tokyo**. It is located on the island of **Honshu**, which is the largest and most populous of Japan's four main islands.
  >
  > Before 1868, Tokyo was known as **Edo**. It was renamed Tokyo ("Eastern Capital") in 1868 during the Meiji Restoration, when the imperial government was established and the capital was moved from Kyoto to Edo.
  *(Byte-for-byte identical output between `hydroxl_metal` and `metal` `llama.cpp`.)*

- **Scenario 2 — Mathematical Reasoning** (*"Solve step by step: A train travels 180 km at 90 km/h and returns the same 180 km at 60 km/h. What is its average speed for the round trip?"*):
  > Total Distance = 180 km + 180 km = 360 km; Going time = 180/90 = 2 hours; Returning time = 180/60 = 3 hours; Total Time = 5 hours; Average Speed = 360 km / 5 hours = **72 km/h** (`finish=eos`).

- **Scenario 3 — C++17 Code Generation** (*"Write a concise C++17 function uint64_t fnv1a_64(std::string_view s) implementing 64-bit FNV-1a hashing and show one static_assert or example call."*):
  > ```cpp
  > #include <string_view>
  >
  > constexpr uint64_t fnv1a_64(std::string_view s) {
  >     constexpr uint64_t FNV_prime = 1099511628211ULL;
  >     constexpr uint64_t FNV_offset = 14695981039377271313ULL;
  >     uint64_t hash = FNV_offset;
  >     for (char c : s) {
  >         hash ^= static_cast<uint64_t>(c);
  >         hash *= FNV_prime;
  >     }
  >     return hash;
  > }
  >
  > static_assert(fnv1a_64("hello") == 11604645224222222223ULL);
  > ```

- **Scenario 5 — Repeated Identical Prompt Determinism (`temp=0.0`):**
  Both Run 1 and Run 2 produced the exact byte-for-byte output (`exact_text_match = true`), stopping cleanly on `eos` (`46` tokens):
  > Unified memory allows both the CPU and GPU to access the same memory space, eliminating the need for explicit data copying between separate memory regions. This simplifies data management and reduces the overhead associated with transferring data between the CPU and GPU.

### Scenario 6 — Context-Length Scaling Within 24 GiB Unified Memory

FP16 KV cache theoretical delta: $2 \times 48 \text{ layers} \times 4 \text{ kv\_heads} \times 128 \text{ head\_dim} \times 2 \text{ bytes} = 98,304 \text{ B/token} = 96 \text{ KiB/token}$ (`384.00 MiB` per `4096` tokens). Measured scaling closely tracks exact theory with `0` swap pressure:

| `n_ctx` | Load (ms) | Decode (tok/s) | CLI Footprint (MiB) | Peak Footprint (MiB) | Engine Mem Est. (MiB) | Swap Delta |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `119.58` | `50.51` | `236.80` | `247.61` | `15793.11` | `<= 0 MiB` |
| `2048` | `157.23` | `50.20` | `381.72` | `392.97` | `15937.29` | `<= 0 MiB` |
| `4096` | `138.47` | `50.50` | `573.38` | `586.69` | `16129.54` | `<= 0 MiB` |
| `8192` | `146.00` | `49.90` | `958.06` | `961.34` | `16514.04` | `<= 0 MiB` |

System-wide macOS `memory_pressure -Q` remained **84% free** at completion.

---

## 6. Cross-Engine Verification Benchmarks (`5` Repetitions Each, `n_ctx=2048`, `n_gen=64`, `temp=0.0`)

Prompt (`35` ChatML tokens): `"Explain in clear engineering terms why unified memory on Apple Silicon eliminates PCIe host-to-device transfers during LLM inference."`

### 6.1 Summary Medians (All 5 Runs) & Cold vs Warm Load

| Metric | `hydroxl_metal` Before Opt (`UNBATCHED=1`) | `hydroxl_metal` After Opt (Default) | HeteroAccel Orchestrated `metal` | Standalone `llama-completion` |
| :--- | :---: | :---: | :---: | :---: |
| Cold Load (Run 1, ms) | `81.33` | `125.62` | `2117.73` | `608.95` |
| Warm Load Median (Runs 2–5, ms) | `119.98` | **`119.68`** | `625.40` | `585.47` |
| Prompt Eval Median (tok/s) | `2.19` | `10.01` | `*` (see note) | **`328.81`** (`llama-bench pp64`: `584.86`) |
| Decode Gen Median (tok/s) | `2.59` | **`49.01`** (warm `49.21`) | `76.15` | **`88.21`** (`llama-bench n64`: `89.42`) |
| TTFT Median (ms) | `15995.40` | `3496.31` | `*` (host async) | `117.53` |
| Total Inference Median (ms) | `40323.00` | `4784.00` | `847.00` | `828.72` |
| Total Wall Clock Median (`time -l`, ms) | `40524.37` | `5025.91` | `1619.30` (run 1: `3086.74`) | `1684.07` |
| Peak Physical Footprint Median (`ri_phys_footprint`, MiB) | `775.92` | `388.31` | `334.31` | `312.37` |
| Max RSS Median (`ru_maxrss`, MiB) | `731.94` | `344.41` | `15989.92` | `15996.84` |
| Swap Growth Delta Across 5 Runs | `0.0 MiB` | `0.0 MiB` | `0.0 MiB` | `0.0 MiB` |

> **\*Measurement Transparency Notes:**
> 1. **Page-cache note:** Because the `15.33 GiB` GGUF resides in macOS's unified buffer cache after verification/warmup, `"Cold Load"` reflects cold process launch without calling `sudo purge`, where OS-level VM page faults still dominate first-touch IOMMU/Metal wiring (`~1.65–1.72 s sys` time per process in `hydroxl_metal`).
> 2. **Orchestrated `metal` prompt timing:** Inside `src/llm/LlamaCppEngine.cpp`, `prompt_eval_ms` measures host-side `llama_decode(prompt_batch)` submission (`4.93–9.13 ms`), which returns before the Metal GPU command buffer completes prefill (`~105 ms` shifts into `generation_ms`, lowering orchestrated decode `76.15` vs standalone `88.21 tok/s`). Use standalone `llama-completion` (`328.81 tok/s`) and `llama-bench -p 64` (`584.86 tok/s`, avg `109.45 ms`, stddev `1.61 ms`) for true GPU-synchronized prefill throughput.

### 6.2 Per-Run Raw Benchmark Measurements (5 Runs Each)

| Engine | Run | Load (ms) | Prompt Eval (tok/s) | Decode (tok/s) | TTFT (ms) | Wall (ms) | Footprint (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hydroxl_metal` Unbatched | 1..5 | `81.33, 118.17, 122.65, 120.38, 119.58` | `2.21, 2.18, 2.18, 2.19, 2.19` | `2.58, 2.58, 2.59, 2.60, 2.59` | `15822.77, 16018.92, 16040.17, 15995.40, 15982.57` | `40407.66, 40752.77, 40566.83, 40407.57, 40524.37` | `775.92, 779.42, 776.49, 774.97, 775.00` |
| `hydroxl_metal` Optimized | 1..5 | `125.62, 119.54, 119.82, 121.73, 119.44` | `10.10, 10.02, 10.01, 9.87, 9.91` | `48.96, 48.78, 49.01, 49.68, 49.41` | `3465.18, 3493.26, 3496.31, 3545.56, 3532.87` | `4997.91, 5025.91, 4996.56, 5054.41, 5040.92` | `389.09, 396.25, 388.31, 387.92, 387.39` |
| Orchestrated `metal` | 1..5 | `2117.73, 621.01, 624.33, 626.47, 628.62` | `(host sync artifact)` | `76.18, 74.86, 77.38, 76.13, 76.15` | `22.26, 18.39, 17.86, 18.44, 18.31` | `3086.74, 1619.30, 1585.94, 1633.22, 1599.02` | `334.45, 334.26, 334.42, 334.29, 334.31` |
| Standalone `llama-completion` | 1..5 | `608.95, 582.85, 596.46, 588.09, 578.95` | `328.81, 327.43, 331.23, 324.25, 333.65` | `90.29, 87.80, 88.97, 88.21, 87.58` | `117.53, 118.28, 116.91, 119.28, 116.32` | `1714.17, 1684.07, 1684.26, 1681.65, 1657.44` | `315.39, 312.37, 312.34, 312.29, 312.45` |

Standalone `llama-bench` (`-ngl 999 -p 64 -n 64 -r 5 -o json`): `pp64` samples `[591.41, 594.69, 585.41, 574.06, 578.74]` -> mean **`584.86 tok/s`** (`109.45 ms`); `tg64` samples `[88.85, 88.54, 88.52, 89.17, 92.04]` -> mean **`89.42 tok/s`** (`715.85 ms`).

---

## 7. Quantitative 744B Model Scalability Engineering Analysis

All figures below distinguish verified single-host runtime components from analytical multi-node scaling projections. **No 744B model or distributed multi-node cluster execution was run or claimed in Phase 37.**

### 7.1 Weight Storage Footprint (`N = 744 × 10^9` Parameters)

| Precision / Quantization | Ideal Bits / Param | Raw Weight Size (`GB`, $10^9$) | Raw Weight Size (`GiB`, $2^{30}$) | Realistic GGUF / Block Metadata Size |
| :--- | :---: | :---: | :---: | :--- |
| **FP16 / BF16** | `16.0` | `1,488.00 GB` | `1,385.81 GiB` | `~1,488 GB` (`1,386 GiB`, norms/headers negligible `< 1 GB`) |
| **INT8 / Q8_0** | `8.0` | `744.00 GB` | `692.90 GiB` | `~790.5 GB` (`736 GiB`) at `Q8_0` (`34 B / 32 = 8.5 bpw`) |
| **6-bit (`Q6_K`)** | `6.0` | `558.00 GB` | `519.68 GiB` | `~610.3 GB` (`568 GiB`) at `Q6_K` (`210 B / 256 = 6.5625 bpw`) |
| **4-bit (`Q4_K_M` / `IQ4_XS`)** | `4.0` | `372.00 GB` | `346.45 GiB` | `~395.3 GB` (`368 GiB`) at `IQ4_XS` (`4.25 bpw`) / `~420 GB` at `Q4_K_M` (`~4.5 bpw` mixed) |
| **3-bit (`Q3_K_M` / `IQ3_XXS`)** | `3.0` | `279.00 GB` | `259.84 GiB` | `~285–325 GB` (`~3.06–3.50 bpw`) depending on `F32`/`Q6_K` attention & router tensors |

### 7.2 KV-Cache & Activation Memory (`B = 1` Batch)

For a representative 744B-class architecture (`L = 128` layers, `GQA kv_heads = 8`, `head_dim = 128`, `d_model = 16,384` if dense or `~8,192` if MoE, FP16 KV):
- **KV cache per token:** $2 \times 128 \times 8 \times 128 \times 2 \text{ B} = 524,288 \text{ B/tok} = 0.50 \text{ MiB/tok}$.
- At `n_ctx = 4,096`: **`2.00 GiB`**. At `n_ctx = 32,768`: **`16.00 GiB`**. At `n_ctx = 131,072`: **`64.00 GiB`** (or halved via FP8/Q8_0 KV quantization).
- **Single-token decode activations & scratch buffers:** `~0.5–2.0 GiB`; prefill microbatch (`n_ubatch = 512`) requires `~4–12 GiB` peak scratch depending on vocab logit materialization (`256k × 512 × 4 B = 512 MiB` before top-k projection).

### 7.3 Single-Host 24 GiB Apple M5 Pro & NVMe Streaming Bandwidth Lower Bound

Can a 744B 4-bit model (`~395 GB` `IQ4_XS`) run on a single `24 GiB` M5 Pro? **Only by out-of-core SSD streaming — never in interactive latency if dense:**
- Peak PCIe Gen4 NVMe sequential read on Apple Silicon: `~6–7 GB/s` (sustained mixed expert random 4 KiB/128 KiB reads are frequently `~2–4 GB/s`).
- **Dense 744B (every weight read per token):** $\ge \frac{395 \text{ GB}}{7 \text{ GB/s}} \approx \mathbf{56.4 \text{ s/token}}$ (`0.018 tok/s` hardware I/O lower bound; random I/O -> `> 100 s/token`), compared to keeping weights in `~300–400 GB/s` unified memory (`~1.0–1.3 s/token` if 400+ GB RAM existed on a single Max/Ultra-cluster host).
- **Sparse MoE 744B (e.g., `~40B` active params per token, `~21.3 GB` at 4.25 bpw):** even reading only active weights from NVMe at `7 GB/s` floors single-token latency at $\ge \mathbf{3.04 \text{ s/token}}$ (`<= 0.33 tok/s`) because cold experts cannot stay pinned inside `24 GiB` (`18 GiB` Metal working set) when `370+ GB` of experts rotate across tokens.

### 7.4 Multi-Node Distributed Placement, Interconnects & HeteroAccel Architecture Mapping

To hold `~395 GB` `IQ4_XS` + `16–64 GiB` KV cache in aggregate GPU/unified memory (targeting `>= 448–512 GB` pooled VRAM with headroom): e.g. `2 × 512 GB` M-series Ultra (`~1 TB`), `6–8 × 80 GB` H100/A100 GPUs, or `8 × 64 GB` / `16 × 32 GB` workstation GPUs.

| Interconnect | Effective Unidirectional BW | 744B **Pipeline Parallel (PP)** Overhead (`128` layers, `B=1`) | 744B **Tensor Parallel (TP=8)** All-Reduce (`2` per layer = `256` per token, `16 KB–32 KB` ring payload) | Verdict |
| :--- | :---: | :--- | :--- | :--- |
| **10 GbE Ethernet** | `~1.1 GB/s`, `50–150 us` RTT | Only hidden state (`~16–32 KB`) once per stage boundary (`7` hops = `< 1 ms`) | `256 × 2 × ~100 us ≈ 51 ms+` pure network RTT latency wall/token | PP-only viable |
| **Thunderbolt 5** | `80 Gb/s` (`120 Gb/s` boost, `~8–10 GB/s` PCIe tunneling), `~10–25 us` | `7` hops `~0.15 ms/token` (negligible!) | `~10–20 ms/token` latency floor across RDMA/IPoTB ring | **PP / hybrid EP strong on Mac clusters** |
| **400 GbE RoCEv2 / InfiniBand NDR** | `~45–50 GB/s`, `1–2 us` RDMA verbs | `< 0.03 ms/token` | `~0.5–1.5 ms/token` (enables full TP + All-to-All MoE EP!) | **TP + EP + PP required for high-throughput prefill** |

**Direct Mapping onto Existing HeteroAccel Abstractions (Honest Implementation Gap Audit):**
1. **`agr::ModelResidencyManager` (`src/model/ModelResidencyManager.h`) & `agr::StreamingEngine` (`src/model/StreamingEngine.h`):** Already implement single-host 3-tier `DISK` $\leftrightarrow$ `WARM (RAM)` $\leftrightarrow$ `HOT (ACCELERATOR)` LRU region eviction and prefetch budgets (`ModelResidencyBudget`, `StreamingTelemetry`), usable immediately for layer-windowed CPU-GPU/NVMe streaming if `StreamingEngine::loadToWarmAsync` uses real direct pointers (it currently retains a Phase 4 dummy read path for opaque `MemoryBlock`, whereas `HydroXLModel`'s `MmapRegion` + Metal `newBufferWithBytesNoCopy:` implements real zero-copy demand paging).
2. **`agr::orchestration::MultiGpuPlanner` (`src/orchestration/MultiGpuPlanner.h/.cpp`):** Already implements single-node `SingleGpu`, `MultiGpuLayerSplit` (layer-range slicing + normalized `tensor_split` proportional to `usable_bytes`), and `CpuGpuHybrid` fallback planning. Note: `HydroXLModel` / `MetalTensorOps` currently execute single-device (`supports_multi_gpu = false`), whereas `LlamaCppEngineAdapter` passes `tensor_split_` for single-host multi-GPU (`supports_multi_gpu = true`).
3. **What is NOT yet implemented (Required for Real 744B Multi-Node Execution):**
   - Distributed TCP/RDMA/Thunderbolt-IP transport & collective primitives (`all_reduce`, `all_gather`, `all_to_all` for MoE EP, KV activation pipeline send/recv).
   - Multi-host topology discovery in `HardwareDetector` (enumerating peer node memory, PCIe/TB5/RDMA links).
   - Remote slice execution inside `CollaborativeExecutionOrchestrator` / `MultiGpuPlanner`.

---

## 8. 4-Tier Validation Classification

| Category | Verified Evidence |
| :--- | :--- |
| **1. Unit-Tested** | `142 / 142` CTest assertions passing (`test_p37_qwen3_moe_and_scalability` IQ4_NL/IQ4_XS `maxAbsDiff < 1e-6`, `qwen3moe` routing, QK RMSNorm, KV sizing, `MmapRegion`, `test_p34_model_compat` registry drift guard, `test_memory_detector`). |
| **2. Successfully Compiled** | Clean Release `build-metal-on` (`HETEROACCEL_ENABLE_METAL=ON`, `30.13 s`) and Clean Release `build-metal-off` (`HETEROACCEL_ENABLE_METAL=OFF`, `30.28 s`), plus standalone `llama.cpp` Release Metal binaries (`llama-completion`, `llama-bench`). |
| **3. Hardware-Validated on Apple M5 Pro** | Real `15.33 GiB` `Qwen3-30B-A3B` (`IQ4_XS`) verified on `hydroxl_metal` (49.01 tok/s decode, 6 scenarios, context lengths `512..8192`, byte-for-byte parity with `metal` `llama.cpp`, 5-run cross-engine benchmarks & before/after 18.92x speedup). |
| **4. Simulated / Analytical / Theoretical** | Multi-vendor CUDA/Vulkan ecosystem mock tests (`test_p36_universal_gpu_ecosystem`); Section 7 `744B` storage, NVMe I/O lower-bound, and multi-node TB5/RDMA/TP/PP/EP scaling projections (not executed at 744B scale). |
