# Phase 35 & 35A — HydroXL Native Engine & Runtime Correctness / Performance Audit Report

**Project:** HeteroAccel — Unified Collaborative Multi-Engine Inference Runtime  
**Phase:** 35 & 35A (HydroXL Native Engine Optimization + Runtime Correctness & Performance Audit)  
**Platform:** Windows 10.0.26200 (x86_64), MSVC 19.50 (Visual Studio 2022 Release)  
**Hardware Validated:** 12th Gen Intel Core i5-1235U (10 physical cores / 12 logical processors, 16,108 MB RAM) + Intel Iris Xe Graphics (Vulkan 1.4, 8,054 MB shared device-local memory)  
**Model Under Test:** `D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (`491,400,032` bytes, `qwen2`, 24 layers, `n_embd=896`, `n_heads=14`, `n_kv_heads=2`, `n_ff=4864`, `vocab=151,936`, `Q4_K_M`)  
**Regression Suite:** **139 / 139 CTest targets passed (`0 failed, 0 skipped`)**

---

## 1. Root Causes Identified

### 1.1 HydroXL Performance Bottlenecks (Previously `14,516 ms` in Collaborative CLI; `4,881.09 ms` TTFT & `5.67 tok/s` Decode)
Profiling and code audit of `src/hydroxl/` and `src/orchestration/HydroXLEngineAdapter.cpp` identified five concrete bottlenecks:

1. **Redundant Non-Final Prefill LM-Head Projection (`~78%` of prefill compute wasted):**
   - In `HydroXLForwardPass::forward` and `HydroXLVulkanEngineAdapter::forward_token`, every prompt token $t \in [0, P-2]$ during prefill executed Step 3 (`output_norm`) and Step 4 (`lm_head` `matvec` over `[vocab_size=151,936, n_embd=896]` = `136,134,656` F32 multiply-adds = `544.54 MB` weight read per token), even though only the final prompt token $t = P-1$ produces logits used for sampling the first generated token.
   - Across a 32-token prompt, `31 × 544.54 MB = 16.88 GB` of F32 LM-head traffic was computed and discarded.
2. **Oversized CPU Thread-Pool Dispatch Threshold (`kParallelThresholdElems = 1u << 20`):**
   - In `src/hydroxl/HydroXLOps.cpp`, `matvec` only dispatched rows across the hardware thread pool when `rows * cols >= 1,048,576`.
   - For `Qwen2.5-0.5B` (`n_embd = 896`, `q_dim = 896`, `kv_dim = 128`), all four attention projections in every layer fell below `1,048,576` elements (`attn_q = 802,816`, `attn_k = 114,688`, `attn_v = 114,688`, `attn_output = 802,816`) and therefore executed **single-threaded on one CPU core** across all 24 layers (`96` matrix-vector multiplications per token).
3. **Wasted Post-Final-Token Transformer Forward Pass in Decode Loop:**
   - In `HydroXLEngine.cpp`, `HydroXLCpuEngineAdapter::run_stream`, and `HydroXLVulkanEngineAdapter::run_stream`, after sampling the last requested token `i == max_new - 1`, the loop unconditionally executed one extra full transformer forward pass whose logits were never sampled.
4. **Per-Head Transcendental Recomputation in RoPE (`rope_apply_ext`):**
   - Inside `rope_apply_ext` (`src/hydroxl/HydroXLOps.cpp`), `std::pow`, `std::cos`, and `std::sin` were evaluated inside the `for (uint32_t h = 0; h < n_heads; ++h)` loop, recomputing identical trigonometric rotation factors 14 times per token per layer for Q heads and 2 times for K heads.
5. **Duplicate CPU F32 Weight Retention After Vulkan Upload:**
   - In `HydroXLVulkanEngineAdapter::initialize`, after uploading all 24 layer weight tensors, `output_norm`, and `output.weight` into Vulkan buffers, `HydroXLModel` retained the host-side `std::vector<float>` copies (`~1.89 GB`), causing `hydroxl_vulkan` steady-state RSS to remain inflated.

---

### 1.2 Memory Budget Enforcement (`--memory-budget-mb 2500` Termination & Single-Engine Peak Estimation)
Auditing `CollaborativeResourceManager`, `WorkloadPartitioner`, and `CollaborativeExecutionOrchestrator` identified four defects:

1. **Missing Pre-Allocation Memory Budget Gate in `acquireEngine`:**
   - `CollaborativeResourceManager::acquireEngine` evicted existing heavy engines when `memory_constrained_mode` was active, but never verified that `current_resident_bytes_ + estimated_engine_bytes <= effectiveBudgetBytes()` before invoking `orch.create_engine(...)`.
   - When `--memory-budget-mb 2500` was specified, `hydroxl_cpu` (`2,657 MB` estimated F32 footprint) was still initialized and allocated `~2.54 GB` of F32 weights in violation of the `2,500 MB` budget.
2. **Unreset Per-Session Peak Residency & Budget-Unaware Single-Engine Routing:**
   - `peak_resident_bytes_` was not reset at the start of a new `execute()` session, and `WorkloadPartitioner` assigned `SIMPLE_FACTUAL_QA` to `HydroXL` (`2,657 MB`) even when `hydroxl_estimated_bytes > effectiveBudgetBytes()` while quantized `llama.cpp` (`~638 MB`) fit easily within the budget.
3. **Unsubstituted Fallback Masking on True Memory Exhaustion:**
   - If both neural engines (`HydroXL` and `llama.cpp`) failed due to `"Memory budget exceeded"`, cross-engine fallback previously included `colibri_cpu` as a backup candidate for neural generation tasks, which could mask an out-of-budget error with a static analyzer summary instead of returning a controlled memory-budget failure.
4. **Missing Cancellation & Time-Budget Polling During Prompt Prefill:**
   - `HydroXLCpuEngineAdapter::run_stream` and `HydroXLVulkanEngineAdapter::run_stream` polled `req.cancel_flag` and `deadline.expired()` only in the decode loop, not during multi-token prompt prefill.

---

### 1.3 Collaborative Response Quality (`GQA 7:1` Leak & Verification Semantics)
1. **Unconditional GGUF Metadata Injection in Collaborative Runs:**
   - In `src/colibri/ColibriEngine.cpp` (Section 5), whenever a GGUF model with `n_heads > n_kv_heads` was loaded (e.g., `Qwen2.5-0.5B` with `14 / 2 = 7:1` GQA), `ColibriEngine::analyze` appended `"Model uses Grouped-Query Attention (GQA 7:1), reducing KV-cache bandwidth and memory footprint by 7x."` to `rep.key_findings` regardless of whether the prompt asked about model architecture or an unrelated algorithm (e.g., binary search or nested loops).
   - Additionally, line 483 checked `lower` (which concatenated `query + upstream_context`) for `"float"` / `"quant"`, allowing upstream text to trigger unrelated numerical precision claims.
2. **Missing Off-Topic & Unverified Benchmark Claim Rejection:**
   - `ColibriVerifier::verifyReport` and `ResultFusionEngine::fuse` did not filter off-topic model metadata claims or unverified `"benchmark-verified"` / `"measured speedup"` claims into `rejected_claims`.
3. **Missing Explicit Verification Level Semantics & Confidence Calibration:**
   - `FusionReport` reported a boolean `validation_passed` without distinguishing `ANALYZED`, `CROSS_ENGINE_VALIDATED`, `TEST_VERIFIED`, and `BENCHMARK_VERIFIED`, and did not cap `overall_confidence` when unresolved cross-engine disagreements remained.

---

### 1.4 Orchestration Concurrency (`ConcurrentWave=YES/NO`)
- `WorkloadPartitioner` previously computed `memory_constrained_mode` from the sum of all three engines in `ModelMemoryProfile` rather than the actual Wave 0 concurrent footprint, and did not emit an explicit `budget_warnings` notice explaining why `ConcurrentWave=NO` (sequential model swapping) was selected when memory-constrained.

---

## 2. Code Changes Implemented

| File | Summary of Changes |
| :--- | :--- |
| `src/hydroxl/HydroXLOps.cpp` | Lowered `kParallelThresholdElems` from `1u << 20` (`1,048,576`) to `1u << 16` (`65,536`) so Qwen2.5-0.5B attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_output`) execute multi-threaded across all CPU cores; hoisted RoPE `(cos, sin)` precomputation out of the per-head loop in `rope_apply_ext`. |
| `src/hydroxl/HydroXLForwardPass.h` / `.cpp` | Added `bool compute_logits = true` parameter to `HydroXLForwardPass::forward(...)`; when `false` (on non-final prefill tokens `0 .. P-2`), skips final `rms_norm`, `lm_head` `matvec` (`151,936 × 896`), and `final_logit_softcap` while updating all 24 layers' KV caches identically. |
| `src/hydroxl/HydroXLModel.h` / `.cpp` | Added `HydroXLModel::releaseUploadedGpuWeights()` to release duplicate host F32 layer, `output_norm`, and `lm_head` vectors after `HydroXLVulkanEngineAdapter` uploads them to Vulkan device buffers. |
| `src/hydroxl/HydroXLEngine.cpp` | Updated prefill loop to pass `compute_logits = (pi + 1 == prompt_tokens.size())` and guarded decode forward pass with `if (i + 1 < max_new)`. |
| `src/orchestration/IInferenceEngine.h` | Added `prompt_eval_ms`, `generation_ms`, `ttft_ms`, and `prompt_tokens_per_second` to `InferenceResult`. |
| `src/orchestration/HydroXLEngineAdapter.h` / `.cpp` | Added `compute_logits` parameter to `HydroXLVulkanEngineAdapter::forward_token`; called `model_->releaseUploadedGpuWeights()` after Vulkan upload; added prefill cancellation/deadline checks, non-final prefill `compute_logits=false`, `if (i + 1 < max_new)` decode guard, and TTFT/prefill/decode throughput metrics to both CPU and Vulkan adapters. |
| `src/orchestration/LlamaCppEngineAdapter.cpp` | Populated `prompt_eval_ms`, `generation_ms`, `ttft_ms`, and `prompt_tokens_per_second` in `InferenceResult`. |
| `src/collaboration/CollaborativeTypes.h` | Added `VerificationLevel` enum (`ANALYZED`, `CROSS_ENGINE_VALIDATED`, `TEST_VERIFIED`, `BENCHMARK_VERIFIED`), `verificationLevelToString()`, `test_verified` / `benchmark_verified` / timing fields on `IntermediateResult`, `verification_level` on `FusionReport`, and `plan_estimated_peak_bytes` on `ResourceCoordinationTelemetry`. |
| `src/collaboration/CollaborativeResourceManager.h` / `.cpp` | Added `beginExecutionSession()` to reset `peak_resident_bytes_` and evict over-budget resident engines; accounted for tied embeddings (`output.weight` absent) in `estimateModelMemory`; enforced `current_resident_bytes_ + estimated_engine_bytes <= budget` before engine creation in `acquireEngine`; recorded `plan_estimated_peak_bytes` in `telemetrySnapshot`. |
| `src/collaboration/WorkloadPartitioner.cpp` | Routed `SIMPLE_FACTUAL_QA` to quantized `llama.cpp` when `hydroxl_estimated_bytes > effectiveBudgetBytes()` and `llamacpp_estimated_bytes <= effectiveBudgetBytes()`; computed Wave 0 concurrent footprint from scheduled Wave 0 tasks and emitted an explicit `budget_warnings` explanation when sequential model swapping (`ConcurrentWave=NO`) is required. |
| `src/collaboration/CollaborativeExecutionOrchestrator.cpp` | Called `resource_mgr_.beginExecutionSession()` at execution start; propagated prefill/TTFT/generation timing into `IntermediateResult`; prevented `colibri_cpu` from masking neural `"Memory budget exceeded"` failures; added `Verification Level` and planned peak residency to `formatTelemetryReport()`. |
| `src/colibri/ColibriEngine.cpp` | Checked `query_lower` (excluding `upstream_context`) for floating-point/quantization triggers and restricted GGUF/GQA metadata emission during collaborative runs (`!upstream_context.empty()`) to queries that explicitly ask about model/GGUF/GQA/attention/KV-cache metadata. |
| `src/collaboration/ColibriVerifier.cpp` | Rejected off-topic GQA/GGUF model metadata claims into `ver.rejected_claims` when the user query does not ask about model architecture. |
| `src/collaboration/ResultFusionEngine.cpp` | Filtered off-topic GQA/GGUF claims and unsubstantiated `"benchmark-verified"` / `"measured speedup"` claims (when `!t.output.benchmark_verified`) into `report.rejected_claims`; computed `VerificationLevel` and calibrated `overall_confidence` (`<= 0.65` on unresolved disagreements). |
| `tests/orchestration/test_p35_runtime_audit.cpp` & `tests/CMakeLists.txt` | Added 139th CTest target (`test_p35_runtime_audit`, 82 assertions across all 9 required audit categories). |

---

## 3. Before / After Benchmark Comparison (`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`)

### 3.1 Side-by-Side Single-Backend Benchmark (`heteroaccel-bench.exe`, `prompt_tokens=32`, `gen_tokens=32`, `temperature=0`, `runs=3`, `warmup=1`)

Baseline numbers are from the committed Phase 29 benchmark on the same machine (`docs/benchmarks/p29_after_i5-1235U_IrisXe.json`). Post-Phase-35 numbers were measured live via `.\build\Release\heteroaccel-bench.exe --model D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`:

| Backend | Metric | Before (Phase 29 Baseline) | After (Phase 35 Measured) | Improvement / Delta |
| :--- | :--- | ---: | ---: | :--- |
| **`hydroxl_cpu`** | First-Token Latency (`ttft_ms`, 32 tok) | `4,881.09 ms` | **`1,579.99 ms`** | **3.09x faster TTFT** (`-67.6%`) |
| **`hydroxl_cpu`** | Prompt Processing (`prompt tok/s`, 32 tok) | `6.56 tok/s` | **`20.25 tok/s`** | **3.09x higher prompt tok/s** |
| **`hydroxl_cpu`** | Generation Throughput (`decode_tps`) | `5.67 tok/s` | **`15.18 tok/s`** (max `15.55`) | **2.68x higher decode tok/s** |
| **`hydroxl_cpu`** | End-to-End Throughput (`e2e_tps`) | `2.99 tok/s` | **`8.91 tok/s`** | **2.98x higher E2E tok/s** |
| **`hydroxl_cpu`** | Context Scaling TTFT (`prompt=16`) | `2,917.88 ms` | **`778.38 ms`** | **3.75x faster** |
| **`hydroxl_cpu`** | Context Scaling TTFT (`prompt=64`) | `10,821.00 ms` | **`3,092.57 ms`** | **3.50x faster** |
| **`hydroxl_cpu`** | Context Scaling TTFT (`prompt=256`) | `44,648.40 ms` | **`13,825.60 ms`** | **3.23x faster** |
| **`hydroxl_cpu`** | Peak Process RSS (`peak_rss_mb`) | `2,566.65 MB` | **`2,566.84 MB`** | Unchanged (full F32 resident) |
| **`llama_cpu`** | First-Token Latency (`ttft_ms`, 32 tok) | `365.41 ms` | **`360.62 ms`** | `88.74 prompt tok/s` |
| **`llama_cpu`** | Generation Throughput (`decode_tps`) | `55.66 tok/s` | **`56.05 tok/s`** | `Peak RSS = 532.03 MB` |
| **`llama_vulkan`** | First-Token Latency (`ttft_ms`, 32 tok) | `122.83 ms` | **`122.98 ms`** | `260.20 prompt tok/s` |
| **`llama_vulkan`** | Generation Throughput (`decode_tps`) | `48.94 tok/s` | **`47.88 tok/s`** | `Peak RSS = 1,259.09 MB`, `VRAM = 1,042.8 MB` |
| **`hydroxl_vulkan`** | Model Load Time (`load_ms`) | `3,005.38 ms` | **`1,993.87 ms`** | **1.51x faster load** |
| **`hydroxl_vulkan`** | First-Token Latency (`ttft_ms`, 32 tok) | `5,805.34 ms` | **`5,119.65 ms`** | **1.13x faster TTFT** |
| **`hydroxl_vulkan`** | Steady-State RSS After Load (`rss_after_load_mb`) | `4,433.30 MB` | **`2,539.36 MB`** | **`-1,894 MB` host RAM freed** post-upload |

**Greedy Token Equivalence (`token_agreement`):**
- `hydroxl_cpu_vs_llama_cpu`: `12/12` natural prompt prefix match, `32/32` synthetic prompt match.
- `hydroxl_vulkan_vs_llama_vulkan`: `12/12` natural prompt prefix match, `32/32` synthetic prompt match.

---

### 3.2 Collaborative CLI Execution Telemetry Before vs. After Phase 35/35A

Query: `adaptive-gpu collaborate --model D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --prompt "Analyze the time and space complexity of binary search on a sorted array" --max-tokens 32`

| Metric | Observed Before (Phase 34 Audit) | After Phase 35/35A (Parallel Wave: `ConcurrentWave=YES`) | After Phase 35/35A (Sequential: `--sequential`) |After Phase 35/35A (`--memory-budget-mb 2500`) |
| :--- | ---: | ---: | ---: | ---: |
| **HydroXL CPU Task 1 Time** | `14,516.00 ms` | **`8,118.63 ms`** (parallel w/ Vulkan) | **`7,262.59 ms`** (**2.00x faster**) | Routed to `llamacpp_cpu` (`1,796.21 ms`) |
| **llama.cpp Vulkan Task 2 Time** | `2,208.00 ms` | `10,567.18 ms` (contended w/ 12-thread CPU) | `5,772.36 ms` (includes ChatML template) | `5,615.85 ms` |
| **Colibri CPU Task 3 Time** | `132.00 ms` | **`120.36 ms`** | **`112.58 ms`** | **`101.12 ms`** |
| **Total Wall-Clock Execution Time** | `~16,856 ms` | **`10,756.31 ms`** | **`13,185.96 ms`** | **`7,549.59 ms`** |
| **Concurrent Wave Executed** | `NO` | **`YES`** (`MemoryConstrainedSwap=NO`) | `NO` (`--sequential` flag) | `NO` (`MemoryConstrainedSwap=YES`) |
| **Effective Memory Budget / Avail RAM** | `2,076 MB / 2,595 MB` | `3,282 MB / 4,103 MB` | `3,205 MB / 4,007 MB` | **`2,500 MB / 6,502 MB`** |
| **Estimated Peak Resident** | `2,657 MB` | `3,303 MB` (both resident) | `3,303 MB` | **`646 MB`** (HydroXL rejected pre-load) |
| **Actual / Peak Process RSS** | `1,235 MB / 2,597 MB` | `3,732 MB / 3,745 MB` | `3,731 MB / 3,745 MB` | **`1,245 MB / 1,258 MB`** |
| **Verification Level** | *(not distinguished)* | **`CROSS_ENGINE_VALIDATED`** | **`CROSS_ENGINE_VALIDATED`** | **`CROSS_ENGINE_VALIDATED`** |
| **Contains unrelated `GQA 7:1`?** | **YES (Defect)** | **NO (Fixed)** | **NO (Fixed)** | **NO (Fixed)** |

---

## 4. Memory Behavior Analysis

1. **Why Estimated Peak Resident was `2,657 MB` vs. Peak Process RSS `2,597 MB` and Final RSS `1,235 MB` in Phase 34:**
   - `HydroXL` dequantizes all GGUF weights to dense F32 on load (`token_embd` + 24 transformer blocks + `48 MB` KV cache = `~2,538–2,601 MB` actual process RSS; `MemoryEstimator` predicts `2,657 MB`, within `2.15%` of actual peak RSS).
   - In memory-constrained sequential execution (`MemoryConstrainedSwap=YES`), `HydroXL` loads in Wave 0 Task 1 (driving OS `Peak Process RSS` to `~2,597 MB`), is then **evicted** by `CollaborativeResourceManager` (`releaseEngine`), and `llama.cpp` loads quantized weights (`~638 MB` host + Vulkan shared-memory buffers = `1,235 MB` current process RSS at completion).
2. **Why `--memory-budget-mb 2500` Hung/Required Termination Previously and How It Behaves Now:**
   - Previously, `acquireEngine` did not compare `estimated_engine_bytes` (`2,657 MB`) against `effectiveBudgetBytes()` (`2,500 MB`) prior to engine creation, loading `2.54 GB` of F32 weights despite the `2,500 MB` limit and running slow unoptimized prefill.
   - Now, `acquireEngine` immediately rejects `hydroxl_cpu` before allocation (`Memory budget exceeded for 'hydroxl_cpu': estimated footprint (2657 MB) exceeds effective RAM budget (2500 MB)`), `executeSingleTask` falls back to `llamacpp_cpu` (`638 MB <= 2,500 MB`), and the entire run finishes in `7,549.59 ms` with `Peak Process RSS = 1,258 MB` (well below `2,500 MB`).
   - If the budget is smaller than **all** neural engines (e.g., `400 MB`, verified in `test_p35_runtime_audit` Test 1A), `execute()` fails cleanly in `< 50 ms` with `"Memory budget exceeded..."` and never hangs or substitutes Colibri static analysis for neural generation.
3. **Single-Engine Factual Query Memory Estimation (`What is the capital of France?`):**
   - When effective RAM budget `>= 2,657 MB` (`Available RAM = 5,178 MB`, budget `4,142 MB`), `SIMPLE_FACTUAL_QA` runs on `HydroXL` CPU in `4,527.27 ms` (`Est Peak Resident = 2,657 MB`, `Actual Process RSS = 2,538 MB`, `Peak Process RSS = 2,601 MB`, output: `"The capital of France is Paris."`, `Verification Level: ANALYZED`).
   - When `--memory-budget-mb 2500` is active (or available RAM is low), `WorkloadPartitioner` routes `SIMPLE_FACTUAL_QA` directly to quantized `llama.cpp` (`Est Peak Resident = 638 MB`, `Actual Process RSS = 1,215 MB`, `Peak Process RSS = 1,246 MB`, `Budget Notice: HydroXL F32 footprint exceeds effective RAM budget; routed to quantized llama.cpp`).
   - For `MODEL_METADATA_INSPECTION`, `Est Peak Resident` reports Colibri's single-engine footprint (`8 MB`).

---

## 5. Collaborative Response Quality & Verification Semantics

### 5.1 Elimination of Unrelated `GQA 7:1` Claims on Algorithmic Queries
- **Verified Live Output (`adaptive-gpu collaborate --prompt "Analyze the time and space complexity of binary search on a sorted array"`):**
  ```text
  2. Complexity, Optimization & Verification (Colibri):
     - Binary search runs in O(log N) time and O(1) iterative auxiliary space on sorted inputs.
     - Cross-engine verification completed on upstream intermediate outputs (454 bytes inspected).
     - Optimization: Compute mid = lo + (hi - lo) / 2 to avoid overflow; verify empty array, 1-element, and not-found (-1) boundary cases.

  3. Validation & Fusion Summary:
     - Validation Status: VERIFIED (Confidence: 87%)
     - Verification Level: CROSS_ENGINE_VALIDATED
     - Findings Deduplicated: 9 raw -> 6 unique
  ```
- When the query explicitly asks for model/GGUF/GQA inspection (`"Inspect GGUF model metadata and GQA attention architecture"`), `Grouped-Query Attention (GQA 7:1)` is preserved (`test_p35_runtime_audit` Test 5).

### 5.2 Verification Level Semantics
- `ANALYZED`: Single-engine execution or multi-engine execution with an unresolved disagreement (confidence capped at `<= 0.65`).
- `CROSS_ENGINE_VALIDATED`: At least two distinct engines completed and passed validation with zero unresolved disagreements.
- `TEST_VERIFIED`: At least one validated task carries executable test verification (`test_verified = true`) with zero unresolved disagreements.
- `BENCHMARK_VERIFIED`: At least one validated task carries actual measured benchmark verification (`benchmark_verified = true`); unsubstantiated `"benchmark-verified"` or `"measured speedup"` text claims without `benchmark_verified == true` are rejected into `fusion.rejected_claims`.

---

## 6. Remaining Architectural & Hardware Limitations

1. **HydroXL F32 In-Memory Weight Representation vs. Quantized `llama.cpp`:**
   - While Phase 35 improved `hydroxl_cpu` prefill TTFT by **3.09x** and decode throughput by **2.68x**, `HydroXL` still dequantizes GGUF weights to F32 at model load time (`~2.54 GB` RSS for a 0.5B model vs. `532 MB` for `llama_cpu` Q4_K_M), making `hydroxl_cpu` memory-bandwidth bound (`~7.46 GB/s` lower-bound weight traffic vs. `19.70 GB/s` host triad bandwidth) compared to quantized `llama_cpu` (`56.05 tok/s`) and `llama_vulkan` (`47.88 tok/s`).
2. **Intel Iris Xe Integrated GPU Shared Memory Contention:**
   - Because Intel Iris Xe Graphics shares system DRAM with the host CPU, running `hydroxl_cpu` (12 CPU threads saturating DRAM bandwidth) concurrently with `llamacpp_vulkan` in Wave 0 (`ConcurrentWave=YES`) increases `llamacpp_vulkan` latency from `5.77 s` to `10.57 s`, even though overall Wave 0 wall-clock time (`10.76 s`) is faster than sequential execution (`13.19 s`).
3. **CUDA Hardware Availability:**
   - No physical NVIDIA GPU is installed on this host (`nvcuda.dll` absent); CUDA paths remain software- and contract-tested (`pending_hardware`).
