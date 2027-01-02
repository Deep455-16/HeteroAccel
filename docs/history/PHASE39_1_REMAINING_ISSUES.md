# Phase 39.1 — Remaining Issues & Honest Limitations

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Base Commit:** `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c` (branch `main`, uncommitted)  
**Overall Phase 39.1 Status:** **PARTIALLY COMPLETE** (all correctness & reference-parity objectives **COMPLETE and physically verified on macOS Apple Silicon M5 Pro Metal + CPU**; cross-platform physical hardware validation on Vulkan, CUDA, Linux, and Windows x86-64 remains unavailable on this development host).

---

## 1. Open Items & Limitations

| ID | Item | Classification | Details & Impact |
|---|---|---|---|
| **R-1** | **Per-layer GPU stage tracing on `HydroXLMetalEngineAdapter`** | Not implemented | `HydroXLDebugTrace` is wired directly into `HydroXLForwardPass::forward()` and `forwardBatch()` (`hydroxl_cpu`). `adaptive-gpu infer --debug-stages` runs the portable CPU stage trace (releasing live `engine.reset()` first to keep peak memory low). Direct per-layer GPU buffer readback inside `HydroXLMetalEngineAdapter` is not yet wired; Metal correctness is currently verified via end-to-end greedy parity vs `hydroxl_cpu` and `llama.cpp` Metal plus `test_p38` logit-diff checks (`max|d| = 0.000114`). |
| **R-2** | **Direct top-8 MoE expert-ID comparison against `llama.cpp` `cb_eval`** | Partially verified | HydroXL recorded exact top-8 expert IDs and normalized weights at layers `0`, `24`, and `47` (sums = `1.00000`), and `ffn_moe_out` matched `llama.cpp` closely (`cos = 0.99996`, `0.99051`, `0.99756`). Our standalone `p391_stage_compare` harness did not yet extract `llama.cpp`'s internal `ffn_moe_topk` integer indices per layer to assert exact `8/8` expert-ID overlap across all 48 layers. |
| **R-3** | **Physical Vulkan GPU validation (`hydroxl_vulkan`)** | Blocked (missing host SDK/GPU) | Phase 39.1 fixed three structural bugs in `HydroXLVulkanEngineAdapter` (`embedToken()`, quantized/tied `output.weight` via `uploadLayerMat`, Qwen3 per-head `attn_q_norm`/`attn_k_norm`). However, this macOS host has no Vulkan SDK, `glslc`, or `vulkaninfo`, so the adapter changes are **not yet compiled or physically GPU-validated** on a Vulkan device. |
| **R-4** | **Physical CUDA / Linux / Windows x86-64 validation** | Blocked (missing hardware) | Shared code remains portable C++17 and `METAL=OFF` builds/passes `145/145` on macOS `arm64`, but physical CUDA, Intel/AMD x86-64 CPU, and ROCm validation require external CI/hardware runners. |
| **R-5** | **Minor residual floating-point drift across 48 MoE layers** | Known numerical behavior | `layer 0` matches `llama.cpp` to `rel_L2 <= 0.00003` (`attn`) / `0.00117` (`ffn_moe_out`); cumulative Q8_0 activation/FMA rounding yields `rel_L2 = 0.01531` (`head_cos = 0.9999050`) on final `result_output` logits, preserving `5/5` top-5 token rank order and generating byte-for-byte identical long greedy outputs (`64/64` tokens on C++ factorial, `48/48` on raw arithmetic). Minor divergence on near-tie tokens at depth 25+ (e.g. CPU explanation prompt) is expected for quantized MoE inference. |
| **R-6** | **Pre-existing non-fatal compiler warnings** | Low priority | Unused local timing variables in `src/hydroxl/HydroXLEngine.cpp` (`t0`, `t_start`, `t_tok0`, `t_tok1`), unused `model_path` in `ExecutionGraphBuilder.cpp`, and CMake duplicate-library linker warnings remain untouched to keep the Phase 39.1 diff minimal. |
| **R-7** | **Remaining Phase 39 performance gaps (out of scope for Phase 39.1)** | Deferred | Metal prefill gap vs `llama.cpp` (especially Workload B `~198 tok/s` vs `~798–859 tok/s` in grouped MoE prefill) remains a Phase 39 performance item; Phase 39.1 deliberately avoided speculative kernel edits. |

---

## 2. Preserved Artifacts & Non-Modifications

- **Phase 40:** NOT started.
- **Git mutations:** NONE (`HEAD` remains `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c` on `main`; no commits, pushes, resets, or cleans).
- **Preserved files:** `docs/COMPATIBILITY_MATRIX.md`, `docs/benchmarks/phase38_qwen30b_mac.json`, `docs/benchmarks/phase39_qwen30b_mac.json`, `docs/phases/PHASE39_*.md`, and `profiles/performance.json` untouched.
- **API / threshold invariants preserved:** `HETEROACCEL_VERSION_STRING == "0.36.0"`, `MemoryTelemetry::assessFeasibility` thresholds (`32`/`8`/`0`), and `OrchestratorInit` default `hydroxl_vulkan` quant types `{0, 1, 7, 8}`.
