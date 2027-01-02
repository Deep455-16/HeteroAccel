# Phase 39.1 — Test & Cross-Platform Validation Matrix

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Base Commit:** `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c` (branch `main`, uncommitted)  
**Validation Host:** Apple MacBook Pro M5 Pro (`arm64`, macOS `26.5.1` / `25F80`, 24 GiB unified memory, Apple clang `21.0.0`)

---

## 1. Automated Build & CTest Results

| Build Configuration | Command / Flags | Build Result | CTest Result | Elapsed |
|---|---|---|---|---|
| **Release + Metal ON** (`build/`) | `HETEROACCEL_ENABLE_METAL=ON` | Exit `0` | **`145 / 145` passed (`100%`)** | `66.35 s` |
| **Release + Metal OFF** (`build-p391-metal-off/`, removed after test) | `HETEROACCEL_ENABLE_METAL=OFF` | Exit `0` (`[620/620]`) | **`145 / 145` passed (`100%`)** | `65.38 s` |

Zero existing tests were removed, disabled, weakened, or skipped.

---

## 2. `test_p39_1_inference_correctness` Breakdown

Executed in **`1.51 s`** (`METAL=ON`) and **`2.15 s`** (`METAL=OFF`), registered in `tests/CMakeLists.txt` with `TIMEOUT 300`.

| Test Function | Coverage | Result |
|---|---|---|
| `testTokenizerPreRulesAndUnicode` | `qwen2`, `gpt-2`, `llama3`, and SentencePiece pre-tokenizers vs `llama_tokenize` (digits, whitespace/newlines, Unicode/emoji/punctuation, contractions, special tokens, `ignore_merges_`, `</s>` EOG override). | **PASS** (caught & fixed `llama3` `ignore_merges_` on `'12345'`) |
| `testTensorOpsAndQuantParity` | Dequantization + `matvec_quant` + `matmul_quant` (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) vs GGML references; `rms_norm`, `per_head_rms_norm`, `rope_apply_ext` (`NEOX`/`NORM`), GQA `causal_attention` & `causal_attention_batch` (with causal-mask non-leakage check), MoE routing. | **PASS** |
| `testDebugTraceSamplerKvAndTemplates` | `HydroXLDebugTrace` stats & `compareFloatTensors()`, `HydroXLSampler` NaN immunity & deduplicated `repeat_penalty`, `HydroXLKVCache` bounds & `currentSeqLen()`, `formatModelChatPrompt()` (`raw`, `passthrough` anti-double-wrap, `chatml`, `no_think`, `llama3`, `gemma`, `phi3`, `mistral`). | **PASS** |
| `testSyntheticKvIsolationAndBatchParity` | CPU batch-vs-single-token parity (`cos = 1`, `max\|d\| = 0`), independent request reset (zero stale KV contamination), and Metal greedy isolation via public `HydroXLMetalEngineAdapter::run()` vs `HydroXLCpuEngineAdapter::run()` (`match = 1`, `first_tok cpu=177 metal=177`). | **PASS** |
| `testRealQwen3Parity` | Real `Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` parity vs `llama.cpp`: `14/14` exact tokenizer IDs, EOG set (`{128247, 151643, 151645, 151662, 151663, 151664}`), metadata, and first-token logit parity. | **PASS** |

---

## 3. Manual / End-to-End Integration Validation (macOS M5 Pro)

| Check | Engine / Backend | Evidence | Result |
|---|---|---|---|
| 5-prompt ChatML `--no-think` (`--greedy`) | `hydroxl_metal` | `p391_5prompt_after.json` (coherent answers, EOS on greeting/capital/math, valid C++ factorial) | **PASS** |
| 3-prompt default auto-chat w/ `<think>` | `hydroxl_metal` | `p391_5prompt_after.json` (auto-applied GGUF `tokenizer.chat_template`, EOS on greeting/capital, CoT reaches `391`) | **PASS** |
| 2-prompt `--raw` completion | `hydroxl_metal` | `p391_5prompt_after.json` (matches upstream `llama.cpp` raw continuation byte-for-byte) | **PASS** |
| Stage-by-stage `44`-stage numerical trace vs `llama.cpp` `cb_eval` | `hydroxl_cpu` | `p391_hx_stages.json` vs `p391_llama_stages.json` (`0` NaN/Inf, top-5 logits exact rank match, `head_cos = 0.9999050`) | **PASS** |
| Performance-protection check (W-A `35→64`) | `hydroxl_metal` | 3-rep mean `166.27 tok/s` prefill / `78.79 tok/s` decode (vs P39 `158.23 / 75.47`) | **PASS** |
| Performance-protection check (W-D `35→16`) | `hydroxl_cpu` | rep 1 `63.56 tok/s` prefill / `62.70 tok/s` decode (vs P39 P1 `54.24 / 50.64`) | **PASS** |

---

## 4. Cross-Platform Validation Matrix (7 Evidence Levels)

Status legend: **Yes** = verified in Phase 39.1 or preserved from Phase 39 as noted; **No** = not verified (hardware or toolchain absent on this host).

| Platform / Backend | Implemented | Compiled | Unit-Tested | Integration-Tested | CI-Validated | Physically Hardware-Validated | Performance-Benchmarked |
|---|---|---|---|---|---|---|---|
| **macOS Apple Silicon — `hydroxl_metal`** | Yes | Yes (`METAL=ON`) | Yes (`145/145`) | Yes (Qwen3-30B-A3B 5-prompt + W-A) | Preserved (prior CI) | **Yes** (M5 Pro, 24 GiB) | **Yes** (W-A check: `166.27 / 78.79 tok/s`) |
| **macOS Apple Silicon — `hydroxl_cpu`** | Yes | Yes (`METAL=ON` & `OFF`) | Yes (`145/145`) | Yes (44-stage trace vs `llama.cpp` + W-D) | Preserved (prior CI) | **Yes** (M5 Pro, 15 cores) | **Yes** (W-D check: `63.56 / 62.70 tok/s`) |
| **Vulkan (`hydroxl_vulkan`)** | Yes (Phase 39.1 fixes in `HydroXLEngineAdapter.cpp`) | No (no Vulkan SDK/`glslc` on macOS host) | Static GLSL contract tests only (`test_p39`) | No | Preserved (prior CI) | **No** (no Vulkan GPU/SDK on host) | **No** |
| **NVIDIA CUDA** | Yes (existing) | No (no `nvcc` on macOS host) | No | No | Preserved (`ubuntu-24.04` `nvcc 12.6` in `.github/workflows/ci.yml`) | **No** | **No** |
| **Windows / Linux x86-64 CPU (Intel/AMD)** | Yes (portable C++17 + runtime ISA dispatch) | No on this host (`METAL=OFF` verified on macOS `arm64`) | No on x86-64 | No on x86-64 | Preserved (prior CI) | **No** | **No** |
| **AMD ROCm/HIP** | Interface/planned only | No | No | No | No | **No** | **No** |

No validation claim is made for Windows, Linux, Vulkan GPU, CUDA GPU, or ROCm hardware that was not physically available.
