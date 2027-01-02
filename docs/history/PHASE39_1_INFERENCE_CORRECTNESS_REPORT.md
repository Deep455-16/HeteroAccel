# Phase 39.1 — Inference Correctness Report

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Base Commit:** `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c` (branch `main`, uncommitted)  
**Model Under Test:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB`, SHA-256 `725f2602a224a4d04855eddad13d31d9106da1989625f10f7f59f32e7a0d3f41`)  
**Validation Date:** 2026-12-26

---

## 1. Root Cause Summary

1. **Primary cause of repetitive/incoherent generation:** `adaptive-gpu infer` previously passed raw text (`use_chat = false`, `parse_special = false`) to `Qwen3-30B-A3B-IQ4_XS.gguf`, which is an instruction-tuned model carrying a ChatML `tokenizer.chat_template`. Both HydroXL and upstream `llama.cpp` generate the exact same repetitive continuation under raw prompting (`" Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied"`).
2. **Real runtime, tokenizer, sampler, KV-cache, SDK, and Vulkan-adapter bugs** discovered during audit were fixed minimally and backed by automated regression tests (Section 2).
3. **Runtime boundary preserved:** `User input -> HeteroAccel -> Pretrained GGUF model -> Actual generated output`. No hardcoded answers, canned responses, assistant wrappers, or hidden `llama.cpp` substitution were introduced.

---

## 2. Exact Files Added & Modified in Phase 39.1

### Added
| File | Purpose |
|---|---|
| `src/hydroxl/HydroXLDebugTrace.h` | Optional, zero-default-overhead numerical stage tracing API (`StageTensorSummary`, `TensorDiffMetrics`, `HydroXLDebugTrace`). |
| `src/hydroxl/HydroXLDebugTrace.cpp` | Pure portable C++17 implementation of tensor summarization, tensor diffing, MoE expert logging, JSON & text report export. |
| `src/hydroxl/HydroXLUnicodeTables.h` | Unicode character-class range tables generated directly from `llama.cpp`'s `unicode-data.cpp` (`kWhitespaceRanges`: 10, `kNumberRanges`: 137, `kLetterRanges`: 660). |
| `tests/hydroxl/test_p39_1_inference_correctness.cpp` | Phase 39.1 automated correctness & reference-parity test suite (tokenizer, ops/quant, debug trace, sampler/KV/templates, synthetic KV isolation/batch parity, real Qwen3 parity). |

### Modified (Phase 39.1 scope; Phase 39 modifications preserved)
| File | Summary of Change |
|---|---|
| `CMakeLists.txt` | Added `src/hydroxl/HydroXLDebugTrace.cpp` to `agr_hydroxl`. |
| `src/hydroxl/HydroXLTokenizer.h` / `.cpp` | Loaded `tokenizer.ggml.pre`, `tokenizer.chat_template`, `tokenizer.ggml.eot_token_id`; implemented `PreTokenizerType::QWEN2` (`\p{N}`), `GPT2` (` ?\p{N}+`), `LLAMA3_DEFAULT` (`\p{N}{1,3}`); fixed `cpIsLetter`/`cpIsDigit`/`cpIsSpace` using `HydroXLUnicodeTables.h`; ASCII-guarded contraction checks; added EOG overrides (`</s>` id `128247`, FIM tokens); implemented `ignore_merges_` for `llama3`/`llama-v3`/`llama-bpe`/`falcon3`/`falcon-h1`/`pixtral`/`midm-2.0`/`lfm2`/`jina-v5-nano`/`minicpm5`. |
| `src/hydroxl/HydroXLSampler.cpp` | Added `#include <limits>`; sanitized `NaN` logits to `-inf` (deterministic return `0` if all invalid); deduplicated `repeat_penalty` via `std::unordered_set<TokenID>`; safe softmax fallback. |
| `src/hydroxl/HydroXLKVCache.cpp` | `writeKV()` now updates `seq_len_` (`if (pos + 1u > seq_len_) seq_len_ = pos + 1u;`). |
| `src/hydroxl/HydroXLForwardPass.h` / `.cpp` | Added optional `debug_trace_` hook in `forward()` and `forwardBatch()` (single null check when disabled); added upfront `pos >= kv_cache_->maxSeqLen()` bounds check in `forward()`. |
| `src/engine/ExecutionContext.h` | Added `parse_special` and `stop_sequences`. |
| `src/hydroxl/HydroXLEngine.cpp` | Propagated `parse_special` and `stop_sequences`; batched prefill in chunks of 32; set `repeat_penalty = (ctx.temperature <= 0.0f) ? 1.0f : 1.1f`. |
| `src/generation/PromptTemplates.h` / `.cpp` | Added `FormattedChatPrompt` and `formatModelChatPrompt()` supporting `raw`, `passthrough` (anti-double-wrap), `chatml` (Qwen3 `<think>\n\n</think>\n\n` only when `no_think`), `llama3`, `gemma`, `phi3`, and `mistral`. |
| `src/cli/main.cpp` | `infer`: auto-applies GGUF `tokenizer.chat_template` unless `--raw`/`--no-chat` is passed; supports `--chat`, `--raw`/`--no-chat`, `--think`, `--no-think`, `--greedy`, `--debug-stages [json_path]`; defaults `max_tokens = 512` for `qwen3`/`qwen3moe` when unspecified and not `--raw`/`--no-think`. `hydroxl`: added `--chat`, `--raw`/`--no-chat`, `--think`, `--no-think`, `--greedy`, `--n-ctx`, `--system`. `chat`: raised default `max_tokens` from `24` to `512`. |
| `src/orchestration/HydroXLEngineAdapter.cpp` | Fixed `HydroXLVulkanEngineAdapter`: moved `uploadLayerMat` above `output.weight` upload and used it for `"output.weight"`; switched embedding lookup to `model_->embedToken()`; added Qwen3 per-head `attn_q_norm` and `attn_k_norm` before `rope_apply_ext`; switched final LM head to `runMatvec("output.weight", ...)`. |
| `src/sdk/HeteroAccelSDK.cpp` | Removed hardcoded `parse_special = false` pre-tokenization in `ha_infer` and `ha_infer_stream` so backend adapters tokenize `req.prompt`. |
| `tests/CMakeLists.txt` | Registered `test_p39_1_inference_correctness` (`TIMEOUT 300`). |

---

## 3. Actual End-to-End Model Outputs (`hydroxl_metal`, `--greedy`)

Captured directly from `build/adaptive-gpu infer --backend hydroxl_metal --greedy` (raw JSON preserved in scratch artifact `p391_5prompt_after.json`).

### A. ChatML `--no-think --max-tokens 256`

| # | Prompt | Prompt Tok | Out Tok | Finish | Prefill / Decode (tok/s) | Actual Generated Output |
|---|---|---:|---:|---|---:|---|
| 1 | `Hi.` | `14` | `11` | `eos` | `3.03` (cold) / `61.07` | `Hello! How can I assist you today? 😊` |
| 2 | `What is the capital of France?` | `19` | `9` | `eos` | `122.06` / `66.44` | `The capital of France is **Paris**.` |
| 3 | `Explain how a CPU executes an instruction.` | `21` | `256` | `max_tokens` | `128.18` / `69.89` | Structured Fetch / Decode / Execute instruction-cycle explanation (Program Counter, IR, CU, opcode, operands). |
| 4 | `What is 17 multiplied by 23?` | `23` | `141` | `eos` | `138.25` / `71.51` | Distributive property derivation: `17 × 23 = (10 + 7) × (20 + 3) = 200 + 30 + 140 + 21 = 391`. `So, **17 × 23 = 391**. ✅` |
| 5 | `Write a C++ function that returns the factorial of a non-negative integer.` | `27` | `256` | `max_tokens` | `136.86` / `68.77` | Valid `unsigned long long factorial(int n)` with negative-input `std::domain_error`, `main()` example, and explanation. |

### B. Default Auto-Chat (Thinking Enabled, `--max-tokens 512`)

CLI prints: `Format: chatml (auto from GGUF tokenizer.chat_template; pass --raw for raw completion)`.

| # | Prompt | Prompt Tok | Out Tok | Finish | Decode (tok/s) | Actual Generated Output (Summary) |
|---|---|---:|---:|---|---:|---|
| 1 | `Hi.` | `10` | `100` | `eos` | `72.92` | `<think>...</think>\n\nHello! How can I assist you today? 😊` |
| 2 | `What is the capital of France?` | `15` | `247` | `eos` | `70.27` | `<think>...</think>\n\nThe capital of France is **Paris**. It is a major city in Europe...` |
| 3 | `What is 17 multiplied by 23?` | `19` | `512` | `max_tokens` | `65.88` | Coherent `<think>` chain-of-thought reaching `17 × 20 = 340`, `17 × 3 = 51`, `340 + 51 = 391` and beginning second verification method. |

### C. Raw Completion (`--raw --max-tokens 48`)

| # | Prompt | Prompt Tok | Out Tok | Finish | Decode (tok/s) | Actual Generated Output |
|---|---|---:|---:|---|---:|---|
| 1 | `Hi.` | `2` | `48` | `max_tokens` | `75.19` | ` I have a question about the following problem: Let $ f(x) = \frac{1}{x} $, and define $ f^{(n)}(x) $ as the nth derivative of $ f(x) $. Find the` |
| 2 | `What is 17 multiplied by 23?` | `11` | `48` | `max_tokens` | `74.95` | ` Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied` |

Raw completion output on prompt #2 matches upstream `llama.cpp` byte-for-byte, confirming `--raw` accurately exposes the pretrained base continuation without injecting templates.

---

## 4. Performance Protection Verification

Phase 39.1 made zero speculative kernel edits. Post-change regression checks on the exact Phase 39 Workload A/D prompt (`"Explain in clear engineering terms why unified memory on Apple Silicon eliminates PCIe host-to-device transfers during LLM inference."`, `--chat --no-think --n-ctx 2048 --temp 0`):

| Backend / Workload | Phase 39 Baseline (5-rep mean) | Phase 39.1 Post-Change Check | Delta / Status |
|---|---|---|---|
| `hydroxl_metal` W-A (`35→64`) prefill | `158.23 ± 8.51 tok/s` | **`166.27 tok/s`** (3-rep mean: `168.44, 168.60, 161.76`; warmup `158.33`) | `+5.08%` (**no regression**) |
| `hydroxl_metal` W-A (`35→64`) decode | `75.47 ± 2.22 tok/s` | **`78.79 tok/s`** (3-rep mean: `79.34, 79.10, 77.93`; warmup `79.04`) | `+4.40%` (**no regression**) |
| `hydroxl_metal` W-A TTFT / E2E | `221.69 ms` / `1361.00 ms` | **`210.58 ms` / `1303.7 ms`** | Faster (**no regression**) |
| `hydroxl_cpu` W-D (`35→16`) prefill | `54.24` (P1) / `48.82` (Final) tok/s | **`63.56 tok/s`** (rep 1; warmup `31.34`) | **No regression** |
| `hydroxl_cpu` W-D (`35→16`) decode | `50.64` (P1) / `42.48` (Final) tok/s | **`62.70 tok/s`** (rep 1; warmup `46.84`) | **No regression** |

Both `hydroxl_metal` and `hydroxl_cpu` produced the identical starting prefix: `"Unified memory on Apple Silicon (such as the M1, M2, M"`. Note: post-change checks used 1 warmup + 3 measured reps on Metal and 1 warmup + 1 measured rep on CPU as a performance-protection sanity check, not a replacement for the Phase 39 5-rep benchmark suite (`docs/benchmarks/phase39_qwen30b_mac.json` remains untouched).

---

## 5. Build & Regression Summary

| Configuration | Build Result | CTest Result | Elapsed Time |
|---|---|---|---|
| Release, `HETEROACCEL_ENABLE_METAL=ON` (`build/`) | Exit `0` | **`145 / 145` passed (`100%`)** | `66.35 s` (`test_p39_1_inference_correctness`: `1.51 s`) |
| Release, `HETEROACCEL_ENABLE_METAL=OFF` (`build-p391-metal-off/`, cleaned after test) | Exit `0` (`[620/620]`) | **`145 / 145` passed (`100%`)** | `65.38 s` (`test_p39_1_inference_correctness`: `2.15 s`) |

Zero tests were removed, weakened, or skipped.
