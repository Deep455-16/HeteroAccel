# Phase 39.1 — Initial Audit (`Model Inference Correctness, Numerical Validation & Reference Parity`)

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Branch / Base Commit:** `main` @ `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c` (uncommitted Phase 39 working tree preserved intact)  
**Target Hardware (Development Host):** Apple MacBook Pro M5 Pro (`arm64`, 15 cores, 24.00 GiB unified memory, macOS `26.5.1` / `25F80`, Apple clang `21.0.0`)  
**Reference Implementation:** Bundled upstream `llama.cpp` (`47c786924`), used strictly as an external numerical reference (never substituted as HeteroAccel's default runtime)  
**Phase Classification:** Correctness & Reference Parity (not a performance phase; Phase 40 NOT started)

---

## 1. Initial Repository State

Before any Phase 39.1 edits were made:
- `git branch --show-current`: `main`
- `git rev-parse HEAD`: `cc543f4a568fa82a6231d2c5a00f3d31b16dbd5c`
- Preserved all existing uncommitted Phase 39 changes across HydroXL Metal/CPU/Vulkan kernels, `KernelSelector`, `shaders/*.comp`, `tests/hydroxl/test_p39_perf_intelligence.cpp`, `docs/phases/PHASE39_*.md`, `docs/benchmarks/phase39_qwen30b_mac.json`, `docs/benchmarks/phase38_qwen30b_mac.json`, `docs/COMPATIBILITY_MATRIX.md`, and `profiles/performance.json`.
- Zero `git reset`, `git clean`, commits, pushes, merges, or deployments performed.

---

## 2. Target Model Metadata Audit

Model path: `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf`  
File size: `16,458,003,104` bytes (`15.33 GiB`)  
SHA-256: `725f2602a224a4d04855eddad13d31d9106da1989625f10f7f59f32e7a0d3f41`

Verified directly via GGUF v3 header (`41` KV pairs, `579` tensors):

| Metadata Key | Value |
|---|---|
| `general.architecture` | `qwen3moe` |
| `general.name` | `Qwen3 30B A3B` |
| `general.license` | `apache-2.0` |
| `qwen3moe.block_count` | `48` |
| `qwen3moe.context_length` | `32768` |
| `qwen3moe.embedding_length` | `2048` |
| `qwen3moe.feed_forward_length` | `6144` (unused dense field; all 48 layers are MoE) |
| `qwen3moe.expert_count` / `expert_used_count` | `128` / `8` (no shared experts) |
| `qwen3moe.expert_feed_forward_length` | `768` |
| `qwen3moe.attention.head_count` / `head_count_kv` | `32` / `4` (`head_dim = 128`, GQA ratio `8:1`) |
| `qwen3moe.rope.freq_base` | `1000000.0` (`rope_type = 2`, NEOX) |
| `qwen3moe.attention.layer_norm_rms_epsilon` | `1e-6` |
| `tokenizer.ggml.model` / `pre` | `gpt2` / `qwen2` |
| `tokenizer.ggml.tokens` / `merges` | `151,936` / `151,387` |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` / `padding_token_id` | `151643` / `151645` / `151643` |
| `tokenizer.ggml.add_bos_token` | `false` |
| `tokenizer.chat_template` | Present (Jinja2 ChatML template with `<think>` block support) |
| Tensor types (`579` total) | `241` `F32`, `48` `Q8_0`, `96` `Q5_K`, `1` `Q6_K`, `193` `IQ4_XS` |
| Effective EOG tokens (`llama_vocab_is_eog`) | `6` IDs: `{128247, 151643, 151645, 151662, 151663, 151664}` |

Note: token `128247` (`</s>`) is mistagged as `token_type = 1` (normal) in the GGUF file itself; upstream `llama.cpp` overrides it as EOG at load time.

---

## 3. Reproduction of Reported Repetitive-Output Symptom

Before modifying any code, the CLI (`build/adaptive-gpu infer`) was tested across three prompt modes on all 5 required prompts (`--backend hydroxl_metal --greedy --max-tokens 48`; recorded in scratch artifact `p391_repro.json`):

1. **Raw mode (the previous CLI default):**
   - `Hi.` → `" I have a question about the following problem: Let $ f(x) = \\frac{1}{x} $, and define $ f^{(n)}(x) $ as the nth derivative of $ f(x) $. Find the"`
   - `What is 17 multiplied by 23?` → **`" Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied"`** (repetitive loop!)
   - `Write a C++ function that returns the factorial of a non-negative integer.` → `" The function should be named 'factorial' and take a single parameter of type int. The function should return an int. You should not use any loops or recursion..."`
2. **Upstream `llama.cpp` Metal on the exact same raw prompt (`What is 17 multiplied by 23?`):**
   - **`" Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied"`** — **identical repetitive output.**
3. **ChatML mode (`--chat --no-think`):**
   - `Hi.` → `"Hello! How can I assist you today? 😊"` (`11 tok`, `finish=eos`)
   - `What is the capital of France?` → `"The capital of France is **Paris**."` (`9 tok`, `finish=eos`)
   - `What is 17 multiplied by 23?` → `"To calculate **17 multiplied by 23**, you can use the standard multiplication method:..."` (coherent derivation)

**Conclusion of reproduction:** The reported repetitive output was **not** caused by broken transformer math in HydroXL Metal. The primary cause was that `adaptive-gpu infer` defaulted to raw, unformatted text (`use_chat = false`, `parse_special = false`) for an instruction-tuned model that ships a ChatML `tokenizer.chat_template`. Under raw prompting, both HydroXL and upstream `llama.cpp` produce the exact same repetitive continuation.

---

## 4. Secondary Bugs Discovered During Full-Pipeline Audit

A stage-by-stage source audit uncovered real correctness bugs outside the primary prompt-format issue:

| Area | File(s) | Defect Found | Severity |
|---|---|---|---|
| **Prompt formatting / CLI** | `src/cli/main.cpp`, `src/generation/PromptTemplates.*` | `infer` defaulted to raw unformatted prompts even when GGUF carried `tokenizer.chat_template`; `chat` defaulted `max_tokens = 24`; `hydroxl` lacked `--chat`/`--raw`/`--think`/`--no-think`/`--greedy`. | High (primary user-facing cause) |
| **Tokenizer pre-tokenization & Unicode** | `src/hydroxl/HydroXLTokenizer.*` | (a) No `tokenizer.ggml.pre` dispatch (`qwen2` requires `\p{N}` single-digit split vs `\p{N}{1,3}`); (b) `cpIsLetter` returned `cp >= 0x80` (misclassifying emoji, math symbols, punctuation, NBSP as letters); (c) `static_cast<char>(c1)` truncated non-ASCII codepoints in contraction checks; (d) missing `ignore_merges_` for `llama3`/`minicpm5` etc. (`llama-vocab.cpp:612`). | High (breaks non-ASCII/digit parity across models) |
| **Tokenizer EOG / metadata** | `src/hydroxl/HydroXLTokenizer.*` | Did not read `tokenizer.chat_template` or `tokenizer.ggml.eot_token_id`; did not apply EOG overrides for `</s>` (`128247`, mistagged `token_type=1`) or FIM special tokens (`<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`). | Medium |
| **Sampler** | `src/hydroxl/HydroXLSampler.cpp` | Missing `<limits>` include; `NaN` logits were not sanitized before argmax/softmax; `repeat_penalty` was applied per occurrence rather than once per unique token ID. | High |
| **KV-cache & bounds** | `src/hydroxl/HydroXLKVCache.cpp`, `src/hydroxl/HydroXLForwardPass.cpp` | `writeKV()` did not advance `seq_len_`; `forward()` lacked an upfront `pos >= kv_cache_->maxSeqLen()` bounds guard. | Medium |
| **Engine orchestration** | `src/engine/ExecutionContext.h`, `src/hydroxl/HydroXLEngine.cpp` | `parse_special` and `stop_sequences` were not propagated; greedy decode (`temperature <= 0`) still applied `repeat_penalty = 1.1f`. | High |
| **SDK pre-tokenization** | `src/sdk/HeteroAccelSDK.cpp` | `ha_infer` and `ha_infer_stream` hardcoded `parse_special = false` pre-tokenization before forwarding to the backend adapter. | Medium |
| **Vulkan adapter parity** | `src/orchestration/HydroXLEngineAdapter.cpp` | `HydroXLVulkanEngineAdapter` skipped `model_->embedToken()`, uploaded `output.weight` without quantized/tied fallback (`uploadLayerMat`), and omitted Qwen3 per-head `attn_q_norm` / `attn_k_norm` before `rope_apply_ext`. | High (structural Vulkan correctness fix; GPU execution still unvalidated on macOS) |
| **Debug observability** | `src/hydroxl/HydroXLDebugTrace.*` | No optional stage-by-stage numerical summary/diff instrumentation existed. | Medium |

---

## 5. Non-Negotiable Architecture Check

Throughout Phase 39.1:
- **Zero hardcoded answers**, synthetic responses, chatbot layers, or personality wrappers exist anywhere in `src/`.
- **HydroXL remains the default inference runtime**; `llama.cpp` is used only as an independent reference tool for validation.
- All fixes are implemented in portable C++17 with zero Apple-only dependencies in shared code.
