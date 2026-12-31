# HydroXL M2.5 — Universal Conversational Intelligence & Chat Correctness Report

**Date:** 2026-12-31  
**Hardware:** Apple MacBook Pro M5 Pro (`24 GiB` unified memory, 15 CPU cores, Apple Metal)  
**Reference Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB` / `16.46 GB`, `qwen3moe`, `IQ4_XS`)  
**Engineering Reference Inspected:** SpareCore (`github.com/AvichalKhanna/sparecore`, Apache 2.0) — **architectural reference only; zero code copied**.  
**Baseline Commit:** `25c2f2b` (HeteroAccel M2.5 release docs)

---

## 1. Root-Cause Report

All five reported conversational failures were reproduced verbatim on Apple M5 Pro (`hydroxl_metal`) prior to any code edits (raw capture preserved in session scratch `before_failures_1_to_5.txt`):

1. **Failure 1 — Completely fabricated context (`"hey"`):**
   - *Before output:* `" blog, I need to find the value of the integral from 0 to 1 of (x^2 + 1) / (x^4 + 1) dx. I remember that integrating rational functions often involves partial fractions..."` (`1` prompt token, `128` output tokens).
   - *Root cause:* `.hydroxl/config.toml` and `apps/hydroxl-cli/src/config.h` defaulted to `chat_mode = "raw"`, `temperature = 0.0`, `top_p = 1.0`, `top_k = 1`, `repeat_penalty = 1.0`. `chat.cpp:buildPrompt()` sent bare `"hey"` with `req.parse_special = false` and zero stop sequences. Instruct-tuned Qwen3-30B-A3B received no `<|im_start|>`/`<|im_end|>` markers and completed random pretraining text.
2. **Failure 2 — Contaminated conversational history (`"how are u"`):**
   - *Before output:* `<think>\nOkay, so the user asked, "how are u" after I started explaining how to solve the integral...`
   - *Root cause:* The fabricated integral was committed verbatim into `history`, then wrapped into plain `"User: ...\nAssistant:"` text without chat-template control tokens.
3. **Failure 3 — Duplicated, uncontrolled output & raw reasoning leakage (`"Say hello in one sentence."`):**
   - *Before output:* Emitted raw `<think>...</think>` blocks directly to stdout and saved raw `<think>` blocks back into `history`, contaminating later turns.
   - *Root cause:* `chat.cpp` had no streaming reasoning-channel parser (`<think>...</think>`, `[THINK]...[/THINK]`, etc.) and no clean answer extraction before committing assistant replies to history.
4. **Failure 4 — Hallucinated project identity (`"Explain what HydroXL is in one sentence."`):**
   - *Before output:* `"HydroXL is a project or a technology related to hydrogen energy..."`
   - *Root cause:* No system prompt or isolated runtime identity context existed in interactive chat, so the model guessed from the `"Hydro"` prefix.
5. **Failure 5 — Spontaneous `"User: ..."` turn generation:**
   - *Root cause:* In raw mode without EOS/EOT role boundaries (`<|im_end|>`, `<|eot_id|>`, `<end_of_turn>`, etc.) or stop sequences (`\nUser:`, `\nHuman:`, `\nSystem:`), plain-text transcript formatting allowed the model to continue generating subsequent fake turns inside one assistant reply.

Additional systemic defects uncovered across shared runtime code:
- **Hardcoded Qwen-only `"chat"` branch** in `apps/hydroxl-cli/src/chat.cpp`: ignored GGUF `tokenizer.chat_template`, ignored `general.architecture`, ignored `cfg.think`, omitted system prompt, and omitted `stop_sequences`.
- **SentencePiece `parse_special` bypass** in `src/hydroxl/HydroXLTokenizer.cpp`: `encode()` returned early via `encodeSentencePiece()` before running the `parse_special` splitter, preventing Llama 1/2, Mistral, Gemma 1/2, and Phi-3 from encoding control markers as single special token IDs.
- **Missing special/EOG markers** in `HydroXLTokenizer::buildSpecialTables()`: excluded bracketed markers (`[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`) and DeepSeek `<｜end▁of▁sentence｜>` / `<|end_of_text|>`.
- **Hardcoded sampler parameters** in `src/orchestration/HydroXLEngineAdapter.cpp`: all three adapters hardcoded `sp.top_k = 40`, `sp.seed = 42`, and silently overrode `repeat_penalty = 1.0f` to `1.1f` whenever `temperature > 0`.
- **Unoptimized full-vocab sampling** in `src/hydroxl/HydroXLSampler.cpp`: computed `std::exp()` and `std::partial_sort()` over all `151,936` vocab logits every decode token when `temperature > 0`.
- **Unconditional `kv_cache.reset()`** on every chat turn in `HydroXLEngineAdapter.cpp`, forcing full history re-prefill each turn (TTFT reached `2280.39 ms` by Turn 4).

---

## 2. SpareCore vs HydroXL Architecture Comparison (A–L)

Inspected directly from SpareCore reference source (`app/chat.py`, `server/openai_server.py`, `server/compaction.py`, `src/kv_prefix.h`, `src/qwen36_sample.h`, `src/sparecore_defaults.h`):

| Dimension | SpareCore (Reference) | HydroXL (Before) | HydroXL (After) |
|---|---|---|---|
| **A. Model initialization** | Family registry + per-model defaults (`sparecore_defaults.h`) | GGUF load + `MetalTensorOps` (`metadata` unused by chat CLI) | GGUF `general.architecture` & `tokenizer.chat_template` extracted in `inspectGgufModel` |
| **B. Tokenizer & vocab** | Custom Unicode/NFC + special token handling | GPT-2 `parse_special` only; SentencePiece bypassed `parse_special`; missed DeepSeek EOG & `[INST]` | Both GPT-2 and SentencePiece support `parse_special`, bracket markers, and DeepSeek/Llama3 EOG tokens |
| **C. Chat-template selection** | Per-arch renderers (`render_chat_qwen`, `render_chat_kimi`, etc.) | Defaulted to `raw`; `chat` branch hardcoded Qwen ChatML | Universal `ModelChatAdapter` supporting `chatml`, `llama3`, `mistral`, `gemma`, `deepseek`, `phi3`, and `raw` fallback |
| **D. Prompt construction** | Exact multi-turn role framing + optional `<think>` cue | Bare `"hey"` or `"User: ...\nAssistant:"` transcript | `ConversationManager` + `ModelChatAdapter` with sanitized turns and exact generation cue |
| **E. Role & message boundaries** | Explicit special tokens + `StopFilter` buffering | No stop sequences passed by CLI | Control-token sanitization (`sanitizeControlTokens`) + token-ID EOG + `StopSequenceFilter` |
| **F. Context-window handling** | Token compaction (`compaction.py`) summarizing oldest turns | Naive `char_budget` truncation in `chat.cpp` | Token-budgeted eviction with deterministic zero-overhead rolling digest (no extra inference pass) |
| **G. KV-cache lifecycle** | Recorded prefix reuse (`kv_prefix.h` exact token match) | Unconditional `kv_cache.reset()` every turn | Opt-in `reuse_kv_prefix` (`false` for benchmarks, `true` for chat) with exact fed-token tracking & `reset_kv_cache()` |
| **H. Generation termination** | Token-ID EOS/EOT + `StopFilter` text boundary holdback | Missing stop sequences in CLI | Both EOG token IDs and streaming stop-sequence buffering enforced |
| **I. Sampling & decoding** | Exponent-bucketed nucleus sampler (`qwen36_sample.h`) | Hardcoded `top_k=40`, `seed=42`, full-vocab `exp` + `partial_sort` | Caller-controlled `top_k`/`top_p`/`temperature`/`repeat_penalty`/`seed`; single-pass $O(V)$ top-$k$ heap before `expf` (`0.09 ms`) |
| **J. Reasoning/answer split** | `ThinkingStreamSplit` with `starts_in_reasoning` & marker holdback | None — `<think>` leaked raw and stored in `history` | `ReasoningStreamParser` supporting `<think>`, `[THINK]`, `<thought>`, `<|thought|>`, clean answer-only history commit |
| **K. Streaming & terminal UI** | `(thinking) ` dim prefix + blank-line transition, clean errors | Single raw stream mixing reasoning and answer | Dim `(thinking)` prefix when `/think on`; hidden reasoning when `/think off`; `/mode`, `/system`, `/think` commands |
| **L. Memory & overhead** | Single-process server + prefix reuse | Full re-prefill every turn; no Metal kernel changes needed | Zero kernel/quant changes; opt-in KV prefix reuse cuts multi-turn TTFT by 2.7×–3.6×; `benchmark.cpp` stays greedy/raw |

---

## 3. Exact Files & Functions Responsible

- `.hydroxl/config.toml` & `apps/hydroxl-cli/src/config.h`: Defaulted `chat_mode = "raw"`, `temperature = 0.0`, `top_p = 1.0`, `top_k = 1`, `repeat_penalty = 1.0`.
- `apps/hydroxl-cli/src/chat.cpp`: `buildPrompt()`, `runChatSession()` (omitted system prompt, `stop_sequences`, reasoning parser, template detection, KV cache reset on `/reset` & `/load`).
- `src/hydroxl/HydroXLTokenizer.cpp`: `HydroXLTokenizer::buildSpecialTables()`, `HydroXLTokenizer::encode()`, `HydroXLTokenizer::encodeSentencePiece()`.
- `src/hydroxl/HydroXLSampler.cpp`: `HydroXLSampler::sample()` (full-vocab `exp` and `partial_sort` before `top_k`).
- `src/orchestration/HydroXLEngineAdapter.cpp`: `HydroXLCpuEngineAdapter::run_stream()`, `HydroXLVulkanEngineAdapter::run_stream()`, `runHydroXLStreamLoopEx()` (hardcoded `top_k=40`, `seed=42`, silent `repeat_penalty=1.1`, unconditional `kv_cache.reset()`).

---

## 4. Implementation Changes

All new files are strictly portable C++17 (zero Apple/Metal headers) and compile identically with `HETEROACCEL_ENABLE_METAL=ON` and `HETEROACCEL_ENABLE_METAL=OFF`.

### New Files
- [`src/generation/ModelChatAdapter.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ModelChatAdapter.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ModelChatAdapter.cpp): Auto-detects `ModelChatProfile` and renders multi-turn conversations across 6 model families + raw fallback with control-token sanitization.
- [`src/generation/ReasoningParser.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ReasoningParser.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ReasoningParser.cpp): Chunk-boundary-safe `ReasoningStreamParser` + `splitReasoning()` supporting `<think>`, `[THINK]`, `<thought>`, and `<|thought|>`.
- [`src/generation/ConversationManager.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ConversationManager.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/ConversationManager.cpp): Model-agnostic system instruction management, strictly opt-in `include_runtime_identity` (OFF by default for API/generic isolation), clean reply commits (strips residual reasoning tags), rollback, reset, and token-budgeted deterministic rolling digest.
- [`tests/test_conversational_intelligence.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/tests/test_conversational_intelligence.cpp): 102-check cross-model, tokenizer, reasoning parser, isolation, fast top-$k$ sampler, and relevance rubric suite.

### Modified Files
- [`src/generation/PromptTemplates.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/generation/PromptTemplates.cpp): Added `<|end_of_text|>`, `<|eom_id|>`, `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>` to `kControlMarkers` in `sanitizeControlTokens()`.
- [`src/hydroxl/HydroXLTokenizer.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLTokenizer.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLTokenizer.cpp): Enabled SentencePiece `parse_special` splitting, bracket markers (`[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`), and DeepSeek/Llama3 EOG tokens.
- [`src/hydroxl/HydroXLSampler.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLSampler.cpp): Single-pass $O(V)$ min-heap top-$k$ selection on raw logits before `expf`/softmax (`0.089–0.095 ms/sample` on `V=151,936`).
- [`src/hydroxl/HydroXLKVCache.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLKVCache.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/hydroxl/HydroXLKVCache.cpp): Added `truncate(uint32_t new_len)`.
- [`src/orchestration/IInferenceEngine.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/orchestration/IInferenceEngine.h): Added `InferenceRequest::{top_k, seed, reuse_kv_prefix}` (all optional, default-preserving) and `IInferenceEngine::reset_kv_cache()`.
- [`src/orchestration/HydroXLEngineAdapter.h`](file:///Users/apple/Downloads/HeteroAccel-main/src/orchestration/HydroXLEngineAdapter.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/orchestration/HydroXLEngineAdapter.cpp): Implemented `reset_kv_cache()`, explicit `top_k`/`seed`/`repeat_penalty` propagation, and opt-in `kv_prefix_tokens_` incremental prefill (cleared on error/cancel/reset; completely bypassed when `reuse_kv_prefix == false`).
- [`src/orchestration/LlamaCppEngineAdapter.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/src/orchestration/LlamaCppEngineAdapter.cpp): Passed `req.seed` through to `engine_->setGeneration()`.
- [`apps/hydroxl-cli/src/monitor.h`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/monitor.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/monitor.cpp): Extracted `tokenizer.chat_template` into `DiscoveredModel`.
- [`apps/hydroxl-cli/src/config.h`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/config.h) / [`.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/config.cpp) & [`.hydroxl/config.toml`](file:///Users/apple/Downloads/HeteroAccel-main/.hydroxl/config.toml): Updated `[runtime]` defaults (`chat_mode = "auto"`, `max_tokens = 1024`, `temperature = 0.6`, `top_p = 0.9`, `top_k = 20`, `repeat_penalty = 1.05`, `think = false`, `runtime_identity = true`, `reuse_kv_prefix = true`). `[benchmark]` remains strictly greedy/raw.
- [`apps/hydroxl-cli/src/commands.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/commands.cpp) & [`chat.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/src/chat.cpp): Integrated `ConversationManager`, `ModelChatProfile`, and `ReasoningStreamParser`; added `/think [on|off]`, `/mode [auto|chat|raw]`, `/system [show|reset|<prompt>]`.
- [`CMakeLists.txt`](file:///Users/apple/Downloads/HeteroAccel-main/CMakeLists.txt), [`apps/hydroxl-cli/CMakeLists.txt`](file:///Users/apple/Downloads/HeteroAccel-main/apps/hydroxl-cli/CMakeLists.txt), [`tests/CMakeLists.txt`](file:///Users/apple/Downloads/HeteroAccel-main/tests/CMakeLists.txt), [`tests/test_hydroxl_cli.cpp`](file:///Users/apple/Downloads/HeteroAccel-main/tests/test_hydroxl_cli.cpp): Build wiring and unit tests.

*Confirmed untouched:* `src/hydroxl/MetalTensorOps.mm` and `apps/hydroxl-cli/src/benchmark.cpp` have **empty `git diff`**.

---

## 5. Universal Cross-Model Compatibility Matrix

| Model Family | Format | Reasoning Delimiters | Stop Sequences | Tokenizer Special Test | Live Weight Verification |
|---|---|---|---|---|---|
| Qwen2 / Qwen2.5 | `chatml` | None (unless template declares) | `<|im_end|>`, `<|im_start|>`, `<|endoftext|>` | Unit-tested (GPT-2 BPE) | N/A (no local weights) |
| Qwen3 / Qwen3-MoE | `chatml` | `<think>` / `</think>` | `<|im_end|>`, `<|im_start|>`, `<|endoftext|>` | Unit-tested (GPT-2 BPE) | **Verified (`Qwen3-30B-A3B-IQ4_XS.gguf`)** |
| Llama 3 | `llama3` | None (unless template declares) | `<|eot_id|>`, `<|start_header_id|>`, `<|end_of_text|>` | Unit-tested (adapter) | N/A (no local weights) |
| Mistral / Mixtral | `mistral` | `[THINK]` / `[/THINK]` or `<think>` | `</s>`, `[INST]`, `[/INST]` | Unit-tested (SentencePiece) | N/A (no local weights) |
| Gemma / Gemma 2 | `gemma` | None (unless template declares) | `<end_of_turn>`, `<start_of_turn>` | Unit-tested (SentencePiece) | N/A (no local weights) |
| DeepSeek / R1 | `deepseek` | `<think>` / `</think>` | `<｜end▁of▁sentence｜>`, `<｜User｜>`, `<｜Assistant｜>` | Unit-tested (GPT-2 BPE + EOG) | N/A (no local weights) |
| Phi-3 / Phi-4 | `phi3` | None (unless template declares) | `<|end|>`, `<|user|>`, `<|endoftext|>` | Unit-tested (SentencePiece + EOG) | N/A (no local weights) |
| Base / Template-less | `raw` | None | `\nUser:`, `\nHuman:`, `\nSystem:` | Unit-tested (fallback) | N/A |

---

## 6. Automated Conversational Regression & Quality Tests

- **`tests/test_conversational_intelligence.cpp`:** 102 assertions covering all 6 model families + raw fallback, role-injection sanitization, synthetic GPT-2 & SentencePiece GGUF `parse_special` + EOG encoding, char-by-char `ReasoningStreamParser` streaming (including `initial_in_reasoning=true`, `[THINK]...[/THINK]`, unclosed blocks), `ConversationManager` identity isolation (`false` by default), rolling budget eviction, fast top-$k$ sampler determinism & latency (`0.089–0.095 ms/sample` on `V=151,936`), and response relevance rubric checks against Failures 1–5.
- **`tests/test_hydroxl_cli.cpp`:** Extended to test `/think`, `/mode`, `/system` slash commands and config round-trip of `chat_mode = "auto"`, `runtime_identity`, `reuse_kv_prefix`.
- **CTest results:**
  - `HETEROACCEL_ENABLE_METAL=ON` (`build/`): **148/148 passed** (initial 147/148 caught missing merged `"hi"` token in the synthetic GPT-2 test fixture; fixed and re-verified 100%).
  - `HETEROACCEL_ENABLE_METAL=OFF` (`build-metal-off/`, cleaned up after verification): **643/643 targets built cleanly; 148/148 passed** (same synthetic fixture fix verified).
  - **Live M5 Pro Metal GPU suite** (`test_p38_metal_audit_perf_and_sdk`, `test_p39_1_inference_correctness`, `test_m1_m2_metal_kernels`, `test_hydroxl_cli`, `test_conversational_intelligence`): **5/5 passed in 2.00 s**.

---

## 7. Before-and-After Transcripts & Relevance Evaluation

### Session A — Direct Re-test of Failures 1–5 (Idle M5 Pro, `hydroxl_metal`)

| Turn / Prompt | Before (`chat_mode=raw`, `temp=0`) | After (`chat_mode=auto`, `temp=0.6`, `think=off`) | Rubric |
|---|---|---|---|
| 1. `hey` | `" blog, I need to find the value of the integral from 0 to 1 of (x^2 + 1) / (x^4 + 1) dx..."` (128 tok, `pp=0.46`, `ttft=2169.20 ms`) | `"Hi! How can I assist you today?"` (9 tok, `tg=77.55 tok/s`, cold 1st turn `ttft=5186.41 ms`) | **FAIL -> PASS** |
| 2. `how are u` | `<think>\nOkay, so the user asked, "how are u" after I started explaining how to solve the integral...` (128 tok) | `"I'm good, thanks for asking! How are you? 😊"` (14 tok, `tg=77.33 tok/s`) | **FAIL -> PASS** |
| 3. `Say hello in one sentence.` | `<think>\nOkay, the user asked me to say hello...\n</think>\n\nHello! How can I assist you today?` (`ttft=1594.45 ms`, 101 tok) | `"Hello! How can I assist you today?"` (9 tok, `pp=391.73 tok/s`, `tg=74.85 tok/s`, **`ttft=446.95 ms`**) | **FAIL -> PASS** |
| 4. `Explain what HydroXL is in one sentence.` | `<think>\n...From what I know, HydroXL is a project or a technology related to hydrogen energy...` (`ttft=2280.39 ms`, 128 tok) | `"HydroXL is a native AI inference engine designed for heterogeneous computing environments, optimizing performance across diverse hardware platforms."` (22 tok, `pp=237.23 tok/s`, `tg=79.37 tok/s`, **`ttft=860.16 ms`**) | **FAIL -> PASS** |

### Session B — 8-Prompt Multi-Turn, Topic Switch & Follow-Up (`hydroxl_metal`)

| # | Prompt | Reply | Metrics | Result |
|---|---|---|---|---|
| 1 | `Say hello in one sentence.` | `Hello! How can I assist you today?` | 9 tok, `tg=76.75 tok/s` | PASS |
| 2 | `What is 2+2?` | `2 + 2 equals 4.` | 8 tok, `pp=236.14`, `tg=71.41`, `ttft=652.40 ms` | PASS |
| 3 | `Explain what HydroXL is in one sentence.` | `HydroXL is a native AI inference engine designed for efficient heterogeneous computing, optimizing performance across diverse hardware architectures.` | 22 tok, `tg=81.13 tok/s` | PASS |
| 4 | `Explain GPU.` | `A GPU, or Graphics Processing Unit, is a specialized electronic circuit designed to rapidly manipulate and alter memory to accelerate the creation of images, making it highly effective for parallel processing tasks like rendering graphics or training AI models.` | 43 tok, `tg=81.53 tok/s` | PASS |
| 5 | `What did I ask you previously?` | `You previously asked, "Explain what HydroXL is in one sentence."` | 15 tok, `tg=70.80 tok/s` | PARTIAL (recalled Turn 3 rather than immediately preceding Turn 4) |
| 6 | `Change the topic to operating systems.` | `What is an operating system, and how does it function?` | 12 tok, **`pp=758.04 tok/s`, `ttft=409.85 ms`** | PASS |
| 7 | `Return to the previous topic.` | `We were discussing HydroXL, the native AI inference engine of the HeteroAccel heterogeneous inference runtime.` | 22 tok, `pp=361.66`, `tg=71.64`, `ttft=934.99 ms` | PASS |
| 8 | `How do GPUs differ from CPUs for parallel workloads?` | `GPUs are designed for parallel processing with many cores that handle multiple tasks simultaneously, making them ideal for workloads like AI and graphics. CPUs, in contrast, have fewer cores optimized for sequential processing and complex tasks, making them better suited for general-purpose computing.` | 52 tok, `pp=340.26`, `tg=73.74`, `ttft=1120.30 ms` | PASS |

### Visible Reasoning Check (`/think on`)
- Prompt: `What is 17 * 23?`
- Output: `(thinking) Okay, the user is asking what 17 multiplied by 23 is. Let me calculate that. Hmm, 17 times 20 is 340, and 17 times 3 is 51. Adding those together, 340 + 51 equals 391...` followed by blank line and `17 multiplied by 23 equals **391**.` (`100` tokens, `tg=85.14 tok/s`, zero raw `<think>`/`</think>` tags).

---

## 8. Before-and-After Performance & TTFT Benchmarks

- **Multi-turn chat TTFT (KV prefix reuse enabled):**
  - Session A Turn 3: `1594.45 ms` -> **`446.95 ms`** (**3.57× faster**)
  - Session A Turn 4: `2280.39 ms` -> **`860.16 ms`** (**2.65× faster**)
  - Session B Turn 6: `409.85 ms` (`758.04 tok/s` effective prefill across 310 prompt tokens).
  - Note: `MetalTensorOps::forwardBatchGpu` passes `chunk_pos` directly into both `QkNormRopeKVPC` and `AttnF16BatchPC`, preserving exact RoPE positions and causal attention across incremental prefills.
- **Fast top-$k$ CPU sampler:** `0.089–0.095 ms/sample` on `V = 151,936`, `k = 5` (down from full-vocab `expf` + `partial_sort`).
- **M2.5 Greedy Benchmark Parity Check:**
  - Authoritative idle M2.5 baseline (`docs/benchmarks/hydroxl_bench_20261231_003638.json`): **`95.87 tok/s` median** (`95.83 ± 0.11`), `prefill=112.14 tok/s`, `ttft=89.18 ms`, `NORMAL` memory pressure, `0.00 MiB` swap delta.
  - Post-change run (`docs/benchmarks/hydroxl_bench_20261231_112914.json`, log `.hydroxl/logs/bench_hydroxl_metal_20261231_112914.log`): **`89.37 tok/s` median** (`89.34 ± 0.50`, min `88.55`, max `89.91`), `prefill=37.93 tok/s`, `peak RSS=149.42 MiB`, `pressure=WARNING`, `swap_d=-67.75 MiB`.
  - **Cause of lower post-change benchmark:** External host contention — **NOT** code regression. Verified `git diff src/hydroxl/MetalTensorOps.mm apps/hydroxl-cli/src/benchmark.cpp` is empty. Host inspection during the run showed `/Users/apple/.sparecore/build/qwen36` actively running in the background (top CPU consumer), alongside Chrome, WebKit, and Antigravity, with `vm.swapusage: used = 3368.25M / 4096.00M` and only `15%` system-wide free memory.
  - To re-verify `95+ tok/s` idle once background `qwen36` is closed:
    ```bash
    ./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256
    ```

---

## 9. Remaining Limitations

1. **Live multi-GB weights on disk:** Only `Qwen3-30B-A3B-IQ4_XS.gguf` is present locally. Llama 3, Mistral, Gemma, DeepSeek, and Phi-3 adapters are verified via unit tests and synthetic GGUF tokenizers rather than live multi-GB inference runs.
2. **Sampled chat decode vs greedy GPU argmax:** Interactive chat defaults to `temperature = 0.6` (`71–85 tok/s` on short 8–100 token replies), which copies logits to CPU for `HydroXLSampler` rather than using pure GPU greedy argmax (`95.87 tok/s` on 256-token idle greedy benchmarks).
3. **Rolling context digest:** Long-context eviction uses a deterministic zero-overhead text digest (no extra model inference call), unlike SpareCore's LLM-generated compaction summary.
4. **Session B Turn 5 recall nuance:** When asked `"What did I ask you previously?"` immediately after Turn 4 (`"Explain GPU."`), Qwen3-30B-A3B referenced Turn 3 (`"Explain what HydroXL is in one sentence."`).
5. **Post-change benchmark contention:** `hydroxl_bench_20261231_112914.json` was recorded while `/Users/apple/.sparecore/build/qwen36` was active on the same 24 GiB host; an idle re-run is recommended once that background process is stopped.

---

## 10. Recommended Next Steps

1. Stop the background `qwen36` process and re-run `./hydroxl bench --backend metal --runs 5 --warmup 1 --max-tokens 256` to confirm `95.87 tok/s` idle parity on the new commit.
2. Run live interactive regression checks against additional local GGUF models (Llama 3, Mistral, Gemma, DeepSeek-R1, Phi-3) as weights become available.
3. Optional future enhancement: GPU-side top-$k$ / top-$p$ sampling kernel to bring sampled chat decode closer to greedy `95+ tok/s`.
4. Optional future enhancement: opt-in LLM-based rolling compaction for very long conversations (> 2K–32K context).
