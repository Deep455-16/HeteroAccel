# Supported Model Architectures & Quantization Matrix (Phases 27, 34 & 36)

This document defines the model architectures, tokenizers, chat templates, and GGML quantization formats supported by the native **HydroXL** inference engine (`hydroxl_cpu`, `hydroxl_vulkan`, `hydroxl_metal`) and the **HeteroAccel** orchestration layer (`metal`, `llamacpp_vulkan`, `cuda`, `llamacpp_cpu`), together with the formal four-level support classification enforced by [`src/compat/CapabilityRegistry.cpp`](../../src/compat/CapabilityRegistry.cpp) and [`src/compat/ModelValidator.cpp`](../../src/compat/ModelValidator.cpp).

For the auto-generated, drift-checked per-engine (`hydroxl_cpu`, `hydroxl_vulkan`, `hydroxl_metal`, `llama.cpp`) and `(architecture × quantization)` pair table, see [`docs/COMPATIBILITY_MATRIX.md`](../COMPATIBILITY_MATRIX.md) (generated via `adaptive-gpu model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md` and enforced by `test_p34_model_compat`). See also [`docs/history/PHASE_36_REPORT.md`](../history/PHASE_36_REPORT.md) for Apple Metal hardware validation results.

---

## 0. Formal Four-Level Compatibility Classification (Phase 34)

Every architecture, quantization type, and `(architecture × quantization)` pair is classified into one of four evidence-backed support levels (plus `unsupported`):

| Level | Meaning | Required Evidence |
| :--- | :--- | :--- |
| **`recognized`** | The architecture string or GGML type ID is known to the GGUF parser/validator, or declared in an orchestrator gate. No decoding or generation guarantee is made. | Parser/gate test (e.g., `Q8_1` block geometry known, or `hydroxl_vulkan` capability gate in `test_p32_release_validation`). |
| **`loadable`** | Header validation passes and tensor weights decode cleanly via a reference-validated decoder, without an end-to-end forward-pass generation test for that specific pair. | Reference decoder test (`test_p19_dequant_ref`, `test_p27_quant_decoders`). |
| **`generates-correctly`** | A named CTest target loads the `(architecture × quantization)` pair, executes a multi-token forward pass, and verifies finite logits (and, for `F32` / real Qwen2.5 `Q4_K_M`, numerical equivalence against `llama.cpp`). | Named generation test (`test_p27_architectures`, `test_p34_model_compat`, `test_p29_real_model_equiv`, `test_p22_vulkan_engine`). |
| **`performance-validated`** | In addition to generating correctly, reproducible throughput, latency, and memory benchmarks are recorded on physical hardware in the repository. | Committed benchmark artifact ([`docs/benchmarks/p29_after_i5-1235U_IrisXe.json`](../benchmarks/p29_after_i5-1235U_IrisXe.json)). |
| **`unsupported`** | Rejected by `validateModelFile()` / `preflightError()` **before** any weight tensor allocation, returning a stable error code and remediation message. | Negative preflight suite (`test_p34_model_compat`). |

---

## 1. Supported Model Architectures (HydroXL Native Engine)

| Architecture Family | GGUF `general.architecture` | Normalization | RoPE Variant & Default `freq_base` | Attention / GQA & Softcapping | FFN Activation & Tensor Layout | Tokenizer (`tokenizer.ggml.model`) | Chat Template Family | HydroXL CPU Level & Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama / Llama 2 / Llama 3** | `llama` | Pre-attn & pre-FFN RMSNorm ($\epsilon = 10^{-5}$) | `NORM` (interleaved consecutive pairs), `10000.0` (`500000.0` in Llama 3 metadata) | MHA / GQA (`head_count_kv`) | `SwiGLU` (`ffn_gate`, `ffn_up`, `ffn_down`) | `llama` (SentencePiece) or `gpt2` (Byte-level BPE) | `plain` *(no native Llama-3 chat template)* | `generates-correctly` (`test_p27_architectures`, `test_p34_model_compat`) |
| **Mistral / Ministral** | `mistral`, `mistral3` | Pre-attn & pre-FFN RMSNorm ($\epsilon = 10^{-5}$) | `NORM` (interleaved consecutive pairs), `10000.0` | GQA + optional sliding window (`attention.sliding_window`) | `SwiGLU` (`ffn_gate`, `ffn_up`, `ffn_down`) | `llama` or `gpt2` | `plain` *(no native `[INST]` template)* | `generates-correctly` (`test_p27_architectures`, `test_p34_model_compat`) |
| **Qwen2 / Qwen2.5** | `qwen2`, `qwen2_vl` | Pre-attn & pre-FFN RMSNorm ($\epsilon = 10^{-6}$) | `NEOX` (half-split pairs), `1000000.0` | GQA + QKV biases (`attn_q.bias`, `attn_k.bias`, `attn_v.bias`) | `SwiGLU` (`ffn_gate`, `ffn_up`, `ffn_down`) | `gpt2` (Byte-level BPE) or `llama` | **`chatml`** (`<\|im_start\|>` / `<\|im_end\|>`) | **`performance-validated`** (`test_p27_architectures`, `test_p29_real_model_equiv`, `p29_after_i5-1235U_IrisXe.json`) |
| **Phi-3** | `phi3` | Pre-attn & pre-FFN RMSNorm ($\epsilon = 10^{-5}$) | `NEOX` (half-split pairs), `10000.0`, partial `rope.dimension_count` supported | MHA / GQA, supports both fused `blk.{l}.attn_qkv.weight` and split `attn_q/k/v` | `SwiGLU`, supports both fused `blk.{l}.ffn_up.weight` (`[n_embd, 2*n_ff]`) and split `ffn_gate` + `ffn_up` | `llama` or `gpt2` | `plain` *(no native `<\|user\|>` template)* | `generates-correctly` (`test_p27_architectures`, `test_p34_model_compat`) |
| **Gemma** | `gemma` | Pre-attn & pre-FFN RMSNorm ($\epsilon = 10^{-6}$), embedding scaled by $\sqrt{n_{\text{embd}}}$ | `NEOX` (half-split pairs), `10000.0` | MHA / GQA, tied LM head (`token_embd.weight`) | `GeGLU` ($\text{GELU}(\text{gate}) \odot \text{up}$) | `llama` (`add_space_prefix = false`) or `gpt2` | `plain` *(no native `<start_of_turn>` template)* | `generates-correctly` (`test_p27_architectures`, `test_p34_model_compat`) |
| **Gemma 2** | `gemma2` | Pre-attn, **post-attn** (`post_attention_norm`), pre-FFN, **post-FFN** (`post_ffw_norm`) RMSNorm ($\epsilon = 10^{-6}$), embedding scaled by $\sqrt{n_{\text{embd}}}$ | `NEOX` (half-split pairs), `10000.0` | GQA + sliding window + attention logit softcapping (`attn_logit_softcapping`) + final logit softcapping (`final_logit_softcapping`), tied LM head | `GeGLU` ($\text{GELU}(\text{gate}) \odot \text{up}$) | `llama` (`add_space_prefix = false`) or `gpt2` | `plain` *(no native `<start_of_turn>` template)* | `generates-correctly` (`test_p27_architectures`, `test_p34_model_compat`) |

The registry also executes `gemma3`, `qwen2moe`, `granite`, `granitemoe`, `internlm2`, `xverse`, `ernie4_5`, `seed_oss`, `smollm3` and `qwen3next`; see the generated [COMPATIBILITY_MATRIX.md](../COMPATIBILITY_MATRIX.md) for per-engine levels.

> **Important Chat-Template & Tokenizer Scope:**
> - **Chat templates:** Only `qwen2` (`qwen2_vl`) has a native control-token chat template (`TemplateFamily::CHATML` with `<|im_start|>` / `<|im_end|>`). All other architectures currently format prompts with `TemplateFamily::PLAIN` (`User:` / `Assistant:` role labels) rather than guessing model-specific control tokens.
> - **Tokenizers:** `HydroXLTokenizer` supports `tokenizer.ggml.model` values `gpt2` (byte-level BPE, requires `tokenizer.ggml.merges`) and `llama` (SentencePiece BPE). Any other tokenizer model is rejected at validation time with `TOKENIZER_UNSUPPORTED`.

---

## 2. GGML Quantization Types (HydroXL Dequantization Engine)

Thirteen GGML tensor types are decoded by [`src/hydroxl/HydroXLDequant.cpp`](../../src/hydroxl/HydroXLDequant.cpp) with block-size divisibility validation, disk byte-bounds checking, overflow protection, and reference equivalence against upstream `ggml-quants.c`. `Q8_1` (`id = 9`) is **recognized** by `GGUFLoader` for byte-offset calculation, but has **no HydroXL weight decoder** and is rejected with `QUANT_UNSUPPORTED` if used on a required model tensor.

> **GPU Quantization Gates (`hydroxl_vulkan` vs. `hydroxl_metal` vs. `llama.cpp`):**  
> `hydroxl_vulkan` and `hydroxl_metal` natively handle `F32` (`0`), `F16` (`1`), `Q5_1` (`7`), and `Q8_0` (`8`) (expanding dequantized F32 weights to device buffers, with `hydroxl_metal` hardware-validated for `F32`, `F16`, and `Q8_0` on Apple M5 Pro in `test_p36_metal_backend`). K-quants (`Q2_K`–`Q8_K`) and `Q4_0`/`Q4_1`/`Q5_0` route natively to `metal` (`GGML_METAL`), `llamacpp_vulkan`, `cuda`, or `hydroxl_cpu`.

| GGML Type Name | GGML Type ID | Elements / Block | Bytes / Block | Formula / Unpacking Summary | `hydroxl_cpu` Level | `hydroxl_vulkan` Gate | Reference & Smoke Evidence |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **`F32`** | `0` | `1` | `4` | IEEE 754 FP32 direct copy | `generates-correctly` | `recognized` (in gate) | `test_p27_quant_decoders`, `test_p27_architectures`, `test_p34_model_compat` |
| **`F16`** | `1` | `1` | `2` | Exact IEEE 754 FP16 $\to$ FP32 conversion | `generates-correctly` | `recognized` (in gate) | `test_p19_dequant_ref`, `test_p27_quant_decoders`, `test_p34_model_compat` |
| **`Q4_0`** | `2` | `32` | `18` | `fp16 d` (2B) + 16B nibbles: $x = (q - 8) \cdot d$ | `generates-correctly` | `unsupported` (routes to CPU / `llamacpp_vulkan`) | `test_p27_quant_decoders`, `test_p34_model_compat` |
| **`Q4_1`** | `3` | `32` | `20` | `fp16 d` (2B) + `fp16 m` (2B) + 16B nibbles: $x = q \cdot d + m$ | `loadable` | `unsupported` | `test_p19_dequant_ref`, `test_p27_quant_decoders` |
| **`Q5_0`** | `6` | `32` | `22` | `fp16 d` (2B) + `uint32 qh` (4B) + 16B nibbles: $x = ((q_4 \mid q_{h}) - 16) \cdot d$ | `loadable` | `unsupported` | `test_p19_dequant_ref`, `test_p27_quant_decoders` |
| **`Q5_1`** | `7` | `32` | `24` | `fp16 d` (2B) + `fp16 m` (2B) + `uint32 qh` (4B) + 16B nibbles: $x = (q_4 \mid q_h) \cdot d + m$ | `loadable` | `recognized` (in gate) | `test_p19_dequant_ref`, `test_p27_quant_decoders` |
| **`Q8_0`** | `8` | `32` | `34` | `fp16 d` (2B) + 32 $\times$ `int8 qs`: $x = d \cdot q$ | `generates-correctly` | `recognized` (in gate) | `test_p19_dequant_ref`, `test_p27_quant_decoders`, `test_p34_model_compat` |
| **`Q8_1`** | `9` | `32` | `36` | Activation-side block (`fp16 d, s` + 32 $\times$ `int8`); **no HydroXL weight decoder** | **`recognized` (not decoded)** | **`unsupported`** | Rejected by `validateModelFile` (`QUANT_UNSUPPORTED`) |
| **`Q2_K`** | `10` | `256` | `84` | 16B 4-bit scales/mins + 64B 2-bit quants + `fp16 d, dmin` | `loadable` | `unsupported` | `test_p27_quant_decoders` |
| **`Q3_K`** | `11` | `256` | `110` | 32B `hmask` + 64B 2-bit `qs` + 12B packed 6-bit scales + `fp16 d` | `loadable` | `unsupported` | `test_p19_dequant_ref`, `test_p27_quant_decoders` |
| **`Q4_K`** | `12` | `256` | `144` | `fp16 d, dmin` + 12B packed 6-bit scales/mins + 128B 4-bit `qs` | **`performance-validated`** (`qwen2`); `loadable` (others) | `unsupported` (routes to `hydroxl_cpu` / `llamacpp_vulkan`) | `test_p19_dequant_ref`, `test_p27_quant_decoders`, `test_p29_real_model_equiv`, `p29_after_i5-1235U_IrisXe.json` |
| **`Q5_K`** | `13` | `256` | `176` | `fp16 d, dmin` + 12B packed 6-bit scales/mins + 32B `qh` + 128B `ql` | `loadable` | `unsupported` | `test_p27_quant_decoders` |
| **`Q6_K`** | `14` | `256` | `210` | 128B `ql` + 64B `qh` + 16B `int8 scales` + `fp16 d` | `generates-correctly` (`qwen2`); `loadable` (others) | `unsupported` | `test_p19_dequant_ref`, `test_p27_quant_decoders`, `test_p29_real_model_equiv` |
| **`Q8_K`** | `15` | `256` | `292` | `fp32 d` (4B) + 256B `int8 qs` + 32B `int16 bsums` | `loadable` | `unsupported` | `test_p27_quant_decoders` |

---

## 3. Adapter Strategy: Adding an Architecture Without Destabilizing Existing Models

HydroXL separates **architecture metadata & tensor-layout mapping** from **shared runtime primitives** (`HydroXLOps`, `HydroXLDequant`, `HydroXLKVCache`, `HydroXLForwardPass`). To add a new GGUF architecture family safely:

1. **Declare the enum and alias parser (`src/hydroxl/HydroXLTypes.h`):**
   - Add the new `ModelArch` enum value and extend `parse_model_arch()` with the exact `general.architecture` string(s).
2. **Map hyperparameters and tensor layout (`src/hydroxl/HydroXLModel.cpp`):**
   - Add a `case` to `HydroXLModel::loadHParams()` specifying only the family's `RoPEType` (`NORM` vs. `NEOX`), `FFNActivation` (`SWIGLU` vs. `GEGLU`), `embedding_scale`, norm epsilon, default `rope_freq_base`, and optional softcapping/sliding-window keys.
   - Do not modify existing `case` branches or shared `HydroXLForwardPass` math unless a new primitive is required behind an explicit `Qwen2HParams` flag defaulted to off (`0.0f` / `false`).
3. **Register capability & preflight contract (`src/compat/CapabilityRegistry.cpp`, `src/compat/ModelValidator.cpp`, `src/orchestration/OrchestratorInit.cpp`):**
   - Add the architecture entry to `CapabilityRegistry` and `register_default_backends()`. Because `test_p34_model_compat` checks that `parse_model_arch()`, `CapabilityRegistry`, and `OrchestratorInit` match, any omission fails the build test immediately.
   - Start new `(architecture × quantization)` pairs at `loadable` until an end-to-end generation test is added.
4. **Add a deterministic synthetic GGUF fixture and reference test (`tests/support/gguf_fixture.h`, `tests/hydroxl/test_p27_architectures.cpp`, `tests/compat/test_p34_model_compat.cpp`):**
   - Verify forward-pass logit equivalence against `llama.cpp` (`cosine_sim >= 0.9999`) and multi-quant smoke generation before raising the registry level to `generates-correctly`.
   - Regenerate [`docs/COMPATIBILITY_MATRIX.md`](../COMPATIBILITY_MATRIX.md) via `adaptive-gpu model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md`.
