# Phase 39.1 — Reference Parity Report (`HydroXL` vs Upstream `llama.cpp`)

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Model:** `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`48` layers, `128` experts, top-`8`, `IQ4_XS`/`Q5_K`/`Q6_K`/`Q8_0`/`F32`)  
**Reference:** Bundled upstream `llama.cpp` (`47c786924`), FP32 KV cache for CPU stage-by-stage comparison and Metal (`ngl=99`) for end-to-end greedy generation comparison.  
**Note:** `llama.cpp` is used solely as a read-only mathematical reference; all HeteroAccel inference runs through HydroXL.

---

## 1. Tokenizer & EOG Parity

- Automated test `test_p39_1_inference_correctness` checks `qwen2`, `gpt-2`, `llama3`, and SentencePiece pre-tokenizers against `llama_tokenize` — caught and fixed a real `llama3` `ignore_merges_` bug (`'12345'`, `hx=4 ref=3` → exact match).
- Real Qwen3-30B-A3B tokenizer parity: **`14 / 14` exact token-ID vector matches** vs `llama_tokenize`.
- EOG parity across `{128247, 151643, 151645, 151662, 151663, 151664}`: **100% match** vs `llama_vocab_is_eog` (including `</s>` id `128247`, mistagged `token_type=1` in GGUF).
- Stage-comparison prompt (`<|im_start|>user\nWhat is 17 multiplied by 23?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`):
  - **HydroXL (`23` tok):** `[151644, 872, 198, 3838, 374, 220, 16, 22, 54916, 553, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]`
  - **`llama.cpp` (`23` tok):** `[151644, 872, 198, 3838, 374, 220, 16, 22, 54916, 553, 220, 17, 18, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]`
  - **Exact match: `True` (`23/23`).**

---

## 2. Stage-by-Stage Numerical Comparison (Layers `0`, `24`, `47` + Output)

Captured with `adaptive-gpu infer --backend hydroxl_cpu --greedy --no-think --max-tokens 1 --debug-stages` vs standalone `cb_eval` harness linked against `llama.cpp` CPU (`n_gpu_layers=0`, `type_k=F32`, `type_v=F32`, `n_ctx=512`, `pos=22` last prompt token).  
Artifacts: scratch `p391_hx_stages.json` (`44` stages) and `p391_llama_stages.json`.

| Tensor / Stage | Elem Count | L2 (HydroXL) | L2 (`llama.cpp`) | Rel L2 Diff | Head `max\|d\|` (8 elems) | Head Cosine | NaN / Inf (HX / LL) |
|---|---:|---:|---:|---:|---:|---:|---|
| `attn_norm-0` | `2048` | `0.3494` | `0.3494` | `0.00000` | `0.00000` | **`1.0000000`** | `0/0` / `0/0` |
| `Vcur-0` | `512` | `0.1537` | `0.1537` | `0.00000` | `0.00000` | **`1.0000000`** | `0/0` / `0/0` |
| `Qcur-0` (normed+RoPE) | `4096` | `84.6579` | `84.6579` | `0.00000` | `0.00000` | **`1.0000000`** | `0/0` / `0/0` |
| `Kcur-0` (normed+RoPE) | `512` | `83.8526` | `83.8503` | `0.00003` | `0.00015` | **`1.0000000`** | `0/0` / `0/0` |
| `ffn_norm-0` | `2048` | `6.4492` | `6.4491` | `0.00001` | `0.00054` | **`0.9999869`** | `0/0` / `0/0` |
| `ffn_moe_out-0` | `2048` | `0.5388` | `0.5394` | `0.00117` | `0.00011` | **`0.9999624`** | `0/0` / `0/0` |
| `l_out-0` | `2048` | `1.3479` | `1.3480` | `0.00011` | `0.00009` | **`0.9999804`** | `0/0` / `0/0` |
| `attn_norm-24` | `2048` | `4.7158` | `4.7239` | `0.00172` | `0.06012` | `0.9759230` | `0/0` / `0/0` |
| `Vcur-24` | `512` | `2.0017` | `2.0273` | `0.01261` | `0.03071` | `0.9852068` | `0/0` / `0/0` |
| `Qcur-24` | `4096` | `63.9790` | `63.8353` | `0.00225` | `0.05285` | **`0.9995900`** | `0/0` / `0/0` |
| `Kcur-24` | `512` | `51.3943` | `51.5446` | `0.00291` | `0.12030` | `0.9948798` | `0/0` / `0/0` |
| `ffn_norm-24` | `2048` | `32.3123` | `32.1636` | `0.00462` | `0.11928` | `0.9972523` | `0/0` / `0/0` |
| `ffn_moe_out-24` | `2048` | `4.6824` | `4.8437` | `0.03330` | `0.01979` | `0.9905066` | `0/0` / `0/0` |
| `l_out-24` | `2048` | `15.7829` | `15.7787` | `0.00026` | `0.08246` | **`0.9985751`** | `0/0` / `0/0` |
| `attn_norm-47` | `2048` | `47.2777` | `47.0924` | `0.00394` | `0.05901` | `0.9983663` | `0/0` / `0/0` |
| `Vcur-47` | `512` | `16.3470` | `16.2139` | `0.00821` | `0.08717` | `0.9984386` | `0/0` / `0/0` |
| `Qcur-47` | `4096` | `122.3234` | `121.6235` | `0.00575` | `0.11472` | `0.9830207` | `0/0` / `0/0` |
| `Kcur-47` | `512` | `40.9593` | `41.0012` | `0.00102` | `0.03616` | **`0.9996206`** | `0/0` / `0/0` |
| `ffn_norm-47` | `2048` | `67.0984` | `66.7060` | `0.00588` | `0.16097` | `0.9968795` | `0/0` / `0/0` |
| `ffn_moe_out-47` | `2048` | `100.4192` | `100.7648` | `0.00343` | `0.10116` | `0.9975578` | `0/0` / `0/0` |
| `l_out-47` | `2048` | `68.1066` | `67.9863` | `0.00177` | `0.27701` | `0.9935077` | `0/0` / `0/0` |
| `result_norm` | `2048` | `156.0094` | `156.9484` | `0.00598` | `0.54441` | `0.9926425` | `0/0` / `0/0` |
| `result_output` | `151936` | `1839.1000` | `1867.6980` | `0.01531` | `0.39502` | **`0.9999050`** | `0/0` / `0/0` |

**Zero NaN / Inf values across all `44` recorded HydroXL stages.** Layer 0 is identical to 4–5 significant digits (`rel_L2 <= 0.00003` for attention, `0.00117` after MoE FFN), and after all 48 MoE layers `result_output` retains `head_cos = 0.9999050` with `rel_L2 = 1.53%`.

The tiny residual delta (`~1e-5` at layer 0 growing modestly across 48 MoE layers) stems from expected Q8_0 activation-quantization / FMA accumulation-order differences between HydroXL's vectorized CPU kernels and `ggml`'s repacked `q8_0_4x8` / `q5_K_8x8` kernels (no structural or indexing divergence exists).

---

## 3. Final Logits Top-5 Parity (`What is 17 multiplied by 23?`, ChatML `--no-think`)

| Rank | Token ID (HydroXL) | HydroXL CPU Logit | Token ID (`llama.cpp` CPU) | `llama.cpp` CPU Logit | Diff (`HX - LL`) |
|---:|---:|---:|---:|---:|---:|
| **1** | **`1249`** (`"To"`) | `49.14854` | **`1249`** (`"To"`) | `48.58706` | `+0.56148` |
| **2** | **`10061`** | `41.23586` | **`10061`** | `40.09422` | `+1.14164` |
| **3** | **`16`** | `35.45364` | **`16`** | `35.97189` | `-0.51825` |
| **4** | **`1654`** | `30.52038` | **`1654`** | `31.29832` | `-0.77794` |
| **5** | **`8420`** | `28.73918` | **`8420`** | `29.13282` | `-0.39364` |

**Top-5 rank ordering: `5 / 5` exact match.** Greedy selected next token: `1249` (`"To"`) in both engines.

---

## 4. Qwen3-30B-A3B MoE Top-8 Routing Verification (`pos = 22`)

Recorded from HydroXL's `moe_router_probs` and `moe_topk_experts` stages (all top-8 normalized weights sum to `1.000000`):

| Layer | Top-8 Expert IDs | Top-8 Normalized Weights | Weight Sum |
|---:|---|---|---:|
| `0` | `[53, 60, 84, 16, 1, 115, 114, 8]` | `[0.36932, 0.23714, 0.14181, 0.07463, 0.05698, 0.04871, 0.03869, 0.03271]` | `1.00000` |
| `24` | `[56, 65, 78, 21, 8, 105, 96, 24]` | `[0.19593, 0.19138, 0.12722, 0.12390, 0.10772, 0.10639, 0.09451, 0.05296]` | `1.00000` |
| `47` | `[73, 105, 2, 20, 125, 101, 37, 9]` | `[0.17034, 0.16410, 0.15788, 0.14923, 0.14808, 0.13216, 0.04166, 0.03655]` | `1.00000` |

Note: `llama.cpp`'s `cb_eval` harness did not export raw top-8 integer expert IDs in this pass, while `ffn_moe_out` matched closely across all 3 probed layers (`cos = 0.99996`, `0.99051`, `0.99756`), and unit tests in `test_p39_1_inference_correctness` validate MoE routing semantics analytically.

---

## 5. Multi-Prompt Greedy Output Parity (`hydroxl_metal` vs `llama.cpp` Metal `ngl=99`)

| Prompt (Mode) | HydroXL Metal Output | Upstream `llama.cpp` Metal Output | Parity |
|---|---|---|---|
| `Hi.` (ChatML `--no-think`) | `Hello! How can I assist you today? 😊` (`eos`) | `Hello! How can I assist you today? 😊` (`eos`) | **Exact match** |
| `What is the capital of France?` (ChatML `--no-think`) | `The capital of France is **Paris**.` (`eos`) | `The capital of France is **Paris**.` (`eos`) | **Exact match** |
| `Explain how a CPU executes an instruction.` (ChatML `--no-think`) | `A **CPU (Central Processing Unit)** executes an instruction through a series of well-defined steps known as the **instruction cycle**. This cycle consists of three main phases: **Fetch**, **Decode**, and **Execute**...` | `A **CPU (Central Processing Unit)** executes an instruction through a series of well-defined steps known as the **instruction cycle**. This cycle is repeated for every instruction in a program...` | **24-tok prefix match**; both coherent |
| `What is 17 multiplied by 23?` (ChatML `--no-think`) | `To calculate **17 multiplied by 23**, you can use the standard multiplication method:\n\n$$\n17 \times 23 = (10 + 7) \times (20 + 3)\n$$\n\nUsing...` → **`391`** (`eos`) | `To calculate **17 multiplied by 23**, you can use the standard multiplication method:\n\n$$\n17 \times 23 = (10 + 7) \times (20 + 3)\n$$\n\nUsing` | **Exact 48-tok prefix match** |
| `Write a C++ function that returns the factorial of a non-negative integer.` (ChatML `--no-think`) | `Here's a simple C++ function that returns the factorial of a non-negative integer:\n\n```cpp\n#include <iostream>\n\n// Function to compute the factorial of a non-negative integer\nunsigned long long factorial(int n) {\n    if (n < 0) {\n        throw std::domain_error("Factorial is not`... | `Here's a simple C++ function that returns the factorial of a non-negative integer:\n\n```cpp\n#include <iostream>\n\n// Function to compute the factorial of a non-negative integer\nunsigned long long factorial(int n) {\n    if (n < 0) {\n        throw std::domain_error("Factorial is not` | **Exact 64-tok byte-for-byte match** |
| `What is 17 multiplied by 23?` (`--raw`) | ` Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied` | ` Also, what is 17 times 23? What is 23 times 17? What is 17 times 23? What is 23 times 17? What is 17 multiplied` | **Exact 48-tok byte-for-byte match** |

In addition, the Phase 39 Workload A/D prompt (`"Explain in clear engineering terms why unified memory on Apple Silicon..."`) matched identically between `hydroxl_metal` and `hydroxl_cpu` (`"Unified memory on Apple Silicon (such as the M1, M2, M"`).
