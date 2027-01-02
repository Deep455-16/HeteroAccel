# Phase 34 Engineering & Verification Report — Model Compatibility, Format Support & Capability Registry

**Repository:** `Deep455-16/HeteroAccel` (branch `main`)  
**Phase:** 34 — Model Compatibility, Format Support & Capability Registry  
**Build Configuration:** Windows 11 x64, MSVC (`Release`), `HETEROACCEL_ENABLE_VULKAN=ON`, `HETEROACCEL_ENABLE_CUDA=OFF`  
**Evaluation Hardware:** 12th Gen Intel(R) Core(TM) i5-1235U (10 cores / 12 threads), 16,108 MB system RAM, Intel(R) Iris(R) Xe Graphics (Vulkan 1.3.250), **no NVIDIA CUDA device**  
**Test Models:** `D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (`qwen2`, 468.6 MiB, 291 tensors: `F32x121`, `Q4_Kx12`, `Q5_0x133`, `Q6_Kx12`, `Q8_0x13`) + deterministic synthetic GGUF v3 fixtures across 6 architecture families and 4 weight encodings (`F32`, `F16`, `Q4_0`, `Q8_0`)  

---

## 1. Summary of Phase 34 Changes

Phase 34 introduces a single code-owned model compatibility registry (`agr_compat`), a header-only GGUF preflight validator (`validateModelFile` / `preflightError`) that rejects malformed or unsupported models before allocating weights, a drift-checked compatibility matrix (`docs/COMPATIBILITY_MATRIX.md`), and the `adaptive-gpu model info|validate|matrix` CLI subcommands.

### Files Created
- `src/compat/CapabilityRegistry.h`, `src/compat/CapabilityRegistry.cpp`: Formal four-level support taxonomy (`recognized`, `loadable`, `generates-correctly`, `performance-validated`, plus `unsupported`), declarative per-architecture and per-quantization tables, `(architecture × quantization)` pair matrix, evidence target/file cross-references, and deterministic Markdown/JSON renderers (`renderMarkdown()`, `renderJson()`).
- `src/compat/ModelValidator.h`, `src/compat/ModelValidator.cpp`: Header-only GGUF validator (`validateModelFile`) and adapter preflight hook (`preflightError`) verifying file existence/size, magic/version (v2/v3), architecture support, tokenizer compatibility (`gpt2` with `merges`, `llama`), hyperparameter consistency (`n_heads % n_kv_heads == 0`, even head/RoPE dimensions, nonzero layers), required tensor presence and shapes (including fused vs. split QKV/FFN and tied LM heads), block-size alignment, disk byte-range bounds (`TENSOR_TRUNCATED`), context-window limits, and resident RAM estimates before any weight buffer is allocated.
- `tests/compat/test_p34_model_compat.cpp`: 8 verification suites (registry/orchestrator consistency & evidence existence check, golden valid GGUF checks, 13 negative preflight/no-allocation checks, 6×4 = 24 `(architecture × quantization)` forward-pass generation smoke tests, tokenizer/chat-template checks, evidence-level discipline, `docs/COMPATIBILITY_MATRIX.md` drift guard, and JSON contract checks).
- `docs/COMPATIBILITY_MATRIX.md`: Auto-generated compatibility matrix produced by `adaptive-gpu model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md`.
- `docs/PHASE_34_REPORT.md`: This report.

### Files Modified
- `CMakeLists.txt`: Added `agr_compat` static library (`CapabilityRegistry.cpp`, `ModelValidator.cpp`) and linked it into `agr_orchestration` and `adaptive-gpu`.
- `tests/CMakeLists.txt`: Registered `test_p34_model_compat` (138th CTest target) with `AGR_SOURCE_DIR` definition.
- `tests/support/gguf_fixture.h`: Extended `TinyArchSpec` (`weight_type`) with reference `F16`, `Q4_0`, and `Q8_0` encoders (`floatToHalf`, `encodeTensorData`) while keeping `GGML_F32` default byte-identical.
- `src/orchestration/OrchestratorInit.cpp`: Synchronized `hydroxl_cpu` and `hydroxl_vulkan` declared `supported_quant_types` (`{0,1,2,3,6,7,8,10,11,12,13,14,15}`) and `supported_arch` (`{"llama","qwen2","qwen2_vl","mistral","mistral3","phi2","phi3","gemma","gemma2"}`) with `HydroXLTypes.h` (`is_quant_type_supported`, `parse_model_arch`), removing the unimplemented quant IDs `16, 17` and `"phi"` alias.
- `src/orchestration/HydroXLEngineAdapter.cpp`: Added `compat::preflightError(model_path, /*hydroxl=*/true)` at the start of `HydroXLCpuEngineAdapter::initialize` and `HydroXLVulkanEngineAdapter::initialize` so corrupt or unsupported GGUF files fail before `HydroXLModel::load` or Vulkan initialization.
- `src/orchestration/LlamaCppEngineAdapter.cpp`: Added `compat::preflightError(model_path, /*hydroxl=*/false)` at the start of `LlamaCppEngineAdapter::initialize` to reject file-level corruption (`GGUF_BAD_MAGIC`, `TENSOR_TRUNCATED`, etc.) without blocking `llama.cpp` on HydroXL-specific architecture/quant limits.
- `src/cli/main.cpp`: Added `adaptive-gpu model info <path> [--json]`, `adaptive-gpu model validate <path> [--engine hydroxl|llamacpp|all] [--n-ctx N] [--probe-llamacpp] [--json]` (exit codes `0` usable, `2` not usable, `1` usage/IO error), and `adaptive-gpu model matrix [--markdown|--json] [--output <file>]`.
- `docs/SUPPORTED_MODELS_AND_QUANTS.md`: Documented the four support levels, clarified that only `qwen2` has a native chat template (`chatml`) while other families use `plain`, documented that `Q8_1` (`9`) is recognized by the GGUF parser but not decoded by HydroXL, linked `docs/COMPATIBILITY_MATRIX.md`, and added the architecture-adapter strategy section.
- `README.md`: Updated test count (`138`), Phase 34 row, `adaptive-gpu model` CLI overview, repository layout (`src/compat/`), and links.

---

## 2. Verification Commands, Exit Codes & Observed Outputs

| Command | Outcome | Exit Code | Observed Result |
|---|---|---:|---|
| `cmake --build .\build --config Release --target adaptive-gpu test_p34_model_compat` | Succeeded | `0` | Built `agr_compat.lib`, `adaptive-gpu.exe`, `test_p34_model_compat.exe` cleanly. |
| `.\build\Release\adaptive-gpu.exe model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md` | Succeeded | `0` | Wrote 69-line deterministic LF-normalized `docs/COMPATIBILITY_MATRIX.md`. |
| `.\build\tests\Release\test_p34_model_compat.exe` | **8/8 suites passed** | `0` | Verified registry consistency, 24/24 `(arch × quant)` smoke pairs, 13 negative preflight cases (`< 250 ms` on 16 GiB declared truncated tensor), tokenizer/chat templates, and doc drift guard. |
| `cmake --build .\build --config Release` | Full Release build succeeded | `0` | All libraries, CLI binaries, SDK targets, and 138 test executables compiled and linked with zero errors and zero new warnings in touched files. |
| `.\build\Release\adaptive-gpu.exe model info D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` | Succeeded | `0` | Reported `qwen2 (chatml)`, `gpt2` vocab `151936`, `468.6 MiB`, `291 tensors` (`F32x121 Q4_Kx12 Q5_0x133 Q6_Kx12 Q8_0x13`), est. RAM `hydroxl ~2.53 GiB`, `llama.cpp ~748.6 MiB`. |
| `.\build\Release\adaptive-gpu.exe model validate D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --json` | Succeeded (`"valid": true`) | `0` | `hydroxl_cpu` usable (`loadable`), `llamacpp` usable (`recognized`), `hydroxl_vulkan` not usable (`Q5_0` not in `{0,1,7,8}` gate). |
| `.\build\Release\adaptive-gpu.exe model validate test_cli_corrupt.gguf` | Rejected corrupt file | `2` | Emitted `[error] GGUF_BAD_MAGIC (file): Not a GGUF file (bad magic)` with remediation message and exit code `2`. |
| `ctest --test-dir .\build -C Release --output-on-failure --parallel 2` | **138/138 passed, 0 failed, 0 skipped** | `0` | Complete Release regression suite passed in `173.59 sec`. |

---

## 3. Evidence Classification Matrix

| Capability | Evidence Label | Exact Scope & Basis |
|---|---|---|
| `CapabilityRegistry`, `ModelValidator`, preflight hooks, `adaptive-gpu model` CLI | `Implemented` + `Build-tested` + `Runtime-tested` | Verified by `test_p34_model_compat` (8 suites) and live CLI runs on Windows 11 x64 MSVC Release (`138/138` CTest). |
| 6 architectures × 4 fixture weight encodings (`F32`, `F16`, `Q4_0`, `Q8_0`) = 24 pairs | `Runtime-tested` *(synthetic fixtures)* | Each pair is written to GGUF v3, validated, loaded into `HydroXLModel`, and stepped for 2 tokens in `HydroXLForwardPass` producing finite logits (`test_p34_model_compat` Suite 4); `F32` also verified for logit equivalence vs. `llama.cpp` in `test_p27_architectures`. |
| Remaining 9 decoded GGML quant types (`Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`) | `Runtime-tested` *(block decoders: `loadable`)* | Reference-tested against upstream `ggml-quants.c` in `test_p19_dequant_ref` and `test_p27_quant_decoders`. Except for `qwen2` (`Q4_K`/`Q6_K` in real `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`), these pairs are capped at `loadable` in `CapabilityRegistry`. |
| Real-weight model validation & benchmarking (`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`) | `Runtime-tested` *(single developer machine)* | Validated and benchmarked on Intel Core i5-1235U + Intel Iris Xe Graphics (`test_p29_real_model_equiv`, `docs/benchmarks/p29_after_i5-1235U_IrisXe.json`). |
| Real-weight multi-GB models for `llama`, `mistral`, `phi3`, `gemma`, `gemma2` | `Blocked / Unevidenced` *(resource-gated / no local weights)* | Only synthetic GGUF fixtures were executed for these 5 architecture families; no multi-GB real weight files were downloaded or run on the 16 GB developer host. |
| NVIDIA CUDA inference execution & multi-OS remote CI completion | `Blocked / Unevidenced` | No NVIDIA GPU is present on the host; remote GitHub Actions CI status polling is not performed via local API calls (viewable at <https://github.com/Deep455-16/HeteroAccel/actions>). |

---

## 4. Known Limitations & Honest Scope Boundaries

1. **Real-weight coverage vs. synthetic architecture fixtures:** Only `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (`qwen2`) is tested with real trained weights on disk. The other five architecture families (`llama`, `mistral`/`mistral3`, `phi3`/`phi2`, `gemma`, `gemma2`) are verified for GGUF loading, forward-pass finite-logit generation (`F32`, `F16`, `Q4_0`, `Q8_0`), and `F32` numerical equivalence against `llama.cpp` using small deterministic synthetic GGUF files (`test_p27_architectures`, `test_p34_model_compat`), because downloading multi-GB models is resource-gated.
2. **Chat template coverage:** Only `qwen2` / `qwen2_vl` has a native chat control-token template (`TemplateFamily::CHATML`). Other architectures use `TemplateFamily::PLAIN` (`User:` / `Assistant:`); native Llama-3, Mistral `[INST]`, Phi-3, and Gemma chat templates are not implemented.
3. **`Q8_1` (`GGMLType = 9`) and I-quants (`IQ2_*`, `IQ3_*`, `IQ4_*`):** `Q8_1` block geometry is recognized by `GGUFLoader` for offset calculation, but HydroXL does not implement a weight decoder for `Q8_1` or `IQ*` types and rejects models that use them on required weight tensors (`QUANT_UNSUPPORTED`) before allocating memory.
