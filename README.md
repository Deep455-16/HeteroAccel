<div align="center">

<img src="docs/assets/banner.svg" alt="HeteroAccel: a hardware-aware collaborative inference runtime for local LLMs" width="100%">

<br>

**Detect the machine, partition the workload across cooperating engines, validate every capability, and fuse verified results safely.**

![Version 0.36.0](https://img.shields.io/badge/version-0.36.0-2ea44f?style=for-the-badge)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![CMake 3.20+](https://img.shields.io/badge/CMake-3.20%2B-064F8C?style=for-the-badge&logo=cmake&logoColor=white)
![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-0078D4?style=for-the-badge)
![Vulkan](https://img.shields.io/badge/Vulkan-compute-AC162C?style=for-the-badge&logo=vulkan&logoColor=white)
![Metal](https://img.shields.io/badge/Metal-Apple%20Silicon-000000?style=for-the-badge&logo=apple&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-optional-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

[Why](#-why-heteroaccel) · [Status](#-status-at-a-glance) · [Architecture](#️-architecture) · [Collaboration](#-collaborative-multi-engine-runtime-phases-3132) · [Models & Quants](#-supported-architectures--quantization-types) · [Phases](#️-phase-progress) · [Build](#-platform-build-instructions) · [Usage & Examples](#-native-hydroxl-cli--sdk-examples) · [Benchmarks](#-performance--reproducible-benchmarks) · [Testing](#-testing) · [Limitations](#️-known-limitations--memory-pressure-warning) · [Layout](#️-repository-layout) · [Developer guide](#️-developer-guide) · [Troubleshooting](#-troubleshooting)

</div>

HeteroAccel is a unified, hardware-adaptive, collaborative multi-engine inference runtime. It inspects CPU, system RAM, unified memory residency (`mincore` / Mach `TASK_VM_INFO`), Apple Metal devices, physical vs. software Vulkan ICDs, and NVIDIA CUDA driver capabilities; analyzes GGUF model architecture, quantization, and memory feasibility; and orchestrates **HydroXL** (native dependency-free engine with zero-copy quantized `mmap` + Metal compute), **llama.cpp** (high-throughput quantized CPU/Metal/Vulkan/CUDA engine), and **Colibri** (deterministic structural, complexity, and cross-engine verification analyzer) either individually or as a cooperating DAG pipeline with intermediate-result exchange, memory-constrained model eviction, and evidence-weighted result fusion.

<img src="docs/assets/pipeline.svg" alt="Pipeline: detect, check, plan, execute, fall back safely" width="100%">

> [!IMPORTANT]
> **M2.5 Release Status (HEAD `bf6c48a`):** On **Apple M5 Pro (`24 GiB` unified memory, Metal)** running **`Qwen3-30B-A3B-IQ4_XS.gguf`** (`15.33 GiB`, `n_ctx=2048`, greedy), native **HydroXL Metal (`hydroxl_metal`)** achieves **`100.97 tok/s` median** at 256 tokens (`mean 100.94 ± 0.07`, `NORMAL` pressure, `0 MiB` additional swap, **`+31.54%`** above M0 `76.76 tok/s`) and **`95.37 tok/s` median** at 1024 tokens (`mean 95.22 ± 0.28`, `NORMAL` pressure, `0 MiB` additional swap) — paired with universal multi-model conversational intelligence (`ModelChatAdapter`, `ReasoningStreamParser`, `ConversationManager`). All **`155/155`** CTest suites pass at `b1c4b12` on both `HETEROACCEL_ENABLE_METAL=ON` and `HETEROACCEL_ENABLE_METAL=OFF`. See [M2.5 90+ tok/s Throughput Report](docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md), [M2.5 Conversational Intelligence Report](docs/history/M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md), [M2.5 Memory Pressure Audit](docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md), and raw JSON artifacts ([256-tok](docs/benchmarks/hydroxl_bench_20261231_120932.json), [1024-tok](docs/benchmarks/hydroxl_bench_20261231_121026.json)).
>
> **M18–M24 and after (1 January 2027):** **`Qwen3-Coder-Next` 80B `Q4_1`** (`46.8 GiB`, twice the Mac's memory) runs natively on Metal at **`50–54 tok/s`** on new prompts, from `19.3–19.6` on the CPU before, and reads prompts of 1,024 tokens at **`600 tok/s`** in the benchmark and `357–480 tok/s` with real text, from `98`. **`Qwen3-30B-A3B`** decodes at **`117 tok/s`** and reads prompts of 512 tokens at **`2,231 tok/s`**, from `210`. See [docs/benchmarks/MODEL_PERFORMANCE.md](docs/benchmarks/MODEL_PERFORMANCE.md).
>
> **Against llama.cpp on the same Mac (2 January 2027):** the 30B is `1.34–1.71×` as fast for prompts and `1.25×` for decoding on the GPU, and `2.4–2.9×` and `1.09×` on the CPU. The 80B is `4.0–6.2×` and `2.0×` as fast on the CPU; llama.cpp cannot run it on this GPU. These figures hold for Apple Silicon only. **Continuing on an Intel machine? Read [docs/development/INTEL_HANDOVER.md](docs/development/INTEL_HANDOVER.md).**
>
> **Hardware validation scope (`Physically validated` vs. `Compile/Runtime-tested` vs. `Planned`).** Physical hardware validation spans **(a)** **Apple M5 Pro (15C arm64, 24 GiB Unified Memory, Metal)** running `Qwen3-30B-A3B-IQ4_XS.gguf` (M0–M2.5 + Phases 36–39.1) and **(b)** Windows 11 **Intel Core i5-1235U (10C/12T) + Intel Iris Xe Graphics (Vulkan 1.3.250, 16 GB RAM)** running `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (Phases 29–35). CUDA (`GGML_CUDA`, Linux CUDA 12.6 CI) is compile- and fallback-tested; physical NVIDIA GPU, native AMD ROCm, and multi-node execution remain **Planned / Pending Hardware**.

## 📑 Contents

[Why HeteroAccel](#-why-heteroaccel) · [Status at a glance](#-status-at-a-glance) · [Architecture](#️-architecture) · [Collaborative Multi-Engine Runtime](#-collaborative-multi-engine-runtime-phases-3132) · [Supported architectures & quantization types](#-supported-architectures--quantization-types) · [Phase progress](#️-phase-progress) · [Platform build instructions](#-platform-build-instructions) · [Usage & SDK examples](#-native-hydroxl-cli--sdk-examples) · [Automatic backend selection & fallback](#-automatic-backend-selection--fallback) · [Performance & reproducible benchmarks](#-performance--reproducible-benchmarks) · [Testing](#-testing) · [Known limitations](#️-known-limitations--memory-pressure-warning) · [Repository layout](#️-repository-layout) · [Developer guide](#️-developer-guide) · [Troubleshooting](#-troubleshooting) · [Contributing](#-contributing)

---

## 🎯 Why HeteroAccel

Calling a single inference engine directly assumes the model fits, the backend works, the hardware is what you expect, and probabilistic token generation alone is sufficient for structural and algorithmic accuracy. HeteroAccel adds hardware verification, capability filtering, multi-engine workload partitioning, deterministic structural verification, and safe fallback in front of that call:

| Problem | What HeteroAccel does |
|---|---|
| ❓ "Will this model run here?" | `analyze`, `plan`, and `ha_model_memory_estimate` inspect the GGUF header/tensors and detected hardware before loading weights. |
| 🤝 Single-engine blind spots | `CollaborativeExecutionOrchestrator` decomposes complex queries into DAG waves across **HydroXL** (semantic framing), **llama.cpp** (deep quantized generation), and **Colibri** (deterministic AST/loop complexity & cross-engine verification), exchanging intermediate outputs and fusing validated findings via `ResultFusionEngine`. |
| 🔌 Backend detected ≠ backend usable | Backends declare supported GGML quantization IDs, architecture families, physical-GPU gates, and minimum RAM/VRAM; software Vulkan rasterizers (`llvmpipe`, `lavapipe`, `SwiftShader`) are explicitly flagged as `is_software = true` so they are never mistaken for physical GPU acceleration. |
| 💾 Limited RAM / VRAM | `CollaborativeResourceManager` measures real OS process RSS / Peak RSS (`GetProcessMemoryInfo` / `/proc/self/status` / `mach_task_basic_info`), tracks per-engine memory budgets, and automatically serializes waves with model eviction (`MemoryConstrainedSwap`) when concurrent engines would exceed the RAM budget. |
| 🛟 Backend fails at runtime | `EngineOrchestrator::create_engine_with_report` captures initialization failures and automatically falls back to `hydroxl_cpu`, recording `attempted_backend`, `selected_backend`, `fallback_occurred`, and `fallback_reason`. |
| 🌐 Streaming UTF-8 corruption | `HydroXLTokenizer::decodeTokenStreaming` buffers incomplete multibyte UTF-8 sequences split across BPE tokens so streaming callbacks never emit premature replacement characters (`U+FFFD`) or broken UTF-8 bytes across English, Devanagari/Hindi, emoji, math, and code. |

---

## 🚦 Status at a glance

| Engine / Subsystem | Backend | Validation Classification | Verified Environment & Notes |
|---|---|---|---|
| **HydroXL** *(Native Engine)* | CPU (`hydroxl_cpu`) | **`PHYSICALLY HARDWARE-VALIDATED`** | Multi-threaded row-parallel `matvec` across 8 architectures (`15` quantized decoders incl. `IQ4_XS` / `IQ4_NL`, `qwen3` / `qwen3moe`); zero-copy quantized `mmap` for large/MoE models; UTF-8 byte-level BPE streaming verified on Intel Core i5-1235U and Apple M5 Pro. |
| **HydroXL** *(Native Engine)* | Vulkan (`hydroxl_vulkan`) | **`PHYSICALLY HARDWARE-VALIDATED`** | SPIR-V compute shaders (`matvec`, `rmsnorm`, `swiglu`) verified on Intel Iris Xe Graphics (Vulkan 1.3.250); 100% greedy token match with `hydroxl_cpu` (`test_p22_vulkan_engine`). Supports `F32`, `F16`, `Q5_1`, `Q8_0` (`test_p32_release_validation`). |
| **HydroXL** *(Native Engine)* | Metal (`hydroxl_metal`) | **`PHYSICALLY HARDWARE-VALIDATED`** *(M2.5 / Apple M5 Pro)* | Zero-copy `MAP_SHARED` `mmap` + M0–M2.5 MSL kernels (concurrent encoder, 2-CB pipelining, parallel argmax, Split-K F32 router & Q8_0, `NSG=2` Q5_K/Q6_K/IQ4_XS, concurrent Q/K/V, MoE `IQ4_XS` 2-blk, **GQA-grouped Split-KV FlashDecoding**, **GPU sample pre-filtering**, zero CPU fallback) + universal conversational intelligence: **`100.97 tok/s` median (256-tok)** / **`95.37 tok/s` median (1024-tok)** (`NORMAL` pressure, `0 MiB` additional swap) on real **`Qwen3-30B-A3B-IQ4_XS.gguf`** (`15.33 GiB`). Exact `1325/1325` greedy parity M0→M2.5 ([M2_5_90PLUS_THROUGHPUT_REPORT.md](docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md)). Since M18: prompts on the M5 [matrix units](docs/design/MATRIX_UNITS.md), and Qwen3-Next with an [expert cache](docs/design/EXPERT_CACHE.md) for models larger than memory. |
| **llama.cpp** *(Compatibility Engine)* | CPU (`llamacpp_cpu`) | **`PHYSICALLY HARDWARE-VALIDATED`** | Verified via `LlamaCppEngineAdapter`, `llm --cpu`, `run`, `chat`, and collaborative execution on Intel Core i5-1235U (`21.00–27.01 tok/s`) and Apple M5 Pro (`3792.95 tok/s` synthetic). |
| **llama.cpp** *(Compatibility Engine)* | Vulkan (`llamacpp_vulkan`) | **`PHYSICALLY HARDWARE-VALIDATED`** | Built with `HETEROACCEL_ENABLE_VULKAN=ON` (`GGML_VULKAN=ON`). Verified on Intel Iris Xe (`31.34 tok/s` standalone decode; concurrent GPU offload in Wave 0 alongside `HydroXL` on CPU). |
| **llama.cpp** *(Compatibility Engine)* | Metal (`metal` / `llama_metal`) | **`PHYSICALLY HARDWARE-VALIDATED`** *(Real 30B-A3B / Apple M5 Pro)* | Built with `HETEROACCEL_ENABLE_METAL=ON` (`GGML_METAL=ON`) + `llama_synchronize(ctx_)` accurate timing. Verified on **`Qwen3-30B-A3B-IQ4_XS.gguf`** (**`285.34 ± 14.23 tok/s`** prefill, **`84.45 ± 3.51 tok/s`** decode, `0.0 MiB` swap delta) and synthetic `Qwen2 Q8_0` ([PHASE_38_COMPLETION_REPORT.md](docs/history/PHASE_38_COMPLETION_REPORT.md)). |
| **llama.cpp** *(Compatibility Engine)* | CUDA (`cuda`) | **`COMPILE-TESTED` + `SOFTWARE-TESTED`** *(Pending Physical NVIDIA GPU)* | `-DHETEROACCEL_ENABLE_CUDA=ON` enables `GGML_CUDA`, `CudaRuntime` driver API, `CUDAAllocator`, and `LlamaCppEngineAdapter` (`cuda`). Compiled with `nvcc` 12.6 in Linux CI (`build-linux-cuda`); driver-absence safety and CPU fallback verified in `test_p26_*` & `test_p32_release_validation`. |
| **Colibri** *(Specialized Analyzer)* | CPU (`colibri_cpu`) | **`PHYSICALLY HARDWARE-VALIDATED`** | Deterministic AST/loop nesting depth (`O(1)`–`O(N^k)`), concurrency hazard analysis, balanced delimiter verification, GGUF metadata inspection, and intermediate-output verification (`<200 ms`). |
| **Collaborative Runtime** | Multi-Engine DAG (`HydroXL` + `llama.cpp` + `Colibri`) | **`PHYSICALLY HARDWARE-VALIDATED`** | `QueryUnderstandingEngine`, `WorkloadPartitioner`, `CollaborativeExecutionOrchestrator`, `CollaborativeResourceManager`, and `ResultFusionEngine` verified end-to-end via CLI, C API, and C++ SDK. |

---

## 🏗️ Architecture

```mermaid
flowchart TB
    USER["User Application / adaptive-gpu CLI / Public C & C++ SDK"]
    UNI["HeteroAccel Unified Inference Interface (collaborate / infer / run / chat)"]
    QRY["QueryUnderstandingEngine (Intent, Code/Loop/Concurrency/Metadata Signals)"]
    PRT["WorkloadPartitioner (Selective 1-Engine vs. Multi-Engine DAG Waves)"]
    RES["CollaborativeResourceManager (HardwareDetector + Quantized Memory Model + OS RSS)"]
    ORC["CollaborativeExecutionOrchestrator (Wave Scheduler, Intermediate Bus, Eviction)"]

    subgraph Engines["Cooperating Execution Engines"]
        HX["HydroXL Native Engine (hydroxl_metal / hydroxl_cpu / hydroxl_vulkan)"]
        LC["llama.cpp Compatibility Engine (metal / llamacpp_vulkan / llamacpp_cpu / cuda)"]
        CB["Colibri Specialized Engine (colibri_cpu)"]
    end

    BUS["Intermediate Result Exchange Bus (Upstream Text, Token IDs, Telemetry)"]
    FUS["ResultFusionEngine (Sanitization, Contradiction Detection, Anti-Majority-Vote Ranking)"]
    OUT["Unified Collaborative Response + Telemetry Report"]

    USER --> UNI --> QRY --> PRT
    RES --> PRT
    PRT --> ORC
    RES --> ORC
    ORC --> HX & LC
    HX & LC --> BUS --> CB
    HX & LC & CB --> FUS --> OUT
```

### 🔀 Inference & Collaboration Paths

<img src="docs/assets/inference-paths.svg" alt="Inference paths in HeteroAccel" width="100%">

1. **HydroXL Native Path (`hydroxl_metal`, `hydroxl_cpu`, `hydroxl_vulkan`)**:
   - Dependency-free GGUF v2/v3 parser, reference-validated dequantizers and direct quantized dot-product kernels for **15 GGML tensor types** (including `IQ4_XS` and `IQ4_NL`), zero-copy `MAP_SHARED` GGUF `mmap` (`QuantTensorView`), GPT-2 byte-level BPE and SentencePiece tokenizer with UTF-8 streaming sequence buffering (`decodeTokenStreaming`), FP16/F32 GQA KV-cache, and configurable architecture forward pass across **8 model families** (including `qwen3` QK-Norm and `qwen3moe` top-k expert routing).
   - **Metal (`hydroxl_metal`)**: Zero-copy unified-memory sliding `newBufferWithBytesNoCopy` windows (`384 MiB` overlap), `TILE_T=8` batched prefill (`hydroxl_qmatmul_*`), expert-grouped batched MoE prefill, parallel 3-dispatch MoE decode, deterministic GPU `hydroxl_argmax_f32`, and per-op `MTLCommandBuffer` hardware timestamps (`--trace-ops`). On M5 GPUs with macOS 26, prompts run on the [matrix units](docs/design/MATRIX_UNITS.md).
   - **Models larger than memory**: a bounded [expert cache](docs/design/EXPERT_CACHE.md) keeps the experts in use and reads the others ahead of time, on the CPU for all mixture-of-experts models and on Metal for Qwen3-Next.
   - **CPU (`hydroxl_cpu`)**: Persistent worker thread pool (`HydroXLOps`) executing 4-way unrolled row-parallel `matvec` directly over quantized `mmap` tensors or F32 buffers.
   - **Vulkan (`hydroxl_vulkan`)**: Uploads dequantized f32 weights to device-local buffers and dispatches `hydroxl_matvec.comp`, `hydroxl_rmsnorm.comp`, and `hydroxl_elemwise.comp` on the GPU while running RoPE and causal GQA attention on the host.
2. **llama.cpp Engine Path (`metal`, `llamacpp_vulkan`, `llamacpp_cpu`, `cuda`, `llm`, `run`, `chat`)**:
   - Drives `llama.cpp` directly with native quantized block kernels (`IQ4_XS`, `Q4_K_M`, `Q2_K`, `Q6_K`, etc.) and `llama_synchronize(ctx_)` timing barriers, supporting full GPU layer offloading (`n_gpu_layers = 999`) on Metal (`GGML_METAL`), Vulkan (`GGML_VULKAN`), or NVIDIA CUDA (`GGML_CUDA`), as well as long-context execution.
3. **Colibri Specialized Path (`colibri_cpu`)**:
   - Deterministic (< 1 MB overhead, sub-200 ms) structural analyzer that parses single-line and multi-line braced/braceless loop nesting depth (`O(1)`, `O(N)`, `O(N^2)`, `O(N^3)`), detects synchronization primitives (`std::mutex`, `atomic`, lock-free hazards), verifies balanced delimiters, inspects GGUF tensor/GQA ratios, and cross-validates intermediate outputs emitted by `HydroXL` and `llama.cpp`.

---

## 🤝 Collaborative Multi-Engine Runtime (Phases 31–32)

HeteroAccel does not blindly run all three engines on every prompt, nor does it merely pick one engine and ignore the others on complex analytical tasks:

| Query Category | Selected Engines | Execution Topology | Why |
|---|---|---|---|
| `SIMPLE_FACTUAL_QA` *(e.g. `"What is the capital of France?"`)* | `HydroXL` (`1` task, `1` wave) | Single-engine fast path (`~2.8–3.7 s`) | Short factual prompt with no code or structural verification requirements; `llama.cpp` and `Colibri` are explicitly recorded in `rejected_candidates` to avoid unnecessary startup overhead. |
| `MODEL_METADATA_INSPECTION` *(e.g. `"Inspect GGUF metadata and GQA head ratio"`)* | `Colibri` (`1` task, `1` wave) | Single-engine deterministic path (`~85–119 ms`, `82 MB` RSS) | Pure GGUF header/tensor structural inspection requires zero neural weight loading. |
| `STATIC_COMPLEXITY_ONLY` *(e.g. `"Static loop nesting depth only: ..."`)* | `Colibri` (`1` task, `1` wave) | Single-engine deterministic path (`< 50 ms`) | Deterministic AST/token loop analysis without LLM generation. |
| `CODE_GENERATION_AND_COMPLEXITY` / `ALGORITHMIC_DESIGN_AND_VERIFICATION` / `HYBRID_REASONING_AND_STRUCTURAL_VALIDATION` | `HydroXL` + `llama.cpp` + `Colibri` (`3` tasks, `2` waves) | **Wave 0 (Parallel):** `HydroXL` (`CPU`) + `llama.cpp` (`Vulkan GPU`)<br>**Wave 1 (Dependent):** `Colibri` (`CPU`) | `HydroXL` and `llama.cpp` execute concurrently across heterogeneous devices (CPU + Vulkan GPU); their intermediate outputs (`233+ bytes`) flow into `Colibri` in Wave 1 for structural & algorithmic verification before `ResultFusionEngine` fuses all three outputs. |

### Evidence-Weighted Fusion & Anti-Majority-Voting Guarantee

`ResultFusionEngine` enforces deterministic structural precedence over probabilistic neural agreement:
- **Sanitization:** NaN, negative, or `> 1.0` confidence scores are clamped to `[0.0, 1.0]`; empty, malformed, unvalidated, or repetitive loop outputs are filtered out and flagged in `validation_warnings`.
- **Contradiction Detection & Structural Precedence:** If both neural engines (`HydroXL` and `llama.cpp`) claim `O(N)` linear complexity for a triply-nested loop while `Colibri` proves `O(N^3)` (`max_loop_nesting_depth = 3`), `ResultFusionEngine` logs the contradiction warning and ranks `Colibri`'s verified structural proof **above** the 2-vs-1 neural majority.

---

## 🧬 Supported Architectures & Quantization Types

Full specifications and test coverage are documented in [docs/reference/SUPPORTED_MODELS_AND_QUANTS.md](docs/reference/SUPPORTED_MODELS_AND_QUANTS.md).

### Supported Model Architectures (HydroXL & Orchestrator)

| Architecture String | Model Family | Normalization | Attention & RoPE | FFN Activation | Final Logit Softcapping |
|---|---|---|---|---|---|
| `llama` | LLaMA / LLaMA 2 / LLaMA 3 | Standard RMSNorm | GQA, Normal RoPE ($\theta = 10000$ or $500000$), optional RoPE scaling | SwiGLU (`ffn_gate` + `ffn_up`) | None |
| `mistral`, `mistral3` | Mistral 7B / Mistral-3 | Standard RMSNorm | GQA, Normal RoPE | SwiGLU | None |
| `qwen2`, `qwen2_vl` | Qwen2 / Qwen2.5 | Standard RMSNorm | GQA + QKV biases (`attn_q/k/v.bias`), NeoX half-split RoPE ($\theta = 10^6$) | SwiGLU | None |
| `qwen3` | Qwen3 Dense | Standard RMSNorm | GQA + per-head QK-Norm (`attn_q_norm`/`attn_k_norm`), explicit `head_dim`, NeoX RoPE ($\theta = 10^6$) | SwiGLU | None |
| `qwen3moe` | Qwen3 MoE *(e.g. `Qwen3-30B-A3B`)* | Standard RMSNorm | GQA + QK-Norm (`head_dim=128`), NeoX RoPE ($\theta = 10^6$) | Top-K Softmax Routed MoE SwiGLU (`ffn_{gate,up,down}_exps`) | None |
| `phi3` | Phi-3 Mini / Medium | Standard RMSNorm | Combined `attn_qkv.weight` (split into Q/K/V) or separate Q/K/V, NeoX RoPE | Combined `ffn_up` `[2*n_ff, n_embd]` or separate `ffn_gate` + `ffn_up` | None |
| `gemma` | Gemma 1 | Gemma `(1 + w)` RMSNorm + $\sqrt{d_{\text{model}}}$ embedding scale | GQA, NeoX RoPE | GeGLU (tanh-approximated GELU gate) | None |
| `gemma2` | Gemma 2 | Gemma `(1 + w)` RMSNorm + post-attention & post-FFN norms + $\sqrt{d_{\text{model}}}$ scale | GQA, Attention logit softcapping (`attn_logit_softcapping`) | GeGLU | `final_logit_softcapping` ($\tanh(\text{logit}/cap) \cdot cap$) |
| `gemma3` | Gemma 3 (text) | As Gemma 2 + QK-Norm | Every 6th layer global, the rest windowed with their own RoPE base | GeGLU | Optional |
| `qwen2moe` | Qwen1.5 / Qwen2 MoE | Standard RMSNorm | GQA + QKV biases, NeoX RoPE | Top-K MoE + gated shared expert | None |
| `granite`, `granitemoe` | Granite 3 | Standard RMSNorm | GQA, Normal RoPE, embedding/residual/attention/logit scales | SwiGLU or Top-K MoE (+ shared expert) | None |
| `internlm2`, `xverse`, `ernie4_5`, `seed_oss`, `smollm3` | InternLM2, XVERSE, ERNIE 4.5, Seed-OSS, SmolLM3 | Standard RMSNorm | GQA, Normal RoPE (`seed_oss`: NeoX; `smollm3`: none on every 4th layer) | SwiGLU | None |
| `qwen3next` | Qwen3-Next / Qwen3-Coder-Next | Standard RMSNorm | Gated DeltaNet recurrence; gated QK-Norm attention every 4th layer | Top-K MoE + gated shared expert | None |

`llama` files with experts (Mixtral) are also supported. `granite`, `granitemoe`, `qwen2moe` and `smollm3` run on `hydroxl_cpu` only, `gemma3` and `qwen3next` on `hydroxl_cpu` and `hydroxl_metal`. Llama 3.1+ files (`rope_freqs.weight`) run on `hydroxl_cpu` and `hydroxl_metal`; the Vulkan graph does not implement per-frequency RoPE factors. Architectures are defined in [`ArchRegistry.cpp`](src/hydroxl/ArchRegistry.cpp); see [docs/development/ARCHITECTURE_REGISTRY.md](docs/development/ARCHITECTURE_REGISTRY.md).

### Supported GGML Quantization Types (15 Reference-Validated Decoders / 16 Registry IDs)

Every decoder listed below is verified against upstream GGML reference implementations in `test_p19_dequant_ref`, `test_p27_quant_decoders`, and `test_p37_qwen3_moe_and_scalability` (`Q8_1` is registered as `recognized` only):

| GGML Type ID | Name | Block Size | Bytes / Block | Layout Summary | Status |
|---|---|---|---|---|---|
| `0` | `F32` | 1 | 4 | IEEE-754 float32 | ✅ Verified |
| `1` | `F16` | 1 | 2 | IEEE-754 float16 | ✅ Verified |
| `2` | `Q4_0` | 32 | 18 | `fp16 d` + 16 bytes 4-bit unsigned (`q - 8`) | ✅ Verified |
| `3` | `Q4_1` | 32 | 20 | `fp16 d`, `fp16 m` + 16 bytes 4-bit unsigned (`d*q + m`) | ✅ Verified |
| `6` | `Q5_0` | 32 | 22 | `fp16 d`, 4-byte high bits `qh`, 16 bytes low nibbles (`q - 16`) | ✅ Verified |
| `7` | `Q5_1` | 32 | 24 | `fp16 d`, `fp16 m`, 4-byte `qh`, 16 bytes low nibbles (`d*q + m`) | ✅ Verified |
| `8` | `Q8_0` | 32 | 34 | `fp16 d` + 32 `int8_t` values (`d * qs[i]`) | ✅ Verified |
| `10` | `Q2_K` | 256 | 84 | 16 bytes scales/mins + 64 bytes 2-bit quants + `fp16 d`, `fp16 dmin` | ✅ Verified |
| `11` | `Q3_K` | 256 | 110 | 32 bytes `hmask` + 64 bytes `qs` + 12 bytes packed 6-bit scales + `fp16 d` | ✅ Verified |
| `12` | `Q4_K` | 256 | 144 | `fp16 d`, `fp16 dmin` + 12 bytes packed 6-bit scales/mins + 128 bytes 4-bit quants | ✅ Verified |
| `13` | `Q5_K` | 256 | 176 | `fp16 d`, `fp16 dmin` + 12 bytes scales/mins + 32 bytes `qh` + 128 bytes `qs` | ✅ Verified |
| `14` | `Q6_K` | 256 | 210 | 128 bytes `ql` + 64 bytes `qh` + 16 `int8` scales + `fp16 d` | ✅ Verified |
| `15` | `Q8_K` | 256 | 292 | `float d` + 256 `int8` `qs` + 16 `int16` `bsums` | ✅ Verified |
| `20` | `IQ4_NL` | 32 | 18 | `fp16 d` + 16 bytes 4-bit non-linear indices via `kvalues_iq4nl` LUT | ✅ Verified |
| `23` | `IQ4_XS` | 256 | 136 | `fp16 d`, `uint16 scales_h`, 4B `scales_l` + 128B 4-bit `qs` via `kvalues_iq4nl` LUT | ✅ Verified |

---

## 🗺️ Phase progress

| Phase | Capability | Status | Notes |
|---|---|---|---|
| 1–2 | Hardware detection; Vulkan compute backend (vector add) | ✅ Implemented | Verified on Intel Iris Xe; logs in [phase2_verification_logs/](docs/history/phase2_verification_logs/). |
| 3 | llama.cpp integration with Vulkan offload | ✅ Implemented | See [docs/history/phase3-setup.md](docs/history/phase3-setup.md). |
| 4 | Unified memory manager; automatic backend selection | ✅ Implemented | Includes real CUDA Driver API allocator (`CUDAAllocator`) added in Phase 26. |
| 5 | Adaptive heterogeneous scheduler, cost model | ✅ Implemented | Multi-backend scheduling and cost estimation. |
| 6 | Model/layer manager, streaming, prefetch | ✅ Implemented | Layer residency and prefetching. |
| 7 | `HeteroRuntime`, `run`, `chat` | ✅ Implemented | Interactive and batch inference via llama.cpp (`--collaborate` flag supported). |
| 8–10 | Profiling, performance history, execution policies, hardening | ✅ Implemented | Auto-tuning and fault tolerance. |
| 11–15 | Engine registry, GGUF inspector, execution planner, residency, DAG graph | ✅ Implemented | `analyze`, `plan`, `residency`, `graph` CLI commands. |
| 16–20 | Native tensor primitives, HydroXL engine, plugin ABI, dequantization, optimizations | ✅ Implemented | Tied embeddings, zero hot-path allocations, multi-threaded dequant. |
| 21–22 | Hardware-aware orchestration & HydroXL Vulkan execution | ✅ Implemented | `EngineOrchestrator` + `VulkanTensorOps` SPIR-V compute pipeline. |
| 23 | Stable public C API and C++ RAII SDK | ✅ Implemented | `heteroaccel.h`, `HeteroAccel.hpp`, `libheteroaccel` shared/static targets. |
| 24 | Native token streaming, cancellation, MemoryEstimator, Python bindings, packaging | ✅ Implemented | `ha_infer_stream`, `ha_session_cancel`, `HeteroAccelConfig.cmake`, `heteroaccel.pc`. |
| 25 | Release readiness (`adaptive-gpu infer`, MIT `LICENSE`) | ✅ Implemented | CLI orchestration command and license verification. |
| 26 | Real NVIDIA CUDA backend & Driver API memory runtime | ✅ Implemented | `HETEROACCEL_ENABLE_CUDA`, `CudaRuntime`, `CUDAAllocator`, `LlamaCppEngineAdapter`, CPU fallback (`test_p26_*`). |
| 27 | HydroXL universal model architectures & 13 GGML quant decoders | ✅ Implemented | LLaMA, Mistral, Qwen2, Phi-3, Gemma 1/2 + Q4_0–Q8_K decoders (`test_p27_*`). |
| 28 | Cross-platform portability & software-Vulkan classification | ✅ Implemented | Windows/Linux/macOS portability, `DynamicLibrary`, `llvmpipe` detection, GitHub Actions CI (`test_p28_*`). |
| 29 | End-to-end benchmarking harness & HydroXL thread-pool `matvec` | ✅ Implemented | `heteroaccel-bench`, 4.36x HydroXL CPU speedup (1.56 → 6.80 tok/s), regression gates (`test_p29_*`). |
| 30 | Documentation audit, version `0.30.0` sync, release validation report | ✅ Implemented | Release validation report in [docs/history/RELEASE_VALIDATION_REPORT.md](docs/history/RELEASE_VALIDATION_REPORT.md). |
| 31 | Unified Collaborative Multi-Engine Runtime (`HydroXL` + `llama.cpp` + `Colibri`) | ✅ Implemented | `ColibriEngine`, `QueryUnderstandingEngine`, `WorkloadPartitioner`, `CollaborativeExecutionOrchestrator`, `ResultFusionEngine` (`test_p31_*`). |
| 32 | Final cross-validation, UTF-8 streaming stabilization, OS RSS telemetry & release | ✅ Implemented | Streaming UTF-8 codepoint buffer, single-line nested loop parser, selective 1-engine fast paths, anti-majority-vote fusion, 136/136 tests (`test_p32_release_validation`), [docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md](docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md). |
| 33 | Response quality, generation budgets, prompt isolation & optional Colibri verification | Implemented + Build-tested + Runtime-tested | Central `GenerationBudget` task profiles, versioned `PromptRegistry` (`<data>` delimiting & control-token sanitization), optional `ColibriVerifier` abstention/relevance gate, evidence-driven fusion, constrained Python + semantic eval (`test_p33_response_quality`), 137/137 tests, [docs/history/PHASE_33_EVALUATION_REPORT.md](docs/history/PHASE_33_EVALUATION_REPORT.md). |
| 34 | Model compatibility registry, GGUF preflight validation & `model` CLI | Implemented + Build-tested + Runtime-tested | 4-level `CapabilityRegistry` (`recognized`, `loadable`, `generates-correctly`, `performance-validated`), header-only `ModelValidator` preflight before allocation, 24 `(arch × quant)` smoke generation pairs, drift-checked [docs/COMPATIBILITY_MATRIX.md](docs/COMPATIBILITY_MATRIX.md), `adaptive-gpu model info|validate|matrix`, 138/138 tests (`test_p34_model_compat`), [docs/history/PHASE_34_REPORT.md](docs/history/PHASE_34_REPORT.md). |
| 35 / 35A | HydroXL native engine optimization, memory budget enforcement & runtime correctness audit | Implemented + Build-tested + Runtime-tested | Non-final prefill LM-head elimination (**3.09x faster TTFT**), multi-threaded attention `matvec` (**2.68x faster decode**), post-upload CPU weight release (`-1.89 GB`), pre-allocation memory budget gate, off-topic `GQA 7:1` & unsubstantiated benchmark claim rejection, `VerificationLevel` (`ANALYZED`, `CROSS_ENGINE_VALIDATED`, `TEST_VERIFIED`, `BENCHMARK_VERIFIED`), 139/139 tests (`test_p35_runtime_audit`), [docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md](docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md), [docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md](docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md). |
| **36** | **Universal GPU Ecosystem & Intelligent Backend Orchestration (`0.36.0`)** | ✅ Implemented + Hardware-Validated (Apple Metal) | `MetalDetector`, `MetalBackend` (`GPUBackend`), `MetalTensorOps`, `HydroXLMetalEngineAdapter`, `GGML_METAL` integration, runtime registration/health/unregistration, vendor-neutral selection scoring + `PerfProfile`, `MultiGpuPlanner` (`SingleGpu`/`MultiGpuLayerSplit`/`CpuGpuHybrid`), collaborative `HardwareBackend::METAL`, CLI `devices`/`backends`/`backend info\|test`/`benchmark metal`, 141/141 CTest targets (`test_p36_universal_gpu_ecosystem`, `test_p36_metal_backend`), [docs/history/PHASE_36_REPORT.md](docs/history/PHASE_36_REPORT.md). |
| **37** | **Large-Model Execution, Qwen 30B-A3B Validation & 744B Scalability** | ✅ Implemented + Hardware-Validated (Apple M5 Pro 24 GiB) | `qwen3` / `qwen3moe` (`128` experts top-8, QK-Norm, `head_dim != n_embd/n_heads`), `IQ4_XS` / `IQ4_NL` decoders + MSL kernels, zero-copy `MAP_SHARED` GGUF `mmap` (`MmapRegion` / `QuantTensorView`), FP16 GPU KV cache, single-`MTLCommandBuffer` encode, XNU reclaimable RAM fix, **real `Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB`)** execution (`49.01 tok/s` decode, `0.0 MiB` swap delta), distributed 744B scalability design, 142/142 CTest targets (`test_p37_qwen3_moe_and_scalability`), [docs/history/PHASE_37_COMPLETION_REPORT.md](docs/history/PHASE_37_COMPLETION_REPORT.md). |
| **38** | **Native Metal Performance Optimization, Execution Transparency & Developer Ecosystem** | ✅ Implemented + Hardware-Validated (Apple M5 Pro 24 GiB) | `TILE_T=8` batched prefill & expert-grouped MoE (**`13.7x` prefill speedup: `9.06` → `124.17 ± 5.94 tok/s`**), parallel 3-dispatch MoE decode + GPU `argmax_f32` (**`+14.3%` decode: `47.99` → `54.83 ± 0.36 tok/s`**), sliding `384 MiB`-overlap `newBufferWithBytesNoCopy`, `MTLCommandBuffer` GPU hardware timestamps (`--trace-ops`, `--telemetry-json`), `MemoryTelemetry` (`mincore()` + pressure adaptation), `llama_synchronize(ctx_)` timing fix, additive C99/C++17 SDKs, 143/143 CTest targets (`test_p38_metal_audit_perf_and_sdk`), [docs/history/PHASE_38_COMPLETION_REPORT.md](docs/history/PHASE_38_COMPLETION_REPORT.md), [docs/history/METAL_EXECUTION_AUDIT.md](docs/history/METAL_EXECUTION_AUDIT.md), [docs/history/PHASE_38_DEVELOPER_GUIDE.md](docs/history/PHASE_38_DEVELOPER_GUIDE.md). |
| **39 / 39.1** | **Performance Intelligence & Numerical Correctness Parity** | ✅ Implemented + Hardware-Validated | `KernelSelector`, `ParallelPool`, NEON+DotProd & AVX2+FMA quantized kernels, `simdgroup_matrix` `64×32` MMA, `HydroXLDebugTrace`, reference parity suite (`test_p39_perf_intelligence`, `test_p39_1_inference_correctness`), [docs/history/PHASE39_IMPLEMENTATION_REPORT.md](docs/history/PHASE39_IMPLEMENTATION_REPORT.md). |
| **M0** | **Audit, Bandwidth Probe, Benchmark Fix & `./hydroxl` CLI Foundation** | ✅ Implemented + Hardware-Validated (`b379445`) | SpareCore (Apache 2.0) & `llama.cpp` (`47c786924`, MIT) audit, portable `MemoryBandwidthBench` (`275.85 GB/s` Triad on M5 Pro), fixed `--gpu-layers` routing bug in legacy `benchmark llm`, normalized baseline (`76.76 tok/s`), `./hydroxl` launcher + `.hydroxl/config.toml` ([M0_AUDIT_AND_BASELINE.md](docs/history/M0_AUDIT_AND_BASELINE.md)). |
| **M1** | **Concurrent Metal Encoder, Zero-Alloc Plan & Interactive Chat CLI** | ✅ Implemented + Hardware-Validated (`f82c680`) | Pre-resolved `ResolvedMatvecPlan`, `MTLResourceStorageModePrivate` scratch/KV, `MTLDispatchTypeConcurrent` + `MTLBarrierScopeBuffers` (`77.96 tok/s`, `+1.56%`), full interactive `./hydroxl chat` & slash commands ([M1_M2_RESULTS_REPORT.md](docs/history/M1_M2_RESULTS_REPORT.md)). |
| **M2** | **Specialized Quantized Metal Kernels & Parity Suite** | ✅ Implemented + Hardware-Validated (`d35f4c6`) | Alignment-safe (`packed_uchar4`/`packed_char4`) multi-block kernels, IQ4_XS MoE 2-blk (`gate+up`, `down`), fused QKV experiments, `test_hydroxl_cli` & `test_m1_m2_metal_kernels` (`80.91 tok/s`, `+5.41%` vs M0, `147/147` tests ON & OFF). |
| **M2.5** | **90+ tok/s Metal Engine, FlashDecoding GQA & Conversational Intelligence** | ✅ Implemented + Hardware-Validated (`06af2ac`, `470c692`, `0326537`, `bf6c48a`) | Env-toggle ordering fix, `commandBufferWithUnretainedReferences` + 2-CB early-commit pipelining (`SPLIT_LAYER=6`), 2-stage parallel `argmax_f32`, Split-K `F32` router (`64 TGs`), Split-K `Q8_0` (`256 TGs`), `NSG=2` `Q5_K`/`Q6_K`/`IQ4_XS`, concurrent specialized Q/K/V (`M2_FQKV=0`), OS-first `MemoryTelemetry`, `releaseUploadedF32Weights()` (`-42.12 MiB` footprint), **GQA-grouped Split-KV FlashDecoding**, **GPU repeat-penalty & exact logit candidate filtering (`GpuSampleFilter`)**, **exact `decode_steps` throughput tracking**, and **universal multi-model conversational intelligence (`ModelChatAdapter`, `ReasoningStreamParser`, `ConversationManager`, opt-in KV-prefix reuse)**. Verified 5-run medians: **`100.97 tok/s` (256-tok)** and **`95.37 tok/s` (1024-tok)** (`NORMAL` pressure, `0 MiB` swap) ([M2_5_90PLUS_THROUGHPUT_REPORT.md](docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md), [M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md](docs/history/M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md), [M2_5_MEMORY_PRESSURE_AUDIT.md](docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md)). |
| **M18–M19** | **Expert cache with reading ahead** | ✅ Implemented + Hardware-Validated (`638dbd5`, `7f3d440`) | Mixture-of-experts models larger than memory, with a bounded cache and identical results ([docs/design/EXPERT_CACHE.md](docs/design/EXPERT_CACHE.md)). |
| **M20–M21** | **Qwen3-Next on Metal, faster kernels** | ✅ Implemented + Hardware-Validated (`aeed2a5`, `31fe261`) | Recurrence, gated attention, routers and experts on the GPU, sharing memory with the cache. |
| **M22** | **Measured choice of backend, recovery after GPU errors** | ✅ Implemented + Hardware-Validated (`4ad9cd1`) | `--backend auto` ([docs/design/SCHEDULING.md](docs/design/SCHEDULING.md)). |
| **M23** | **Checking guessed tokens (`--speculate`)** | ✅ Implemented + Hardware-Validated (`85947cc`) | Helps with edited text on the CPU; no gain for the 80B model ([docs/design/SPECULATION.md](docs/design/SPECULATION.md)). |
| **M24** | **Hardening, targets, matrix units** | ✅ Implemented + Hardware-Validated (`f1832f3`) | `bench --standard`, `--report`, `--check`; prompts about ten times as fast on M5 GPUs ([docs/design/MATRIX_UNITS.md](docs/design/MATRIX_UNITS.md)). |
| **After M24** | **Faster decoding and prompts on Metal** | ✅ Implemented + Hardware-Validated (`f4c1fbd` to `028e7bc`) | One attention pass per layer, next token queued early, weights unpacked once for long prompts, Llama 3.1+ on Metal, Qwen3-Next prompts on the matrix units. Qwen3-30B-A3B decodes at `117 tok/s` ([docs/benchmarks/MODEL_PERFORMANCE.md](docs/benchmarks/MODEL_PERFORMANCE.md)). |

---

## 🚀 Platform Build Instructions

### Prerequisites

| Requirement | Needed for |
|---|---|
| **C++17 compiler** | MSVC 2022/2026 (Windows), GCC 11+ or Clang 14+ (Ubuntu Linux), AppleClang 15+ (macOS). |
| **CMake ≥ 3.20** | All platforms. |
| **Git** | First CMake configure fetches `llama.cpp` via `FetchContent` (subsequent configures can pass `-DFETCHCONTENT_UPDATES_DISCONNECTED=ON`). |
| **Vulkan SDK** *(optional)* | Required when `HETEROACCEL_ENABLE_VULKAN=ON` (default) for Vulkan headers, loader, and `glslc`/`glslangValidator` shader compilation. When absent or `-DHETEROACCEL_ENABLE_VULKAN=OFF`, the build cleanly produces a CPU-only runtime. |
| **NVIDIA CUDA Toolkit 12.x** *(optional)* | Required only when `-DHETEROACCEL_ENABLE_CUDA=ON`. Compiles `ggml-cuda` kernels and enables the `cuda` backend in `EngineOrchestrator`. |

### 1. Windows 10/11 (MSVC)

```powershell
git clone https://github.com/Deep455-16/HeteroAccel.git
cd HeteroAccel

# Default build (CPU + Vulkan if Vulkan SDK is installed)
cmake -S . -B build -A x64 -DHETEROACCEL_ENABLE_VULKAN=ON -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --config Release

# CPU-only build (no GPU SDKs required)
cmake -S . -B build-cpu -A x64 -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-cpu --config Release

# CUDA-enabled build (requires NVIDIA CUDA Toolkit 12.x + nvcc)
cmake -S . -B build-cuda -A x64 -DHETEROACCEL_ENABLE_VULKAN=ON -DHETEROACCEL_ENABLE_CUDA=ON -DHETEROACCEL_CUDA_ARCHITECTURES="75;86;89"
cmake --build build-cuda --config Release
```

### 2. Ubuntu Linux (GCC / Clang)

```bash
# Install dependencies (Ubuntu 22.04 / 24.04)
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build libvulkan-dev vulkan-tools glslang-tools

# CPU + Vulkan build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_VULKAN=ON -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --parallel

# CUDA-enabled build (with CUDA Toolkit installed in /usr/local/cuda)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DHETEROACCEL_CUDA_ARCHITECTURES="75;86;89"
cmake --build build-cuda --parallel
```

### 3. macOS (Apple Silicon / Intel)

```bash
# Apple Silicon Metal build (recommended: GGML_METAL embedded + HydroXL MetalTensorOps)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_METAL=ON -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --parallel

# CPU-only portable build
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_METAL=OFF -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-cpu --parallel
```

### Installation & CMake Package Verification

```powershell
cmake --install build --config Release --prefix build/install_verify
```

Installs `include/heteroaccel/heteroaccel.h`, `include/heteroaccel/HeteroAccel.hpp`, shared/static `heteroaccel` libraries, `lib/cmake/HeteroAccel/HeteroAccelConfig.cmake`, and `lib/pkgconfig/heteroaccel.pc`.

---

## 💻 Native `./hydroxl` CLI & SDK Examples

Full command and slash-command reference: [docs/reference/CLI.md](docs/reference/CLI.md).

```bash
./hydroxl                                                    # Choose an installed model and chat (default)
./hydroxl chat coder-next                                    # Chat with a model, by name or path
./hydroxl chat --backend metal                               # Chat on native HydroXL Metal
./hydroxl chat --backend auto                                # Let measured speeds choose the backend
./hydroxl bench                                              # Choose an installed model and the settings, then measure it
./hydroxl bench Qwen3-30B-A3B                                # Measure this model, by name or path, without asking
./hydroxl bench --all                                        # Every installed model, one after the other, and a comparison
./hydroxl bench coder-next --backend metal --runs 5 --warmup 1 --max-tokens 256
./hydroxl bench --new-prompts                                # A different prompt per run: fair for models larger than memory
./hydroxl bench --standard                                   # Like llama-bench: pp32 to pp1024 and tg128
./hydroxl bench --report                                     # Every local model with target, status and distance to llama.cpp
./hydroxl bench --check                                      # Repeat this machine's baselines; fails if one is 10% slower
./hydroxl devices --detail --memory --backends --bandwidth   # Device & measured Metal bandwidth
./hydroxl models scan                                        # Discover local GGUF models
./hydroxl models compatibility <file.gguf>                   # What each backend can do with a model, and why not
./hydroxl models discover <owner/name>                       # The same for a Hugging Face repository (metadata only)
./hydroxl calc "387218647 * 23324"                           # Exact calculator, also used by the chat
./hydroxl memory                                             # Process RSS, footprint, wired, OS pressure
./hydroxl diagnostics                                        # Full runtime diagnostics
./hydroxl update --check                                     # Show available updates (see docs/development/RELEASING.md)
./hydroxl update                                             # Update; undo with: ./hydroxl update --rollback
```

### Legacy `adaptive-gpu` CLI & Model Setup

Default local model expected by `.hydroxl/config.toml`: `models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB`; models are never tracked in Git). For cross-platform single-engine or collaborative commands, set `HETEROACCEL_MODEL_PATH`:

```powershell
$env:HETEROACCEL_MODEL_PATH = "D:\HeteroAccel\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
$exe = ".\build\Release\adaptive-gpu.exe"
```

### Hardware Detection, Backend Ecosystem & Model Inspection

```bash
./build/adaptive-gpu devices              # Unified CPU + GPU (CUDA/Metal/Vulkan) ecosystem inventory
./build/adaptive-gpu devices --json       # Machine-readable device capability JSON (v1)
./build/adaptive-gpu backends             # Registered backends, families, health & capabilities
./build/adaptive-gpu backend info         # Detailed ops, dtypes, features & availability per backend
./build/adaptive-gpu backend test         # Live self-test of CPU, Metal, Vulkan & CUDA fallback paths
./build/adaptive-gpu benchmark metal      # Apple Metal shared-memory vector-add microbenchmark
./build/adaptive-gpu hardware --json      # Legacy hardware capability JSON report
./build/adaptive-gpu analyze "$HETEROACCEL_MODEL_PATH"
./build/adaptive-gpu plan    "$HETEROACCEL_MODEL_PATH"
```

### Multi-Engine Collaborative CLI (`collaborate`, `run --collaborate`, `chat --collaborate`)

```powershell
# 1. Parallel 3-engine collaboration (Wave 0: HydroXL on CPU + llama.cpp on Vulkan GPU; Wave 1: Colibri on CPU)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH `
  --prompt "Analyze the time complexity of: void process(int n) { for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) {} } and propose an optimization." `
  --max-tokens 24 --telemetry

# 2. Memory-constrained collaboration (enforces model eviction & swap to cap Peak RSS)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH `
  --prompt "Analyze the time complexity of: void process(int n) { for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) {} } and propose an optimization." `
  --max-tokens 24 --memory-budget-mb 2500 --telemetry

# 3. Selective single-engine routing via collaborate (fast factual Q&A or metadata inspection)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH --prompt "What is the capital of France?" --max-tokens 16 --telemetry
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH --prompt "Inspect GGUF metadata and GQA head ratio of this model." --telemetry

# 4. Collaborative mode in run and interactive chat
& $exe run  $env:HETEROACCEL_MODEL_PATH "Analyze complexity of: for(int i=0;i<n;++i) for(int j=0;j<n;++j) {}" --collaborate --max-tokens 16
& $exe chat $env:HETEROACCEL_MODEL_PATH --collaborate --max-tokens 16
```

### Single-Engine CLI (`infer`, `hydroxl`, `llm`)

```powershell
# 1. Orchestrated inference (auto-selects best available backend with CPU fallback)
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --prompt "The capital of France is" --max-tokens 16

# 2. Force CPU, Vulkan, or CUDA backend explicitly through the orchestrator
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend hydroxl_cpu     --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend hydroxl_vulkan  --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend llamacpp_vulkan --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend cuda            --prompt "The capital of France is" --max-tokens 16

# 3. Direct HydroXL native CLI (with ChatML & Phase 38 hardware telemetry) & llama.cpp CLI
& $exe hydroxl --model $env:HETEROACCEL_MODEL_PATH --prompt "The capital of France is" --max-tokens 16 --temperature 0
./build/adaptive-gpu infer --model models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf \
  --backend hydroxl_metal --chat --no-think --temp 0 --max-tokens 64 --trace-ops --telemetry-json telemetry.json
& $exe llm     --model $env:HETEROACCEL_MODEL_PATH --gpu-layers 999 --prompt "What is an integrated GPU?" --max-tokens 64
```

### Model Compatibility & Preflight CLI (`model info|validate|matrix`)

```powershell
# 1. Inspect GGUF metadata, tensor quantization histogram, and estimated memory without loading weights
& $exe model info $env:HETEROACCEL_MODEL_PATH

# 2. Validate compatibility across engines (exit 0 = usable, exit 2 = not usable, exit 1 = usage/IO error)
& $exe model validate $env:HETEROACCEL_MODEL_PATH --engine all --json

# 3. Print or regenerate the code-owned compatibility matrix
& $exe model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md
& $exe model matrix --json
```

### Public C SDK Example (`ha_infer`, `ha_collaborate` & Phase 38 Extended Telemetry APIs)

Full C99 and C++17 reference documentation for the additive Phase 38 APIs is in [docs/history/PHASE_38_DEVELOPER_GUIDE.md](docs/history/PHASE_38_DEVELOPER_GUIDE.md), with runnable binaries compiled as `c_example` and `cpp_example`.

```c
#include <heteroaccel/heteroaccel.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    printf("HeteroAccel v%s\n", ha_version_string());
    HaRuntime rt = ha_runtime_create();

    HaSystemMemoryInfo sys_mem;
    if (ha_system_memory_query(&sys_mem) == HA_OK) {
        printf("Avail RAM: %.2f GiB (pressure=%d)\n",
               sys_mem.available_reclaimable_bytes / (1024.0 * 1024.0 * 1024.0),
               sys_mem.pressure_level);
    }

    HaError err = HA_OK;
    HaModel model = ha_model_load(rt, "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", &err);
    HaSessionOptions opts = {0};
    opts.n_ctx = 2048u;
    opts.backend_override = "hydroxl_metal"; // or NULL for automatic hardware selection
    opts.allow_cpu_fallback = 1;
    HaSession session = ha_session_create_ex(model, &opts, &err);

    HaInferParamsEx params = {0};
    params.prompt = "Explain unified memory in two sentences.";
    params.max_tokens = 64;
    params.temperature = 0.0f;
    params.use_chat_template = 1;
    params.no_think = 1;
    params.collect_op_trace = 1;

    HaResult res;
    if (ha_infer_stream_ex(session, &params, NULL, NULL, &res) == HA_OK) {
        HaExecutionTelemetry tel;
        ha_session_last_telemetry(session, &tel, NULL, 0);
        printf("[%.2f tok/s | gpu_hw=%.2f ms | fallbacks=%llu]\n%s\n",
               res.tokens_per_second, tel.gpu_hardware_ms,
               (unsigned long long)tel.fallback_count, res.output_text);
    }

    ha_session_destroy(session);
    ha_model_unload(model);
    ha_runtime_destroy(rt);
    return 0;
}
```

### Public C++17 RAII SDK Example (`ha::Runtime::open_session`, `ExtendedSession` & `collaborate`)

```cpp
#include <heteroaccel/HeteroAccel.hpp>
#include <iostream>

int main() {
    ha::Runtime rt;
    auto assess = rt.assess_memory("models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", 2048);
    std::cout << assess.summary << "\n";

    ha::Runtime::SessionOptions opts;
    opts.n_ctx = 2048;
    opts.allow_cpu_fallback = true;
    auto session = rt.open_session("models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", opts);

    ha::Runtime::InferParamsEx params;
    params.prompt = "Explain unified memory in two sentences.";
    params.max_tokens = 64;
    params.use_chat_template = true;
    params.no_think = true;

    ha::Result res = session.infer_stream(params, [](const std::string& token, int) {
        std::cout << token << std::flush;
        return true;
    });
    auto tel = session.last_telemetry(true); // include structured telemetry JSON
    std::cout << "\nSpeed: " << res.tokens_per_second << " tok/s | GPU HW: "
              << tel.gpu_hardware_ms << " ms | Fallbacks: " << tel.fallback_count << "\n";
    return 0;
}
```

---

## 🧭 Automatic Backend Selection & Fallback

This is the selection of the SDK and `adaptive-gpu`. `./hydroxl --backend auto` chooses among HydroXL's own backends from measured speeds and never falls back to another engine: [docs/design/SCHEDULING.md](docs/design/SCHEDULING.md).

```mermaid
flowchart TD
    A["SelectionRequest: arch, quant_type, model_size_bytes, n_ctx, forced_backend"] --> B{"forced_backend set?"}
    B -- yes --> C{"Backend available + supports arch & quant?"}
    C -- yes --> Z["Use forced_backend"]
    C -- no --> F
    B -- no --> D["Filter candidates: physical GPU gates, quant ID, arch, RAM/VRAM >= 1.2x model size"]
    D --> E{"Any candidate left?"}
    E -- yes --> S["Score: throughput x memory headroom / init-cost + priority"]
    S --> P["Select highest-scoring backend"]
    E -- no --> F{"allow_cpu_fallback?"}
    F -- yes --> G["Select hydroxl_cpu (is_fallback = true)"]
    F -- no --> H["Return no backend selected"]
    P --> I["create_engine_with_report: instantiate + initialize"]
    Z --> I
    G --> I
    I -- "init fails & allow_cpu_fallback" --> J["Fallback to hydroxl_cpu & record CreationReport.fallback_reason"]
```

| Backend ID | Engine | Registered When | Priority | Notes |
|---|---|---|---|---|
| `cuda` | `LlamaCppEngineAdapter` (`GGML_CUDA`) | Built with `HETEROACCEL_ENABLE_CUDA=ON` (available when `CudaRuntime` detects >=1 CUDA device with compute capability >= 5.0) | 30 | Falls back cleanly to `hydroxl_cpu` if CUDA init or VRAM allocation fails. |
| `metal` | `LlamaCppEngineAdapter` (`GGML_METAL`) | Built with `HETEROACCEL_ENABLE_METAL=ON` on macOS and `HardwareDetector::has_metal()` is true | 28 | Full GGML quant support (`Q4_K_M`, `Q8_0`, `IQ*`, etc.) on Apple Silicon unified memory. |
| `llamacpp_vulkan` | `LlamaCppEngineAdapter` (`GGML_VULKAN`) | Built with `HETEROACCEL_ENABLE_VULKAN=ON` and `HardwareDetector::has_vulkan()` is true | 25 | Supports all 13 GGML quant formats directly on physical Vulkan GPUs without F32 weight expansion. |
| `hydroxl_metal` | `HydroXLMetalEngineAdapter` | Built with `HETEROACCEL_ENABLE_METAL=ON` and `HardwareDetector::has_metal()` is true | 24 | Native MSL kernels on zero-copy quantized `mmap` unified memory (`F32`, `F16`, `Q4_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`; 8 architectures incl. `qwen3` / `qwen3moe`). |
| `hydroxl_vulkan` | `HydroXLVulkanEngineAdapter` | `HardwareDetector::has_vulkan()` is true | 20 | Requires a physical Vulkan GPU (`has_physical_vulkan_gpu()`) and supported quant (`F32`, `F16`, `Q5_1`, `Q8_0`). |
| `llamacpp_cpu` | `LlamaCppEngineAdapter` (CPU) | Always | 15 | High-throughput quantized CPU backend supporting long contexts (`> 2048`). |
| `hydroxl_cpu` | `HydroXLCpuEngineAdapter` | Always | 10 | Universal native fallback supporting all 8 architectures and 15 validated GGML quant formats (with direct quantized `mmap` matvec). |
| `colibri_cpu` | `ColibriEngineAdapter` | Always | 5 | Specialized deterministic structural, complexity, and cross-engine verification engine. |

---

## 📊 Performance & Reproducible Benchmarks

Detailed methodology and all preserved JSON reports are indexed in [docs/benchmarks/README.md](docs/benchmarks/README.md) and [docs/guides/BENCHMARKING.md](docs/guides/BENCHMARKING.md).

### 1. HydroXL M2.5 — Verified 90+ tok/s Milestone

- **Hardware:** Apple MacBook Pro M5 Pro (`arm64`, 15 CPU cores, `24 GiB` unified memory, Apple Metal `hydroxl_metal`, measured Triad BW **`275.85 GB/s`**)
- **Model:** `Qwen3-30B-A3B` (`models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf`, `15.33 GiB`, `qwen3moe`, `IQ4_XS` quantization, 48 layers, 128 experts / 8 active, `1.8478 GB/tok` active weights)
- **Benchmark Config:** `backend=hydroxl_metal`, `gpu_used=true`, `n_ctx=2048`, greedy decoding (`temp=0`), 1 warm-up + 5 measured runs

#### Verified 5-Run Benchmark Results (`./hydroxl bench`)

| Configuration | Gen Length | Decode Median | Decode Mean | Stddev | Min / Max | Prefill Median | TTFT Median | Peak RSS | Pressure | Swap Δ | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **256-token** | `256` | **`100.97 tok/s`** | `100.94 tok/s` | `0.07 tok/s` | `100.86 / 100.99` | `112.38 tok/s` | `88.99 ms` | `15.20 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_120932.json`](docs/benchmarks/hydroxl_bench_20261231_120932.json) |
| **1024-token** | `1024` | **`95.37 tok/s`** | `95.22 tok/s` | `0.28 tok/s` | `94.78 / 95.44` | `112.07 tok/s` | `89.23 ms` | `15.07 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20261231_121026.json`](docs/benchmarks/hydroxl_bench_20261231_121026.json) |
| **256-token, re-check at `b1c4b12`** | `256` | `100.57 tok/s` | `100.57 tok/s` | `0.02 tok/s` | `100.55 / 100.60` | `113.00 tok/s` | `88.49 ms` | `0.15 GiB`¹ | `NORMAL` | `0 MiB` | [`hydroxl_bench_20270101_005814.json`](docs/benchmarks/hydroxl_bench_20270101_005814.json) |
| **1024-token, re-check at `b1c4b12`** (one run, no warm-up) | `1024` | `95.16 tok/s` | — | — | — | `109.21 tok/s` | `91.57 ms` | `15.48 GiB` | `NORMAL` | `0 MiB` | [`hydroxl_bench_20270101_005834.json`](docs/benchmarks/hydroxl_bench_20270101_005834.json) |

¹ macOS does not always count the memory-mapped model file in RSS. The model still occupies about 15.3 GiB.

> **Scope note:** Prefill throughput (`pp`) and autoregressive decode throughput (`tg`) are distinct metrics and must not be conflated. These five-run figures apply to the tested model (`Qwen3-30B-A3B-IQ4_XS.gguf`), prompt, context window (`n_ctx=2048`), greedy decoding, and Apple M5 Pro hardware; they do not represent all possible contexts, prompts, models, or hardware configurations.

#### Milestone Comparison (`hydroxl_metal`, 256-tok except where noted)

| Milestone | Harness | Decode Median | Mean ± Std | Min / Max | % vs M0 | Latency (ms/tok) | Artifact |
|---|---|---:|---:|---:|---:|---:|---|
| **M0 Baseline** | `benchmark_unified.py` | 76.76 tok/s | 76.73 ± 0.10 | 76.57 / 76.83 | — | 13.03 | [`m0_baseline_m5pro.json`](docs/benchmarks/m0_baseline_m5pro.json) |
| **M1 Execution** | `benchmark_unified.py` | 77.96 tok/s | 78.00 ± 0.14 | 77.83 / 78.14 | +1.56% | 12.83 | [`m1_m5pro.json`](docs/benchmarks/m1_m5pro.json) |
| **M2 Kernels** | `benchmark_unified.py` | 80.91 tok/s | 80.78 ± 0.40 | 80.07 / 81.07 | +5.41% | 12.36 | [`m2_m5pro.json`](docs/benchmarks/m2_m5pro.json) |
| **M2.5 initial baseline** (`06af2ac`) | `benchmark_unified.py` | 95.03 tok/s | 94.71 ± 0.78 | 93.49 / 95.39 | +23.80% | 10.52 | [`m25_m5pro.json`](docs/benchmarks/m25_m5pro.json) |
| **M2.5 post-memory-fix** (`470c692`) | `./hydroxl bench` | 95.87 tok/s | 95.83 ± 0.11 | 95.64 / 95.89 | +24.90% | 10.43 | [`hydroxl_bench_20261231_003638.json`](docs/benchmarks/hydroxl_bench_20261231_003638.json) |
| **M2.5 FlashDecoding + GPU filter (256-tok)** (`bf6c48a`) | `./hydroxl bench` | **100.97 tok/s** | **100.94 ± 0.07** | **100.86 / 100.99** | **+31.54%** | **9.90** | [`hydroxl_bench_20261231_120932.json`](docs/benchmarks/hydroxl_bench_20261231_120932.json) |
| **M2.5 FlashDecoding + GPU filter (1024-tok)** (`bf6c48a`) | `./hydroxl bench` | **95.37 tok/s** | **95.22 ± 0.28** | **94.78 / 95.44** | — | **10.49** | [`hydroxl_bench_20261231_121026.json`](docs/benchmarks/hydroxl_bench_20261231_121026.json) |

#### Interactive Conversational Validation (`./hydroxl chat`)

Interactive end-to-end testing via `./hydroxl chat` (`temperature=0.6`, streaming, universal chat template + reasoning suppression) exercised:
- Greetings and short conversational responses
- A concise GPU explanation and a ~1000-word GPU explanation
- An explanation of the HydroXL inference engine
- A follow-up request for a 500-word explanation
- Assistant identity and capability questions
- Long-form responses

Observed interactive decode throughput:
- **Short responses:** approximately `95–98 tok/s`
- **Long responses:** approximately `91–97 tok/s`
- **1000-word GPU response:** `91.39 tok/s`
- **1000-word identity response:** `91.15 tok/s`

*Note: These figures are observed single-session interactive measurements, not five-run statistical benchmark medians.*

#### M2.5 Technical Improvements

1. **GQA-grouped Split-KV FlashDecoding** (`hydroxl_gqa_attention_f16kv_flash_s1`/`s2`) parallelizing KV attention across sequence splits (`up to 32` splits).
2. **Reduced redundant KV-cache reads** through grouped query-head processing (the `8` Q heads sharing each KV head on Qwen3-30B-A3B share a single KV load instead of reading the cache 8×).
3. **Metal threadgroup SRAM reuse** (`4 KB` `k_tile`/`v_tile` loaded cooperatively per GQA head group with block-wise online softmax and `fast::exp2`).
4. **GPU-assisted repeat-penalty and exact logit candidate filtering** (`GpuSampleFilter`, keeping penalized greedy fully on GPU and copying only high-probability candidates on sampled turns, with lossless CPU fallback).
5. **Reduced CPU transfer and allocation overhead** during token generation (`HydroXLSampler::sampleCandidates()` for zero-vocab-scan candidate sampling and reusable `seen_tokens_` storage replacing per-token `std::unordered_set` allocations).
6. **More accurate decode throughput measurement** (`decode_steps` counting actual `fwd_tok` passes executed across CPU, Vulkan, and Metal stream loops, correcting EOS-terminated short-response under-reporting).
7. **Metal ON/OFF compatibility** (`src/hydroxl/MetalTensorOpsStub.cpp` keeps non-Metal builds clean and portable).

#### Conversational Intelligence Improvements

- **Automatic model chat-template detection** (`ModelChatAdapter::detectProfile` inspects GGUF `tokenizer.chat_template` and model metadata).
- **Model-family-aware conversation formatting** across 6 families (`chatml`/Qwen, `llama3`, `mistral`, `gemma`, `deepseek`, `phi3`) plus `raw` fallback and control-token sanitization.
- **Reasoning token parsing and suppression** (`ReasoningStreamParser` supporting `<think>`, `[THINK]`, `<thought>`, and `<|thought|>` safely across streaming chunk boundaries).
- **Clean answer-only conversation history** (`ConversationManager` strips residual reasoning tags before storing assistant replies).
- **Answers without a length limit, and an honest reason when one is cut off** (repeated passages are left out, loops are recovered from or named; see [docs/design/RESPONSE_COMPLETION.md](docs/design/RESPONSE_COMPLETION.md)).
- **Multi-turn context management and rolling summaries** (opt-in `reuse_kv_prefix` incremental prefill plus token-budgeted deterministic rolling digests when older turns are trimmed).
- **Interactive chat commands** (`/think`, `/mode`, `/system`, `/reset`, `/clear`, `/history`, `/save`, `/load`, `/bench`, `/info`, `/status`, `/models`, `/model`, `/backend`).
- **Separation of interactive vs. benchmark config** (`.hydroxl/config.toml` keeps `[runtime]` configured for chat — `chat_mode="auto"`, `temperature=0.6`, `top_p=0.9`, `top_k=20`, `repeat_penalty=1.05`, `max_tokens="unlimited"` — while `[benchmark]` remains strictly greedy/raw).

#### Reproducibility

```bash
./hydroxl bench Qwen3-30B-A3B
./hydroxl bench Qwen3-30B-A3B --backend metal --runs 5 --warmup 1 --max-tokens 256
./hydroxl bench Qwen3-30B-A3B --backend metal --runs 5 --warmup 1 --max-tokens 1024
./hydroxl chat Qwen3-30B-A3B
```

> Close competing inference workloads and memory-heavy applications and monitor macOS memory pressure (e.g., `./hydroxl mem` or `memory_pressure`) when reproducing benchmarks on a 24 GiB unified-memory machine.

#### Reference Engines (Normalized M0 Session, `scripts/benchmark_unified.py`, 256 tok greedy, 1+5 runs)

| Engine / Backend | Decode Median | Mean ± Std | Prefill Median | Peak RSS | Swap Δ |
|---|---:|---:|---:|---:|---:|
| `hydroxl_cpu` (15-core CPU) | 64.80 tok/s | 64.69 ± 1.92 | 44.92 tok/s | 10.43 GiB | 0.0 MB |
| `metal` (orchestrated `llama.cpp`) | 90.65 tok/s | 90.44 ± 0.55 | 134.18 tok/s | 15.61 GiB | 0.0 MB |
| `llama_standalone` (`llama-cli -st`) | 91.70 tok/s | 91.64 ± 0.30 | 191.10 tok/s | 15.63 GiB | 0.0 MB |

> **Qualification:** `scripts/benchmark_unified.py` runs each repetition in a fresh OS process (cold mmap bind), while `./hydroxl bench` reuses a loaded engine across warmup + 5 runs. Results are labeled by harness accordingly. Note also that pure batch=1 decode at `150 tok/s` would require `277.2 GB/s` weight reads alone (`100.5%` of measured `275.85 GB/s` Triad BW). HydroXL's matrix products have since read weights at up to `286 GB/s`.

### 2. M18–M24: models larger than memory, and faster prompts

Apple M5 Pro, 24 GiB, `n_ctx=2048`, greedy. All runs at `NORMAL` pressure without swap. Details and limits: [docs/benchmarks/MODEL_PERFORMANCE.md](docs/benchmarks/MODEL_PERFORMANCE.md).

| Model | Test | Before | Now |
|---|---|---:|---:|
| Qwen3-Coder-Next 80B `Q4_1` | decode, new prompts | `19.3–19.6 tok/s` (CPU, 64 tok) | **`50–54 tok/s`** (Metal, 128–512 tok) |
| Qwen3-Coder-Next 80B `Q4_1` | prompt of 1,024 tokens | `98 tok/s` (Metal) | **`600 tok/s`** (random tokens), `357–480 tok/s` (real text) |
| Qwen3-Coder-Next 80B `Q4_1` | decode, repeated prompt, 256 tok | `25.3 tok/s` (CPU) | **`60.6 tok/s`** (Metal) |
| Qwen3-30B-A3B `IQ4_XS` | decode, new prompts, 256 tok ([3 runs](docs/benchmarks/hydroxl_bench_20270101_165109.json)) | `100.4 tok/s` | **`117.1 tok/s`** |
| Qwen3-30B-A3B `IQ4_XS` | decode, new prompts, 1,024 tok ([2 runs](docs/benchmarks/hydroxl_bench_20270101_165122.json)) | `95.0 tok/s` | **`114.3 tok/s`** |
| Qwen3-30B-A3B `IQ4_XS` | prompt of 512 tokens | `210 tok/s` | **`2,231 tok/s`** |

Against llama.cpp on the same Mac (`hydroxl bench --standard` and `llama-bench`, tok/s):

| 30B, GPU against GPU | HydroXL | llama.cpp | |
|---|---:|---:|---:|
| pp32 | 525 | 360 | 1.46× |
| pp128 | 1278 | 950 | 1.34× |
| pp512 | 2211 | 1552 | 1.42× |
| pp1024 | 2506 | 1470 | **1.71×** |
| tg128 | 117.1 | 93.4 | 1.25× |

| CPU against CPU | 30B, HydroXL | llama.cpp | | 80B, HydroXL | llama.cpp ¹ | |
|---|---:|---:|---:|---:|---:|---:|
| pp32 | 236 | 99.8 | **2.4×** | 70 | 14.1 | **5.0×** |
| pp128 | 385 | 130.8 | **2.9×** | 94 | 23.6 | **4.0×** |
| pp512 | 407 | 162.3 | **2.5×** | 148 | 24.4 | **6.1×** |
| pp1024 | 384 | 142.3 | **2.7×** | 149 | 24.1 | **6.2×** |
| tg128 | 76.9 | 70.8 | 1.09× | 32.1 | 15.7 | **2.0×** |

¹ Measured with 15 threads only.

On the GPU HydroXL runs the 80B at 84 (pp32), 197 (pp128), 398 (pp512), 595 (pp1024) and 52.0 tok/s (tg128). llama.cpp has no GPU
figure for it: the model does not fit into GPU memory, and **loading it with llama.cpp on Metal made this Mac restart**.

The benchmark repeats the same random tokens, so much of what the 80B model needs is already in memory. With real text a prompt of 1,024 tokens ran at 357 tok/s right after starting and at 416 to 480 later.

Small models against llama.cpp (five files from 0.6B to 3B): on the GPU prompts `1.04–1.99×`, decoding `1.06–1.28×`; on the CPU prompts `1.00–1.75×`, decoding `1.02–1.11×`, except Qwen3 0.6B `Q8_0`, where llama.cpp is ahead for 32-token prompts (`0.78×`) and decoding (`0.94×`). [All figures](docs/benchmarks/MODEL_PERFORMANCE.md#small-models).

<details>
<summary>Qwen3-Coder-Next 80B on the CPU before M18</summary>


- **Hardware:** the same Apple M5 Pro, 24 GiB, `backend=hydroxl_cpu`, `n_ctx=2048`, greedy
- **Model:** `Qwen3-Coder-Next` 80B `Q4_1` (`46.8 GiB` in two files, `qwen3next`, 512 experts / 10 active)

| Test | Tokens | Runs | Before (`f40fd8e`) | After (`b1c4b12`) | Artifacts |
|---|---:|---|---:|---:|---|
| **Four new prompts** (harmonic mean) | 64 | 1 per prompt, no warm-up; two passes after | `3.40 tok/s` | **`19.32` / `19.57 tok/s`** | Before: [`20270101_005847`](docs/benchmarks/hydroxl_bench_20270101_005847.json) [`20270101_005915`](docs/benchmarks/hydroxl_bench_20270101_005915.json) [`20270101_005936`](docs/benchmarks/hydroxl_bench_20270101_005936.json) [`20270101_010000`](docs/benchmarks/hydroxl_bench_20270101_010000.json)<br>After: [`20270101_010023`](docs/benchmarks/hydroxl_bench_20270101_010023.json) [`20270101_010027`](docs/benchmarks/hydroxl_bench_20270101_010027.json) [`20270101_010031`](docs/benchmarks/hydroxl_bench_20270101_010031.json) [`20270101_010036`](docs/benchmarks/hydroxl_bench_20270101_010036.json) and [`20270101_010041`](docs/benchmarks/hydroxl_bench_20270101_010041.json) [`20270101_010045`](docs/benchmarks/hydroxl_bench_20270101_010045.json) [`20270101_010049`](docs/benchmarks/hydroxl_bench_20270101_010049.json) [`20270101_010054`](docs/benchmarks/hydroxl_bench_20270101_010054.json) |
| Repeated prompt (median) | 32 | 1 warm-up + 3 before, + 5 after | `5.32 tok/s` | `42.01 tok/s` | [`20270101_010058`](docs/benchmarks/hydroxl_bench_20270101_010058.json) → [`20270101_010134`](docs/benchmarks/hydroxl_bench_20270101_010134.json) |
| Repeated prompt, longer answer (median) | 256 | 1 warm-up + 3 | not measured | `25.33 tok/s` | [`20270101_011935`](docs/benchmarks/hydroxl_bench_20270101_011935.json) |

Expect the *new prompts* figure in use. With a repeated prompt the experts it needs are mostly in memory already. All runs: `NORMAL` pressure, `0 MiB` swap, no GPU. Peak RSS was 11.6–15.2 GiB, and 17.5 GiB for the 256-token test. 

</details>

### 3. Historical Individual Engine Benchmarks (Intel Core i5-1235U + Intel Iris Xe, `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`)

| Engine / Backend | Cold Load (ms) | TTFT (ms) | Decode (tok/s) | E2E (tok/s) | Peak RSS (MB) | Effective BW (GB/s) | Validation Status |
|---|---|---|---|---|---|---|---|
| `hydroxl_cpu` *(Phase 28 baseline, single-thread matvec)* | 5232.9 | 3199.6 | 1.56 | 1.19 | 2663.5 | 2.91 | Baseline |
| **`hydroxl_cpu` *(Thread-pool matvec)*** | **1758.5** | **796.9** | **6.80–8.93** | **5.24** | **2662.2** | **12.69** | **`PHYSICALLY HARDWARE-VALIDATED`** |
| `hydroxl_vulkan` *(Intel Iris Xe hybrid GPU/CPU)* | 2691.4 | 1323.1 | 3.74–6.65 | 2.96 | 2536.6 | 6.98 | **`PHYSICALLY HARDWARE-VALIDATED` (`gpu_used: true`)** |
| `llamacpp_cpu` *(llama.cpp b9999 CPU)* | 1087.1 | 190.4 | 21.00–27.01 | 16.87 | 3128.4 | 7.93 | **`PHYSICALLY HARDWARE-VALIDATED`** |
| `llamacpp_vulkan` *(llama.cpp b9999 Intel Iris Xe)* | 1300.9 | 127.0 | 31.34 | 26.78 | 3129.0 | 11.83 | **`PHYSICALLY HARDWARE-VALIDATED` (`gpu_used: true`)** |
| `colibri_cpu` *(Deterministic structural/metadata engine)* | < 1.0 | < 5.0 | Deterministic | N/A (`85–196 ms` total) | 82.0 | N/A | **`PHYSICALLY HARDWARE-VALIDATED`** |

### 4. Historical Collaborative Multi-Engine Benchmarks (`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`, 24 tokens)

| Collaborative Mode | Active Engines & Backends | Waves / Parallel | Total Time (ms) | HydroXL Time (ms) | llama.cpp Time (ms) | Colibri Time (ms) | Actual RSS (MB) | Peak RSS (MB) | Evictions |
|---|---|---|---|---|---|---|---|---|---|
| **3-Engine Parallel Collaboration** | `HydroXL (CPU)` + `llama.cpp (Vulkan)` + `Colibri (CPU)` | 2 waves (`ConcurrentWave=YES`) | **17,195.60** | 12,204.54 | 16,902.74 | 190.98 | 3,732 | 3,746 | 0 |
| **3-Engine Sequential (`--sequential`)** | `HydroXL (CPU)` → `llama.cpp (Vulkan)` → `Colibri (CPU)` | 3 waves (`ConcurrentWave=NO`) | **27,826.13** | 14,859.10 | 12,741.47 | 181.29 | 3,732 | 3,746 | 0 |
| **3-Engine Memory-Constrained (`--memory-budget-mb 2500`)** | `HydroXL (CPU)` → *evict* → `llama.cpp (Vulkan)` → `Colibri (CPU)` | 3 waves (`MemoryConstrainedSwap=YES`) | **24,906.51** | 12,159.44 | 12,515.34 | 196.62 | **1,244** *(-66.7%)* | **2,601** *(-30.6%)* | **1** |
| **Selective 1-Engine (`SIMPLE_FACTUAL_QA`)** | `HydroXL (CPU)` only | 1 wave (`1` task) | **2,792.11–3,736.33** | 3,662.28 | *Skipped* | *Skipped* | 2,537 | 2,601 | 0 |
| **Selective 1-Engine (`MODEL_METADATA_INSPECTION`)** | `Colibri (CPU)` only | 1 wave (`1` task) | **119.38** | *Skipped* | *Skipped* | 85.20 | **82** | **97** | 0 |

### 5. Historical Phase 37–38 Apple Silicon Metal Benchmarks (`Qwen3-30B-A3B-IQ4_XS.gguf`, `15.33 GiB`, `max_tokens=64`)

Measured on **Apple M5 Pro (`arm64`, 24.00 GiB Unified Memory, macOS 26.5.1)** with `n_ctx = 2048`, `max_tokens = 64`, `temperature = 0.0`, identical 35-token ChatML `--no-think` prompt, 5 sequential warm repetitions (mean ± stddev). Raw per-run telemetry is saved in [`docs/benchmarks/phase38_qwen30b_mac.json`](docs/benchmarks/phase38_qwen30b_mac.json).

| Engine / Revision | Cold Load (ms) | Prompt Eval (tok/s) | TTFT (ms) | Decode Speed (tok/s) | Total Inference (ms) | OS Peak Anon Footprint | OS Swap Delta | CPU Fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hydroxl_metal` *(Phase 37 baseline)* | `119.74` | `9.06` | `3864.48` | `47.99` | `5179` | `392.4 MiB` | `0.0 MiB` | *Unmeasured* |
| **`hydroxl_metal` *(Phase 38 Optimized)*** | `992.89 ± 56.86` | **`124.17 ± 5.94`** *(`13.70x`)* | **`282.42 ± 14.10`** *(`13.68x`)* | **`54.83 ± 0.36`** *(`+14.25%`)* | **`1699.4 ± 23.5`** *(`3.05x`)* | `400.3 MiB` | **`0.0 MiB`** | **`0`** (`44,033` GPU ops) |
| **`metal`** *(Orchestrated `llama.cpp` + `llama_synchronize`)* | `810.42 ± 21.34` | `285.34 ± 14.23` | `134.77 ± 6.38` | `84.45 ± 3.51` | `882.4 ± 34.1` | `334.4 MiB` | `0.0 MiB` | — |
| `llama-completion` *(Standalone `llama.cpp` Metal)* | `782.16 ± 22.80` | `324.10 ± 5.62` | `108.02 ± 1.89` | `82.85 ± 6.27` | `880.9 ± 67.7` | `317.5 MiB` | `0.0 MiB` *(median)* | — |

*Isolated microbenchmark reference (`llama-bench -p 64 -n 64 -r 5 -ngl 999`, not directly 1:1 comparable to end-to-end chat): `pp64 = 545.43 ± 5.73 tok/s`, `tg64 = 88.15 ± 2.25 tok/s`.*

### Historical Phase 20 & Phase 22 Charts

<img src="docs/history/perf-cpu-vs-vulkan.svg" alt="Bar chart: HydroXL CPU versus HydroXL Vulkan" width="100%">

<img src="docs/history/phase20-before-after.svg" alt="Before and after charts for cold load, generation throughput, time to first token and peak RSS" width="100%">

---

## 🧪 Testing

```bash
# Run the complete test suite in Release mode
ctest --test-dir build --output-on-failure -j 4

# Run M1/M2/M2.5 Metal kernel parity, conversational intelligence, CLI & Phase 36–39.1 suites
ctest --test-dir build -R "test_p36|test_p37|test_p38|test_p39|test_hydroxl_cli|test_m1_m2_metal_kernels|test_conversational_intelligence" --output-on-failure
```

- **164 automated test targets** registered in `tests/CMakeLists.txt`.
- Latest full-suite verification on macOS (`Apple M5 Pro` arm64, `24 GiB` unified memory): **`100% passed (164/164), 0 failed`** with `HETEROACCEL_ENABLE_METAL=ON`. The portable build (`HETEROACCEL_ENABLE_METAL=OFF`) has 161 tests, because three need Metal; GitHub runs it on Linux and Windows. The tests of the expert cache, speculation, scheduler and Metal kernels also pass under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer.
- **CPU prompts:** `test_quant_tiles` checks the kernels for whole batches against single products and plain floating point, for ten formats.
- **M18–M24:** `test_expert_cache`, `test_speculative_decoder`, `test_metal_matrix_units`, `test_metal_projections` and `test_metal_decode` (the new Metal kernels against double precision or the CPU), and bit-for-bit identical logits with and without the cache or guessed tokens (`test_arch_parity`).
- **`test_m1_m2_metal_kernels` (282/282):** `M1 vs Serial max|d| = 0`, `M2 vs Serial max|d| = 4.66108e-05`, `M2.5 vs Serial max|d| = 4.66108e-05`, `FlashGQA (pos=15, n_splits=1) max|d| = 3.19481e-05`, `FlashGQA (pos=70, n_splits>1) max|d| = 8.53837e-06` (`< 1e-3`), plus bit-identical `GpuSampleFilter` and penalized greedy parity. **256-token greedy parity:** exact `1325/1325` chars across M0 → M1 → M2 → M2.5.
- **`test_conversational_intelligence` (117/117):** Multi-family chat templates, SentencePiece & GPT-2 `parse_special`/EOG encoding, streaming reasoning parser, identity isolation, `HydroXLSampler::sampleCandidates()` bit-identical parity, and conversational rubric checks.
- **Phase 26 (`test_p26_*`)**: CUDA Driver API probing, `CUDAAllocator` allocation/transfer/cleanup, `LlamaCppEngineAdapter` registration, and CUDA-to-CPU fallback.
- **Phase 27 (`test_p27_*`)**: Exact numerical verification for all 13 GGML quantization decoders (`Q4_0` through `Q8_K`, `F16`, `F32`) and synthetic GGUF v3 end-to-end forward-pass tests for `llama`, `mistral`, `qwen2`, `phi3`, `gemma`, and `gemma2`.
- **Phase 28 (`test_p28_*`)**: Cross-platform `DynamicLibrary`, filesystem/threading portability, and software-Vulkan (`llvmpipe`/`lavapipe`/`SwiftShader`) rejection.
- **Phase 29 (`test_p29_*`)**: End-to-end performance regression gates, multi-threaded `matvec` numerical equivalence, and real-model greedy token equivalence between HydroXL and `llama.cpp`.
- **Phase 31 (`test_p31_*`)**: `ColibriEngine` structural & complexity analysis, `WorkloadPartitioner` DAG construction, `CollaborativeResourceManager` contention avoidance, `ResultFusionEngine` synthesis, and `CollaborativeExecutionOrchestrator` end-to-end tests.
- **Phase 32 (`test_p32_release_validation`)**: 20-case UTF-8 & split-multibyte BPE streaming validation, 12-scenario engine-selection & hardware-scheduling matrix, HydroXL Vulkan quantization capability gates, 11 `ResultFusionEngine` edge cases (including 2-vs-1 anti-majority-voting structural precedence), OS RSS telemetry & 5x repeated execution stability, and live 151,936-vocab Qwen2.5 multilingual streaming.
- **Phase 33 (`test_p33_response_quality`)**: `GenerationBudget` task profiles & clamping, versioned `PromptRegistry` (`<data>` delimiting & control-token sanitization), 4-thread request isolation, `HydroXLTokenizer` special/EOG handling, optional `ColibriVerifier` abstention/relevance gate, evidence-driven fusion (no fabricated corroboration + preserved disagreements), negative controls (`max_tokens`, `cancel`, `time_budget`), plus optional live 3-backend semantic + constrained Python evaluation (`docs/history/PHASE_33_EVALUATION_REPORT.md`).
- **Phase 34 (`test_p34_model_compat`)**: `CapabilityRegistry` <-> `HydroXLTypes` / `OrchestratorInit` consistency & evidence existence check, golden + 13 negative header-only `ModelValidator` preflight tests, 24 `(architecture × quantization)` smoke generation pairs (`F32`, `F16`, `Q4_0`, `Q8_0`), tokenizer/chat-template checks, `docs/COMPATIBILITY_MATRIX.md` drift guard, and JSON schema verification (`docs/history/PHASE_34_REPORT.md`).
- **Phase 35 (`test_p35_runtime_audit`)**: 82 checks validating HydroXL prefill LM-head elimination, multi-threaded attention `matvec`, post-upload CPU weight release, prefill cancellation, pre-allocation memory budget gating, off-topic/claim-suppression guards, and `VerificationLevel` provenance (`docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md`).
- **Phase 36 (`test_p36_universal_gpu_ecosystem`, `test_p36_metal_backend`)**: Runtime backend registration/health/unregistration, `supports_ops`, simulated multi-vendor device enumeration (CUDA + Metal + AMD/Intel Vulkan), vendor-neutral unified-memory vs PCIe selection & `PerfProfile` history, driver-missing/init-failure CPU fallback, `MultiGpuPlanner` (`SingleGpu`, `MultiGpuLayerSplit`, `CpuGpuHybrid`, `planHeterogeneousTasks`), collaborative `HardwareBackend::METAL` routing, live Apple Metal compute kernels (`vector_add`, `matvec`, `rmsnorm`, `elemwise`, `softmax`), `HydroXLMetalEngineAdapter` greedy token parity vs CPU, and `GGML_METAL` offloading ([docs/history/PHASE_36_REPORT.md](docs/history/PHASE_36_REPORT.md)).
- **Phase 37 (`test_p37_qwen3_moe_and_scalability`)**: Exact `IQ4_NL` / `IQ4_XS` dequantization & `dot_quant_row` vs `libggml` (`< 1e-6` diff), `qwen3` / `qwen3moe` GGUF validation + RAM preflight rejection, top-k MoE routing isolation, 3-engine synthetic `Qwen3-MoE IQ4_XS` logit/token parity (`hydroxl_cpu` vs `hydroxl_metal` vs `llama.cpp`), `head_dim=128` FP16/F32 KV cache, and orchestrator Metal fallback ([docs/history/PHASE_37_COMPLETION_REPORT.md](docs/history/PHASE_37_COMPLETION_REPORT.md)).
- **Phase 38 (`test_p38_metal_audit_perf_and_sdk`)**: Cross-platform `MemoryTelemetry` & `mincore()` mmap page residency, simulated `NORMAL`/`WARNING`/`CRITICAL` memory-pressure degradation, honest `<128 MiB` hybrid CPU-fallback audit vs zero-fallback quantized-mmap Metal execution, `forwardBatchGpu` (`TILE_T=8` batched prefill & GPU `argmax`) vs `forwardTokenGpu` logit parity, `llama_synchronize(ctx_)` timing telemetry, and additive C99 / C++17 developer SDK coverage ([docs/history/PHASE_38_COMPLETION_REPORT.md](docs/history/PHASE_38_COMPLETION_REPORT.md)).

---

## ⚠️ Known Limitations & Memory-Pressure Warning

> [!WARNING]
> **24 GiB Unified Memory Headroom & Pre-Fix Metal OOM Incident:** Running `Qwen3-30B-A3B-IQ4_XS.gguf` (`15.33 GiB` wired by Metal) alongside desktop/browser apps on a 24 GiB Mac leaves limited free memory (`~1.7–2.0 GiB`). A pre-fix M2.5 benchmark session (`06af2ac`, [`.hydroxl/logs/bench_hydroxl_metal_20261231_002451.log`](.hydroxl/logs/bench_hydroxl_metal_20261231_002451.log)) encountered `Metal command buffer error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)` (~10% free, 1,199,117 wired pages, 152,290 compressed pages). While `470c692` fixed the `MemoryTelemetry` false-`CRITICAL` heuristic and released `48.80 MiB` of duplicate CPU F32 weights — and the latest 5-run verification (`20261231_003638`) completed cleanly at `95.87 tok/s` with `NORMAL` pressure and `0.00 MiB` swap delta — **zero swap growth does not guarantee unlimited headroom**, and `kIOGPUCommandBufferCallbackErrorOutOfMemory` under heavy concurrent desktop memory contention remains an open monitoring item. See [M2.5 Memory Pressure Audit](docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md).

1. **CUDA Physical Hardware Execution Pending**:
   - The CUDA backend (`CudaRuntime`, `CUDAAllocator`, `LlamaCppEngineAdapter`, `GGML_CUDA` CMake integration, and CPU fallback) is `COMPILE-TESTED` (Ubuntu CUDA 12.6 CI) and `SOFTWARE-TESTED` on driver-absence/fallback paths. Because physical validation hosts lack an NVIDIA GPU, physical NVIDIA GPU inference execution remains pending an NVIDIA hardware runner.
2. **HydroXL Zero-Copy Mmap (`>= 128 MiB` / MoE) vs `< 128 MiB` F32 Hybrid Mode**:
   - For large models (`>= 128 MiB`) and all MoE models (including `15.33 GiB` `Qwen3-30B-A3B-IQ4_XS.gguf`), HydroXL uses **zero-copy quantized `MAP_SHARED` `mmap`** (`QuantTensorView`) and sliding Metal `newBufferWithBytesNoCopy` windows, bounding anonymous RAM footprint to `~384–400 MiB` (`KV cache + scratch`) with zero CPU fallback. Only tiny dense models (`< 128 MiB`) expand weights to F32 hybrid buffers (where attention intentionally stays on CPU and reports explicit fallbacks in `--trace-ops`).
3. **HydroXL Vulkan Quantization Gate (`F32`, `F16`, `Q5_1`, `Q8_0`)**:
   - `HydroXLVulkanEngineAdapter` explicitly declares support for `F32` (`0`), `F16` (`1`), `Q5_1` (`7`), and `Q8_0` (`8`) in `OrchestratorInit.cpp`. For K-quant models such as `Q4_K_M` (`12`), `CollaborativeResourceManager` and `EngineOrchestrator` automatically route Vulkan GPU execution to `llamacpp_vulkan` and keep `HydroXL` on `hydroxl_cpu`.
4. **HydroXL Vulkan Hybrid Host/Device Transfers**:
   - `HydroXLVulkanEngineAdapter` keeps weights resident in Vulkan `DEVICE_LOCAL` buffers and executes `matvec`, `rmsnorm`, and `swiglu` on the GPU, while activations cross the staging boundary per operation and RoPE/causal attention run on the CPU.
5. **Models larger than memory**:
   - Speed depends on the disk and on how often experts change. Qwen3-Coder-Next 80B on a 24 GiB Mac ranges from 42 to 62 tok/s between prompts. On Metal only Qwen3-Next can keep experts on disk; other mixture-of-experts models larger than memory need `hydroxl_cpu`.
   - The M18–M24 work and the faster CPU prompts were measured on one Mac. Linux and Windows builds are checked by CI; their speed has not been measured. The new CPU kernels need ARM's I8MM instructions, so Intel and AMD processors keep the older ones ([docs/development/INTEL_HANDOVER.md](docs/development/INTEL_HANDOVER.md)).
6. **Single-GPU Selection**:
   - `HardwareDetector::best_gpu()` selects the single physical GPU with the largest dedicated VRAM. Multi-GPU tensor parallelism across multiple discrete GPUs is not implemented.

---

## 🗺️ Planned Roadmap (Not Yet Implemented)

- **At least 1.5 times llama.cpp** for prompts and decoding, on more models. The focus is on large models: Qwen3-30B-A3B, Qwen3-Coder-Next 80B and others of that size. For Qwen3-30B-A3B, memory limits decoding to about 147 tok/s with one pass per token, `1.57×` llama.cpp.
- **Matrix units** for the remaining quantizations.
- **Native AMD ROCm & Multi-GPU tensor parallelism:** Beyond current Vulkan/CPU AMD routing and single-GPU selection.

## 🗂️ Repository Layout

```text
.
├── hydroxl                   Root native CLI launcher (invokes build/hydroxl-cli)
├── .hydroxl/config.toml      Default model, runtime, benchmark & path configuration
├── apps/hydroxl-cli/         Native HydroXL CLI, interactive chat, bench, update & monitor
├── scripts/                  Normalized benchmark runner (benchmark_unified.py)
├── CMakeLists.txt            Root build configuration (CPU, Vulkan, Metal, CUDA options, FetchContent llama.cpp)
├── include/heteroaccel/      Public C API (heteroaccel.h) and C++17 RAII SDK (HeteroAccel.hpp)
├── src/
│   ├── platform/             Phase 26/28: Cross-platform DynamicLibrary (LoadLibrary / dlopen)
│   ├── cuda/                 Phase 26: CudaRuntime Driver API loader, device probe, HtoD/DtoH transfers
│   ├── hardware/             Phase 1/28/38: CPU, RAM, Unified MemoryTelemetry (mincore/TASK_VM_INFO), Vulkan, Metal & CUDA detectors
│   ├── gpu/                  Phase 2: VulkanBackend, SPIR-V shader locator, CPU reference
│   ├── llm/ inference/       Phase 3/7: llama.cpp backend wrapper, HeteroRuntime
│   ├── mem/ backend/         Phase 4/26: MemoryManager, CUDAAllocator, BackendSelector
│   ├── scheduler/ profiler/  Phase 5/8/9: AdaptiveScheduler, CostModel, AutoTuner, Profiler
│   ├── model/                Phase 6/14: ModelManager, Residency, StreamingEngine, Prefetch
│   ├── engine/               Phase 11: IExecutionEngine, ExecutionEngineRegistry
│   ├── analysis/ planner/    Phase 12/13: GGUFInspector, CapabilityAnalyzer, ExecutionPlanner
│   ├── execution/            Phase 15: ExecutionGraph and DAG scheduler
│   ├── primitives/           Phase 16: Tensor, HostBuffer, CPU ops
│   ├── hydroxl/              Phase 17–38: GGUF zero-copy mmap, 8 archs, 15 quant decoders, UTF-8 streaming, Metal & Vulkan ops, HW telemetry
│   ├── plugin/               Phase 18/28: Plugin ABI v1 and cross-platform PluginLoader
│   ├── orchestration/        Phase 21–32: EngineOrchestrator, HardwareDetector, HydroXL, LlamaCpp & Colibri adapters
│   ├── colibri/              Phase 31–33: ColibriEngine deterministic structural, complexity & algorithm verification engine
│   ├── collaboration/        Phase 31–33: QueryUnderstandingEngine, WorkloadPartitioner, ColibriVerifier, CollaborativeResourceManager, ResultFusionEngine, CollaborativeExecutionOrchestrator
│   ├── generation/           Phase 33 + M2.5: GenerationBudget, PromptRegistry, ModelChatAdapter, ReasoningParser, ConversationManager, SemanticEvaluator
│   ├── compat/               Phase 34: CapabilityRegistry and header-only ModelValidator preflight
│   ├── sdk/                  Phase 23–34: Public C/C++ SDK implementation (ha_infer, ha_collaborate), MemoryEstimator, PerfProfile
│   ├── benchmark/            Phase 29: EndToEndBench harness and heteroaccel-bench CLI
│   └── cli/main.cpp          adaptive-gpu CLI command dispatcher (Wide-char Windows UTF-8 arg support)
├── examples/                 Public C (c_example.c) and C++ (cpp_example.cpp) consumer examples
├── python/                   Python ctypes bindings (heteroaccel.py) and unit tests
├── shaders/                  GLSL compute shaders compiled to SPIR-V at build time
├── tests/                    160 automated CTest executables (Phases 1–39.1, M0–M24)
├── docs/                     Architecture, CLI.md, benchmarks/README.md, phases/M0–M2.5 reports, COMPATIBILITY_MATRIX.md
├── LICENSE                   MIT License
└── SECURITY.md               Security policy and vulnerability reporting
```

---

## 🛠️ Developer Guide

### Add an Inference Backend or Collaborative Engine

1. Implement `IInferenceEngine` (`src/orchestration/IInferenceEngine.h`): `initialize`, `run`, `run_stream`, `shutdown`, `backend_id`, `is_ready`.
2. Populate a `BackendCapabilities` descriptor (`supported_quant_types`, `supported_architectures`, `requires_vulkan`, `requires_cuda`, `min_vram_bytes`, `min_ram_bytes`, `priority`).
3. Register the descriptor and factory in `src/orchestration/OrchestratorInit.cpp` (`register_default_backends`).
4. Add unit and integration tests under `tests/` and register them in `tests/CMakeLists.txt`.

---

## 🩺 Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| CMake warns "Neither glslangValidator nor glslc was found" | Vulkan SDK `Bin` directory is not on `PATH`. CPU builds still succeed; install the Vulkan SDK if you need `hydroxl_vulkan` shader compilation. |
| `cuda` backend reports `not available on current hardware` | Built without `-DHETEROACCEL_ENABLE_CUDA=ON` or no NVIDIA GPU / `nvcuda.dll` / `libcuda.so.1` driver is present. When `allow_cpu_fallback` is true, `EngineOrchestrator` and `CollaborativeResourceManager` automatically fall back to Vulkan/CPU. |
| CMake reconfigure stalls in offline/sandboxed environments | Pass `-DFETCHCONTENT_UPDATES_DISCONNECTED=ON` after the initial `llama.cpp` clone so CMake does not attempt a network `git fetch`. |
| Software Vulkan adapter (`llvmpipe`) detected on Linux CI | HeteroAccel flags `llvmpipe`/`lavapipe`/`SwiftShader` with `is_software = true` and `has_physical_vulkan_gpu() == false`, preventing slow CPU-emulated Vulkan from outranking native multi-threaded CPU execution. |

---

## 🤝 Contributing

1. Build in Release mode and run `ctest --test-dir build -C Release --output-on-failure` to ensure 100% of tests pass with zero skips.
2. Validate numerical changes against upstream reference implementations (`ggml` for quantization decoders, `llama.cpp` for end-to-end model outputs).
3. Never claim hardware validation or benchmark numbers that were not measured on real hardware.
4. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## 📄 Licensing & Third-Party Attribution

- **HeteroAccel:** [MIT License](LICENSE).
- **`llama.cpp` / `ggml`:** MIT License (fetched via CMake `FetchContent`, commit `47c786924`).
- **SpareCore:** Apache License 2.0 (architectural study reference only for M0/M3 planning — **zero SpareCore source code copied** into HeteroAccel).

## 🔗 Links

- Repository: <https://github.com/Deep455-16/HeteroAccel>
- **HydroXL CLI Reference:** [docs/reference/CLI.md](docs/reference/CLI.md)
- **Architecture Overview:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Benchmark Index & M0–M2.5 Artifacts:** [docs/benchmarks/README.md](docs/benchmarks/README.md)
- **Performance by Model (before/after, limits):** [docs/benchmarks/MODEL_PERFORMANCE.md](docs/benchmarks/MODEL_PERFORMANCE.md)
- **M2.5 90+ tok/s Throughput Report (`100.97` / `95.37 tok/s` verified):** [docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md](docs/history/M2_5_90PLUS_THROUGHPUT_REPORT.md)
- **M2.5 Conversational Intelligence Report:** [docs/history/M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md](docs/history/M2_5_CONVERSATIONAL_INTELLIGENCE_REPORT.md)
- **M2.5 Results Report (`95.87 tok/s` post-memfix baseline):** [docs/history/M2_5_90TOKS_RESULTS_REPORT.md](docs/history/M2_5_90TOKS_RESULTS_REPORT.md)
- **M2.5 Memory Pressure Audit:** [docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md](docs/history/M2_5_MEMORY_PRESSURE_AUDIT.md)
- **M1–M2 Results Report:** [docs/history/M1_M2_RESULTS_REPORT.md](docs/history/M1_M2_RESULTS_REPORT.md)
- **M0 Audit & Normalized Baseline:** [docs/history/M0_AUDIT_AND_BASELINE.md](docs/history/M0_AUDIT_AND_BASELINE.md)
- **Phase 39 Reports:** [docs/history/PHASE39_IMPLEMENTATION_REPORT.md](docs/history/PHASE39_IMPLEMENTATION_REPORT.md) | [docs/history/PHASE39_1_INFERENCE_CORRECTNESS_REPORT.md](docs/history/PHASE39_1_INFERENCE_CORRECTNESS_REPORT.md)
- Phase 38 Native Metal Optimization, Execution Transparency & Developer Ecosystem Report: [docs/history/PHASE_38_COMPLETION_REPORT.md](docs/history/PHASE_38_COMPLETION_REPORT.md)
- Phase 38 Metal Execution Transparency Audit: [docs/history/METAL_EXECUTION_AUDIT.md](docs/history/METAL_EXECUTION_AUDIT.md)
- Phase 38 Developer Guide (C99 & C++17 SDKs + CLI Telemetry): [docs/history/PHASE_38_DEVELOPER_GUIDE.md](docs/history/PHASE_38_DEVELOPER_GUIDE.md)
- Phase 37 Large-Model Execution, Qwen3-30B-A3B Validation & 744B Scalability Report: [docs/history/PHASE_37_COMPLETION_REPORT.md](docs/history/PHASE_37_COMPLETION_REPORT.md)
- Phase 36 Universal GPU Ecosystem & Backend Orchestration Report: [docs/history/PHASE_36_REPORT.md](docs/history/PHASE_36_REPORT.md)
- Phases 33–35 Independent Verification & Finalization Report: [docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md](docs/history/PHASE_33_34_35_FINALIZATION_REPORT.md)
- Phase 35 & 35A Runtime Correctness & Performance Audit Report: [docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md](docs/history/PHASE_35_RUNTIME_AUDIT_REPORT.md)
- Phase 34 Model Compatibility & Capability Registry Report: [docs/history/PHASE_34_REPORT.md](docs/history/PHASE_34_REPORT.md)
- Auto-Generated Compatibility Matrix: [docs/COMPATIBILITY_MATRIX.md](docs/COMPATIBILITY_MATRIX.md)
- Phase 33 Response Quality & Evaluation Report: [docs/history/PHASE_33_EVALUATION_REPORT.md](docs/history/PHASE_33_EVALUATION_REPORT.md)
- Phase 32 Final Engineering & Release Report: [docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md](docs/history/PHASE_32_FINAL_ENGINEERING_REPORT.md)
- Supported Models & Quantizations: [docs/reference/SUPPORTED_MODELS_AND_QUANTS.md](docs/reference/SUPPORTED_MODELS_AND_QUANTS.md)
- Benchmarking Guide: [docs/guides/BENCHMARKING.md](docs/guides/BENCHMARKING.md)
- Release Validation Report (v0.30.0): [docs/history/RELEASE_VALIDATION_REPORT.md](docs/history/RELEASE_VALIDATION_REPORT.md)
- Security Policy: [SECURITY.md](SECURITY.md)

<div align="center">

<sub>HeteroAccel v0.36.0 · detect · partition · collaborate · verify · fuse safely</sub>

</div>
