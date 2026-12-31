# Universal architecture initiative: audit and status

## Audit of the engine at `87d74bf`

1. **Executable:** llama, mistral, qwen2, qwen3, qwen3moe, phi3, gemma, gemma2.
2. **Recognized but not executable:** nothing was recorded; every other name was simply "unsupported".
3. **Quantization:** 15 decoders (F32, F16, Q4_0/1, Q5_0/1, Q8_0, Q2_K-Q6_K, Q8_K, IQ4_NL, IQ4_XS). Missing: BF16, IQ1, IQ2, IQ3, ternary.
4. **Backends:** Metal runs dense and Qwen3-MoE graphs. Vulkan runs dense graphs for F32, F16, Q5_1 and Q8_0.
5. **Reusable kernels:** (quantized) matmul, RMSNorm, RoPE, causal attention, SwiGLU/GeGLU, softcap, top-k MoE.
6. **Missing operations:** shared experts, Gated DeltaNet, SSM/RWKV recurrences, LayerNorm graphs, MLA, YaRN/LongRoPE.
7. **Limitations:** the list of architectures was duplicated in six places; split GGUF files were loaded as if complete.
8. **Correctness defects in "supported" models** (all fixed or now refused):

   | Defect | Now |
   |---|---|
   | Llama 3.1+ `rope_freqs.weight` ignored | Applied on CPU; refused on Metal and Vulkan |
   | YaRN / LongRoPE treated as linear scaling | Refused |
   | Gemma 2 sliding window applied to every layer | Alternates; 27B attention scale added |
   | Mixtral (`llama` with experts) not handled | Executes |
   | `phi2` aliased to Phi-3 although its graph differs | No longer claimed |
   | Extra tensors (FFN or output biases) silently dropped | Refused |

9. **Dependencies:** registry -> loader/shards -> traits -> MoE kernel -> hybrid graph -> GPU graphs -> wider quantization.

## Status

| Milestone | State |
|---|---|
| M1 audit and discovery, M2 registry | Done |
| M3 GGUF, tensor mapping, quantization | Shards and tensor checks done. BF16 and IQ1-IQ3 decoders, YaRN and LongRoPE not started |
| M4 dense architectures | gemma3, granite, internlm2, xverse, ernie4_5, seed_oss, smollm3 added. Falcon, StarCoder, Command-R, Phi-2 and others remain |
| M5 MoE and Qwen3-Next | Mixtral, qwen2moe, granitemoe, qwen3next added. DeepSeek (MLA), GPT-OSS remain |
| M6 recurrent and hybrid | Gated DeltaNet only. Mamba, RWKV, Jamba, Bamba not started |
| M7 multimodal, M8 backend work, M9 expert caching | Not started. Experts are paged by the operating system through `mmap` |
| M10 HeteroAccel integration | Backend selection and preflight read the registry |
| M11 validation, M12 documentation | Done for what is listed above |

By downloads, HydroXL has a graph for about 7% of the GGUF models sampled from the Hub. The most used missing ones are
`qwen4exp`, `qwen35`, `gemma4` and `qwen35moe`.

## Measurements (Apple M5 Pro, 24 GB)

**Qwen3-Coder-Next Q4_1** (46.8 GiB, two shards), `hydroxl_cpu`:

- Against llama.cpp on a 29-token text: the top token agrees at 29 of 29 positions; worst logit cosine 0.998.
- `hydroxl bench --backend cpu --runs 3 --warmup 1 --max-tokens 16 --n-ctx 512`: decode median 5.53 tok/s (5.39-5.55),
  peak RSS 9.2 GiB, no swap change. The cold warmup run was 2.75 tok/s. Runs repeat one prompt, so their experts are
  already in the page cache; varied prompts will be slower.

**Qwen3-30B-A3B IQ4_XS**, `hydroxl_metal`, old and new binaries on the same machine and day:

| Tokens | Pre-change build | This change |
|---|---|---|
| 256 (medians of two 3-run sets) | 100.07, 100.74 | 99.79, 100.68 |
| 1024 (median of 3) | 94.85 | 94.42 |

## Known limits

- The added architectures other than qwen3next are validated on small random-weight fixtures, not on released checkpoints.
- Vulkan execution of the added architectures is untested.
- Quantized MoE and hybrid models show rounding differences from exact arithmetic of the same size as llama.cpp's own.
