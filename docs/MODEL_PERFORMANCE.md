# Performance by model

Measured on an Apple M5 Pro (5 + 10 cores, 24 GB unified memory, macOS 26.5), greedy decoding, context 2048, on 31 December 2026 and 1 January 2027. Only models that were actually run are listed. "Before" is commit `f40fd8e`, "after" is `b1c4b12`. Raw results: [benchmarks/README.md](benchmarks/README.md).

## Qwen3-Coder-Next 80B Q4_1, hydroxl_cpu

`Qwen_Qwen3-Coder-Next-Q4_1-0000{1,2}-of-00002.gguf`, 46.8 GiB, `qwen3next`, 512 experts, 10 per token.

| Metric | Before | After |
|---|---|---|
| Decode, new prompts (tok/s) | 3.40 | **19.32 / 19.57** |
| Decode, repeated prompt (tok/s) | 5.32 | **42.01** |
| Prefill, repeated prompt (tok/s) | 5.65 | **57.44** |
| First token, repeated prompt (ms) | 1770 | **174** |
| Peak resident memory, repeated prompt (GiB) | 11.63 | 11.64 |
| Swap used by the run | 0 | 0 |
| GPU used | no | no |
| Same top token as llama.cpp | 29/29 | 29/29 |

- *New prompts*: harmonic mean over four different prompts, 64 tokens each, one run each. The "after" pass was done twice. Together they need more experts than the file cache holds. **This is the number to expect in use.** A 1024-token coding answer in the chat ran at 16.2 tok/s.
- *Repeated prompt*: 32 tokens, one warm-up, median of 3 runs before and 5 after. Most experts are already in memory. A 256-token answer to a repeated prompt ran at 25.33 tok/s.

### What was slow

1. Q4_1 and Q5_1 weights were expanded to floats before multiplying (about 70% of busy CPU time). They now use integer dot products, as do Q5_0, Q4_0 and Q8_0, through one shared kernel.
2. Every expert matrix was a separate parallel loop. All active experts now run in two loops per layer. Every mixture-of-experts model on the CPU uses this path.
3. Missing experts were read one 16 KB page at a time (1.7 GB/s). They are now requested whole (6.5 to 8.2 GB/s) when the model exceeds 70% of the installed memory.

### Tried and dropped

Splitting expert reads further, skipping requests for recently used experts, predicting the next layer's experts, and a different thread pool. None gave a clear gain.

### Can it reach 90 tok/s on this Mac?

Not with this file. Each token uses 2.65 GB of weights: 1.71 GB always, 0.94 GB of experts.

| Needed for 90 tok/s | Measured limit |
|---|---|
| 239 GB/s of memory reads | 248 GB/s (CPU, reads only) |
| about 10 GB/s of disk reads (110 MB per token missing from memory) | 6.5 to 8.2 GB/s |

The disk alone rules it out for new prompts. More memory or a smaller quantization changes that.

### Metal

Not supported. Missing: the Gated DeltaNet recurrent layers, gated attention, the shared expert, Q4_1 and Q5_1 kernels, split files, and paging experts that exceed GPU memory.

### llama.cpp, CPU only

Same file, tokens and 15 threads, 29-token prompt, 96 tokens generated, second of two passes: llama.cpp 9.65 tok/s, HydroXL 13.04 tok/s. The texts are identical for 26 tokens and then differ. HydroXL differs from itself just as much when its input is changed by 0.01%, so this is the model's sensitivity to rounding.

Reproduce with `test_arch_parity <model.gguf> 96`.

**Do not load this model with llama.cpp on Metal on a 24 GB Mac.** It pins all memory and macOS restarts. HydroXL now refuses to do so.

## Qwen3-30B-A3B IQ4_XS

`Qwen_Qwen3-30B-A3B-IQ4_XS.gguf`, 15.3 GiB, `qwen3moe`, 128 experts, 8 per token.

| Metric | Before | After |
|---|---|---|
| Metal decode, 256 tokens (tok/s) | 100.97 | 100.57 |
| Metal decode, 1024 tokens (tok/s) | 95.37 | 95.16 |
| CPU decode, 64 tokens (tok/s) | 76.5 | 75.8 |
| CPU prefill (tok/s) | 119 | 143 |

The Metal path was not changed. CPU decode is about 1% slower through the shared expert path.

## Other models

None were available locally, so nothing is claimed about their speed. The kernels and the expert path are shared, and the architecture tests cover their correctness on small random models.
