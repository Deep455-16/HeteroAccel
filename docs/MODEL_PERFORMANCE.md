# Performance by model

Measured on 1 January 2027 on an Apple M5 Pro (5 + 10 CPU cores, 16 GPU cores, 24 GB unified memory, macOS 26.5), greedy
decoding, context 2048. Only models that were actually run are listed. Raw results: [benchmarks/README.md](benchmarks/README.md).

`hydroxl bench --report` prints this overview from the stored results, `hydroxl bench --check` repeats the baselines.

| Model | Backend | Decode, sustained | Peak | Target | Status |
|---|---|---:|---:|---|---|
| Qwen3-Coder-Next 80B Q4_1 (46.8 GiB) | Metal | **51–54 tok/s**, new prompts | 62.0 | 50 | TARGET ACHIEVED |
| | CPU | 32–33 tok/s, new prompts | 35.7 | 50 | BELOW TARGET |
| Qwen3-30B-A3B IQ4_XS (15.3 GiB) | Metal | **100.4 tok/s** (95.0 over 1024 tokens) | 100.5 | 95, goal 110 | TARGET ACHIEVED |
| | CPU | 63–71 tok/s, new prompts | 75.8 | 50 | TARGET ACHIEVED |

*Sustained* is all tokens divided by all the time, over 3 to 9 runs. *New prompts* means a different prompt in every run.

## Targets

One number for all models would say little: every token reads its weights from memory, and how many bytes that is differs by
a factor of ten.

- **Floor:** 50 tok/s, 35 for models of the 120B class that exceed the memory.
- **Models that fit into memory** get a target and a goal from the bytes they read per token, the bandwidth of the machine
  (240 GB/s for the GPU of this Mac) and a cost per layer.
- **`docs/benchmarks/targets.json`** can name a model. Qwen3-30B-A3B is set to at least 95, goal 110.
- **HARDWARE LIMITED** is reported if the memory or the disk rules the target out. Targets are not lowered for that.

## Against llama.cpp

`hydroxl bench --standard` measures like `llama-bench`: random tokens, one warm-up, three runs, `pp` for prompts and `tg` for
decoding. llama.cpp is version 47c786924, measured on the same machine. The aim is at least 1.5 times its speed, the goal 1.7.

| Test | 30B, HydroXL Metal | llama.cpp Metal | | 80B, HydroXL Metal | llama.cpp CPU ¹ | |
|---|---:|---:|---:|---:|---:|---:|
| pp32 | 514 | 360 | 1.43× | 79 | 14.1 | 5.6× |
| pp128 | 1187 | 950 | 1.25× | 94 | 23.6 | 4.0× |
| pp512 | 2169 | 1552 | 1.40× | 92 | 24.4 | 3.8× |
| pp1024 | 2372 | 1470 | **1.61×** | 98 | 24.1 | 4.1× |
| tg128 | 101.5 | 93.4 | 1.09× | 52.3 | 15.7 | 3.3× |

¹ The 80B model does not fit into GPU memory, and **loading it with llama.cpp on Metal made this Mac restart**. Mixed CPU and
GPU settings of llama.cpp were not tested for that reason. On the CPU alone HydroXL is 2.2 to 4.3 times as fast for prompts
and 1.7 times for decoding.

The table shows the latest session. An earlier one of the 80B model on Metal gave 83, 99, 104 and 104 tok/s for the prompts and
48.0 for tg128, where single runs varied by 8 tok/s. The 30B model varied by at most 4% between sessions.

### What the hardware allows for the 30B model

- **Decoding:** one token reads 1.85 GB. At 240 GB/s that is 130 tok/s at most, for any program that runs one pass per token.
  1.5 times llama.cpp would be 140. Going beyond 130 needs several tokens per pass.
- **Short prompts:** even 32 random tokens need most of the experts, so most of the file is read for one small batch. That
  limits them to roughly 580 tok/s. This is an estimate, not a measurement.
- **Long prompts** are limited by arithmetic. There is still room.

## Qwen3-Coder-Next 80B Q4_1

`qwen3next`, 512 experts, 10 per token, 46.8 GiB in two files. Larger than the memory: see [EXPERT_CACHE.md](EXPERT_CACHE.md).

| Decode, tok/s | Before M18, CPU | Now, Metal | Now, CPU |
|---|---:|---:|---:|
| One prompt repeated, 256 tokens | 25.3 | **60.6** | – |
| New prompts, 32 tokens | – | 50.4 | – |
| New prompts, 64 tokens | 19.3–19.6 | – | – |
| New prompts, 128 tokens | – | 53.6 / 51.1 ² | 33.0 / 32.2 ² |
| New prompts, 256 tokens | – | 54.0 | – |
| New prompts, 512 tokens | – | 52.6 | – |
| First answer after starting the program, 128 tokens | – | 49.5 | – |

² Two sessions. Single answers range from 42 to 62 tok/s, depending on how many experts they need from disk.

- **Time per token on Metal:** about 19 ms, of which 5 to 6 ms are spent waiting for experts.
- **Operations:** 95% run on the GPU. The CPU picks experts, reads them and samples. No run fell back to the CPU.
- **Memory:** 14 to 15 GiB, no swap, normal memory pressure.

### Can it reach 90 tok/s on this Mac?

Not with this file. A token reads 2.65 GB of weights, so 90 tok/s would take the full bandwidth of the GPU with nothing left for
computing or for reading experts from disk. More memory bandwidth or a smaller quantization changes that.

## Qwen3-30B-A3B IQ4_XS

`qwen3moe`, 128 experts, 8 per token, fits into memory.

| | Before M18 | Now |
|---|---:|---:|
| Metal decode, 256 tokens (tok/s) | 100.6 | 100.4 |
| Metal decode, 1024 tokens (tok/s) | 95.2 | 95.0 |
| Metal prompts, 512 tokens (tok/s) | 210 | **2169** |
| Metal prompts, 1024 tokens (tok/s) | 200 | **2372** |
| CPU decode, 256 tokens, new prompts (tok/s) | – | 63–71 |

Prompts are faster because they run on the GPU's matrix units: see [MATRIX_UNITS.md](MATRIX_UNITS.md).

## Published llama.cpp figures for other models

Supplied by the project owner as a reference for an M5 Pro. They were **not measured here**, the source and the meaning of the
asterisks were not given, and an M5 Pro also exists with 20 GPU cores. HydroXL has not run these files yet.

| Model | Quantization | tg128 | pp512 | HydroXL |
|---|---|---:|---:|---|
| Qwen3-30B-A3B | Q2_K | 102.7* | 1,893* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q3_K_M | 97.3* | 1,708* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q4_K_M | 95.2* | 1,845* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q5_K_M | 84.7* | 1,644* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q6_K | 78.9* | 1,646* | NOT BENCHMARKED |
| Qwen3.6-35B-A3B | Q3_K_M | 67.5* | 1,737* | NOT BENCHMARKED |
| Qwen3.6-35B-A3B | Q5_K_M | 61.5* | 1,533* | NOT BENCHMARKED |
| Qwen3 0.6B | Q4_K_M | 358.3 | 14,509 | NOT BENCHMARKED |
| Qwen3 0.6B | Q8_0 | 283.0 | 14,942 | NOT BENCHMARKED |

The list also names Mixtral, DeepSeek MoE, Llama 3.2 1B and 3B, and Qwen3 1.7B, without verified figures.

## History: the CPU path before M18

Commit `f40fd8e` to `b1c4b12`, Qwen3-Coder-Next on the CPU, four new prompts of 64 tokens: 3.40 to 19.3–19.6 tok/s.

1. Q4_1 and Q5_1 weights were expanded to floats before multiplying. They now use integer dot products.
2. Every expert matrix was a separate parallel loop. All active experts now run in two loops per layer.
3. Missing experts were read one 16 KB page at a time (1.7 GB/s). They are now read whole.
