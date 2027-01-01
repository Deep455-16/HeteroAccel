# Performance by model

Measured on 1 January 2027 on an Apple M5 Pro (5 + 10 CPU cores, 16 GPU cores, 24 GB unified memory, macOS 26.5), greedy
decoding, context 2048. Only models that were actually run are listed. Raw results: [benchmarks/README.md](benchmarks/README.md).

`hydroxl bench --report` prints this overview from the stored results, `hydroxl bench --check` repeats the baselines.

| Model | Backend | Decode, sustained | Peak | Target | Status |
|---|---|---:|---:|---|---|
| Qwen3-Coder-Next 80B Q4_1 (46.8 GiB) | Metal | **50–54 tok/s**, new prompts ³ | 62.0 | 50 | TARGET ACHIEVED, no margin |
| | CPU | 32–33 tok/s, new prompts | 35.7 | 50 | BELOW TARGET |
| Qwen3-30B-A3B IQ4_XS (15.3 GiB) | Metal | **117.1 tok/s**, new prompts (114.3 over 1024 tokens) | 120.4 | 95, goal 110 | TARGET and goal ACHIEVED |
| | CPU | 63–71 tok/s, new prompts | 75.8 | 50 | TARGET ACHIEVED |

³ The latest two sessions, four prompts of 256 tokens each, gave [50.35](benchmarks/hydroxl_bench_20270101_164634.json) and
[49.98](benchmarks/hydroxl_bench_20270101_164524.json) tok/s, the second just under the target. Single answers range from 41 to 62 tok/s.

*Sustained* is all tokens divided by all the time, over 3 to 9 runs. *New prompts* means a different prompt in every run.

## Targets

One number for all models would say little: every token reads its weights from memory, and how many bytes that is differs by
a factor of ten.

- **Floor:** 50 tok/s, 35 for models of the 120B class that exceed the memory.
- **Models that fit into memory** get a target and a goal from the bytes they read per token, the bandwidth of the machine
  (280 GB/s for the GPU of this Mac, reached by its matrix products) and a cost per layer.
- **`docs/benchmarks/targets.json`** can name a model. Qwen3-30B-A3B is set to at least 95, goal 110.
- **HARDWARE LIMITED** is reported if the memory or the disk rules the target out. Targets are not lowered for that.

## Against llama.cpp

`hydroxl bench --standard` measures like `llama-bench`: random tokens, one warm-up, three runs, `pp` for prompts and `tg` for
decoding. llama.cpp is version 47c786924, measured on the same machine. The aim is at least 1.5 times its speed, the goal 1.7.

| Test | 30B, HydroXL Metal | llama.cpp Metal | | 80B, HydroXL Metal | llama.cpp CPU ¹ | |
|---|---:|---:|---:|---:|---:|---:|
| pp32 | 531 | 360 | 1.47× | 82 | 14.1 | 5.8× |
| pp128 | 1266 | 950 | 1.33× | 198 | 23.6 | 8.4× |
| pp512 | 2231 | 1552 | 1.44× | 398 | 24.4 | 16× |
| pp1024 | 2522 | 1470 | **1.72×** | 600 | 24.1 | 25× |
| tg128 | 117.5 | 93.4 | 1.26× | 52.3 | 15.7 | 3.3× |

¹ The 80B model does not fit into GPU memory, and **loading it with llama.cpp on Metal made this Mac restart**. Mixed CPU and
GPU settings of llama.cpp were not tested for that reason. On the CPU alone HydroXL is 2.2 to 4.3 times as fast for prompts
and 1.7 times for decoding.

The table shows the latest session ([30B](benchmarks/hydroxl_standard_20270101_164346.json),
[80B](benchmarks/hydroxl_standard_20270101_163336.json)). The pp32 result of the 80B model varied by 15 tok/s between runs.

**With real text the 80B model is slower than in the table.** The benchmark repeats the same random tokens, so many experts are
still in memory. A text of 1,024 tokens ran at 357 tok/s right after the program started and 1,000 to 1,088 tokens at 416 to 480
afterwards (single runs of a test program). Reading experts from the disk is the limit: 27 to 34 GB for such a prompt.

### What the hardware allows for the 30B model

- **Decoding:** one token reads 1.85 GB. At 280 GB/s that takes 6.6 ms, which would be 150 tok/s if the GPU did nothing else.
  A copy with the first 8 layers, run without any wait between steps (which gives wrong answers), points to about 147 for the
  whole model. 1.5 times llama.cpp would be 140.
  Earlier versions of this page said 130 at most. That was wrong: it rested on a simple read test that reached only 240 GB/s.
- **Short prompts:** even 32 random tokens need most of the experts, so most of the file is read for one small batch. That
  limits them to roughly 580 tok/s. This is an estimate, not a measurement.
- **Long prompts** are limited by arithmetic. There is still room.

### Before

| Test, tok/s | 30B, M24 | 30B, now | 80B, M24 | 80B, now |
|---|---:|---:|---:|---:|
| pp32 | 514 | 531 | 79 | 82 |
| pp128 | 1187 | 1266 | 94 | 198 |
| pp512 | 2169 | 2231 | 92 | 398 |
| pp1024 | 2372 | 2522 | 98 | 600 |
| tg128 | 101.5 | 117.5 | 52.3 | 52.3 |

- **30B:** one attention pass per layer, the next token queued early (greedy decoding only, about 0.24 ms per token), weights
  unpacked once per pass.
- **80B:** prompts run on the matrix units in passes of up to 1,024 tokens (`028e7bc`). Before, a pass had 32 tokens and every token
  read its own weights. The buffers take the place of 88 experts, which costs about 0.8% of decoding speed.

## Qwen3-Coder-Next 80B Q4_1

`qwen3next`, 512 experts, 10 per token, 46.8 GiB in two files. Larger than the memory: see [EXPERT_CACHE.md](EXPERT_CACHE.md).

| Decode, tok/s | Before M18, CPU | Now, Metal | Now, CPU |
|---|---:|---:|---:|
| One prompt repeated, 256 tokens | 25.3 | **60.6** | – |
| New prompts, 32 tokens | – | 50.4 | – |
| New prompts, 64 tokens | 19.3–19.6 | – | – |
| New prompts, 128 tokens | – | 53.6 / 51.1 ² | 33.0 / 32.2 ² |
| New prompts, 256 tokens | – | 54.0 / 50.4 / 50.0 ² | – |
| New prompts, 512 tokens | – | 52.6 | – |
| First answer after starting the program, 128 tokens | – | 49.5 | – |

² Several sessions. Single answers range from 42 to 62 tok/s, depending on how many experts they need from disk.

- **Time per token on Metal:** about 19 ms, of which 5 to 6 ms are spent waiting for experts.
- **Without the disk** a token takes 12.7 ms, which is 79 tok/s (24 tokens repeated, so that every expert is in memory; measured
  with a test program). About 9.6 ms of that is reading weights, the rest the many small steps that depend on each other. The CPU
  needs 0.14 ms per token to choose experts. The kernels for Q4_1 read 275 GB/s, so there is little left to gain in them.
- **Moving wrongly guessed experts to the end of the cache** was tried and made it slower: 49.7 instead of 50.4 tok/s.
- **Operations:** 95% run on the GPU. The CPU picks experts, reads them and samples. No run fell back to the CPU.
- **Memory:** 14 to 15 GiB, no swap, normal memory pressure.

### Can it reach 90 tok/s on this Mac?

Not with this file. Even with every expert in memory it decodes at 79 tok/s, and a token reads 2.65 GB of weights, so 90 tok/s would
take 239 GB/s, 85% of what the GPU reads at best. In practice waiting for experts from disk adds 5 to 6 ms. More memory, more
bandwidth or a smaller quantization changes that.

## Qwen3-30B-A3B IQ4_XS

`qwen3moe`, 128 experts, 8 per token, fits into memory.

| | Before M18 | M24 | Now |
|---|---:|---:|---:|
| Metal decode, 256 tokens (tok/s) | 100.6 | 100.4 | **117.1** |
| Metal decode, 1024 tokens (tok/s) | 95.2 | 95.0 | **114.3** |
| Metal prompts, 512 tokens (tok/s) | 210 | 2169 | **2231** |
| Metal prompts, 1024 tokens (tok/s) | 200 | 2372 | **2522** |
| CPU decode, 256 tokens, new prompts (tok/s) | – | 63–71 | – |

Prompts are faster because they run on the GPU's matrix units: see [MATRIX_UNITS.md](MATRIX_UNITS.md).

## Small models

Measured to check that the work above holds for dense models too. They fit into memory easily and are not the focus.
HydroXL Metal / llama.cpp Metal, tok/s, three runs each, `bench --standard` and `llama-bench`. For llama.cpp the faster result of
running with and without flash attention counts ([raw results](benchmarks/llama_bench_small_models_20270101.json)).

| Model | pp32 | pp128 | pp512 | pp1024 | tg128 |
|---|---:|---:|---:|---:|---:|
| Qwen3 0.6B Q4_K_M | 4461 / 2913, 1.53× | 10730 / 9444, 1.14× | 16183 / 12712, 1.27× | 15638 / 11007, 1.42× | 445 / 349, 1.28× |
| Qwen3 0.6B Q8_0 | 4590 / 2869, 1.60× | 11852 / 9212, 1.29× | 16502 / 12701, 1.30× | 15913 / 11009, 1.45× | 344 / 284, 1.21× |
| Qwen3 1.7B Q4_K_M | 2446 / 1305, 1.87× | 4957 / 4131, 1.20× | 6118 / 5382, 1.14× | 6620 / 5045, 1.31× | 202 / 188, 1.07× |
| Llama 3.2 1B Q4_K_M | 3527 / 1936, 1.82× | 7134 / 6133, 1.16× | 8972 / 8147, 1.10× | 9583 / 7746, 1.24× | 285 / 269, 1.06× |
| Llama 3.2 3B Q4_K_M | 1557 / 782, 1.99× | 2559 / 2456, 1.04× | 3232 / 2778, 1.16× | 3490 / 2669, 1.31× | 122 / 116, 1.06× |

- **The aim of 1.5 times is met only for prompts of 32 tokens.** Everything else is below it.
- **Greedy answers** of 256 tokens, five runs: 485, 367, 210, 302 and 125 tok/s in the order above. They are faster than `tg128`
  because the next token is queued before the current one is finished, which random tokens do not allow.
- **Limit for decoding:** with every wait left out, these models would reach 1.2 to 1.9 times llama.cpp. The rest is memory.

## Published llama.cpp figures for other models

Supplied by the project owner as a reference for an M5 Pro. They were **not measured here**, the source and the meaning of the
asterisks were not given, and an M5 Pro also exists with 20 GPU cores.

| Model | Quantization | tg128 | pp512 | HydroXL |
|---|---|---:|---:|---|
| Qwen3-30B-A3B | Q2_K | 102.7* | 1,893* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q3_K_M | 97.3* | 1,708* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q4_K_M | 95.2* | 1,845* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q5_K_M | 84.7* | 1,644* | NOT BENCHMARKED |
| Qwen3-30B-A3B | Q6_K | 78.9* | 1,646* | NOT BENCHMARKED |
| Qwen3.6-35B-A3B | Q3_K_M | 67.5* | 1,737* | NOT BENCHMARKED |
| Qwen3.6-35B-A3B | Q5_K_M | 61.5* | 1,533* | NOT BENCHMARKED |
| Qwen3 0.6B | Q4_K_M | 358.3 | 14,509 | 445 / 16,183, see [above](#small-models) |
| Qwen3 0.6B | Q8_0 | 283.0 | 14,942 | 344 / 16,502, see [above](#small-models) |

The list also names Mixtral and DeepSeek MoE, without verified figures.

## History: the CPU path before M18

Commit `f40fd8e` to `b1c4b12`, Qwen3-Coder-Next on the CPU, four new prompts of 64 tokens: 3.40 to 19.3–19.6 tok/s.

1. Q4_1 and Q5_1 weights were expanded to floats before multiplying. They now use integer dot products.
2. Every expert matrix was a separate parallel loop. All active experts now run in two loops per layer.
3. Missing experts were read one 16 KB page at a time (1.7 GB/s). They are now read whole.
