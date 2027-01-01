# Prompts on the GPU's matrix units

From the M5 on, Apple's GPU cores contain units that multiply small matrices. On an M5 Pro with 16 cores they reach up to 26
trillion operations per second in half precision, several times what the same cores do otherwise. Metal 4 (macOS 26) makes them available
to compute kernels.

They help where arithmetic is the limit: a prompt multiplies many tokens with the same weights. Decoding multiplies one token
and waits for memory, so it does not use them.

## What runs there

| Step | With the units |
|---|---|
| Query, key, value and output projections, dense feed-forward layers, router | yes |
| Experts, grouped so that all tokens of one expert are multiplied together | yes |
| Attention | yes, with an exact softmax |
| Embedding, norms, rotary positions, choosing experts, output scores | ordinary kernels |

Weights stay packed in memory and are unpacked straight into the registers that feed the units: IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0
and F32. Other formats, batches below 16 tokens and matrices of unusual shape use the ordinary kernels. Reports name the kernels
that ran (`matrix_units_*`).

A pass takes up to 1,024 tokens, but only as many as it can finish in about half a second, so that the screen stays responsive,
and only if its buffers leave the model room in memory.

## Where it is not available

On an older GPU, an older macOS, or if a kernel fails to compile or a check of the hardware's behaviour fails, the ordinary
kernels are used and the reason is kept. `HYDROXL_MATRIX_UNITS=0` switches the units off.

## Accuracy

The units compute in half precision and add up in full precision. Typical errors are 0.04 to 0.13% of a result, far below the
rounding of 4-bit weights. `test_metal_matrix_units` checks every kernel against double precision, including batches that do not fill a
tile, uneven expert groups, sliding windows and contexts that do not start at zero.

On Qwen3-30B-A3B, with prompts of 17 to 1,400 tokens, the most likely next token was the same as with the ordinary kernels in all
eight cases (KL divergence at most 0.004).

## Measured

Qwen3-30B-A3B IQ4_XS on an M5 Pro, `hydroxl bench --standard`:

| Prompt | Ordinary kernels | Matrix units | llama.cpp (Metal, same units) |
|---|---:|---:|---:|
| 32 tokens | 171 tok/s | 514 tok/s | 360 tok/s |
| 128 tokens | 214 tok/s | 1,187 tok/s | 950 tok/s |
| 512 tokens | 210 tok/s | 2,169 tok/s | 1,552 tok/s |
| 1,024 tokens | 200 tok/s | 2,372 tok/s | 1,470 tok/s |

Qwen3-Next (`GatedDeltaMetal`) does not use them yet.
