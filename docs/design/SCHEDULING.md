# Choosing where a model runs

`--backend auto` (chat, bench, `/backend auto`) chooses among HydroXL's own backends and prints why. It never
switches to another engine. A backend that is named explicitly is used or refused, never replaced.

## How the choice is made

1. Backends that cannot run the architecture, the weight format or the model's size are left out, each with a reason.
   - A backend normally needs memory for the whole file.
   - Backends that keep experts partly on disk need everything else plus a small cache: `hydroxl_cpu` for all
     mixture-of-experts models, `hydroxl_metal` for Qwen3-Next. This applies once the file exceeds 70% of the memory.
2. If this model's speed was measured on this machine, that decides. `bench` and chat answers of 32 tokens or more are
   remembered per model in `.hydroxl/measured_speeds.txt`. Delete the file to forget them.
3. Backends not measured yet are estimated on the same scale, so one that should be faster still gets a try.
4. Without measurements, the backend's class and the device's memory bandwidth decide.

The SDK and `adaptive-gpu` use the same rules with their own profile (`~/.config/heteroaccel/perf_profile.json`).

## Inside the Metal backend for Qwen3-Next

| Work | Where |
|---|---|
| Recurrence, attention, routers, experts, output | GPU |
| Choosing experts from the router's scores, reading missing ones | CPU |
| Embedding look-up, sampling | CPU |

- Nothing is copied between CPU and GPU for experts: both use the same memory.
- The GPU waits for the CPU through shared memory. If that fails, the answer is not lost: the tokens so far are run
  again with one command buffer per layer, the session stays in that mode, and reports list it as a fallback.
- The expert cache shrinks under memory pressure and grows back later. See [EXPERT_CACHE.md](EXPERT_CACHE.md).

## Why a layer is not split between CPU and GPU

Measured on an M5 Pro (24 GB), reading memory:

| Readers | CPU | GPU | Together |
|---|---|---|---|
| GPU alone | – | 240 GB/s | 240 GB/s |
| CPU alone | 250 GB/s | – | 250 GB/s |
| Both | 105 GB/s | 183 GB/s | 288 GB/s |

The matrix products written later read up to 286 GB/s on the GPU alone, which leaves even less to gain from sharing.

In this test, both together read at most 20% faster than either alone. Only the experts' share of a token could be split, which
would save an estimated 0.8 ms of 12 ms, minus 48 more hand-overs. That is an estimate; the split was not built.
