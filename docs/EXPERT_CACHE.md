# Expert cache: mixture-of-experts models larger than memory

A mixture-of-experts layer uses only a few of its experts for each token. Qwen3-Coder-Next has
512 experts in each of 48 layers and uses 10. When all experts do not fit in memory, HydroXL keeps the recently used ones
in a bounded cache and reads the others from the model file when they are selected.

The cache changes where weights come from, never what is computed. `test_arch_parity` runs every
mixture-of-experts fixture with a cache far smaller than the model and requires identical logits, bit for bit.

It is used when the experts do not fit in the memory the machine can spare: by the CPU backend for every
mixture-of-experts model, and by the Metal backend for Qwen3-Next, where the GPU reads the cache directly. Models that fit
are not affected.

## Memory

- **Limit:** available memory as the system reports it, minus the weights every token needs, the
  context and a reserve of 1/8 of RAM, and never more than half of RAM. If that leaves almost nothing, a small cache
  (at most 1/16 of RAM and a third of what is available) is used.
- **Growth:** in chunks, only as experts are needed, and not while the system reports memory pressure.
- **Under pressure:** the cache gives back 1/8 (warning) or 1/2 (critical) of its memory and does not
  grow again for 512 tokens. It never shrinks below one layer's experts.
- **Pinned:** the CPU's cache is pinned in memory where the system permits it, as the GPU's always is. Otherwise macOS
  may compress it in favour of its file cache without reporting pressure: a cache of 14.5 GiB on a 24 GiB Mac ran at
  13 to 16 tokens per second, one of 11 to 13 GiB at 26 to 28. If pinning is refused and more than 16 MB per token are
  decompressed, the cache gives back 1/8 and does not grow again for 4096 tokens.
- Reads bypass the system's file cache where possible, so an expert is not held in memory twice.

`HYDROXL_EXPERT_CACHE_MB` sets a different limit.

## Which experts stay

The least recently used expert is replaced first. On recorded routing of five different prompts
(250 tokens each) this missed fewer experts than every frequency-based variant tried.

## Reading ahead

While a layer runs, the next layer's router is applied to the current hidden state, which is close to what
the next layer will see. The best 12 candidates are read in the background.

- Reads for experts needed now always go first; two reader threads are kept for them.
- Guesses whose reading has not begun when their layer runs, and which it does not need, are cancelled.
- Reading ahead stops for a while if layers wait nearly as often as they would without it (it has to save at
  least a tenth of the waits). The share of right guesses is reported but decides nothing: wrong guesses are
  harmless while the disk has time to spare.
- It also stops when it is not needed. A list of expert ids tracks what a cache of the same size would hold
  without reading ahead. If fewer than 2% of selections would miss, wrong guesses would mostly displace useful
  experts, so none are fetched.

## Seeing what it does

`hydroxl bench` prints the profile of the decode phase and writes it to the JSON report under `"experts"`.

| Line | Meaning |
|---|---|
| Memory | Cache size, its limit, and how many experts are resident |
| Cache | Selected experts that were in memory, still loading, or read on demand |
| Disk | Megabytes read per token, throughput while reading, time from request to ready |
| Time | Inference waiting for experts, and multiplying with them |
| Prefetch | Share of selected experts predicted, experts fetched ahead per token, share of those used |
| Use | Distinct experts used, and the share of selections that went to the busiest 10% |
| Reuse | Tokens since the same expert was last used (`4:` means 4 to 7) |
| Pressure | Shown only if memory was given back or growth was refused |

Use `hydroxl bench --new-prompts` to measure such models. Repeating one prompt flatters them, because
everything the prompt needs is already in memory after the first run.
