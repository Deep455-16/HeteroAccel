# Architecture registry

`src/hydroxl/ArchRegistry.cpp` is the only place that says which architectures HydroXL executes. The loader, preflight
validator, orchestrator, collaboration planner and compatibility matrix all read it.

## What "supported" means

| Stage | Where it is recorded |
|---|---|
| Discovered on Hugging Face | `data/architectures/hf_inventory.json` |
| Recognized (name known, **not** executable) | `ArchCatalog.inc`, listed in [ARCHITECTURE_INVENTORY.md](../ARCHITECTURE_INVENTORY.md) |
| Metadata, tensors and CPU graph implemented | a descriptor in `ArchRegistry.cpp` |
| Metal / Vulkan graph implemented | `archHasGpuGraph()`, refined per file by `gpuGraphGap()` |
| Numerically validated, benchmarked | evidence in `CapabilityRegistry.cpp`, shown in [COMPATIBILITY_MATRIX.md](../COMPATIBILITY_MATRIX.md) |

`test_arch_parity` fails if a descriptor exists without a llama.cpp comparison.

## Adding an architecture

1. Read the reference graph. If it is the standard transformer with known variations, add a descriptor that sets the
   matching traits. If it needs a new operation, implement that first; a different layer structure gets its own graph
   file, as `GatedDeltaGraph.cpp` does.
2. Add a case to `tests/hydroxl/test_arch_parity.cpp`. It must match llama.cpp in F32 and F16 to 0.1% of the logit range.
3. If the GPU graphs lack something the architecture needs, extend `archHasGpuGraph()` and `gpuGraphGap()` so they refuse it.
4. Regenerate: `adaptive-gpu model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md` and
   `python3 scripts/arch_discovery.py generate`.

Files are refused, before weights are loaded, when they contain a block tensor the graph does not use, an unimplemented
RoPE scaling type (`yarn`, `longrope`), or an incomplete or mismatched set of shards.

## Discovery

`scripts/arch_discovery.py` needs only the Python standard library. `fetch` reads public Hub metadata; it never downloads
weights or runs model code, and drops any identifier that is not plain `[A-Za-z0-9._-]`. `report`, `generate` and
`check` work offline from the cached JSON.

To compare a real model with llama.cpp position by position, run `test_arch_parity <model.gguf>`.
