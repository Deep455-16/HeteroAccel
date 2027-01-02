# Documentation

New here? Start with the [README](../README.md).

## Guides

| Page | |
|---|---|
| [Installing and removing](guides/INSTALL.md) | One-line install, what it does, updates |
| [Models](guides/MODELS.md) | Use the models you have, get a first one, choose one that fits |
| [Measuring speed](guides/BENCHMARKING.md) | Measure, compare fairly, send results |
| [Your own program](guides/SDK.md) | C, C++ and Python |
| [`adaptive-gpu`](guides/ADAPTIVE_GPU.md) | The older program, for looking inside |
| [Troubleshooting](guides/TROUBLESHOOTING.md) | Common problems and their answers |

## Reference

| Page | |
|---|---|
| [Command line](reference/CLI.md) | Every command and option |
| [Configuration](reference/CONFIGURATION.md) | Every setting and environment variable |
| [Compatibility matrix](COMPATIBILITY_MATRIX.md) | What each engine can run, generated from the code |
| [Models and formats in detail](reference/SUPPORTED_MODELS_AND_QUANTS.md) | How model types and formats differ |
| [Known model types](ARCHITECTURE_INVENTORY.md) | Also those that do not run yet, generated |

## Benchmarks

| Page | |
|---|---|
| [Results](benchmarks/README.md) | Every tested model, with its records |
| [What limits the speed](benchmarks/MODEL_PERFORMANCE.md) | Targets, and why the numbers are what they are |
| [Previous results](benchmarks/previous_bench.md) | How the speed developed |

## Design

| Page | |
|---|---|
| [Architecture](../ARCHITECTURE.md) | The whole in one page |
| [Expert cache](design/EXPERT_CACHE.md) | Models larger than memory |
| [Matrix units](design/MATRIX_UNITS.md) | Fast prompts on M5 GPUs |
| [Choosing where a model runs](design/SCHEDULING.md) | `--backend auto` |
| [Guessing tokens](design/SPECULATION.md) | `--speculate` |
| [End of an answer](design/RESPONSE_COMPLETION.md) | No length limit, loops, long conversations |
| [Several engines together](design/COLLABORATION.md) | Used by `adaptive-gpu collaborate` |

## Development

| Page | |
|---|---|
| [Contributing](../.github/CONTRIBUTING.md) | Start here |
| [Building](development/BUILDING.md) | All systems and options |
| [Testing](development/TESTING.md) | What is tested, and how to run it |
| [Adding an architecture](development/ARCHITECTURE_REGISTRY.md) | New model types |
| [Installing, updating and releasing](development/RELEASING.md) | For maintainers |
| [Handover to Intel](development/INTEL_HANDOVER.md) | State of January 2027, and where to go on |

[History](history/README.md): reports of finished phases, not updated.
