# Architecture

How HeteroAccel is built today, and where to start reading. Details of single parts are in [docs/design/](docs/README.md#design).

- **HeteroAccel** is the platform: it finds out what the computer can do, checks the model file, and chooses an engine.
- **HydroXL** is its own inference engine in `src/hydroxl/`. *Inference* means computing an answer with a finished model.
- **llama.cpp** is the second engine. CMake downloads a fixed version (`b9999`) and builds it in.

## Overview

```mermaid
flowchart TB
    subgraph Programs
        CLI["hydroxl<br>apps/hydroxl-cli"]
        OLD["adaptive-gpu<br>src/cli"]
        SDK["C, C++, Python<br>include, src/sdk, python"]
    end
    subgraph Platform
        HW["Hardware<br>src/hardware"]
        CK["Model check<br>src/compat"]
        ORC["Choice of engine<br>src/orchestration"]
        GEN["Conversation and text<br>src/generation"]
    end
    subgraph Engines
        HX["HydroXL<br>CPU · Metal · Vulkan"]
        LL["llama.cpp<br>CPU · Metal · Vulkan · CUDA"]
        CO["Colibri<br>checks code, no language model"]
    end
    Programs --> ORC
    CLI --> GEN
    HW --> ORC
    CK --> ORC
    ORC --> HX & LL & CO
```

All engines implement one interface, `IInferenceEngine` (`src/orchestration/IInferenceEngine.h`): `initialize`, `run`, `run_stream`, `shutdown`.

## The folders

| Folder | Content |
|---|---|
| `apps/hydroxl-cli/` | The command `hydroxl`: model list, chat, benchmark, settings, search for models, updates |
| `include/heteroaccel/` | The public interface: `heteroaccel.h` for C, `HeteroAccel.hpp` for C++ |
| `python/` | The same for Python, through `ctypes` |
| `shaders/` | Vulkan programs for the GPU, compiled while building |
| `data/architectures/` | The list of known model types |
| `scripts/` | Installers, release tool, benchmark tools, images for the README |
| `tests/` | One folder per area; [how to run them](docs/development/TESTING.md) |

### In `src/`

| Folder | What it does |
|---|---|
| `hydroxl/` | The engine HydroXL, see [below](#inside-hydroxl) |
| `orchestration/` | Registers the backends that exist here, chooses one, starts it; adapters for HydroXL and llama.cpp; memory estimates |
| `hardware/` | Finds processor features, memory, and GPUs (Metal, Vulkan, CUDA); measures memory pressure and bandwidth |
| `compat/` | What each engine can do with a model type and format; checks a file before anything is loaded |
| `generation/` | Chat formats of the model families, conversation history, end of an answer, repetition, the exact calculator |
| `sdk/` | Implements the public C interface |
| `llm/`, `inference/` | The connection to llama.cpp |
| `collaboration/` | Several engines working on one question ([design](docs/design/COLLABORATION.md)) |
| `colibri/` | Counts loops and checks brackets in code, without a language model |
| `gpu/`, `cuda/`, `platform/` | Access to Vulkan and Metal devices, the NVIDIA driver, and shared libraries |
| `mem/`, `backend/`, `model/` | Memory pools, buffers, and loading parts of a model |
| `scheduler/`, `profiler/`, `planner/`, `execution/`, `engine/`, `analysis/`, `primitives/` | The older scheduler and planner, used by `adaptive-gpu` |
| `plugin/` | Loads engines from shared libraries |
| `benchmark/` | `heteroaccel-bench`, which compares engines in separate processes |
| `core/`, `json/`, `cli/` | Shared types, JSON output, the program `adaptive-gpu` |

## From the model file to the answer

This is what happens when you type `hydroxl chat`:

1. **Settings.** `config.cpp` reads `.hydroxl/config.toml`. `home.cpp` decides in which folder that is.
2. **Model.** `model_library.cpp` lists the GGUF files it finds, reading only their headers. `selector.cpp` lets you choose.
3. **Check.** `ModelValidator` compares model type, format and size with what the backend can do. A file that cannot run is refused here, before memory is used.
4. **Loading.** `GGUFLoader` reads the description of every tensor. *Tensors* are the tables of numbers a model consists of. The large ones are not copied: the file is
   mapped into memory, and the processor or GPU reads it in place.
5. **Text to tokens.** `ModelChatAdapter` puts the conversation into the format the model was trained with. `HydroXLTokenizer` cuts it into tokens.
6. **Reading the prompt.** Many tokens go through the model at once, up to 512 on the CPU. This is the `pp` in benchmarks.
7. **Writing the answer.** One token after the other (`tg` in benchmarks). Every step gives a score for each possible next token, and `HydroXLSampler` picks one.
   The *KV cache* keeps what was computed for earlier tokens, so that it is not computed again.
8. **Showing it.** Tokens become text again and appear at once. `Completion` and `LoopGuard` decide when the answer has ended
   ([design](docs/design/RESPONSE_COMPLETION.md)).

## Inside HydroXL

| Task | Files in `src/hydroxl/` |
|---|---|
| Which model types exist, and what they need | `ArchRegistry.cpp`, `ArchCatalog.inc` |
| Reading the file, weights, tokenizer | `GGUFLoader.cpp`, `HydroXLModel.cpp`, `HydroXLTokenizer.cpp` |
| The way through the model's layers | `HydroXLForwardPass.cpp`; for Qwen3-Next `GatedDeltaGraph.cpp` |
| CPU: multiplication in 15 formats, threads | `HydroXLDequant.cpp`, `QuantTiles.cpp`, `HydroXLOps.cpp`, `KernelSelector.cpp` |
| Apple GPU | `MetalTensorOps.mm`, `MetalMatrixUnits.mm`, `GatedDeltaMetal.mm` |
| Vulkan GPU | `VulkanTensorOps.cpp` with `shaders/` |
| Mixture-of-experts models | `HydroXLMoE.cpp`, `ExpertCache.cpp` |
| Guessing several tokens at once | `SpeculativeDecoder.cpp` |

- **The CPU code asks the processor at run time** which instructions it has. The fastest code for prompts needs the I8MM instructions of ARM processors. Intel and AMD
  processors use older AVX2 code, and every processor has a plain version to fall back on.
- **Metal** uses the matrix units of M5 GPUs for prompts ([design](docs/design/MATRIX_UNITS.md)).
- **Vulkan** covers four formats (`F32`, `F16`, `Q5_1`, `Q8_0`) and computes part of every step on the CPU.
- Without Metal or Vulkan, small `*Stub.cpp` files take the place of the GPU code. The rest of the program does not change.

## How an engine is chosen

**In `hydroxl`** you choose: `--backend`, or `default_backend` in the settings.

- A backend you name is used or refused. It is never replaced.
- If the backend in the settings does not exist on this computer, HydroXL says so and uses the CPU. A benchmark records which backend really ran.
- `--backend auto` chooses among HydroXL's own backends, from speeds measured on this computer ([design](docs/design/SCHEDULING.md)).

**In the C, C++ and Python interface and in `adaptive-gpu`**, `EngineOrchestrator::select_backend` decides:

1. Leave out backends that are missing here, do not know the model type or format, or do not have enough memory.
2. Score the others by expected speed, free memory and start-up time. Measured speeds count more than estimates.
3. If none is left, or the chosen one does not start, use the CPU, if the caller allows it. The result says that this happened and why.

| Backend | Engine | Exists when |
|---|---|---|
| `hydroxl_cpu` | HydroXL | always |
| `hydroxl_metal` | HydroXL | built with Metal, on a Mac with a suitable GPU |
| `hydroxl_vulkan` | HydroXL | built with Vulkan, and a device is present. Software devices are marked as such |
| `metal` | llama.cpp | built with Metal |
| `cuda` | llama.cpp | built with CUDA, and an NVIDIA GPU is present |
| `llamacpp_cpu`, `llamacpp_vulkan` | llama.cpp | in `adaptive-gpu` |
| `colibri_cpu` | Colibri | in `adaptive-gpu` |

What each can run: [compatibility matrix](docs/COMPATIBILITY_MATRIX.md), generated from the code.

## Memory and the expert cache

- **Before loading**, the needed memory is estimated: weights, KV cache and working space.
- **While running**, `MemoryTelemetry` asks the system how tight memory is. On macOS the system's own pressure level counts.
- **On a Mac** the CPU and GPU share one memory, so weights are there only once.

*Mixture-of-experts* models have many parts, the experts, and each token needs only a few of them. That makes it possible to run a model that is larger than the memory:

```mermaid
flowchart LR
    T["Token"] --> R["Router: which<br>experts are needed?"]
    R --> Q{"In the cache?"}
    Q -- yes --> C["Compute"]
    Q -- no --> D["Read from the file"] --> C
    R -. "likely next ones" .-> P["Read ahead"] -.-> Q
```

The cache has a fixed upper limit, shrinks when memory gets tight, and gives the same results as a model that is fully in memory. It works on the CPU for all
mixture-of-experts models and on Metal for Qwen3-Next ([design](docs/design/EXPERT_CACHE.md)).

## Where to start reading

| You want to | Start with |
|---|---|
| Follow a chat from start to end | `apps/hydroxl-cli/src/main.cpp`, then `chat.cpp` |
| Understand the computation | `HydroXLForwardPass.cpp`, function `forward` |
| Add a model type | [Adding an architecture](docs/development/ARCHITECTURE_REGISTRY.md), `ArchRegistry.cpp` |
| Make the CPU faster | `HydroXLDequant.cpp`, `QuantTiles.cpp`, test `tests/hydroxl/test_quant_tiles.cpp` |
| Add a backend | `IInferenceEngine.h`, `OrchestratorInit.cpp` |
| Use it in your program | [SDK guide](docs/guides/SDK.md), `examples/` |

How it became what it is: [history](docs/history/README.md).
