# Troubleshooting

Start with `hydroxl diagnostics`. It shows the processor, graphics, memory, backends and settings that were found.

## Installing and starting

| Problem | What to do |
|---|---|
| `hydroxl: command not found` right after installing | Open a new terminal. If that does not help, add `~/.local/bin` to your `PATH` |
| The installer says that no release has been published | Until the next release, [build from source](../development/BUILDING.md) |
| The installer says that your computer is not supported | It names what is missing. Building from source may still work |
| `HydroXL CLI binary not found` | You are in a source checkout that is not built: `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target hydroxl-cli --parallel` |

## Models

| Problem | What to do |
|---|---|
| My model is not in the list | `hydroxl models scan FOLDER`. Only `.gguf` files are found |
| The list shows a model but it cannot be chosen | The reason is next to it: an unknown type, a missing part, or too little memory |
| `ARCH_UNSUPPORTED` | HydroXL does not know this model type. See the [list](../COMPATIBILITY_MATRIX.md) |
| Strange or repeated text | Try another file or format of the model. If it stays, please [report it](https://github.com/Deep455-16/HeteroAccel/issues/new/choose) |

## Backends and speed

| Problem | What to do |
|---|---|
| A message says that the CPU is used instead | The backend in the settings does not exist here. Change `default_backend` in the [settings](../reference/CONFIGURATION.md) |
| `Backend 'metal' is unavailable` | Metal needs a Mac with a suitable GPU, and a build with Metal |
| It is much slower than in the README | Those results are from an Apple M5 Pro. Intel and AMD processors use older code |
| The first answer is slow | The model is still being read from the disk. Later answers are faster |
| A large model is slow, or the Mac says that memory is tight | Close large programs, or use a smaller model. `hydroxl memory` shows the state |
| `kIOGPUCommandBufferCallbackErrorOutOfMemory` | The GPU ran out of memory. Close other programs or shorten the context with `--n-ctx 2048` |
| The Mac restarts with a large model | Do not use `--backend llama.cpp` with models that are larger than the GPU's memory |

## Updating

| Problem | What to do |
|---|---|
| `update` stops because of changed files | In a source checkout, commit your changes first. `update` never throws them away |
| The new version does not work | `hydroxl update --rollback` |
| The line about a new version is in the way | [Turn it off](../reference/CONFIGURATION.md#updates) |

## Still stuck?

[Open an issue](https://github.com/Deep455-16/HeteroAccel/issues/new/choose) with the command, the message, and the output of `hydroxl version`.
