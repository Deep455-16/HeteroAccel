# Testing

```bash
cmake --build build --parallel
ctest --test-dir build --output-on-failure -j 4          # on Windows add: -C Release
```

With Metal there are more tests than without, because some need an Apple GPU. `ctest --test-dir build -N` lists them all.

| Folder in `tests/` | What is tested |
|---|---|
| `hydroxl/`, `metal/`, `vulkan/` | The engine: formats, kernels, model types, expert cache |
| `cli/`, `update/`, `install/` | The command `hydroxl`, updates, the installers |
| `orchestration/`, `compat/`, `hardware/`, `engine/` | Choosing an engine, checking models, finding hardware |
| `generation/` | Conversations, end of an answer, repetition, calculator |
| `sdk/`, `external_consumer/`, `plugin/` | The public interface and plugins |
| `memory/`, `scheduling/`, `cuda/`, `llm/`, `benchmark/` | The older parts |
| `docs/` | Links in the documents; tables and images against the benchmark records |

One area: `ctest --test-dir build -R hydroxl`.

## With a real model

Most tests make tiny artificial models, so nothing has to be downloaded. Some compare with llama.cpp if a real one is given:

```bash
HETEROACCEL_MODEL_PATH=/path/model.gguf ctest --test-dir build -R p29 --output-on-failure
```

## Finding memory errors

```bash
cmake -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DHETEROACCEL_ENABLE_METAL=OFF \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan --parallel && ctest --test-dir build-asan --output-on-failure -j 2
```

`test_p24_python_bindings` always stops in this build, because Python itself is not built with the memory checker. It has to pass in a normal build.

## What GitHub runs

| Workflow | What |
|---|---|
| `ci.yml` | All tests for the CPU on Ubuntu 24.04, Ubuntu 22.04 with an ARM processor, and Windows; with Vulkan on Ubuntu and Windows (without a real GPU); compiling with CUDA. The jobs for macOS run only if the repository variable `ENABLE_MACOS_RUNNER` is `true` |
| `cmake-single-platform.yml` | A second build on Ubuntu |
| `installers.yml` | The installers on macOS, Linux and Windows against a release on the same computer |
| `release.yml` | Builds and tests the packages, macOS included |

## Good to know

- `test_p38_metal_audit_perf_and_sdk` and `test_arch_parity` can fail if memory is short. Close large programs and run them again.
- `uint64_t` is another type on Linux than on macOS and Windows. Some errors only show there.
- A new kernel has to give the same results as the plain one: `test_quant_tiles`, `test_p27_quant_decoders`, `test_arch_parity`.
