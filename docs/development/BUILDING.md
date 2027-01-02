# Building from source

## What you need

| | |
|---|---|
| C++17 compiler | macOS: Xcode command line tools (`xcode-select --install`). Linux: GCC 11 or Clang 14. Windows: Visual Studio 2022 with C++ |
| CMake | 3.20 or newer |
| Git | The first configuration downloads llama.cpp |
| Python 3 | Only for some tests and tools |
| Vulkan SDK | Only for Vulkan. Without it, the build goes on without Vulkan |
| CUDA Toolkit 12 | Only for NVIDIA through llama.cpp |

## macOS

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./hydroxl version
```

Metal is on by default. Turn it off with `-DHETEROACCEL_ENABLE_METAL=OFF`.

## Linux

```bash
sudo apt-get install -y build-essential cmake git
sudo apt-get install -y libvulkan-dev glslang-tools        # only for Vulkan
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./hydroxl version
```

With CUDA (never tried on a real NVIDIA GPU, only compiled):

```bash
cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DHETEROACCEL_ENABLE_VULKAN=OFF \
  -DHETEROACCEL_ENABLE_CUDA=ON -DHETEROACCEL_CUDA_ARCHITECTURES="75;86;89"
cmake --build build-cuda --parallel
```

## Windows

```powershell
cmake -B build -A x64
cmake --build build --config Release --parallel
$env:HYDROXL_ROOT = (Get-Location).Path
.\build\Release\hydroxl-cli.exe version
```

`./hydroxl` is a shell script for macOS and Linux. On Windows start `hydroxl-cli.exe` itself. `HYDROXL_ROOT` tells it where the settings are.

## Options

| Option | Default | Meaning |
|---|---|---|
| `HETEROACCEL_ENABLE_METAL` | on for macOS | Apple GPU, in HydroXL and llama.cpp |
| `HETEROACCEL_ENABLE_VULKAN` | on | Vulkan, if the SDK is found |
| `HETEROACCEL_ENABLE_CUDA` | off | NVIDIA GPU through llama.cpp |
| `HETEROACCEL_CUDA_ARCHITECTURES` | empty | For which NVIDIA generations to compile |
| `HETEROACCEL_ENABLE_BLAS` | on | On Linux and Windows, use a BLAS library of the system if there is one |
| `HYDROXL_PACKAGED` | off | Builds the program as in a release: data in the user's folder, updates from releases |

Only the command line, without tests: `cmake --build build --target hydroxl-cli --parallel`.

## What is built

| Target | |
|---|---|
| `hydroxl-cli` | the command `hydroxl` |
| `adaptive-gpu` | the older program, [guide](../guides/ADAPTIVE_GPU.md) |
| `heteroaccel` | the library for your own programs, [guide](../guides/SDK.md) |
| `heteroaccel-bench` | compares engines in separate processes, [guide](../guides/BENCHMARKING.md#comparing-engines-in-one-run) |
| `c_example`, `cpp_example` | small examples |

`cmake --install build --prefix DIR` installs the library, its headers and the files for CMake and pkg-config.

## Problems

| Message | What to do |
|---|---|
| `Neither glslangValidator nor glslc was found` | Only matters for Vulkan. Install the Vulkan SDK or `glslang-tools` |
| The configuration waits for the network | After the first time add `-DFETCHCONTENT_UPDATES_DISCONNECTED=ON` |
| `HydroXL CLI binary not found` | The build is missing or in another folder than `build` |
