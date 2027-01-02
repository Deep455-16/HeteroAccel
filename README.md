<div align="center">

<img src="docs/assets/logo.svg" alt="HeteroAccel: your language models, on the hardware you have" width="620">

**Chat with open language models on your own computer, on its GPU or CPU, without a cloud service.**

[![Tests](https://github.com/Deep455-16/HeteroAccel/actions/workflows/ci.yml/badge.svg)](https://github.com/Deep455-16/HeteroAccel/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-2ea44f)](LICENSE)
![Systems: macOS, Linux, Windows](https://img.shields.io/badge/systems-macOS%20%7C%20Linux%20%7C%20Windows-1f6fd1)
![C++17](https://img.shields.io/badge/C%2B%2B-17-1f6fd1)

[Install](#install) · [Use it](#use-it) · [Benchmarks](#benchmarks) · [Hardware and models](#hardware-and-models) · [Questions](#questions) · [Documentation](docs/README.md)

</div>

## 💡 What it is

- **HeteroAccel** is the platform. It looks at your processor, graphics chip and memory, reads the model file, and chooses an engine that can run it.
- **HydroXL** is its own engine, written in C++ without other libraries for the model itself. The command `hydroxl` starts it.
- **llama.cpp** is the second engine, for hardware and formats that HydroXL does not cover.

Models are files that end in `.gguf`. You bring your own; HydroXL finds those that LM Studio or Hugging Face tools have already downloaded.

## ✨ Highlights

<!-- highlights:begin (written by scripts/make_readme_charts.py, do not edit) -->
- 📚 **Models larger than your memory.** An 80B model of 46.8 GiB writes [52.0 tokens per second](docs/benchmarks/hydroxl_standard_20270102_121153.json) on a Mac
  with 24 GB. HydroXL keeps the parts in use in memory and reads the others from the disk ahead of time.
- ⚡ **Long prompts are read fast.** The 30B model reads 1,024 tokens at [2,506 tokens per second](docs/benchmarks/hydroxl_standard_20270102_115702.json) on the GPU, 1.71× the
  speed of llama.cpp on the same GPU. On the CPU it is [382](docs/benchmarks/hydroxl_standard_20270102_115526.json), 2.68× llama.cpp on the same CPU.
<!-- highlights:end -->
- 🔎 **It uses the models you have.** The first chat offers to look in the folders of LM Studio and Hugging Face. Nothing is copied or moved.
- 📏 **Results you can check.** Every speed here links to its record. Where llama.cpp is faster, [that is shown too](#small-models-on-the-cpu).

<a id="install"></a>

## 🚀 Install

**Today: build from source.** You need Git, [CMake](https://cmake.org/download/) 3.20 or newer, and a C++17 compiler (Xcode command line tools, GCC 11, or Visual Studio 2022).

macOS and Linux:

```bash
git clone https://github.com/Deep455-16/HeteroAccel.git
cd HeteroAccel
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target hydroxl-cli --parallel
./hydroxl chat
```

<details>
<summary>Windows (PowerShell)</summary>

```powershell
git clone https://github.com/Deep455-16/HeteroAccel.git
cd HeteroAccel
cmake -B build -A x64
cmake --build build --config Release --target hydroxl-cli --parallel
$env:HYDROXL_ROOT = (Get-Location).Path
.\build\Release\hydroxl-cli.exe chat
```

</details>

Vulkan, CUDA and other options: [building from source](docs/development/BUILDING.md).

### With one command

> [!NOTE]
> **Available with the next release.** There is no release to download yet, so these commands stop with a message today.

macOS and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.sh | sh
```

Windows, in PowerShell (🟡 **not tested on a real PC yet**):

```powershell
irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1 | iex
```

The Windows package uses the **CPU only**, and the fastest CPU code needs an ARM processor. Expect less speed there than in the images below.

**What happens then:** the installer checks your computer, downloads the newest release, compares its checksum, and installs it for you alone, without
administrator rights. Then type `hydroxl chat`. It asks whether it may look for models on your computer, and you choose one from the list. If you have
none, it shows how to download a small one. [More about installing](docs/guides/INSTALL.md)

<a id="use-it"></a>

## 💬 Use it

| Command | What it does |
|---|---|
| `hydroxl chat` | Choose a model on your computer and chat |
| `hydroxl bench` | Choose a model and measure its speed |
| `hydroxl models scan` | List the models found, and look for more |
| `hydroxl update` | Install the newest version. `--check` only looks, `--rollback` goes back |

After installing, it is `hydroxl` in any folder, on Windows too. In a source checkout on macOS and Linux it is `./hydroxl`.

```bash
hydroxl chat qwen3-30b                  # part of the name is enough
hydroxl chat ~/Downloads/model.gguf     # or the file itself
hydroxl bench --standard                # reading and writing speed, comparable with llama-bench
```

**News of updates:** at most once a day, the chat looks for a newer release and shows one line if there is one. It sends nothing about you. Turn it off
with the environment variable `HYDROXL_NO_UPDATE_CHECK=1`, or with `check = false` under `[updates]` in the settings file.

All commands: [command line](docs/reference/CLI.md) · All settings: [configuration](docs/reference/CONFIGURATION.md) · For programs: [C, C++ and Python](docs/guides/SDK.md)

<a id="benchmarks"></a>

## 📊 Benchmarks

Speeds are in **tokens per second**. A token is a piece of a word. *Reading* is the time before an answer starts, *writing* is the answer itself.
A GPU is only compared with a GPU, and a CPU with a CPU, on the same computer with the same file. Differences below 5% are a tie.

**These results are from one Mac.** Your computer will give other numbers.

<!-- bench-decode-gpu:begin (written by scripts/make_readme_charts.py, do not edit) -->
<img src="docs/assets/bench-decode-gpu.svg" alt="Writing speed on the GPU in tokens per second. Qwen3-Coder-Next 80B Q4_1: HydroXL 52.0, llama.cpp not measured; Qwen3 30B-A3B IQ4_XS: HydroXL 117, llama.cpp 93.4, 1.25×; Llama 3.2 3B Instruct Q4_K_M: HydroXL 122, llama.cpp 116, 1.06×; Qwen3 1.7B Q4_K_M: HydroXL 202, llama.cpp 188, 1.07×; Llama 3.2 1B Instruct Q4_K_M: HydroXL 285, llama.cpp 269, 1.06×; Qwen3 0.6B Q8_0: HydroXL 344, llama.cpp 284, 1.21×; Qwen3 0.6B Q4_K_M: HydroXL 445, llama.cpp 349, 1.28×." width="720">

<details>
<summary>The same as a table</summary>

| Model | HydroXL | [llama.cpp](docs/benchmarks/llama_cpp_reference.json) | Speed-up |
|---|---:|---:|---:|
| Qwen3-Coder-Next 80B Q4_1 | [52.0](docs/benchmarks/hydroxl_standard_20270102_121153.json) | not measured | – |
| Qwen3 30B-A3B IQ4_XS | [117](docs/benchmarks/hydroxl_standard_20270102_115702.json) | 93.4 | 1.25× |
| Llama 3.2 3B Instruct Q4_K_M | [122](docs/benchmarks/hydroxl_standard_20270101_160513.json) | 116 | 1.06× |
| Qwen3 1.7B Q4_K_M | [202](docs/benchmarks/hydroxl_standard_20270101_160506.json) | 188 | 1.07× |
| Llama 3.2 1B Instruct Q4_K_M | [285](docs/benchmarks/hydroxl_standard_20270101_160510.json) | 269 | 1.06× |
| Qwen3 0.6B Q8_0 | [344](docs/benchmarks/hydroxl_standard_20270101_160503.json) | 284 | 1.21× |
| Qwen3 0.6B Q4_K_M | [445](docs/benchmarks/hydroxl_standard_20270101_160502.json) | 349 | 1.28× |

</details>
<!-- bench-decode-gpu:end -->

<!-- bench-prompt-gpu:begin (written by scripts/make_readme_charts.py, do not edit) -->
<img src="docs/assets/bench-prompt-gpu.svg" alt="Reading speed of Qwen3 30B-A3B on the GPU in tokens per second. 32 tokens: HydroXL 525, llama.cpp 360, 1.46×; 128 tokens: HydroXL 1,278, llama.cpp 950, 1.34×; 512 tokens: HydroXL 2,211, llama.cpp 1,552, 1.43×; 1,024 tokens: HydroXL 2,506, llama.cpp 1,470, 1.71×." width="720">

<details>
<summary>The same as a table</summary>

| Test | [HydroXL](docs/benchmarks/hydroxl_standard_20270102_115702.json) | [llama.cpp](docs/benchmarks/llama_cpp_reference.json) | Speed-up |
|---|---:|---:|---:|
| Reading 32 tokens | 525 | 360 | 1.46× |
| Reading 128 tokens | 1,278 | 950 | 1.34× |
| Reading 512 tokens | 2,211 | 1,552 | 1.43× |
| Reading 1,024 tokens | 2,506 | 1,470 | 1.71× |

</details>
<!-- bench-prompt-gpu:end -->

<!-- bench-30b-cpu:begin (written by scripts/make_readme_charts.py, do not edit) -->
<img src="docs/assets/bench-30b-cpu.svg" alt="Qwen3 30B-A3B on the CPU in tokens per second. reading 32 tokens: HydroXL 248, llama.cpp 99.8, 2.49×; reading 128 tokens: HydroXL 374, llama.cpp 131, 2.86×; reading 512 tokens: HydroXL 403, llama.cpp 162, 2.48×; reading 1,024 tokens: HydroXL 382, llama.cpp 142, 2.68×; writing 128 tokens: HydroXL 77.2, llama.cpp 70.8, 1.09×." width="720">

<details>
<summary>The same as a table</summary>

| Test | [HydroXL](docs/benchmarks/hydroxl_standard_20270102_115526.json) | [llama.cpp](docs/benchmarks/llama_cpp_reference.json) | Speed-up |
|---|---:|---:|---:|
| Reading 32 tokens | 248 | 99.8 | 2.49× |
| Reading 128 tokens | 374 | 131 | 2.86× |
| Reading 512 tokens | 403 | 162 | 2.48× |
| Reading 1,024 tokens | 382 | 142 | 2.68× |
| Writing 128 tokens | 77.2 | 70.8 | 1.09× |

</details>
<!-- bench-30b-cpu:end -->

<!-- bench-80b:begin (written by scripts/make_readme_charts.py, do not edit) -->
<img src="docs/assets/bench-80b.svg" alt="Qwen3-Coder-Next 80B, tokens per second. reading 32 tokens: HydroXL GPU 84.2, HydroXL CPU 70.2, llama.cpp CPU 14.1, CPU against CPU 4.98×; reading 128 tokens: HydroXL GPU 197, HydroXL CPU 93.5, llama.cpp CPU 23.6, CPU against CPU 3.97×; reading 512 tokens: HydroXL GPU 398, HydroXL CPU 148, llama.cpp CPU 24.4, CPU against CPU 6.06×; reading 1,024 tokens: HydroXL GPU 595, HydroXL CPU 149, llama.cpp CPU 24.1, CPU against CPU 6.17×; writing 128 tokens: HydroXL GPU 52.0, HydroXL CPU 32.1, llama.cpp CPU 15.7, CPU against CPU 2.04×. llama.cpp on the GPU was not measured." width="720">

<details>
<summary>The same as a table</summary>

| Test | [HydroXL, GPU](docs/benchmarks/hydroxl_standard_20270102_121153.json) | [HydroXL, CPU](docs/benchmarks/hydroxl_standard_20270102_115552.json) | [llama.cpp, CPU](docs/benchmarks/llama_cpp_reference.json) | CPU against CPU |
|---|---:|---:|---:|---:|
| Reading 32 tokens | 84.2 | 70.2 | 14.1 | 4.98× |
| Reading 128 tokens | 197 | 93.5 | 23.6 | 3.97× |
| Reading 512 tokens | 398 | 148 | 24.4 | 6.06× |
| Reading 1,024 tokens | 595 | 149 | 24.1 | 6.17× |
| Writing 128 tokens | 52.0 | 32.1 | 15.7 | 2.04× |

</details>
<!-- bench-80b:end -->

> [!WARNING]
> Do not load a model that is larger than the GPU's memory with llama.cpp on a Mac's GPU. The 80B model made this Mac restart.

### Small models on the CPU

HydroXL / llama.cpp. `pp32` is reading 32 tokens, `tg128` is writing 128. **With Qwen3 0.6B `Q8_0`, llama.cpp is faster** for short prompts and for writing.

<!-- bench-small-cpu:begin (written by scripts/make_readme_charts.py, do not edit) -->
| Model | pp32 | pp128 | pp512 | pp1024 | tg128 |
|---|---:|---:|---:|---:|---:|
| [Llama 3.2 3B Instruct Q4_K_M](docs/benchmarks/hydroxl_standard_20270102_115803.json) | 451 / 352, 1.28× | 519 / 346, 1.50× | 529 / 365, 1.45× | 502 / 356, 1.41× | 98.7 / 89.3, 1.11× |
| [Qwen3 1.7B Q4_K_M](docs/benchmarks/hydroxl_standard_20270102_120025.json) | 792 / 640, 1.24× | 916 / 632, 1.45× | 982 / 645, 1.52× | 960 / 620, 1.55× | 161 / 146, 1.10× |
| [Llama 3.2 1B Instruct Q4_K_M](docs/benchmarks/hydroxl_standard_20270102_115728.json) | 1,353 / 1,034, 1.31× | 1,647 / 1,099, 1.50× | 1,612 / 1,108, 1.45× | 1,375 / 1,040, 1.32× | 224 / 220, 1.02× |
| [Qwen3 0.6B Q8_0](docs/benchmarks/hydroxl_standard_20270102_120003.json) | 1,815 / 2,326, 0.78× | 2,384 / 2,161, 1.10× | 2,512 / 2,124, 1.18× | 2,485 / 1,769, 1.40× | 255 / 272, 0.94× |
| [Qwen3 0.6B Q4_K_M](docs/benchmarks/hydroxl_standard_20270102_115939.json) | 1,805 / 1,797, 1.00× | 2,345 / 1,738, 1.35× | 2,554 / 1,628, 1.57× | 2,510 / 1,435, 1.75× | 335 / 310, 1.08× |
<!-- bench-small-cpu:end -->

### Tested models and devices

Speed is writing speed. **NVIDIA and AMD graphics, other Macs and Linux: not measured yet.**
[Send a result from your computer](.github/CONTRIBUTING.md#send-a-benchmark-from-new-hardware)

<!-- tested-devices:begin (written by scripts/make_readme_charts.py, do not edit) -->
| Model | Format | Size | Device | System | Backend | Speed | Date | Record |
|---|---|---:|---|---|---|---:|---|---|
| Qwen3-Coder-Next 80B | `Q4_1` | 46.8 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 52.0 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_121153.json) |
| Qwen3-Coder-Next 80B | `Q4_1` | 46.8 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 32.1 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115552.json) |
| Qwen3 30B-A3B | `IQ4_XS` | 15.3 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 117 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115702.json) |
| Qwen3 30B-A3B | `IQ4_XS` | 15.3 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 77.2 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115526.json) |
| Llama 3.2 3B Instruct | `Q4_K_M` | 1.9 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 122 | 1 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270101_160513.json) |
| Llama 3.2 3B Instruct | `Q4_K_M` | 1.9 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 98.7 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115803.json) |
| Qwen3 1.7B | `Q4_K_M` | 1.2 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 202 | 1 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270101_160506.json) |
| Qwen3 1.7B | `Q4_K_M` | 1.2 GiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 161 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_120025.json) |
| Llama 3.2 1B Instruct | `Q4_K_M` | 770 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 285 | 1 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270101_160510.json) |
| Llama 3.2 1B Instruct | `Q4_K_M` | 770 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 224 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115728.json) |
| Qwen3 0.6B | `Q8_0` | 767 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 344 | 1 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270101_160503.json) |
| Qwen3 0.6B | `Q8_0` | 767 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 255 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_120003.json) |
| Qwen3 0.6B | `Q4_K_M` | 462 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | GPU (Metal) | 445 | 1 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270101_160502.json) |
| Qwen3 0.6B | `Q4_K_M` | 462 MiB | Apple M5 Pro, 24 GB | macOS 26.5 | CPU | 335 | 2 Jan 2027 | [record](docs/benchmarks/hydroxl_standard_20270102_115939.json) |
| Qwen2.5 0.5B Instruct | `Q4_K_M` | 469 MiB | Intel i5-1235U, Iris Xe, 16 GB | Windows | GPU (Vulkan) ¹ | 5.8 | 13 Nov 2026 | [record](docs/benchmarks/p29_after_i5-1235U_IrisXe.json) |
| Qwen2.5 0.5B Instruct | `Q4_K_M` | 469 MiB | Intel i5-1235U, Iris Xe, 16 GB | Windows | CPU ¹ | 5.7 | 13 Nov 2026 | [record](docs/benchmarks/p29_after_i5-1235U_IrisXe.json) |
<!-- tested-devices:end -->

¹ Version 0.24 and another test (32 tokens). llama.cpp was 8 to 11 times as fast there, and a second set of results disagrees: [details](docs/benchmarks/previous_bench.md#intel-core-i5-1235u-iris-xe-16-gb-windows).

[All tests of every model](docs/benchmarks/README.md) · [what limits the speed](docs/benchmarks/MODEL_PERFORMANCE.md) · [older results](docs/benchmarks/previous_bench.md)

## ⚙️ How it works

```mermaid
flowchart LR
    U["hydroxl chat / bench<br>C, C++ or Python"] --> C["Check the computer:<br>processor, GPU, memory"]
    M["Model file (.gguf)"] --> R["Read its header:<br>type, format, size"]
    C --> E{"Engine that<br>can run it"}
    R --> E
    E --> H["HydroXL<br>CPU · Metal · Vulkan"]
    E --> L["llama.cpp<br>CPU · Metal · Vulkan · CUDA"]
    H <--> X["Expert cache: parts of<br>the model on disk"]
    H --> A["Answer, word by word"]
    L --> A
```

`hydroxl` uses the backend from its settings or from `--backend`. It never changes to another engine without telling you. Programs that use the C, C++ or
Python interface can leave the choice to HeteroAccel. [Architecture](ARCHITECTURE.md)

<a id="hardware-and-models"></a>

## 🖥️ Hardware and models

✅ works · 🟡 partly · ❌ not available

| Hardware | HydroXL | llama.cpp | Automated tests | Speed measured |
|---|---|---|---|---|
| Apple silicon, GPU (Metal) | ✅ | ✅ | ✅ on our Mac | ✅ M5 Pro only |
| ARM CPU | ✅ | ✅ | ✅ on our Mac | ✅ M5 Pro only |
| Intel or AMD CPU | ✅ older, slower code | ✅ | ✅ Linux and Windows | 🟡 one laptop, old version |
| Vulkan GPU (Intel, AMD, NVIDIA) | 🟡 four formats | ✅ | 🟡 without a real GPU | 🟡 one laptop, old version |
| NVIDIA GPU (CUDA) | ❌ | 🟡 built, never run on a real GPU | 🟡 compiles | ❌ |
| AMD GPU (ROCm) | ❌ | ❌ | ❌ | ❌ |

In `hydroxl`, llama.cpp is there for Apple GPUs and CUDA. On the CPU and with Vulkan it runs through the second program, [`adaptive-gpu`](docs/guides/ADAPTIVE_GPU.md).

**Models that HydroXL runs:** Llama 2 and 3, Mixtral, Mistral, Qwen2 and 2.5, Qwen3, Qwen3 MoE, Qwen3-Next and Qwen3-Coder-Next, Phi-3, Gemma 1 to 3 (text),
Granite 3, InternLM2, ERNIE 4.5, Seed-OSS, SmolLM3 and XVERSE, in 15 formats from `Q2_K` to `F32`. Not every pair of model and GPU works, and most were tested with
small artificial models, not with the real files. [Exact table](docs/COMPATIBILITY_MATRIX.md)

## 🧭 Limits and roadmap

- **Only text.** Pictures and sound are not supported.
- **One GPU at a time.** Several are not combined.
- **Larger than memory** works for mixture-of-experts models only: models made of many parts, of which each word needs a few. On the GPU only for Qwen3-Next.
- **Real text is slower** than the images show for the 80B model, because more parts must come from the disk.

| | |
|---|---|
| ✅ Done | Own engine for CPU and Metal, models larger than memory, updates with a way back |
| 🔧 In progress | First release with the one-line install |
| 📋 Planned | Faster code for Intel and AMD processors, more formats on the GPU's matrix units, more formats with Vulkan |
| 🔬 Research | Several GPUs together, AMD ROCm, models with pictures |

<a id="questions"></a>

## ❓ Questions

<details>
<summary><b>Does it use the internet?</b></summary>

Chatting does not. Your questions and answers stay on your computer. The internet is used for installing and updating, for the daily look at the newest version
(which you can turn off), and for `hydroxl models search` and `discover`, which ask Hugging Face. Building from source downloads llama.cpp.

</details>

<details>
<summary><b>Is it always faster than llama.cpp?</b></summary>

No. It was faster for the large models on our Mac. For small models the difference is often small, and with Qwen3 0.6B `Q8_0` on the CPU llama.cpp is ahead.
On Intel and AMD processors HydroXL was much slower when it was last measured. Run `hydroxl bench --standard` to see your own numbers.

</details>

<details>
<summary><b>How do I remove it?</b></summary>

macOS and Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.sh | sh -s -- --uninstall
```

Windows:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.ps1))) -Uninstall
```

Your settings and results stay, and the command tells you where. A source checkout is removed by deleting its folder.

</details>

<details>
<summary><b>Something does not work</b></summary>

`hydroxl diagnostics` shows what was found on your computer. Common problems and their answers are in [troubleshooting](docs/guides/TROUBLESHOOTING.md).
If that does not help, [open an issue](https://github.com/Deep455-16/HeteroAccel/issues/new/choose).

</details>

## 📖 Documentation and contributing

- [All documents](docs/README.md), [architecture](ARCHITECTURE.md), [security](SECURITY.md)
- [How to contribute](.github/CONTRIBUTING.md). Benchmarks from other computers are especially welcome.
- **Licence:** [MIT](LICENSE). llama.cpp has the MIT licence too. **Models have licences of their own**, which you find where you download them.
