# HydroXL CLI Reference (`./hydroxl`)

The root `./hydroxl` launcher invokes the compiled `hydroxl-cli` binary (`apps/hydroxl-cli/`) relative to the repository root, providing a standalone command-line and interactive chat experience for HeteroAccel.

> Build first if `build/hydroxl-cli` is missing:
> `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target hydroxl-cli -j`

---

## 1. Direct Commands

Every command below is verified against `apps/hydroxl-cli/src/commands.cpp`.

```bash
./hydroxl                        # Choose a model and chat (default)
./hydroxl help [command]         # Show general or command-specific help
./hydroxl --help | -h            # Alias for help
./hydroxl version | --version    # Show runtime, version, and Git commit
```

### Choosing a model

`./hydroxl chat` and `./hydroxl bench` ask which installed model to use:

```text
HYDROXL MODEL SELECTOR
Which model do you want to benchmark?

› 1. Qwen3-30B-A3B
     Architecture: qwen3moe
     Quantization: IQ4_XS
     Size: 15.33 GiB
     Backend: Metal + CPU, also llama.cpp on Metal

  2. Qwen3-Coder-Next
     Architecture: qwen3next
     Quantization: Q4_1
     Size: 46.78 GiB in 2 files
     Backend: Metal + CPU
```

- `↑`/`↓`, the mouse wheel or a number move; `Enter` or a click selects; `Esc`, `q` or `Ctrl+C` cancel. After cancelling no model is loaded and the exit code is 130.
- The list comes from the files in the model folders of `.hydroxl/config.toml`. A model split into several files is one entry, and all its files are checked before loading.
- `Backend` names only what this build can run with this file on this machine. Models that cannot be used are at the end, with the reason.
- The model configured as the default is only where the list starts. It is never used without asking.

To skip the list, name the model. All forms also work with `--model`:

```bash
./hydroxl bench Qwen3-30B-A3B                  # name, in any spelling
./hydroxl chat coder-next                      # whole words of the name are enough
./hydroxl bench "/path/to/model.gguf"          # path; of a split model, any of its files
```

- A name that fits no model, or a path that does not exist, is an error that lists the installed models. If a name fits several models, only those are offered.
- A model that does not run on the backend given with `--backend` is refused. Neither the model nor the backend is replaced.
- Without a terminal (scripts, pipes) nobody can be asked: if several models are installed, the command fails and lists them. Terminals without cursor control (`TERM=dumb`) get a numbered list.
- The console version of the list for Windows has been written but not tested.

### Interactive Chat

```bash
./hydroxl chat [name|path.gguf] [--backend <name>] [--max-tokens <N|unlimited>] [--n-ctx <N|auto>] [--verbose]
```

- Resolves everything but the model from `.hydroxl/config.toml`.
- `/model switch` shows the list again, `/model switch <name|path>` changes directly. If the new model cannot be loaded, the previous one is loaded again.
- Multiline input: end a line with `\` or wrap text in `"""` delimiters.
- Answers have no length limit unless you set one. If an answer is cut off, a note says why; see [RESPONSE_COMPLETION.md](../design/RESPONSE_COMPLETION.md).
- `Ctrl+C` cancels active generation; `Ctrl+C` or `Ctrl+D` on an empty prompt exits cleanly.
- Slash commands are never sent to the model as prompts.

### Benchmarking

```bash
./hydroxl bench [name|path.gguf] [options]
./hydroxl bench --all
```

After choosing a model from the list, the settings (backend, context, warmup, runs, generated tokens, prompts) are shown and can be changed with the arrow keys, digits or the mouse before the benchmark starts. With a model on the command line the benchmark starts at once. The results name the file that the engine has loaded; if that is not the chosen one, the benchmark stops.

`--all` measures every installed model one after the other, each in its own process, so that two large models are never in memory together. Models that cannot run are listed with the reason. The comparison is saved as `hydroxl_comparison_<timestamp>.json`.

| Flag | Default | Description |
|---|---|---|
| `--backend <name>` | `.hydroxl/config.toml` | `auto` (see [SCHEDULING.md](../design/SCHEDULING.md)), or a verified backend: `metal`, `cpu`, `llama.cpp`, `vulkan`, `cuda` |
| `--all` | off | Benchmark every installed model and compare them |
| `--all-backends` | off | Benchmark one model on every backend that can run it (this was `--all` before) |
| `--model <name\|path.gguf>` | asks | The model, as an option |
| `--prompt <text>` | configured default | Override prompt string |
| `--n-ctx <N>` | `2048` | Context window length |
| `--max-tokens <N>` | `256` | Generated token count |
| `--warmup <N>` | `1` | Warm-up runs excluded from summary statistics |
| `--speculate` | off | Guess repeated text and check several tokens at once; also for `chat`. See [SPECULATION.md](../design/SPECULATION.md) |
| `--new-prompts` | on for models larger than memory | Use a different built-in prompt in every run. Repeating one prompt flatters models that page experts from disk, because everything it needs is already in memory |
| `--same-prompt` | on for all others | Use the same prompt in every run |
| `--runs <N>` | `5` | Measured runs for median/mean/stddev/min/max |
| `--standard` | off | Measure prompts (`pp32` to `pp1024`) and decoding (`tg128`) the way `llama-bench` does, and compare with `docs/benchmarks/llama_cpp_reference.json`: a CPU with llama.cpp on the CPU, a GPU with llama.cpp on the GPU. Saved as `hydroxl_standard_<timestamp>.json` |
| `--report` | off | Measure nothing: list every local model with its target, status and distance to llama.cpp from stored results |
| `--check` | off | Repeat the baselines of this machine from `docs/benchmarks/baselines.json`. Exit code 3 if one is more than 10% slower |
| `--json` | off | Emit machine-readable JSON |
| `--json-file <path>` | — | Also write the JSON report to this file |
| `--help` | — | Show benchmark help |

`./hydroxl bench` forces the requested backend with `allow_cpu_fallback = false` and aborts if `res.backend_used != requested` — it never silently substitutes CPU for GPU. Every result gets a status (`TARGET ACHIEVED`, `BELOW TARGET`, `HARDWARE LIMITED`, `UNSUPPORTED`, `NOT BENCHMARKED`) against the target of its model; see [MODEL_PERFORMANCE.md](../benchmarks/MODEL_PERFORMANCE.md#targets). Raw logs are written to `.hydroxl/logs/bench_<backend>_<timestamp>.log` and JSON reports to `docs/benchmarks/hydroxl_bench_<timestamp>.json`.

### Model discovery and compatibility

```bash
./hydroxl models compatibility <file.gguf>     # what each backend can do with this file, and what is missing
./hydroxl models search qwen3 coder            # GGUF repositories on Hugging Face
./hydroxl models discover <owner/name>         # architecture, formats, quantizations, shards, backend support
```

- Only metadata is read; weights are never downloaded. All commands accept `--json`.
- Support levels come from the architecture registry ([ARCHITECTURE_REGISTRY.md](../development/ARCHITECTURE_REGISTRY.md)). An architecture found on Hugging Face is not thereby supported.
- HydroXL loads GGUF only. Safetensors and PyTorch files are listed with that remark.
- If a model is refused as `ARCH_UNSUPPORTED` by an executable older than your checkout, the message says so and how to rebuild.

Measured speeds and limits per model are in [MODEL_PERFORMANCE.md](../benchmarks/MODEL_PERFORMANCE.md). `--backend llama.cpp` runs llama.cpp on Metal with the whole model in GPU memory; models that do not fit are refused.

### Mathematics in chat

```bash
./hydroxl calc "387218647 * 23324"             # 387,218,647 × 23,324 = 9,031,487,722,628
```

- Pure calculations typed into the chat are answered by the exact calculator, marked `[exact calculator]`. In other questions the verified results are passed to the model.
- Finished lines of an answer are checked: a wrong `expression = number` gets a `↳ corrected:` line. Statements that are not plain arithmetic are not checked, and neither is the reasoning itself.
- LaTeX and Markdown emphasis are shown as Unicode text; code is left unchanged.
- `math_assist = false` under `[runtime]` in `.hydroxl/config.toml` turns all three off.
- The calculator keeps integers and fractions exact (up to about 10,000 digits); irrational results have about 14 digits and are marked `≈`. Angles are radians unless written with `°`. Not supported: more than one unknown, equations above degree 2, calculus, matrices.

### Updating

```bash
./hydroxl update --check              # show what is available, change nothing
./hydroxl update [--yes]              # update
./hydroxl update --rollback           # return to the previous version
./hydroxl update --version X.Y.Z      # packaged installations: a specific release
./hydroxl update --channel nightly    # packaged installations: nightly instead of stable
```

- A packaged installation downloads the official release, verifies it and replaces the executable.
- A Git checkout fast-forwards, rebuilds under a separate name, runs the smoke test and only then replaces `build/hydroxl-cli`. It refuses modified or diverged checkouts and never runs `git reset`, `git clean` or a forced checkout.
- The previous executable is kept; models, configuration, logs and benchmark reports are not touched.

Details, installation and release procedure: [RELEASING.md](../development/RELEASING.md).

### Model Discovery & Inspection

```bash
./hydroxl models [scan|info|loaded] [--json]
./hydroxl models inspect <path> [--json]
./hydroxl models compare <model1> <model2> [--json]
```

Discovers GGUF models in configured `directories` and `external_directories`, reporting filename, size, architecture, quantization, accessibility, and header metadata where available.

### Performance & Telemetry

```bash
./hydroxl speed [--live|--history] [--json]
./hydroxl perf [--json]
./hydroxl latency [--json]
./hydroxl telemetry [--json]
```

Separates prefill throughput, decode throughput, TTFT, and per-token latency. Unavailable metrics are reported explicitly as `N/A` with a reason — never fabricated.

### Devices, Resources & Storage

```bash
./hydroxl devices [--detail] [--memory] [--backends] [--detect] [--bandwidth] [--json]
./hydroxl memory [--pressure] [--json]
./hydroxl cache [--json]
./hydroxl diagnostics [--json]
./hydroxl logs [--json]
./hydroxl storage [scan|verify] [--json]
```

- `./hydroxl devices --bandwidth` executes the portable `MemoryBandwidthBench` (`StorageModePrivate` Metal GPU timestamps on macOS; explicit unavailable reason on non-Metal builds).
- `./hydroxl memory` reports process RSS, peak RSS, physical footprint, system total/available RAM, wired & compressed pages (macOS), swap usage, and memory pressure with source tag `(os)` or `(heuristic)`.

---

## 2. Interactive Chat Slash Commands

| Command | Behavior |
|---|---|
| `/help` | Show interactive slash command help |
| `/exit`, `/quit` | Exit chat safely |
| `/clear` | Clear terminal screen (retains conversation history) |
| `/reset` | Reset conversation history and KV context |
| `/info` | Show active model, backend, device, and runtime info |
| `/status` | Show runtime status and live memory usage |
| `/bench [--runs N]` | Run a benchmark with the active model and backend |
| `/models [scan\|loaded\|info]` | List or inspect locally configured models |
| `/model [inspect [path]\|switch [name\|path]]` | Display, inspect, or switch the active model; `switch` alone shows the list |
| `/backend [<auto\|metal\|cpu\|...>]` | Display or switch active backend |
| `/history` | Print current session conversation history |
| `/save <file>` | Save conversation history to a file |
| `/load <file>` | Load saved conversation history |
| `/speed [live\|history]` | Show live, rolling, or historical throughput |
| `/perf` | Show latest performance metrics |
| `/latency` | Show TTFT and per-token latency stats |
| `/telemetry` | Show runtime telemetry summary |
| `/device [list\|detail\|memory\|backends\|bandwidth]` | Inspect detected devices and backends |
| `/memory [pressure]` | Show process/system memory and pressure |
| `/cache` | Show runtime and disk cache status |
| `/threads` | Show configured CPU thread count |
| `/context` | Show context window utilization, the answer length limit, and how the last answer ended |
| `/queue` | Show active execution queue status |
| `/diagnostics` | Run runtime and backend diagnostics |
| `/logs` | Show recent benchmark/runtime logs |
| `/storage [scan\|verify]` | Scan and verify model storage integrity |
| `/update [--check\|--rollback]` | Update HydroXL (takes effect on restart) |
| `/version` | Display runtime version |

---

## 3. Backend Name Mapping

| CLI Name | Canonical Backend ID | Engine |
|---|---|---|
| `metal`, `hydroxl_metal`, `hydroxl-metal` | `hydroxl_metal` | Native HydroXL Metal engine |
| `cpu`, `hydroxl_cpu`, `hydroxl-cpu` | `hydroxl_cpu` | Native HydroXL CPU engine |
| `llama.cpp`, `llamacpp`, `llama_metal`, `ggml_metal` | `metal` | `llama.cpp` `GGML_METAL` engine |
| `vulkan`, `hydroxl_vulkan` | `hydroxl_vulkan` | Native HydroXL Vulkan engine |
| `cuda`, `ggml_cuda` | `cuda` | `llama.cpp` `GGML_CUDA` engine |

Any unrecognized backend name exits non-zero with a clear error message.

---

## 4. Configuration (`.hydroxl/config.toml`)

```toml
[model]
default_path = "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf"
directories = ["models"]
external_directories = []

[runtime]
default_backend = "metal"
context_length = "auto"    # up to 8192 tokens, as the model and the free memory allow; or a number
max_tokens = "unlimited"   # the model ends its answers itself; or a number
temperature = 0.6
top_p = 0.9
top_k = 20
repeat_penalty = 1.05
seed = 42
threads = 0
chat_mode = "auto"
think = false

[benchmark]
prompt = "Explain heterogeneous Mixture-of-Experts inference."
context_length = 2048
max_tokens = 256
warmup_runs = 1
measured_runs = 5
output_dir = "docs/benchmarks"
log_dir = ".hydroxl/logs"
```

---

## 5. Troubleshooting

| Issue | Guidance |
|---|---|
| `Backend 'metal' is unavailable` | Rebuild with `-DHETEROACCEL_ENABLE_METAL=ON` on macOS Apple Silicon. |
| `Model file not found` | Verify `default_path` in `.hydroxl/config.toml` or pass `--model <path>`. |
| `kIOGPUCommandBufferCallbackErrorOutOfMemory` on 24 GB Mac | Close memory-heavy desktop/browser apps, inspect `./hydroxl memory`, and reduce `--n-ctx` if needed. See [M2.5 Memory Pressure Audit](../history/M2_5_MEMORY_PRESSURE_AUDIT.md). |
| `./hydroxl update` stops with dirty tree | Commit or stash local changes first; `./hydroxl update` never discards user modifications. |
| `adaptive-gpu` legacy CLI needed | `./build/adaptive-gpu` remains fully supported for `collaborate`, `model`, `analyze`, `plan`, and `--trace-ops`. |
