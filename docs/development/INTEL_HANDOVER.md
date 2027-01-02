# Handover: from the Mac to Intel

Written on 2 January 2027, when development moved from an Apple M5 Pro to an Intel machine. It says what was built on the Mac,
what was measured, what an Intel machine gets from it, and where to go on.

**In short:** on the Mac, HydroXL is faster than llama.cpp with Qwen3-30B-A3B in every test, GPU against GPU and CPU against
CPU, and with Qwen3-Coder-Next 80B in every test on the CPU. **None of these speeds apply to Intel.** The code builds and passes
its tests there, but its speed has not been measured since Phase 35, and the fastest new kernels use instructions that only ARM
processors have. Being faster than llama.cpp on Intel is the next piece of work, not a result.

## Results on the Mac

Apple M5 Pro, 5 + 10 CPU cores, 16 GPU cores, 24 GB, 2 January 2027. Tokens per second, `hydroxl bench --standard` against
`llama-bench` 47c786924. `pp512` reads a prompt of 512 tokens, `tg128` writes 128 tokens. More in
[MODEL_PERFORMANCE.md](../benchmarks/MODEL_PERFORMANCE.md).

| Qwen3-30B-A3B IQ4_XS | HydroXL GPU | llama.cpp GPU | | HydroXL CPU | llama.cpp CPU | |
|---|---:|---:|---:|---:|---:|---:|
| pp32 | 525 | 360 | 1.46× | 248 | 99.8 | 2.5× |
| pp128 | 1278 | 950 | 1.34× | 374 | 130.8 | 2.9× |
| pp512 | 2211 | 1552 | 1.42× | 403 | 162.3 | 2.5× |
| pp1024 | 2506 | 1470 | 1.71× | 382 | 142.3 | 2.7× |
| tg128 | 117.1 | 93.4 | 1.25× | 77.2 | 70.8 | 1.09× |

| Qwen3-Coder-Next 80B Q4_1 | HydroXL GPU | llama.cpp GPU | HydroXL CPU | llama.cpp CPU | |
|---|---:|---:|---:|---:|---:|
| pp32 | 84 | cannot run | 70 | 14.1 | 5.0× |
| pp128 | 197 | cannot run | 94 | 23.6 | 4.0× |
| pp512 | 398 | cannot run | 148 | 24.4 | 6.1× |
| pp1024 | 595 | cannot run | 149 | 24.1 | 6.2× |
| tg128 | 52.0 | cannot run | 32.1 | 15.7 | 2.0× |

- The 80B file (46.8 GiB) is twice the Mac's memory. Loading it with llama.cpp on the GPU restarted the Mac.
- With real prompts (`bench --check`) HydroXL decoded at 120.0 (30B, GPU), 87.1 (30B, CPU), 50.5 (80B, GPU) and 31.8 tok/s (80B, CPU).
- The llama.cpp CPU figures of the 80B were measured with 15 threads only. Another number of threads could be faster.
- **Not reached:** the aim of 1.5 times llama.cpp for decoding, except for the 80B on the CPU. With Qwen3 0.6B Q8_0 on the CPU,
  llama.cpp is still ahead for pp32 and tg128.

## What was built

| Work | Where | On Intel |
|---|---|---|
| Native CLI: model selector, chat, bench, reports, updater | `apps/hydroxl-cli/`, [CLI.md](../reference/CLI.md) | Works; the Windows console list was never tried by hand |
| Answers that end by themselves, loop detection, long conversations | `src/generation/`, [RESPONSE_COMPLETION.md](../design/RESPONSE_COMPLETION.md) | Same code |
| Architecture registry and ten more model families | `src/hydroxl/`, [ARCHITECTURE_REGISTRY.md](ARCHITECTURE_REGISTRY.md) | Same code |
| Expert cache: models larger than memory, experts read ahead | `ExpertCache.cpp`, [EXPERT_CACHE.md](../design/EXPERT_CACHE.md) | Works on the CPU. On Windows the cache cannot be locked in memory |
| Checking guessed tokens several at a time | `SpeculativeDecoder.cpp`, [SPECULATION.md](../design/SPECULATION.md) | Same code |
| Measured choice of the backend | [SCHEDULING.md](../design/SCHEDULING.md) | Same code; it has to measure your machine first |
| CPU prompts: 512 tokens per pass, experts and attention in parallel, input converted once | `HydroXLOps.cpp`, `HydroXLMoE.cpp`, `HydroXLForwardPass.cpp`, `GatedDeltaGraph.cpp` | Larger passes and parallel loops: yes. Input converted once: only for single tokens |
| CPU thread pool without waiting for paused threads | `ParallelPool` in `HydroXLOps.cpp` | Same code. Its tuning (how many threads stay asleep while decoding) was done on the Mac |
| CPU prompt kernel, 4 rows × 4 tokens, ten formats | `QuantTiles.cpp` | **No**, needs the ARM I8MM instructions. Intel keeps the older kernels |
| CPU kernels for single tokens | `HydroXLDequant.cpp` | **No**, NEON. Intel has its own, older branches in the same file |
| Everything on Metal: matrix units, Qwen3-Next graph, decoding kernels | `Metal*.mm`, [MATRIX_UNITS.md](../design/MATRIX_UNITS.md) | **No**, Apple GPUs only |

## Setting up the Intel machine

Models are not in the repository (`*.gguf` is ignored). Copy the files into `models/`.
`hydroxl models search` and `hydroxl models discover` find GGUF repositories on Hugging Face; the files are downloaded by hand.

**Windows (MSVC 2022)**

```powershell
git clone https://github.com/Deep455-16/HeteroAccel.git
cd HeteroAccel
cmake -S . -B build -A x64 -DHETEROACCEL_ENABLE_VULKAN=ON -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure -j 4
$env:HYDROXL_ROOT = (Get-Location).Path
.\build\Release\hydroxl-cli.exe chat
```

The `./hydroxl` starter is a shell script, so on Windows start `hydroxl-cli.exe` itself.

**Linux**

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure -j 4
./hydroxl chat
```

- Without the Vulkan SDK, add `-DHETEROACCEL_ENABLE_VULKAN=OFF`.
- **Choose models by memory.** The earlier Intel machine (Core i5-1235U, 16 GB) cannot hold the 30B (15.3 GiB). HydroXL can keep
  experts on disk on the CPU, but that depends on the drive. Begin with Qwen3 0.6B or 1.7B.
- HydroXL's Vulkan backend supports F32, F16, Q5_1 and Q8_0 only. For other formats the GPU is used through llama.cpp.
- `HETEROACCEL_THREADS` sets the number of CPU threads, `HYDROXL_EXPERT_CACHE_MB` the memory for experts.
- On Linux a system BLAS is used if found. Batched attention calls it from several threads at once. If it is slow, compare with
  `OPENBLAS_NUM_THREADS=1`. This has not been tried.

## The first things to try on Windows

These parts were written on the Mac and have never run on a real Windows PC:

1. **The installer.** `ctest --test-dir build -C Release -R test_install_script --output-on-failure` runs it against a release on the same computer.
   After the first release, run the one-line command of the README in a new PowerShell window, then `hydroxl version` in the same window and in a new one.
2. **The model list** with arrow keys and mouse, and a model in a folder with umlauts or other special letters.
3. **The data folder** `%LOCALAPPDATA%\HydroXL`, and the search for models of LM Studio and Hugging Face.

When the installer has passed, remove "not tested on a real PC yet" from `README.md` and `docs/guides/INSTALL.md`.

## Comparing with llama.cpp on Intel

1. Build `llama-bench` from the llama.cpp version HeteroAccel already fetched:

   ```bash
   cmake -S build/_deps/llama_cpp-src -B build/llama-bench-build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TOOLS=ON
   cmake --build build/llama-bench-build --config Release --target llama-bench --parallel
   ```

2. Measure both, one after the other and with nothing else running:

   ```bash
   hydroxl bench MODEL --backend cpu --standard --runs 3
   llama-bench -m MODEL -ngl 0 -dev none -t 4,6,8,10,12 -p 32,128,512,1024 -n 128 -r 3
   ```

3. Count llama.cpp's best number of threads for every test. Add the figures to `docs/benchmarks/llama_cpp_reference.json` with
   `"backend": "cpu"` and the `machine` text that `bench --standard` prints. HydroXL then shows the ratio by itself. A CPU is only
   compared with a CPU, and a GPU with a GPU. Add `date` and `runs` too.
4. For the tables and images, add the computer to `docs/benchmarks/models.json` and run `python3 scripts/make_readme_charts.py`. The script draws one
   computer only so far, so it needs a small change for a second one.

On Intel the `machine` text names the GPU, not the processor. Two machines with the same graphics, threads and memory look alike.

## Where to go on

In the order of what should bring most. These are expectations from reading the code, not measurements.

1. **Measure first**, as above, with a small Q4_K_M and a Q8_0 model.
2. **Unpack weights with AVX2.** In `dot_quant_row_q8_batch4` (`HydroXLDequant.cpp`) the multiplication uses AVX2, but the 4, 5 and
   6 bit weights are unpacked one byte at a time. Q6_K also multiplies without AVX2. Only Q8_0 and IQ4_XS have complete AVX2
   kernels, and only for single tokens. This concerns Q4_K_M, the most common format.
3. **Use VNNI.** `vpdpbusd` does in one instruction what now takes three. Intel Core processors since the 12th generation have it
   as AVX-VNNI, servers as AVX-512 VNNI. `CPUDetector` does not look for AVX-VNNI yet.
4. **A prompt kernel for several rows and tokens**, the counterpart of `QuantTiles.cpp`. Add it behind `quant_tiles_supported()`
   and `quant_tiles_multiply()`; then `matmul_quant_shared`, the experts and `tests/hydroxl/test_quant_tiles.cpp` use it without changes.
   `KernelSelector.cpp` must name the kernel that really runs.
5. **`swiglu` and `softmax_inplace`** are vectorized with NEON only.
6. **Performance and efficiency cores** differ more on Intel than on the M5 Pro. Measure the number of threads for decoding.
7. **Vulkan:** more formats for HydroXL's own backend.

New instructions belong into functions of their own with a check at run time (see `AGR_AVX2_FN`), never into compiler flags for
the whole program. Otherwise it crashes on older processors.

## Still open on the Mac

- 30B decoding on the GPU is at 1.25 times llama.cpp. Memory allows about 1.57 times with one pass per token.
- Once, a 30B prompt on the GPU ran at about 700 instead of 2,250 tok/s right after loading. Possibly the batch was chosen small because
  memory looked tight (`prepareTransformerState` in `HydroXLEngineAdapter.cpp`). Not confirmed.
- M3 and M4 have the I8MM instructions too, but were never measured. An M1 does not have them.

## Rules that proved useful

- **Never load a model with llama.cpp on the GPU that does not fit into its memory.** It can bring the whole machine down.
- Load one large model at a time, and do not compile or run tests while measuring.
- Compare the same kind of processor, the same file and the same test. Differences under 5% are noise.
- A new kernel has to match the plain one: `test_quant_tiles`, `test_p27_quant_decoders`, `test_arch_parity`.
- `test_p38` and `test_arch_parity` can each fail one check if memory is short. Close large programs and repeat them.
- `uint64_t` is a different type on Linux than on macOS and Windows; some errors only show there.
- GitHub checks every push to `main` on Linux, Windows and with Vulkan. The macOS and NVIDIA hardware jobs are skipped.
