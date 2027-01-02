# Contributing

Thank you for helping. Small fixes can go straight into a pull request. For larger changes please open an issue first, so that nobody works for nothing.

## Build and test

```bash
git clone https://github.com/Deep455-16/HeteroAccel.git
cd HeteroAccel
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure -j 4
```

On Windows add `--config Release` when building and `-C Release` for `ctest`. More: [building](../docs/development/BUILDING.md), [testing](../docs/development/TESTING.md).

## Pull requests

1. Make a branch from `main`. One topic per pull request.
2. Keep to the style of the code around your change. The project uses C++17.
3. Add a test that fails without your change. Do not weaken or remove a test to get a green result.
4. Run all tests. GitHub runs them on Linux and Windows; the jobs for macOS are switched off, so say if you tested on a Mac.
5. Change the documents too if a command, a default or a path changes.

**Commit messages** have the form `type(area): what changes`, for example `fix(cli): keep Windows paths in the settings file`. Types are `feat`, `fix`, `perf`, `refactor`,
`docs`, `test` and `chore`.

Never commit model files, keys, or paths with your name.

## Changes that should make something faster

- Measure **before and after** on the same computer, with the same file, and nothing else running. Put both records into the pull request.
- Use `hydroxl bench MODEL --standard`. Differences below 5% are noise.
- Show that the results are still right: `test_quant_tiles`, `test_p27_quant_decoders` and `test_arch_parity` compare new code with plain code.
- Compare a GPU only with a GPU, and a CPU only with a CPU.

## Send a benchmark from new hardware

So far almost all speeds come from one Mac. Results from other computers help a lot, slow ones too.

1. Choose a model that fits into your memory. Good for comparing: Qwen3 0.6B `Q8_0` or `Q4_K_M`, Qwen3 1.7B `Q4_K_M`, Llama 3.2 3B `Q4_K_M`.
2. Close large programs. Connect a laptop to power.
3. Measure:

   ```bash
   hydroxl bench MODEL --standard --backend cpu
   hydroxl bench MODEL --standard --backend metal      # or vulkan, if you have it
   ```

   The result is saved as `hydroxl_standard_DATE_TIME.json`, and the command prints where. It contains the file name of the model, a short description of the computer and the speeds. It contains
   no personal data, but please look before you send it.
4. If you like, measure the same file with `llama-bench` from llama.cpp:

   ```bash
   llama-bench -m MODEL.gguf -ngl 0 -dev none -p 32,128,512,1024 -n 128 -r 3     # CPU
   llama-bench -m MODEL.gguf -ngl 99 -p 32,128,512,1024 -n 128 -r 3              # GPU
   ```

   **On a Mac, never do this on the GPU with a model that is larger than the GPU's memory.** It can restart the computer.
5. Open an issue with the form [Benchmark from new hardware](https://github.com/Deep455-16/HeteroAccel/issues/new?template=benchmark.yml) and attach the files.

Maintainers add the record to `docs/benchmarks/` and the computer to `docs/benchmarks/models.json`. The tables are then written by `python3 scripts/make_readme_charts.py`.

## Questions and problems

- Bugs and ideas: [issues](https://github.com/Deep455-16/HeteroAccel/issues/new/choose)
- Security: privately, see [SECURITY.md](../SECURITY.md)
- How we treat each other: [code of conduct](CODE_OF_CONDUCT.md)

Your contribution is published under the [MIT licence](../LICENSE) of the project.
