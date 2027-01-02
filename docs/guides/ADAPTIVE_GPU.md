# The program `adaptive-gpu`

The older command line of HeteroAccel. For chatting and measuring, use `hydroxl`. `adaptive-gpu` is for looking inside: detected hardware, the choice of an engine,
llama.cpp on the CPU or with Vulkan, and several engines on one question. It is only built from source, and not part of the packages.

The examples for PowerShell use:

```powershell
$env:HETEROACCEL_MODEL_PATH = "D:\Models\Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
$exe = ".\build\Release\adaptive-gpu.exe"
```

## Hardware and model inspection

```bash
./build/adaptive-gpu devices              # Unified CPU + GPU (CUDA/Metal/Vulkan) ecosystem inventory
./build/adaptive-gpu devices --json       # Machine-readable device capability JSON (v1)
./build/adaptive-gpu backends             # Registered backends, families, health & capabilities
./build/adaptive-gpu backend info         # Detailed ops, dtypes, features & availability per backend
./build/adaptive-gpu backend test         # Live self-test of CPU, Metal, Vulkan & CUDA fallback paths
./build/adaptive-gpu benchmark metal      # Apple Metal shared-memory vector-add microbenchmark
./build/adaptive-gpu hardware --json      # Legacy hardware capability JSON report
./build/adaptive-gpu analyze "$HETEROACCEL_MODEL_PATH"
./build/adaptive-gpu plan    "$HETEROACCEL_MODEL_PATH"
```

## Several engines on one question

```powershell
# 1. Parallel 3-engine collaboration (Wave 0: HydroXL on CPU + llama.cpp on Vulkan GPU; Wave 1: Colibri on CPU)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH `
  --prompt "Analyze the time complexity of: void process(int n) { for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) {} } and propose an optimization." `
  --max-tokens 24 --telemetry

# 2. Memory-constrained collaboration (enforces model eviction & swap to cap Peak RSS)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH `
  --prompt "Analyze the time complexity of: void process(int n) { for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < n; ++k) {} } and propose an optimization." `
  --max-tokens 24 --memory-budget-mb 2500 --telemetry

# 3. Selective single-engine routing via collaborate (fast factual Q&A or metadata inspection)
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH --prompt "What is the capital of France?" --max-tokens 16 --telemetry
& $exe collaborate --model $env:HETEROACCEL_MODEL_PATH --prompt "Inspect GGUF metadata and GQA head ratio of this model." --telemetry

# 4. Collaborative mode in run and interactive chat
& $exe run  $env:HETEROACCEL_MODEL_PATH "Analyze complexity of: for(int i=0;i<n;++i) for(int j=0;j<n;++j) {}" --collaborate --max-tokens 16
& $exe chat $env:HETEROACCEL_MODEL_PATH --collaborate --max-tokens 16
```

## One engine

```powershell
# 1. Orchestrated inference (auto-selects best available backend with CPU fallback)
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --prompt "The capital of France is" --max-tokens 16

# 2. Force CPU, Vulkan, or CUDA backend explicitly through the orchestrator
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend hydroxl_cpu     --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend hydroxl_vulkan  --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend llamacpp_vulkan --prompt "The capital of France is" --max-tokens 16
& $exe infer --model $env:HETEROACCEL_MODEL_PATH --backend cuda            --prompt "The capital of France is" --max-tokens 16

# 3. Direct HydroXL native CLI & llama.cpp CLI
& $exe hydroxl --model $env:HETEROACCEL_MODEL_PATH --prompt "The capital of France is" --max-tokens 16 --temperature 0
./build/adaptive-gpu infer --model model.gguf \
  --backend hydroxl_metal --chat --no-think --temp 0 --max-tokens 64 --trace-ops --telemetry-json telemetry.json
& $exe llm     --model $env:HETEROACCEL_MODEL_PATH --gpu-layers 999 --prompt "What is an integrated GPU?" --max-tokens 64
```

## Checking models

```powershell
# 1. Inspect GGUF metadata, tensor quantization histogram, and estimated memory without loading weights
& $exe model info $env:HETEROACCEL_MODEL_PATH

# 2. Validate compatibility across engines (exit 0 = usable, exit 2 = not usable, exit 1 = usage/IO error)
& $exe model validate $env:HETEROACCEL_MODEL_PATH --engine all --json

# 3. Print or regenerate the code-owned compatibility matrix
& $exe model matrix --markdown --output docs/COMPATIBILITY_MATRIX.md
& $exe model matrix --json
```

All commands: `adaptive-gpu --help`.
