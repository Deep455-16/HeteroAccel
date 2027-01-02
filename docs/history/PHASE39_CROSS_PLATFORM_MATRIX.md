# Phase 39 — Cross-Platform Compatibility & Validation Matrix

**Project:** HeteroAccel (`Deep455-16/HeteroAccel`)  
**Base Commit:** `cc543f4` | **Scope:** Phase 39 Finalization & Cross-Platform Engineering Directive  
**Architectural Principle:** **Portable C++17 core. Hardware-specific execution. One unified inference runtime.**

No single host machine can physically validate every platform in this matrix. This document strictly separates **code/shader implementation**, **compilation/CI**, **unit/integration testing**, **physical hardware validation**, and **performance benchmarking**.

---

## 1. Formal 11-Row Platform & Hardware Validation Matrix

Validation tier legend: `YES` = verified, `CI` = configured/verified in GitHub Actions (`.github/workflows/ci.yml`), `NO` = not yet verified on this platform/hardware, `N/A` = not applicable or not yet implemented.

| # | Platform | Hardware | Backend(s) | 1. Implemented | 2. Compiled | 3. Unit Tested | 4. Integration Tested | 5. Physically HW Validated | 6. Performance Benchmarked | Section 7 Status Tag |
|---:|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 1 | **macOS** | Apple Silicon (`M5 Pro`, `24 GiB`, `arm64`) | Metal (`hydroxl_metal`, `metal`) + CPU (`hydroxl_cpu`, `NEON+DotProd+Accelerate`) | YES | YES (`METAL=ON` & `OFF`) | YES | YES (`Qwen3-30B-A3B`) | **YES** | **YES** (vs `llama.cpp`) | **Benchmark verified** |
| 2 | **Windows** | Intel CPU (`x86_64`) | CPU (`hydroxl_cpu`, `noinline` AVX2/AVX-512BW + optional CBLAS) | YES | CI (`windows-2022`) | CI (pre-P39 `p35` fix applied) | NO | NO | NO | **Implemented** (not yet hardware benchmarked) |
| 3 | **Windows** | AMD CPU (`x86_64`) | CPU (`hydroxl_cpu`, `noinline` AVX2/AVX-512BW + optional CBLAS) | YES | CI (`windows-2022`) | CI (pre-P39 `p35` fix applied) | NO | NO | NO | **Implemented** (not yet hardware benchmarked) |
| 4 | **Windows** | NVIDIA GPU | CUDA (`LlamaCppEngine` `GGML_CUDA`) + Vulkan (`hydroxl_vulkan`, 11 GLSL shaders) | YES (Vulkan + CUDA wrapper) | Vulkan: CI (`windows-2022`); CUDA: Linux CI only | NO (shader contracts only) | NO | NO | NO | **Not yet verified** |
| 5 | **Windows** | AMD GPU | Vulkan (`hydroxl_vulkan`) / ROCm (`HIP` not implemented natively) | Vulkan: YES; **ROCm: NO** | Vulkan: CI (`windows-2022`); ROCm: N/A | NO | NO | NO | NO | **Not yet verified** (ROCm: not implemented) |
| 6 | **Windows** | Intel Arc GPU | Vulkan (`hydroxl_vulkan`, 11 GLSL `#version 450` shaders) | YES | CI (`windows-2022`) | NO (shader contracts only) | NO | NO | NO | **Not yet verified** |
| 7 | **Linux** | Intel CPU (`x86_64`) | CPU (`hydroxl_cpu`, `noinline` AVX2/AVX-512BW + optional CBLAS) | YES | CI (`ubuntu-24.04`) | CI | NO | NO | NO | **Implemented** (not yet hardware benchmarked) |
| 8 | **Linux** | AMD CPU (`x86_64`) | CPU (`hydroxl_cpu`, `noinline` AVX2/AVX-512BW + optional CBLAS) | YES | CI (`ubuntu-24.04`) | CI | NO | NO | NO | **Implemented** (not yet hardware benchmarked) |
| 9 | **Linux** | NVIDIA GPU | CUDA (`LlamaCppEngine` `GGML_CUDA`) + Vulkan (`hydroxl_vulkan`) | YES | CI (`ubuntu-24.04` `nvcc 12.6` + Vulkan software ICD) | CI (software ICD / skips HW tests) | NO | NO (`cuda-gpu` runner gated) | NO | **Not yet verified** |
| 10 | **Linux** | AMD GPU | Vulkan (`hydroxl_vulkan`) / ROCm (`HIP` not implemented natively) | Vulkan: YES; **ROCm: NO** | Vulkan: CI (software ICD); ROCm: N/A | NO | NO | NO | NO | **Not yet verified** (ROCm: not implemented) |
| 11 | **Linux** | Intel GPU | Vulkan (`hydroxl_vulkan`, 11 GLSL `#version 450` shaders) | YES | CI (`ubuntu-24.04` software ICD) | CI (software ICD only) | NO | NO | NO | **Not yet verified** |

> **Important Honesty Notes:**
> - A green macOS build or benchmark does **not** prove Windows or Linux parity.
> - Static GLSL shader contract tests (`test_p39` Test 8) and software-ICD (`llvmpipe`/`lavapipe`) CI runs do **not** prove physical Vulkan GPU execution or throughput.
> - Apple Silicon `hydroxl_cpu` numbers (`NEON+DotProd`, `15` cores) do **not** prove Intel or AMD x86-64 performance.
> - **AMD ROCm / HIP** is **not yet implemented** natively; AMD GPUs currently target `hydroxl_vulkan` on Windows/Linux. The `IExecutionEngine` / `ExecutionEngineRegistry` / `EngineOrchestrator` interfaces provide the extension point for a future HIP/ROCm backend without modifying shared inference logic.
> - **NVIDIA CUDA** is implemented via `LlamaCppEngine` (`GGML_CUDA`) and `CudaRuntime` device discovery. `.github/workflows/ci.yml` compiles CUDA on `ubuntu-24.04` with `nvcc 12.6` (`-DHETEROACCEL_CUDA_ARCHITECTURES="75"`), while physical GPU execution requires the optional self-hosted runner (`vars.HAS_NVIDIA_RUNNER == 'true'`).

---

## 2. Backend Capability & Portability Summary

| Subsystem | Portable Core vs Isolated Backend | Key Runtime Guards & Fallbacks |
|---|---|---|
| `src/hydroxl/HydroXLDequant.cpp` | Portable scalar + isolated ISA-gated helpers | `#if defined(__x86_64__) || defined(_M_X64)` with strictly `noinline` `AGR_AVX2_FN` / `AGR_AVX512_FN` helpers; ARM64 NEON+DotProd (`vdotq_s32`) gated via `CPUDetector`; portable scalar Q8 fallback for baseline CPUs. |
| `src/hydroxl/HydroXLOps.cpp` | Portable thread pool + optional BLAS | Apple Accelerate on macOS; `HETEROACCEL_ENABLE_BLAS` (`AGR_HAVE_CBLAS=1`) for OpenBLAS/MKL on Linux/Windows; 4-row cache-blocked fallback with runtime-gated `noinline` AVX2 `dot_f32_avx2`. |
| `src/hydroxl/KernelSelector.h/.cpp` | **100% Portable** | Zero platform headers. Deterministic dispatch across CPU (`avx512bw`/`avx2`/`neon_dotprod`/`neon`/`cblas`/`accelerate`/`scalar`), Metal (`nr2`/`nr4`/`tc8`/`mma`), and Vulkan (with `SOFTWARE_ICD` tagging). |
| `src/hydroxl/MetalTensorOps.mm` | Isolated (`#ifdef AGR_HAVE_METAL`) | Apple Silicon Metal shaders + `MTLGPUFamilyApple7` check for `simdgroup_matrix` MMA. Cleanly excluded on Linux/Windows and `HETEROACCEL_ENABLE_METAL=OFF`. |
| `src/hydroxl/VulkanTensorOps.h/.cpp` + `shaders/*.comp` | Isolated (`#ifdef AGR_HAVE_VULKAN`) | 11 portable GLSL `#version 450` shaders (no `GL_NV_`/`GL_AMD_` vendor extensions), `VkPipelineCache`, persistent `VkFence`/CB batching, `Q5_1` (`qtype=7`), 128-thread parallel GQA reduction, quantized C++ upload/dispatch, explicit `isSoftwareDevice()` detection (`llvmpipe`/`lavapipe`/`SwiftShader`). |
| `src/llm/LlamaCppEngine.cpp` | Isolated (`GGML_METAL`/`GGML_CUDA`/`GGML_VULKAN`) | External baseline/accelerator integration behind `IExecutionEngine` with `llama_synchronize()` timing barriers. |

---

## 3. Copy-Pasteable Cross-Platform Build, Validation & Benchmark Commands

### 3.1 macOS (Apple Silicon — Metal + CPU)

```bash
# Release build (Metal enabled)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_METAL=ON \
  -DHETEROACCEL_ENABLE_VULKAN=OFF \
  -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure --parallel 4

# Release build (Metal disabled — portability check)
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_METAL=OFF \
  -DHETEROACCEL_ENABLE_VULKAN=OFF \
  -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-cpu --config Release --parallel
ctest --test-dir build-cpu -C Release --output-on-failure --parallel 4

# Hardware inference & op-trace check (Metal)
./build/adaptive-gpu infer \
  --model models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf \
  --backend hydroxl_metal --chat --no-think --n-ctx 2048 \
  --max-tokens 64 --temp 0 --trace-ops \
  --telemetry-json /tmp/p39_mac_metal_trace.json \
  --prompt "Explain in clear engineering terms why unified memory eliminates PCIe transfers."
```

### 3.2 Linux (Intel/AMD CPU, Vulkan GPU, NVIDIA CUDA)

```bash
# Install Vulkan + optional OpenBLAS dependencies (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build libvulkan-dev mesa-vulkan-drivers \
  vulkan-tools glslc glslang-tools spirv-tools spirv-headers libshaderc-dev libopenblas-dev

# Verify all 11 GLSL shaders compile to valid SPIR-V (no warnings/errors)
for s in shaders/*.comp; do
  glslc -O "$s" -o "/tmp/$(basename "$s").spv" && spirv-val "/tmp/$(basename "$s").spv"
done

# Inspect physical Vulkan GPU (reject llvmpipe/lavapipe for GPU benchmarks!)
vulkaninfo --summary

# Build & test: Vulkan + CPU (with optional OpenBLAS CBLAS)
cmake -B build-vk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_VULKAN=ON \
  -DHETEROACCEL_ENABLE_CUDA=OFF \
  -DHETEROACCEL_ENABLE_BLAS=ON
cmake --build build-vk --parallel
ctest --test-dir build-vk --output-on-failure --parallel 4

# Build & test: CUDA (requires CUDA Toolkit 12.x + NVIDIA driver)
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_VULKAN=OFF \
  -DHETEROACCEL_ENABLE_CUDA=ON \
  -DGGML_CUDA_FORCE_CUBLAS=ON
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure --parallel 4

# Verify physical Vulkan backend (ensure actual_backend=hydroxl_vulkan and no SOFTWARE_ICD tag)
./build-vk/adaptive-gpu infer \
  --model /path/to/model.gguf --backend hydroxl_vulkan \
  --n-ctx 2048 --max-tokens 64 --temp 0 --trace-ops \
  --telemetry-json /tmp/p39_linux_vulkan_trace.json \
  --prompt "Explain in clear engineering terms why unified memory eliminates PCIe transfers."
```

### 3.3 Windows (PowerShell + MSVC — Intel/AMD CPU, Vulkan GPU, NVIDIA CUDA)

```powershell
# Ensure Vulkan SDK is installed (sets $env:VULKAN_SDK and adds glslc.exe to PATH)
vulkaninfo --summary

# Verify all 11 GLSL shaders compile to SPIR-V
Get-ChildItem shaders\*.comp | ForEach-Object {
  glslc.exe -O $_.FullName -o "$env:TEMP\$($_.Name).spv"
  if ($LASTEXITCODE -ne 0) { throw "Shader compile failed: $($_.Name)" }
}

# Build & test: CPU-only (runtime-dispatched noinline AVX2/AVX-512BW + optional CBLAS)
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release `
  -DHETEROACCEL_ENABLE_VULKAN=OFF -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-cpu --config Release --parallel
ctest --test-dir build-cpu -C Release --output-on-failure --parallel 4

# Build & test: Vulkan (copy_directory ensures all 11 .spv shaders land in Release\)
cmake -B build-vk -DHETEROACCEL_ENABLE_VULKAN=ON -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-vk --config Release --parallel
ctest --test-dir build-vk -C Release --output-on-failure --parallel 4

# Run physical Vulkan check
.\build-vk\Release\adaptive-gpu.exe infer `
  --model C:\models\model.gguf --backend hydroxl_vulkan `
  --n-ctx 2048 --max-tokens 64 --temp 0 --trace-ops `
  --telemetry-json "$env:TEMP\p39_win_vulkan_trace.json" `
  --prompt "Explain in clear engineering terms why unified memory eliminates PCIe transfers."
```

### 3.4 Required 12-Metric Cross-Platform `llama.cpp` Comparison Protocol

Every external hardware benchmark contribution must use the **identical GGUF file (SHA-256 verified)**, prompt, `n_ctx = 2048`, `max_tokens = 64`, `temperature = 0.0`, `1` cold warmup + `5` measured warm runs, and record all 12 metrics in machine-readable JSON:

1. Model load time (`ms`)
2. Prompt prefill throughput (`tok/s`)
3. Decode throughput (`tok/s`)
4. Time to first token (`TTFT`, `ms`)
5. End-to-end generation latency (`ms`)
6. Peak resident memory (`RSS`, bytes/GiB)
7. Peak GPU / driver / unified memory (`MiB`)
8. CPU utilization (`%`)
9. GPU utilization (`%`, where measurable)
10. Effective memory bandwidth (`GB/s`, active bytes per token / decode ms)
11. Backend fallback frequency (count + `SOFTWARE_ICD` check)
12. Kernel dispatch overhead (`command_buffers`, `gpu_kernel_dispatches`, `host_sync_ms`)
