# Phase 38 — Developer Ecosystem & SDK Guide

**SDK Version:** `0.36.0` (100% source & API backwards compatibility preserved; Phase 38 features added via additive C99 & C++17 extensions)  
**Headers:** `include/heteroaccel/heteroaccel.h` (C99) · `include/heteroaccel/HeteroAccel.hpp` (C++17 RAII)

---

## 1. Build Configurations

### Apple Silicon (Native Metal Enabled)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHETEROACCEL_ENABLE_METAL=ON
cmake --build build -j 12
```

### Portable CPU-Only / Non-Metal Build
```bash
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DHETEROACCEL_ENABLE_METAL=OFF \
  -DHETEROACCEL_ENABLE_VULKAN=OFF \
  -DHETEROACCEL_ENABLE_CUDA=OFF
cmake --build build-cpu -j 12
```
Both configurations compile cleanly and pass all `143/143` CTest suites. Note that under sandboxed macOS execution (`seatbelt`), `MTLCopyAllDevices()` returns no Metal devices unless executed with normal entitlements; run Metal inference and tests directly from your terminal session.

---

## 2. CLI Transparency & Benchmarking Flags

The `adaptive-gpu infer` command supports full op-level execution audit and structured telemetry output:

```bash
./build/adaptive-gpu infer \
  --model models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf \
  --backend hydroxl_metal \
  --chat --no-think \
  --n-ctx 2048 --max-tokens 64 --temp 0 \
  --prompt "Explain unified memory on Apple Silicon." \
  --trace-ops \
  --telemetry-json /tmp/telemetry.json
```

Flags:
- `--backend hydroxl_metal|metal|hydroxl_cpu|vulkan|cuda`: Explicit backend selection (or omit for automatic hardware selection).
- `--trace-ops`: Splits Metal submission per logical op and prints hardware `GPUEndTime - GPUStartTime` per op stage along with any CPU fallbacks.
- `--telemetry-json [<path>]`: Writes structured JSON telemetry (`ExecutionTransparencyReport::toJson()`) to `<path>` or stdout.

---

## 3. C99 SDK Quickstart (`include/heteroaccel/heteroaccel.h`)

Refer to `examples/c_example.c` for a complete runnable program.

```c
#include <heteroaccel/heteroaccel.h>
#include <stdio.h>
#include <string.h>

static int on_tok(const char* tok, int id, void* ud) {
    (void)id; (void)ud;
    fputs(tok, stdout);
    fflush(stdout);
    return 0; // return non-zero to cancel streaming
}

int main(void) {
    HaRuntime rt = ha_runtime_create();

    // 1. Inspect host unified memory & OS pressure
    HaSystemMemoryInfo mem;
    ha_system_memory_query(&mem);

    // 2. Query detailed hardware capabilities per registered backend
    int n = ha_backend_count(rt);
    for (int i = 0; i < n; ++i) {
        HaBackendCapabilities cap;
        if (ha_backend_get_capabilities(rt, i, &cap) == HA_OK) {
            printf("%s: unified=%d int4=%d rec_ws=%.2f GiB\n",
                   cap.id, cap.unified_memory, cap.supports_int4,
                   cap.recommended_max_working_set_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    // 3. Header-only validation & memory feasibility check (zero weight allocation)
    const char* path = "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf";
    HaValidationInfo val;
    ha_model_validate_path(path, /*use_hydroxl=*/1, &val);
    HaMemoryAssessment assess;
    ha_model_assess_memory(rt, path, /*n_ctx=*/2048, &assess);
    if (!val.valid || !assess.execution_feasible) return 1;

    // 4. Load model + create configured session
    HaError err = HA_OK;
    HaModel model = ha_model_load(rt, path, &err);
    HaSessionOptions opts = { .n_ctx = 2048, .backend_override = "hydroxl_metal", .allow_cpu_fallback = 1 };
    HaSession sess = ha_session_create_ex(model, &opts, &err);

    // 5. Stream chat-formatted output and inspect post-run telemetry
    HaInferParamsEx p = {0};
    p.prompt = "Summarize unified memory in two sentences.";
    p.max_tokens = 24;
    p.temperature = 0.0f;
    p.use_chat_template = 1;
    p.no_think = 1;
    HaResult res;
    ha_infer_stream_ex(sess, &p, on_tok, NULL, &res);

    HaExecutionTelemetry tel;
    ha_session_last_telemetry(sess, &tel, NULL, 0);
    printf("\nGPU HW: %.2f ms | Fallbacks: %llu | Resident mmap: %.2f MiB\n",
           tel.gpu_hardware_ms, (unsigned long long)tel.fallback_count,
           tel.mapped_model_resident_bytes / (1024.0 * 1024.0));

    ha_session_destroy(sess);
    ha_model_unload(model);
    ha_runtime_destroy(rt);
    return 0;
}
```

### Verified Run on Qwen3-30B-A3B (`./build/c_example`)
- **Output:** `"Unified memory allows the CPU and GPU to share the same address space, reducing the overhead of data transfers between separate memory systems"` (`24` tokens, `56.86 tok/s`, `gpu_hw=599.91 ms`, `fallbacks=0`, `swap_delta=0.00 MiB`, `2.782s` total wall time).

---

## 4. C++17 RAII SDK Quickstart (`include/heteroaccel/HeteroAccel.hpp`)

Refer to `examples/cpp_example.cpp` for a complete runnable program.

```cpp
#include <heteroaccel/HeteroAccel.hpp>
#include <iostream>

int main() {
    ha::Runtime rt;
    auto mem = rt.system_memory();
    auto val = rt.validate_model("models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf");
    auto assess = rt.assess_memory("models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", 2048);
    if (!val.valid || !assess.execution_feasible) return 1;

    ha::Runtime::SessionOptions opts;
    opts.n_ctx = 2048;
    opts.backend_override = "hydroxl_metal";
    auto session = rt.open_session("models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", opts);

    ha::Runtime::InferParamsEx params;
    params.prompt = "Summarize unified memory in two sentences.";
    params.max_tokens = 24;
    params.temperature = 0.0f;
    params.use_chat_template = true;
    params.no_think = true;

    auto res = session.infer_stream(params, [](../const std::string& tok, int) {
        std::cout << tok << std::flush;
        return true;
    });
    auto tel = session.last_telemetry(/*include_json=*/true);
    std::cout << "\nSpeed: " << res.tokens_per_second << " tok/s, fallbacks=" << tel.fallback_count << "\n";
    return 0;
}
```

### Verified Run on Qwen3-30B-A3B (`./build/cpp_example`)
- **Output:** Exact deterministic match (`24` tokens, `56.19 tok/s`, `gpu_hw=598.79 ms`, `fallbacks=0`, `2.631s` total wall time).

---

## 5. Memory Pressure Adaptation Reference

| Condition (`MemoryTelemetry::assessFeasibility`) | `execution_feasible` | `full_residency_feasible` | `recommended_prefill_batch` | Runtime Action |
|---|---:|---:|---:|---|
| `NORMAL` + `full_ws + 2 GiB <= effective_pool` | `YES` | `YES` | `32` | `POSIX_MADV_WILLNEED` + `MTLResidencySet` + 32-token batched prefill |
| `NORMAL` + tighter RAM (no 2 GiB reserve) | `YES` | `NO` | `32` | `POSIX_MADV_RANDOM`, no residency lock, batched prefill (`32`) |
| `WARNING` pressure (`<16%` headroom) | `YES` | `NO` | `8` | `POSIX_MADV_RANDOM`, caps prefill batch to `8`, lowers scratch |
| `CRITICAL` pressure & anonymous buffers won't fit | `NO` | `NO` | `0` | Clean initialization refusal with actionable diagnostic error |
