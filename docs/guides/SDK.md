# Using HeteroAccel in your own program

There is one library, `heteroaccel`, with interfaces for C, C++ and Python. Build and install it:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cmake --install build --prefix ~/heteroaccel
```

In your `CMakeLists.txt`:

```cmake
find_package(HeteroAccel REQUIRED)
target_link_libraries(my_program PRIVATE HeteroAccel::heteroaccel)
```

Configure your project with `-DCMAKE_PREFIX_PATH=$HOME/heteroaccel`.

The library chooses a backend by itself, or takes the one you name. Names: `hydroxl_cpu`, `hydroxl_metal`, `hydroxl_vulkan`, `metal` and `cuda` (both llama.cpp).

## C

```c
#include <heteroaccel/heteroaccel.h>
#include <stdio.h>

int main(void) {
    printf("HeteroAccel v%s\n", ha_version_string());
    HaRuntime rt = ha_runtime_create();

    HaSystemMemoryInfo sys_mem;
    if (ha_system_memory_query(&sys_mem) == HA_OK) {
        printf("Avail RAM: %.2f GiB (pressure=%d)\n",
               sys_mem.available_reclaimable_bytes / (1024.0 * 1024.0 * 1024.0),
               sys_mem.pressure_level);
    }

    HaError err = HA_OK;
    HaModel model = ha_model_load(rt, "model.gguf", &err);
    HaSessionOptions opts = {0};
    opts.n_ctx = 2048u;
    opts.backend_override = "hydroxl_metal"; // or NULL for automatic hardware selection
    opts.allow_cpu_fallback = 1;
    HaSession session = ha_session_create_ex(model, &opts, &err);

    HaInferParamsEx params = {0};
    params.prompt = "Explain unified memory in two sentences.";
    params.max_tokens = 64;
    params.temperature = 0.0f;
    params.use_chat_template = 1;
    params.no_think = 1;
    params.collect_op_trace = 1;

    HaResult res;
    if (ha_infer_stream_ex(session, &params, NULL, NULL, &res) == HA_OK) {
        HaExecutionTelemetry tel;
        ha_session_last_telemetry(session, &tel, NULL, 0);
        printf("[%.2f tok/s | gpu_hw=%.2f ms | fallbacks=%llu]\n%s\n",
               res.tokens_per_second, tel.gpu_hardware_ms,
               (unsigned long long)tel.fallback_count, res.output_text);
    }

    ha_session_destroy(session);
    ha_model_unload(model);
    ha_runtime_destroy(rt);
    return 0;
}
```

## C++

```cpp
#include <heteroaccel/HeteroAccel.hpp>
#include <iostream>

int main() {
    ha::Runtime rt;
    auto assess = rt.assess_memory("model.gguf", 2048);
    std::cout << assess.summary << "\n";

    ha::Runtime::SessionOptions opts;
    opts.n_ctx = 2048;
    opts.allow_cpu_fallback = true;
    auto session = rt.open_session("model.gguf", opts);

    ha::Runtime::InferParamsEx params;
    params.prompt = "Explain unified memory in two sentences.";
    params.max_tokens = 64;
    params.use_chat_template = true;
    params.no_think = true;

    ha::Result res = session.infer_stream(params, [](const std::string& token, int) {
        std::cout << token << std::flush;
        return true;
    });
    auto tel = session.last_telemetry(true); // include structured telemetry JSON
    std::cout << "\nSpeed: " << res.tokens_per_second << " tok/s | GPU HW: "
              << tel.gpu_hardware_ms << " ms | Fallbacks: " << tel.fallback_count << "\n";
    return 0;
}
```

## Python

`python/heteroaccel.py` is one file without other packages. It looks for the library in `build/`, or where `HETEROACCEL_LIB_PATH` says.

```python
import sys
sys.path.insert(0, "python")
import heteroaccel

with heteroaccel.Runtime() as runtime:
    with runtime.load_model("model.gguf") as model:
        with model.create_session() as session:
            result = session.infer("The capital of France is", max_tokens=16)
            print(result["output_text"], result["backend_used"])
```

## Good to know

- `allow_cpu_fallback` lets the library use the CPU if the GPU cannot be used. The result says if that happened. Set it to 0 if you would rather get an error.
- Return 0 or `false` from the function that receives the tokens to stop early.
- One session answers one question at a time.

Full examples: [`examples/c_example.c`](../../examples/c_example.c), [`examples/cpp_example.cpp`](../../examples/cpp_example.cpp). All functions, with comments:
[`heteroaccel.h`](../../include/heteroaccel/heteroaccel.h), [`HeteroAccel.hpp`](../../include/heteroaccel/HeteroAccel.hpp).
