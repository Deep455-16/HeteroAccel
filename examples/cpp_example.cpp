// examples/cpp_example.cpp
// Phase 23: Minimal C++ SDK Consumer Example

#include <heteroaccel/HeteroAccel.hpp>

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string model_path;
    if (const char* env_p = std::getenv("HETEROACCEL_MODEL_PATH")) {
        model_path = env_p;
    }
    std::string prompt = "Explain in two sentences why unified memory speeds up LLM inference.";
    std::string backend_override;
    int max_tokens = 24;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (a == "--backend" && i + 1 < argc) {
            backend_override = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::stoi(argv[++i]);
        } else if (!a.empty() && a[0] != '-') {
            if (model_path.empty()) model_path = a;
            else prompt = a;
        }
    }

    std::cout << "=== HeteroAccel C++17 SDK Example (v" << ha::Runtime::version() << ") ===\n";

    try {
        ha::Runtime rt;
        const auto mem = rt.system_memory();
        std::cout << std::fixed << std::setprecision(2)
                  << "System Memory: total=" << (mem.total_physical_bytes / (1024.0 * 1024.0 * 1024.0))
                  << " GiB, avail=" << (mem.available_reclaimable_bytes / (1024.0 * 1024.0 * 1024.0))
                  << " GiB, pressure=" << mem.pressure_level << "\n";

        int n_backends = rt.backend_count();
        std::cout << "Registered backends: " << n_backends << "\n";
        for (int i = 0; i < n_backends; ++i) {
            const auto cap = rt.backend_capabilities(i);
            std::cout << "  [" << i << "] " << cap.id
                      << " avail=" << (cap.available ? "YES" : "NO")
                      << " gpu=" << (cap.is_gpu ? "YES" : "NO")
                      << " unified=" << (cap.unified_memory ? "YES" : "NO")
                      << " dev=\"" << cap.name << "\"\n";
        }

        if (model_path.empty()) {
            std::cout << "No model path supplied (--model or HETEROACCEL_MODEL_PATH). Skipping inference.\n";
            return 0;
        }

        const auto val = rt.validate_model(model_path, true);
        std::cout << "Validation: valid=" << (val.valid ? "YES" : "NO")
                  << " arch=" << val.architecture
                  << " quant=" << val.quantization
                  << " chat=" << val.chat_family
                  << " size=" << (val.file_size_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";

        const auto assess = rt.assess_memory(model_path, 2048);
        std::cout << "Memory Assessment: " << assess.summary << "\n";

        ha::Runtime::SessionOptions sopts;
        sopts.n_ctx = 2048;
        sopts.backend_override = backend_override;
        sopts.allow_cpu_fallback = true;
        auto session = rt.open_session(model_path, sopts);

        ha::Runtime::InferParamsEx params;
        params.prompt = prompt;
        params.max_tokens = (max_tokens > 0) ? max_tokens : 24;
        params.temperature = 0.0f;
        params.use_chat_template = true;
        params.no_think = true;

        std::cout << "Streaming inference:\n";
        ha::Result res = session.infer_stream(params, [](const std::string& token_text, int) {
            std::cout << token_text << std::flush;
            return true;
        });
        std::cout << "\n";

        std::cout << "Tokens generated: " << res.n_output_tokens
                  << " (prompt=" << res.n_prompt_tokens << ") | Speed: "
                  << res.tokens_per_second << " tok/s | Backend: "
                  << res.backend_used << " (GPU=" << (res.gpu_used ? "YES" : "NO") << ")\n";

        const auto tel = session.last_telemetry(false);
        std::cout << "Telemetry: pipeline=" << tel.pipeline_mode
                  << " gpu_hw=" << tel.gpu_hardware_ms << " ms"
                  << " (prefill=" << tel.prefill_gpu_hardware_ms
                  << " ms decode=" << tel.decode_gpu_hardware_ms << " ms)"
                  << " host_sync=" << tel.host_sync_overhead_ms << " ms"
                  << " mmap_res=" << (tel.mapped_model_resident_bytes / (1024.0 * 1024.0)) << " MiB"
                  << " driver_alloc=" << (tel.metal_driver_allocated_bytes / (1024.0 * 1024.0)) << " MiB"
                  << " fallbacks=" << tel.fallback_count << "\n";

        return 0;
    } catch (const ha::Exception& e) {
        std::cerr << "HeteroAccel exception: " << e.what()
                  << " (code: " << ha_error_string(e.code()) << ")\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Standard exception: " << e.what() << "\n";
        return 1;
    }
}
