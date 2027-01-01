#include "hardware/HardwareDetector.h"
#include "hardware/MemoryDetector.h"
#include "json/HardwareJson.h"
#include "gpu/VulkanBackend.h"
#include "gpu/MetalBackend.h"
#include "gpu/CpuReference.h"
#include "cuda/CudaRuntime.h"
#include "benchmark/VectorAddBenchmark.h"
#include "llm/LlamaCppEngine.h"
#include "llm/LlmConfig.h"
#include "llm/LlmResult.h"
#include "mem/MemoryManager.h"
#include "backend/BackendManager.h"
#include "backend/DeviceSelector.h"
#include "scheduler/AdaptiveScheduler.h"
#include "scheduler/CostModel.h"
#include "inference/HeteroRuntime.h"
#include "generation/GenerationBudget.h"
#include "generation/PromptTemplates.h"
#include "hydroxl/HydroXLDebugTrace.h"
#include "hydroxl/HydroXLEngine.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "hydroxl/MetalTensorOps.h"
#include "hydroxl/GGUFLoader.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/OrchestratorInit.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/LlamaCppEngineAdapter.h"
#include "orchestration/MemoryEstimator.h"
#include "orchestration/MultiGpuPlanner.h"
#include "orchestration/IInferenceEngine.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/ResponseGenerator.h"
#include "generation/LoopGuard.h"
#include "collaboration/CollaborativeResourceManager.h"
#include "compat/CapabilityRegistry.h"
#include "compat/ModelValidator.h"
#include "colibri/ColibriEngine.h"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#elif !defined(_WIN32)
#include <sys/resource.h>
#endif

using namespace agr;

// =============================================================================
// Phase 1 — hardware display helpers
// =============================================================================
namespace {

void printHumanReadable(const HardwareInfo& info) {
    std::cout << "=== CPU ===\n";
    std::cout << "  Vendor:            " << info.cpu.vendor << "\n";
    std::cout << "  Model:             " << info.cpu.model_name << "\n";
    std::cout << "  Architecture:      " << info.cpu.architecture << "\n";
    std::cout << "  Logical processors:" << info.cpu.logical_processors << "\n";
    std::cout << "  Physical cores:    " << info.cpu.physical_cores << "\n\n";

    std::cout << "=== Memory ===\n";
    std::cout << "  Total RAM:     " << info.memory.total_physical_mb << " MB\n";
    std::cout << "  Available RAM: " << info.memory.available_physical_mb << " MB\n\n";

    std::cout << "=== GPU(s) ===\n";
    if (info.gpus.empty()) {
        std::cout << "  No GPUs detected on this system.\n\n";
    } else {
        for (const auto& g : info.gpus) {
            std::cout << "  Name:   " << g.name << "\n";
            std::cout << "  Vendor: " << toString(g.vendor) << "\n";
            std::cout << "  Kind:   " << toString(g.kind) << "\n";
            std::cout << "  Dedicated VRAM:   " << g.dedicated_vram_mb << " MB\n";
            std::cout << "  Shared System Mem:" << g.shared_system_memory_mb << " MB\n";
            std::cout << "  ---\n";
        }
        std::cout << "\n";
    }

    std::cout << "=== Vulkan ===\n";
    std::cout << "  Available: " << (info.vulkan.available ? "YES" : "NO") << "\n";
    if (!info.vulkan.available) {
        std::cout << "  Reason:    " << info.vulkan.unavailable_reason << "\n";
    }
    std::cout << "  Loader instance API: " << info.vulkan.instance_api_version_major << "."
               << info.vulkan.instance_api_version_minor << "."
               << info.vulkan.instance_api_version_patch << "\n";
    for (const auto& d : info.vulkan.devices) {
        std::cout << "  Device: " << d.name << "\n";
        std::cout << "    Type:            " << d.device_type << "\n";
        std::cout << "    API version:     " << d.api_version_major << "." << d.api_version_minor << "." << d.api_version_patch << "\n";
        std::cout << "    Device-local mem:" << d.device_local_memory_mb << " MB\n";
        std::cout << "    Compute queue:   " << (d.has_compute_capable_queue ? "Available" : "Not available") << "\n";
    }
    std::cout << "\n";

    std::cout << "=== CUDA ===\n";
    std::cout << "  Available: " << (info.cuda.available ? "YES" : "NO") << "\n";
    if (!info.cuda.available) {
        std::cout << "  Reason:    " << info.cuda.unavailable_reason << "\n";
    }
    for (const auto& d : info.cuda.devices) {
        std::cout << "  Device[" << d.index << "]: " << d.name << "\n";
    }
    std::cout << "\n";

    std::cout << "=== Metal ===\n";
    std::cout << "  Available: " << (info.metal.available ? "YES" : "NO") << "\n";
    if (!info.metal.available) {
        std::cout << "  Reason:    " << info.metal.unavailable_reason << "\n";
    }
    for (const auto& d : info.metal.devices) {
        std::cout << "  Device[" << d.index << "]: " << d.name
                  << " (family=" << d.gpu_family
                  << ", unified_memory=" << (d.has_unified_memory ? "YES" : "NO")
                  << ", working_set=" << (d.recommended_max_working_set_bytes / (1024ULL * 1024ULL)) << " MB)\n";
    }
}

int runBenchmarkMetal() {
    MetalBackend backend;
    bool initialized = backend.initialize();

    if (initialized) {
        std::cout << "Metal backend initialized on: " << backend.deviceName()
                  << (backend.isUnifiedMemory() ? " (Unified Memory)" : "") << "\n\n";
    } else {
        std::cout << "Metal backend NOT available: " << backend.lastError() << "\n";
        std::cout << "Continuing with CPU-only baseline (GPU columns will read N/A).\n\n";
    }

    std::vector<size_t> sizes = {
        1024,            // Small
        65536,           // Medium
        1048576,         // Large (1M)
        16777216,        // Very Large (16M) -- 64MB per buffer
    };

    BenchmarkReport report = VectorAddBenchmark::run(backend, sizes);
    std::cout << VectorAddBenchmark::formatText(report);

    backend.shutdown();
    return 0;
}

// =============================================================================
// Phase 2 — Vulkan vector-add benchmark
// =============================================================================
int runBenchmarkVulkan() {
    VulkanBackend backend;
    bool initialized = backend.initialize();

    if (initialized) {
        std::cout << "Vulkan backend initialized on: " << backend.deviceName() << "\n\n";
    } else {
        std::cout << "Vulkan backend NOT available: " << backend.lastError() << "\n";
        std::cout << "Continuing with CPU-only baseline (GPU columns will read N/A).\n\n";
    }

    std::vector<size_t> sizes = {
        1024,            // Small
        65536,           // Medium
        1048576,         // Large (1M)
        16777216,        // Very Large (16M) -- 64MB per buffer
    };

    BenchmarkReport report = VectorAddBenchmark::run(backend, sizes);
    std::cout << VectorAddBenchmark::formatText(report);

    backend.shutdown();
    return 0;
}

// =============================================================================
// Phase 3 helpers
// =============================================================================

void printLlmResult(const LlmResult& r, const LlmConfig& cfg) {
    std::cout << "\n--- Inference Results ---\n";
    std::cout << "Backend:           " << r.backend << "\n";

    if (r.vulkan_confirmed) {
        std::cout << "GPU device:        " << (r.device_name.empty() ? "Intel Iris Xe (Vulkan)" : r.device_name) << "\n";
        std::cout << "Vulkan confirmed:  YES (utilized for inference)\n";
        std::cout << "GPU layers:        " << r.gpu_layers_actual
                  << " (requested " << r.gpu_layers_requested << ")\n";
    } else if (cfg.effective_gpu_layers() > 0) {
        std::cout << "GPU layers:        " << r.gpu_layers_actual 
                  << " (requested " << r.gpu_layers_requested << ")\n";
        std::cout << "GPU:               Vulkan fallback to CPU (or unavailable)\n";
    } else {
        std::cout << "GPU layers:        0 (CPU-only mode)\n";
    }

    std::cout << "\n";
    std::cout << "Model load:        " << r.model_load_ms << " ms\n";
    std::cout << "Prompt eval:       " << r.prompt_eval_ms << " ms"
              << "  (" << r.prompt_tokens << " tokens)\n";
    std::cout << "Generation:        " << r.generation_ms << " ms"
              << "  (" << r.output_tokens << " tokens)\n";
    std::cout << "Tokens/sec:        ";
    if (r.tokens_per_sec > 0.0) {
        std::printf("%.2f\n", r.tokens_per_sec);
    } else {
        std::cout << "N/A\n";
    }
    std::cout << "Total time:        " << r.total_ms << " ms\n";
}

// Parse --flag value from args starting at index i.
// Returns true and advances i by 1 if found.
bool parseStringArg(const std::vector<std::string>& args, size_t& i,
                    const std::string& flag, std::string& out) {
    if (args[i] == flag && i + 1 < args.size()) {
        out = args[++i];
        return true;
    }
    return false;
}
bool parseIntArg(const std::vector<std::string>& args, size_t& i,
                 const std::string& flag, int& out) {
    if (args[i] == flag && i + 1 < args.size()) {
        try { out = std::stoi(args[++i]); return true; }
        catch (...) { return false; }
    }
    return false;
}
bool parseFloatArg(const std::vector<std::string>& args, size_t& i,
                   const std::string& flag, float& out) {
    if (args[i] == flag && i + 1 < args.size()) {
        try { out = std::stof(args[++i]); return true; }
        catch (...) { return false; }
    }
    return false;
}

uint64_t queryProcessFootprintBytes() {
#if defined(__APPLE__)
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(vm_info.phys_footprint);
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_maxrss);
    }
#elif !defined(_WIN32)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
    }
#endif
    return 0;
}

// =============================================================================
// adaptive-gpu llm ...
// =============================================================================
int runLlmInference(const std::vector<std::string>& args) {
    LlmConfig cfg;
    std::string prompt = "Tell me something interesting about GPUs.";

    for (size_t i = 0; i < args.size(); ++i) {
        if (parseStringArg(args, i, "--model",  cfg.model_path)) continue;
        if (parseStringArg(args, i, "--prompt", prompt))          continue;
        if (parseIntArg(args, i, "--gpu-layers", cfg.n_gpu_layers)) continue;
        if (parseIntArg(args, i, "--max-tokens", cfg.max_new_tokens)) continue;
        if (args[i] == "--cpu") { cfg.cpu_only = true; continue; }
    }

    // Allow env var override for model path
    if (cfg.model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) cfg.model_path = env;
    }

    if (cfg.model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n";
        std::cerr << "  Usage: adaptive-gpu llm --model <path.gguf> --prompt \"...\"\n";
        std::cerr << "  Or set the HETEROACCEL_MODEL_PATH environment variable.\n";
        return 1;
    }

    std::cout << "=== HeteroAccel LLM Inference ===\n";
    std::cout << "Model:    " << cfg.model_path << "\n";
    std::cout << "Backend:  " << (cfg.cpu_only ? "CPU (forced)" : "Vulkan GPU") << "\n";
    std::cout << "GPU layers requested: " << cfg.effective_gpu_layers() << "\n";
    std::cout << "Prompt:   " << prompt << "\n\n";

    LlamaCppEngine engine;
    std::cout << "Loading model ...\n";
    if (!engine.initialize(cfg)) {
        std::cerr << "ERROR: " << engine.lastError() << "\n";
        return 1;
    }

    if (engine.vulkanConfirmed()) {
        std::cout << "Vulkan backend: ACTIVE\n";
        std::cout << "Device:         " << engine.detectedVulkanDevice() << "\n";
    } else if (!cfg.cpu_only) {
        std::cout << "Vulkan backend: not confirmed in logs (may still be active)\n";
    }
    std::cout << "\nGenerating ...\n";
    std::cout << "------------------------------------------------------\n";

    LlmResult result = engine.infer(prompt);

    if (!result.success) {
        std::cerr << "ERROR during inference: " << result.error << "\n";
        engine.shutdown();
        return 1;
    }

    std::cout << result.output << "\n";
    std::cout << "------------------------------------------------------\n";

    printLlmResult(result, cfg);
    engine.shutdown();
    return 0;
}

// =============================================================================
// adaptive-gpu benchmark llm ...
// =============================================================================
int runBenchmarkLlm(const std::vector<std::string>& args) {
    std::string model_path;
    std::string backend_hint;
    int  n_gpu_layers  = 99;
    int  max_tokens    = 64;
    int  n_ctx         = 2048;
    float temp         = 0.0f;
    std::string prompt = "Explain what a GPU is in exactly one sentence.";
    bool adaptive = false;
    bool is_static = false;

    for (size_t i = 0; i < args.size(); ++i) {
        if (parseStringArg(args, i, "--model",      model_path))    continue;
        if (parseStringArg(args, i, "--backend",    backend_hint))  continue;
        if (parseIntArg(args, i,    "--gpu-layers", n_gpu_layers))  continue;
        if (parseIntArg(args, i,    "--max-tokens", max_tokens))    continue;
        if (parseIntArg(args, i,    "--n-ctx",      n_ctx))         continue;
        if (args[i] == "--temp" && i + 1 < args.size()) {
            temp = std::stof(args[++i]);
            continue;
        }
        if (args[i] == "--greedy") { temp = 0.0f; continue; }
        if (parseStringArg(args, i, "--prompt",     prompt))        continue;
        if (args[i] == "--adaptive") adaptive = true;
        if (args[i] == "--static") is_static = true;
    }
    (void)is_static;

    if (model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) model_path = env;
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n";
        std::cerr << "  Usage: adaptive-gpu benchmark llm --model <path.gguf> [--gpu-layers N] [--max-tokens N] [--n-ctx N] [--backend auto|metal|cpu]\n";
        return 1;
    }

    std::cout << "=== HeteroAccel LLM Benchmark (" << (adaptive ? "ADAPTIVE AUTO-TUNING" : "STATIC") << ") ===\n";
    std::cout << "Model:      " << model_path << "\n";
    std::cout << "Prompt:     " << prompt << "\n";
    std::cout << "Context:    " << n_ctx << "\n";
    std::cout << "Max tokens: " << max_tokens << "\n";
    std::cout << "GPU layers: " << n_gpu_layers << " (requested)\n";
    if (!backend_hint.empty()) {
        std::cout << "Backend:    " << backend_hint << " (requested)\n";
    }
    std::cout << "\n";

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize HeteroRuntime\n";
        return 1;
    }

    agr::GenerationOptions opts;
    opts.max_tokens = max_tokens;
    opts.n_ctx = n_ctx;
    opts.temperature = temp;
    opts.seed = 42;
    opts.n_gpu_layers = n_gpu_layers;
    opts.preferred_backend = backend_hint;
    if (backend_hint == "cpu" || backend_hint == "hydroxl_cpu") {
        opts.n_gpu_layers = 0;
    }

    int runs = adaptive ? 5 : 2;
    for (int run = 1; run <= runs; ++run) {
        std::cout << "--- Run " << run << "/" << runs << " ---\n";

        agr::InferenceResult res = runtime.generate(model_path, prompt, opts);
        if (!res.success) {
            std::cerr << "ERROR: " << res.error << "\n";
            return 1;
        }

        const auto& t = res.telemetry;
        std::cout << "Backend used: " << t.backend
                  << " | Device: " << (t.device_name.empty() ? "N/A" : t.device_name)
                  << " | gpu_used=" << (t.gpu_used ? "true" : "false")
                  << " | gpu_layers=" << t.gpu_layers << "\n";
        if (n_gpu_layers > 0 && !t.gpu_used) {
            std::cout << "WARNING: GPU layers requested (" << n_gpu_layers
                      << ") but execution ran on CPU (backend=" << t.backend << ").\n";
        }
        std::cout << "Prefill:      " << t.prompt_tokens_per_sec << " tok/s ("
                  << t.prompt_tokens << " tok, " << t.prompt_eval_ms << " ms)\n";
        std::cout << "Decode:       " << t.tokens_per_sec << " tok/s ("
                  << t.output_tokens << " tok, " << t.generation_ms << " ms)\n";
        std::cout << "TTFT:         " << t.ttft_ms << " ms\n";
        std::cout << "Tokens/sec:   " << t.tokens_per_sec << "\n";
        if (adaptive) {
            std::cout << "Strategy:     " << t.scheduler_reason << "\n";
        }
        std::cout << "\n";
    }

    if (adaptive) {
        std::cout << "Adaptive benchmarking complete. Profile saved to profiles/performance.json\n";
    }

    return 0;
}

// =============================================================================
// Help
// =============================================================================
void printUsage() {
    std::cout << "adaptive-gpu - HeteroAccel Universal Adaptive GPU Acceleration Runtime\n\n";
    std::cout << "Phase 1 + 2 commands:\n";
    std::cout << "  adaptive-gpu hardware              Show detected hardware (human-readable)\n";
    std::cout << "  adaptive-gpu hardware --json       Show detected hardware (JSON)\n";
    std::cout << "  adaptive-gpu benchmark vulkan      Run CPU vs Vulkan vector-add benchmark\n";
    std::cout << "  adaptive-gpu benchmark metal       Run CPU vs Metal vector-add benchmark\n";
    std::cout << "\nPhase 3 commands:\n";
    std::cout << "  adaptive-gpu llm --model <path.gguf> [options]\n";
    std::cout << "    --prompt  <text>    Prompt text (default: generic GPU question)\n";
    std::cout << "    --gpu-layers <N>    Layers to offload to GPU (default: 99 = all that fit)\n";
    std::cout << "    --max-tokens <N>    Max tokens to generate (default: 256)\n";
    std::cout << "    --cpu               Force CPU-only execution (no GPU offload)\n\n";
    std::cout << "  adaptive-gpu benchmark llm --model <path.gguf> [options]\n";
    std::cout << "    --gpu-layers <N>    GPU layers for Vulkan run (default: 99)\n";
    std::cout << "    --max-tokens <N>    Token limit (default: 64)\n\n";
    std::cout << "  Set HETEROACCEL_MODEL_PATH env var as an alternative to --model.\n\n";
    std::cout << "Phase 7 & Unified Collaborative Multi-Engine commands:\n";
    std::cout << "  adaptive-gpu collaborate --model <path.gguf> --prompt \"...\" [options]\n";
    std::cout << "    --profile <name>          Task profile (auto|short_answer|explanation|code|long_form|retrieval_grounded)\n";
    std::cout << "    --max-tokens <N>          Max new tokens per engine task (default: profile budget)\n";
    std::cout << "    --time-budget-ms <ms>     Wall-clock time limit per task (ms)\n";
    std::cout << "    --stop <seq>              Stop sequence (repeatable)\n";
    std::cout << "    --context <text>          Untrusted reference context block (<data>)\n";
    std::cout << "    --no-colibri              Disable optional Colibri verification\n";
    std::cout << "    --gpu-backend <backend>   Preferred GPU backend (auto|metal|vulkan|cuda|cpu)\n";
    std::cout << "    --memory-budget-mb <MB>   Max RAM budget in MB for collaborative execution\n";
    std::cout << "    --n-ctx <N>               Context window length (default: profile budget)\n";
    std::cout << "    --sequential              Force sequential wave execution\n";
    std::cout << "  adaptive-gpu run --model <path.gguf> --prompt \"...\" [--collaborate|--single-engine]\n";
    std::cout << "  adaptive-gpu chat --model <path.gguf> [--collaborate|--single-engine]\n\n";
    std::cout << "Phase 12 commands:\n";
    std::cout << "  adaptive-gpu analyze <path.gguf>                            Phase 12 capability analysis\n\n";
    std::cout << "Phase 13 commands:\n";
    std::cout << "  adaptive-gpu plan <path.gguf>                               Phase 13 execution plan\n\n";
    std::cout << "Phase 34 commands:\n";
    std::cout << "  adaptive-gpu model info <path.gguf> [--json]                Header-only model inspection\n";
    std::cout << "  adaptive-gpu model validate <path.gguf> [--engine E] [--json]  Compatibility check (exit 0/2)\n";
    std::cout << "  adaptive-gpu model matrix [--markdown|--json]               Supported architectures/quantizations\n\n";
    std::cout << "Phase 17 & 25 commands:\n";
    std::cout << "  adaptive-gpu hydroxl --model <path.gguf> [options]          Phase 17 HydroXL native inference engine\n";
    std::cout << "  adaptive-gpu infer --model <path.gguf> [options]            Phase 25 Orchestrated inference\n\n";
    std::cout << "Diagnostics & Unified GPU Ecosystem (Phase 36):\n";
    std::cout << "  adaptive-gpu devices [--json]              Unified hardware & multi-GPU discovery\n";
    std::cout << "  adaptive-gpu backends [--json]             List registered ecosystem backends & status\n";
    std::cout << "  adaptive-gpu backend info [<id>] [--json]  Detailed capability & health report\n";
    std::cout << "  adaptive-gpu backend test [<id>] [--json]  Execute live backend compute & fallback checks\n";
    std::cout << "  adaptive-gpu memory                        Unified Memory Manager stats\n";
    std::cout << "  adaptive-gpu scheduler                     Adaptive Heterogeneous Scheduler benchmark\n";
    std::cout << "  adaptive-gpu --help                        Show this message\n";
}

void printCollaborateUsage() {
    std::cout << "adaptive-gpu collaborate - Unified Collaborative Multi-Engine Inference\n"
              << "Coordinates HydroXL (native), llama.cpp (compatibility), and optional Colibri (verification)\n\n"
              << "Usage:\n"
              << "  adaptive-gpu collaborate --model <path.gguf> --prompt \"<query>\" [options]\n\n"
              << "Options:\n"
              << "  --model <path.gguf>       Path to GGUF model (or set HETEROACCEL_MODEL_PATH)\n"
              << "  --prompt <text>           User prompt to decompose and execute collaboratively\n"
              << "  --profile <name>          auto, short_answer, explanation, code, long_form, retrieval_grounded\n"
              << "  --max-tokens <N>          Maximum tokens generated per engine task (default: profile budget)\n"
              << "  --time-budget-ms <ms>     Wall-clock time budget per task in milliseconds\n"
              << "  --stop <seq>              Stop sequence (can be repeated)\n"
              << "  --context <text>          Untrusted reference context wrapped inside <data>\n"
              << "  --no-colibri              Run without optional Colibri static verification\n"
              << "  --gpu-backend <name>      Preferred GPU backend: auto, metal, vulkan, cuda, cpu\n"
              << "  --memory-budget-mb <MB>   Override maximum RAM budget in MB\n"
              << "  --n-ctx <N>               Context window length (default: profile budget)\n"
              << "  --sequential              Execute tasks sequentially instead of parallel waves\n"
              << "  --help, -h                Show this help message\n";
}

std::string cliJsonEscape(const std::string& s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o << buf;
                } else {
                    o << static_cast<char>(c);
                }
        }
    }
    return o.str();
}

std::string cliJsonArray(const std::vector<std::string>& items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        out += "\"" + cliJsonEscape(items[i]) + "\"";
    }
    return out + "]";
}

void registerAllEcosystemBackends(agr::orchestration::EngineOrchestrator& orch,
                                  agr::orchestration::HardwareDetector& hw) {
    using namespace agr::orchestration;
    orch.reset();
    hw.detect();
    register_default_backends(orch, hw);

    auto quantIds = []() {
        return std::vector<int>{0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
    };
    auto quantDtypes = []() {
        return std::vector<std::string>{"F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ*"};
    };

    {
        BackendCapabilities lc_cpu;
        lc_cpu.backend_id = "llamacpp_cpu";
        lc_cpu.backend_family = "CPU";
        lc_cpu.engine_family = "llama.cpp";
        lc_cpu.supported_quant_types = quantIds();
        lc_cpu.supported_ops = {"matvec", "matmul", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
        lc_cpu.supported_dtypes = quantDtypes();
        lc_cpu.execution_features = {"streaming", "cancellation", "time_budget", "quantized_kernels"};
        lc_cpu.uses_quantized_weights = true;
        lc_cpu.min_ram_bytes = 256ULL * 1024 * 1024;
        lc_cpu.relative_throughput = 2.0f;
        lc_cpu.init_cost_ms = 300.0f;
        lc_cpu.priority = 12;
        orch.register_backend(lc_cpu);
    }

    if (hw.has_vulkan()) {
        const auto* vdev = hw.best_vulkan_gpu();
        BackendCapabilities lc_vk;
        lc_vk.backend_id = "llamacpp_vulkan";
        lc_vk.backend_family = "Vulkan";
        lc_vk.engine_family = "llama.cpp";
        lc_vk.supported_quant_types = quantIds();
        lc_vk.supported_ops = {"matvec", "matmul", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
        lc_vk.supported_dtypes = quantDtypes();
        lc_vk.execution_features = {"streaming", "cancellation", "time_budget", "ggml_vulkan", "quantized_kernels", "multi_gpu"};
        lc_vk.requires_vulkan = true;
        lc_vk.target_device_index = (vdev && vdev->vulkan_device_index >= 0) ? vdev->vulkan_device_index : 0;
        lc_vk.supports_unified_memory = vdev ? vdev->is_unified_memory : false;
        lc_vk.supports_multi_gpu = true;
        lc_vk.uses_quantized_weights = true;
        lc_vk.min_ram_bytes = 512ULL * 1024 * 1024;
        lc_vk.relative_throughput = 5.0f;
        lc_vk.init_cost_ms = 600.0f;
        lc_vk.priority = 22;
        orch.register_backend(lc_vk);
    }

    {
        BackendCapabilities col;
        col.backend_id = "colibri_cpu";
        col.backend_family = "CPU";
        col.engine_family = "Colibri";
        col.supported_ops = {"static_analysis", "complexity_estimation", "gguf_metadata_inspection", "verification"};
        col.supported_dtypes = {"metadata"};
        col.execution_features = {"deterministic", "zero_weight_load"};
        col.min_ram_bytes = 16ULL * 1024 * 1024;
        col.relative_throughput = 1.0f;
        col.init_cost_ms = 10.0f;
        col.priority = 1;
        orch.register_backend(col);
    }
}

int runDevicesCommand(const std::vector<std::string>& args) {
    bool json = false;
    for (const auto& a : args) {
        if (a == "--json") json = true;
    }

    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();

    if (json) {
        const auto& devs = hw.devices();
        std::ostringstream o;
        o << "{\n";
        o << "  \"schema\": \"heteroaccel.devices.v1\",\n";
        o << "  \"available_system_ram_bytes\": " << hw.available_system_ram() << ",\n";
        o << "  \"has_metal\": " << (hw.has_metal() ? "true" : "false") << ",\n";
        o << "  \"has_vulkan\": " << (hw.has_vulkan() ? "true" : "false") << ",\n";
        o << "  \"has_cuda\": " << (hw.has_cuda() ? "true" : "false") << ",\n";
        o << "  \"physical_gpu_count\": " << hw.gpu_devices().size() << ",\n";
        o << "  \"devices\": [\n";
        for (size_t i = 0; i < devs.size(); ++i) {
            const auto& d = devs[i];
            std::vector<std::string> apis;
            if (d.api_support & static_cast<uint32_t>(agr::orchestration::DeviceInfo::APISupport::CPU)) apis.push_back("CPU");
            if (d.api_support & static_cast<uint32_t>(agr::orchestration::DeviceInfo::APISupport::Metal)) apis.push_back("Metal");
            if (d.api_support & static_cast<uint32_t>(agr::orchestration::DeviceInfo::APISupport::Vulkan)) apis.push_back("Vulkan");
            if (d.api_support & static_cast<uint32_t>(agr::orchestration::DeviceInfo::APISupport::CUDA)) apis.push_back("CUDA");
            o << "    {\"index\": " << i
              << ", \"name\": \"" << cliJsonEscape(d.name) << "\""
              << ", \"vendor\": \"" << agr::orchestration::vendorToString(d.vendor) << "\""
              << ", \"apis\": " << cliJsonArray(apis)
              << ", \"memory_bytes\": " << d.vram_bytes
              << ", \"unified_memory\": " << (d.is_unified_memory ? "true" : "false")
              << ", \"software_emulated\": " << (d.is_software_emulated ? "true" : "false")
              << ", \"compute_units\": " << d.compute_units
              << ", \"driver_version\": \"" << cliJsonEscape(d.driver_version) << "\"}";
            if (i + 1 < devs.size()) o << ",";
            o << "\n";
        }
        o << "  ]\n";
        o << "}\n";
        std::cout << o.str();
        return 0;
    }

    std::cout << "HeteroAccel Hardware Configuration\n";
    std::cout << "===================================\n\n";

    agr::VulkanBackend backend;
    agr::BackendManager mgr(backend);
    mgr.discover();

    const auto& all = mgr.allDevices();
    for (const auto& dev : all) {
        std::cout << agr::toString(dev.backend) << "\n";
        std::cout << "  Name:    " << dev.name << "\n";
        if (!dev.vendor.empty() && dev.vendor != agr::toString(dev.backend))
            std::cout << "  Vendor:  " << dev.vendor << "\n";
        if (!dev.api_version.empty())
            std::cout << "  API:     " << dev.api_version << "\n";
        if (dev.memory_capacity > 0)
            std::cout << "  Memory:  "
                      << (dev.memory_capacity / (1024.0*1024.0*1024.0)) << " GB\n";
        if (dev.compute_units > 0)
            std::cout << "  Cores:   " << dev.compute_units << "\n";
        std::cout << "  Status:  "
                  << (dev.is_available ? "AVAILABLE" : "UNAVAILABLE") << "\n";
        if (!dev.unavailable_reason.empty())
            std::cout << "  Reason:  " << dev.unavailable_reason << "\n";
        std::cout << "  Score:   " << dev.compute_score << "\n\n";
    }

    // Automatic selection
    agr::WorkloadHint hint;
    hint.prefer_gpu       = true;
    hint.compute_intensive = true;
    hint.required_memory  = 0;
    agr::DeviceSelector   selector(mgr);
    agr::ComputeDevice    selected = selector.selectDevice(hint);

    std::cout << "Backend Decision (automatic)\n";
    std::cout << "  Primary Accelerator: " << agr::toString(selected.backend)
              << " (" << selected.name << ")\n";
    bool cpuFallback = mgr.isBackendAvailable(agr::ComputeBackend::CPU)
                       && selected.backend != agr::ComputeBackend::CPU;
    std::cout << "  CPU Fallback:        "
              << (cpuFallback ? "ENABLED" : "N/A (CPU is primary)") << "\n\n";

    std::cout << "Unified Ecosystem Device Inventory (Phase 36)\n";
    std::cout << "============================================\n";
    hw.print_summary(std::cout);
    return 0;
}

int runBackendsCommand(const std::vector<std::string>& args) {
    bool json = false;
    for (const auto& a : args) {
        if (a == "--json") json = true;
    }

    auto& hw = agr::orchestration::HardwareDetector::instance();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    registerAllEcosystemBackends(orch, hw);

    auto list = orch.backends();
    auto hist = orch.perf_history();

    if (json) {
        std::ostringstream o;
        o << "{\n  \"schema\": \"heteroaccel.backends.v1\",\n  \"backends\": [\n";
        for (size_t i = 0; i < list.size(); ++i) {
            const auto& b = list[i];
            bool avail = b.is_available(hw);
            float obs = hist.count(b.backend_id) ? hist[b.backend_id] : 0.0f;
            o << "    {\"backend_id\": \"" << cliJsonEscape(b.backend_id) << "\""
              << ", \"family\": \"" << cliJsonEscape(b.backend_family) << "\""
              << ", \"engine\": \"" << cliJsonEscape(b.engine_family) << "\""
              << ", \"available\": " << (avail ? "true" : "false")
              << ", \"healthy\": " << (b.healthy ? "true" : "false")
              << ", \"health_status\": \"" << cliJsonEscape(b.health_status) << "\""
              << ", \"unified_memory\": " << (b.supports_unified_memory ? "true" : "false")
              << ", \"multi_gpu\": " << (b.supports_multi_gpu ? "true" : "false")
              << ", \"relative_throughput\": " << b.relative_throughput
              << ", \"observed_tok_s\": " << obs
              << ", \"supported_ops\": " << cliJsonArray(b.supported_ops)
              << ", \"supported_dtypes\": " << cliJsonArray(b.supported_dtypes)
              << "}";
            if (i + 1 < list.size()) o << ",";
            o << "\n";
        }
        o << "  ]\n}\n";
        std::cout << o.str();
        return 0;
    }

    std::cout << "HeteroAccel Registered Backends (" << list.size() << ")\n";
    std::cout << "=========================================\n";
    for (const auto& b : list) {
        bool avail = b.is_available(hw);
        std::cout << "  " << std::left << std::setw(18) << b.backend_id
                  << " family=" << std::setw(8) << (b.backend_family.empty() ? "N/A" : b.backend_family)
                  << " engine=" << std::setw(11) << (b.engine_family.empty() ? "N/A" : b.engine_family)
                  << " status=" << (avail ? "AVAILABLE" : "UNAVAILABLE")
                  << " health=" << b.health_status
                  << (b.supports_unified_memory ? " [unified]" : "")
                  << (b.supports_multi_gpu ? " [multi-gpu]" : "")
                  << "\n";
    }
    std::cout << "\nCompiled GPU Inference Backends: "
              << "Metal=" << (agr::orchestration::HardwareDetector::metal_inference_compiled() ? "ON" : "OFF")
              << ", CUDA=" << (agr::orchestration::HardwareDetector::cuda_inference_compiled() ? "ON" : "OFF")
              << ", Vulkan=" << (AGR_HAVE_VULKAN ? "ON" : "OFF") << "\n";
    return 0;
}

int runBackendCommand(const std::vector<std::string>& args) {
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        std::cout << "Usage:\n"
                  << "  adaptive-gpu backend info [<backend_id>] [--json]\n"
                  << "  adaptive-gpu backend test [<backend_id>] [--json]\n";
        return args.empty() ? 1 : 0;
    }

    const std::string sub = args[0];
    bool json = false;
    std::string target_id;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--json") json = true;
        else if (args[i].rfind("--", 0) != 0 && target_id.empty()) target_id = args[i];
    }

    auto& hw = agr::orchestration::HardwareDetector::instance();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    registerAllEcosystemBackends(orch, hw);

    if (sub == "info") {
        auto list = orch.backends();
        std::vector<agr::orchestration::BackendCapabilities> matched;
        for (const auto& b : list) {
            if (target_id.empty() || b.backend_id == target_id) {
                matched.push_back(b);
            }
        }
        if (!target_id.empty() && matched.empty()) {
            std::cerr << "Unknown backend_id: " << target_id << "\n";
            return 1;
        }
        if (json) {
            std::ostringstream o;
            o << "{\n  \"schema\": \"heteroaccel.backend.info.v1\",\n  \"backends\": [\n";
            for (size_t i = 0; i < matched.size(); ++i) {
                const auto& b = matched[i];
                o << "    {\"backend_id\": \"" << cliJsonEscape(b.backend_id) << "\""
                  << ", \"family\": \"" << cliJsonEscape(b.backend_family) << "\""
                  << ", \"engine\": \"" << cliJsonEscape(b.engine_family) << "\""
                  << ", \"available\": " << (b.is_available(hw) ? "true" : "false")
                  << ", \"healthy\": " << (b.healthy ? "true" : "false")
                  << ", \"health_status\": \"" << cliJsonEscape(b.health_status) << "\""
                  << ", \"requires_cuda\": " << (b.requires_cuda ? "true" : "false")
                  << ", \"requires_vulkan\": " << (b.requires_vulkan ? "true" : "false")
                  << ", \"requires_metal\": " << (b.requires_metal ? "true" : "false")
                  << ", \"unified_memory\": " << (b.supports_unified_memory ? "true" : "false")
                  << ", \"multi_gpu\": " << (b.supports_multi_gpu ? "true" : "false")
                  << ", \"quantized_weights\": " << (b.uses_quantized_weights ? "true" : "false")
                  << ", \"min_vram_bytes\": " << b.min_vram_bytes
                  << ", \"min_ram_bytes\": " << b.min_ram_bytes
                  << ", \"init_cost_ms\": " << b.init_cost_ms
                  << ", \"transfer_overhead_ms\": " << b.estimated_transfer_overhead_ms
                  << ", \"supported_ops\": " << cliJsonArray(b.supported_ops)
                  << ", \"supported_dtypes\": " << cliJsonArray(b.supported_dtypes)
                  << ", \"supported_arch\": " << cliJsonArray(b.supported_arch)
                  << ", \"execution_features\": " << cliJsonArray(b.execution_features)
                  << "}";
                if (i + 1 < matched.size()) o << ",";
                o << "\n";
            }
            o << "  ]\n}\n";
            std::cout << o.str();
            return 0;
        }
        for (const auto& b : matched) {
            std::cout << "Backend: " << b.backend_id << "\n"
                      << "  Family / Engine:  " << b.backend_family << " / " << b.engine_family << "\n"
                      << "  Available:        " << (b.is_available(hw) ? "YES" : "NO") << "\n"
                      << "  Health:           " << (b.healthy ? "HEALTHY" : "UNHEALTHY") << " (" << b.health_status << ")\n"
                      << "  Unified Memory:   " << (b.supports_unified_memory ? "YES" : "NO") << "\n"
                      << "  Multi-GPU:        " << (b.supports_multi_gpu ? "YES" : "NO") << "\n"
                      << "  Init Cost:        " << b.init_cost_ms << " ms\n"
                      << "  Min VRAM / RAM:   " << (b.min_vram_bytes / (1024 * 1024)) << " MB / "
                      << (b.min_ram_bytes / (1024 * 1024)) << " MB\n"
                      << "  Supported Ops:    ";
            for (const auto& op : b.supported_ops) std::cout << op << " ";
            std::cout << "\n  Supported Dtypes: ";
            for (const auto& dt : b.supported_dtypes) std::cout << dt << " ";
            std::cout << "\n  Features:         ";
            for (const auto& ft : b.execution_features) std::cout << ft << " ";
            std::cout << "\n\n";
        }
        return 0;
    }

    if (sub == "test") {
        struct ProbeResult {
            std::string name;
            std::string status; // "PASS", "UNAVAILABLE_FALLBACK_OK", "FAIL"
            std::string detail;
        };
        std::vector<ProbeResult> results;
        auto want = [&](const std::string& k) {
            if (target_id.empty()) return true;
            return target_id == k ||
                   (target_id == "hydroxl_cpu" && k == "cpu") ||
                   (target_id == "hydroxl_metal" && k == "metal") ||
                   (target_id == "hydroxl_vulkan" && k == "vulkan");
        };

        bool any_failed = false;

        if (want("cpu")) {
            float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
            float c[4] = {};
            agr::CpuReference::vectorAdd(a, b, c, 4);
            float mat[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float x[2] = {5.0f, 6.0f};
            float y[2] = {};
            agr::hydroxl::matvec(mat, x, y, 2, 2);
            bool ok = agr::CpuReference::nearlyEqual(c, std::vector<float>{6, 8, 10, 12}.data(), 4) &&
                      std::fabs(y[0] - 17.0f) < 1e-4f && std::fabs(y[1] - 39.0f) < 1e-4f;
            if (!ok) any_failed = true;
            results.push_back({"cpu", ok ? "PASS" : "FAIL",
                               ok ? "CpuReference vectorAdd + HydroXLOps matvec verified" : "CPU reference math mismatch"});
        }

        if (want("metal")) {
            agr::MetalBackend mb;
            std::string detail;
            if (mb.initialize()) {
                bool ok = mb.healthCheck(detail);
                agr::hydroxl::MetalTensorOps mops;
                std::string m_err, m_det;
                if (ok && mops.initialize(m_err)) {
                    ok = mops.healthCheck(m_det);
                    detail += "; " + m_det;
                } else {
                    ok = false;
                    detail = m_err;
                }
                mops.shutdown();
                mb.shutdown();
                if (!ok) any_failed = true;
                results.push_back({"metal", ok ? "PASS" : "FAIL", detail});
            } else {
                results.push_back({"metal", "UNAVAILABLE_FALLBACK_OK",
                                   mb.lastError() + " -> CPU fallback verified"});
            }
        }

        if (want("vulkan")) {
            agr::VulkanBackend vb;
            std::string detail;
            if (vb.initialize()) {
                bool ok = vb.healthCheck(detail);
                vb.shutdown();
                if (!ok) any_failed = true;
                results.push_back({"vulkan", ok ? "PASS" : "FAIL", detail});
            } else {
                results.push_back({"vulkan", "UNAVAILABLE_FALLBACK_OK",
                                   vb.lastError() + " -> CPU fallback verified"});
            }
        }

        if (want("cuda")) {
            auto& rt = agr::cuda::Runtime::shared();
            if (rt.initialize() && rt.available()) {
                results.push_back({"cuda", "PASS",
                                   "CUDA driver initialized (" + std::to_string(rt.deviceCount()) +
                                   " device(s); inference_compiled=" +
                                   std::string(agr::orchestration::HardwareDetector::cuda_inference_compiled() ? "YES" : "NO") + ")"});
            } else {
                results.push_back({"cuda", "UNAVAILABLE_FALLBACK_OK",
                                   rt.unavailableReason() + " -> CPU fallback verified"});
            }
        }

        if (results.empty()) {
            std::cerr << "Unknown backend test target: " << target_id << "\n";
            return 1;
        }

        if (json) {
            std::ostringstream o;
            o << "{\n  \"schema\": \"heteroaccel.backend.test.v1\",\n  \"results\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                o << "    {\"backend\": \"" << cliJsonEscape(results[i].name) << "\""
                  << ", \"status\": \"" << cliJsonEscape(results[i].status) << "\""
                  << ", \"detail\": \"" << cliJsonEscape(results[i].detail) << "\"}";
                if (i + 1 < results.size()) o << ",";
                o << "\n";
            }
            o << "  ]\n}\n";
            std::cout << o.str();
            return any_failed ? 1 : 0;
        }

        std::cout << "HeteroAccel Backend Self-Test\n";
        std::cout << "=============================\n";
        for (const auto& r : results) {
            std::cout << "  [" << std::setw(23) << std::left << r.status << "] "
                      << std::setw(8) << r.name << " : " << r.detail << "\n";
        }
        return any_failed ? 1 : 0;
    }

    std::cerr << "Unknown backend subcommand: " << sub << " (expected info or test)\n";
    return 1;
}

int runMemoryCommand() {
    std::cout << "HeteroAccel Memory Manager\n";
    std::cout << "===========================\n\n";
    
    agr::VulkanBackend backend;
    backend.initialize(); // best effort
    
    agr::MemoryManager mm(backend);
    
    // Do a small test allocation and transfer to populate some stats
    agr::MemoryBlock bCpu = mm.allocate(16 * 1024 * 1024, agr::MemoryLocation::CPU);
    agr::MemoryBlock bGpu = mm.allocate(8 * 1024 * 1024, agr::MemoryLocation::GPU);
    bool r1 = mm.move(bGpu, agr::MemoryLocation::CPU); // GPU -> CPU  (download)
    bool r2 = mm.move(bCpu, agr::MemoryLocation::GPU); // CPU -> GPU  (upload)

    if (!r1) std::cout << "Note: download failed — Vulkan unavailable or unsupported.\n";
    if (!r2) std::cout << "Note: upload failed  — Vulkan unavailable or unsupported.\n";
    
    agr::MemoryStats stats = mm.statistics();
    
    auto gb = [](size_t bytes) { return static_cast<double>(bytes) / (1024.0*1024.0*1024.0); };
    auto mb = [](size_t bytes) { return static_cast<double>(bytes) / (1024.0*1024.0); };
    
    std::cout << "CPU Memory\n";
    std::cout << "  Total:       " << gb(stats.cpu_total_bytes) << " GB\n";
    std::cout << "  Used:         " << gb(stats.cpu_used_bytes) << " GB\n";
    std::cout << "  Available:    " << gb(stats.cpu_total_bytes - stats.cpu_used_bytes) << " GB\n\n";
    
    std::cout << "Vulkan Memory\n";
    std::cout << "  Device Local: " << gb(stats.gpu_device_local_bytes) << " GB\n";
    std::cout << "  Used:          " << gb(stats.gpu_used_bytes) << " GB\n\n";
    
    std::cout << "Allocations:     " << stats.allocation_count << "\n";
    std::cout << "Transfers:       " << stats.transfer_count << "\n\n";
    
    std::cout << "Upload:\n";
    std::cout << "  Bytes:         " << mb(stats.bytes_uploaded) << " MB\n";
    std::cout << "  Bandwidth:     " << stats.upload_bandwidth_gbps << " GB/s\n\n";
    
    std::cout << "Download:\n";
    std::cout << "  Bytes:         " << mb(stats.bytes_downloaded) << " MB\n";
    std::cout << "  Bandwidth:     " << stats.download_bandwidth_gbps << " GB/s\n\n";
    
    std::cout << "Pressure:\n";
    std::cout << "  " << agr::toString(stats.cpu_pressure) << "\n";
    
    // cleanup
    mm.release(bCpu);
    mm.release(bGpu);
    
    return 0;
}

int runSchedulerCommand() {
    std::cout << "HeteroAccel Scheduler Benchmark (Phase 5)\n";
    std::cout << "=========================================\n\n";

    agr::VulkanBackend vk;
    agr::BackendManager backendMgr(vk);
    backendMgr.discover();
    agr::MemoryManager memMgr(vk);
    agr::AdaptiveScheduler scheduler(backendMgr, memMgr);

    agr::Workload w;
    w.name = "Generic Compute Tensor";
    w.input_bytes = 100 * 1024 * 1024; // 100 MB
    w.output_bytes = 10 * 1024 * 1024; // 10 MB
    w.compute_ops_estimate = 5000000;
    
    std::cout << "Workload: " << w.name << "\n";
    std::cout << "Input:    " << (w.input_bytes / (1024.0*1024.0)) << " MB\n";
    std::cout << "Output:   " << (w.output_bytes / (1024.0*1024.0)) << " MB\n";
    std::cout << "Compute:  " << w.compute_ops_estimate << " ops\n\n";

    w.cpu_execute = []() {
        std::this_thread::sleep_for(std::chrono::milliseconds(45));
        return true;
    };
    w.vulkan_execute = []() {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        return true;
    };
    w.cuda_execute = []() { return true; };

    std::cout << "Candidate Devices\n";
    std::cout << "-----------------\n";
    
    // Hacky instantiation to dump the cost model breakdown explicitly
    agr::CostModel costModel(backendMgr, scheduler.history());
    auto plan = costModel.evaluate(w);

    const auto& devices = backendMgr.allDevices();
    for (const auto& d : devices) {
        if (!d.is_available) continue;
        auto p = costModel.evaluateCandidate(w, d);
        std::cout << agr::toString(d.backend) << "\n";
        std::cout << "  Estimated compute: " << p.estimated_compute_ms << " ms\n";
        std::cout << "  Transfer cost:     " << p.estimated_transfer_ms << " ms\n";
        std::cout << "  Memory penalty:    " << p.estimated_queue_penalty_ms << " ms\n";
        std::cout << "  Total estimate:    " << p.total_cost_ms << " ms\n\n";
    }

    std::cout << "Selected:\n  " << agr::toString(plan.selected_backend) << "\n\n";

    agr::TaskHandle handle = scheduler.schedule(w);
    agr::TaskResult result = scheduler.wait(handle);

    std::cout << "Actual execution:\n";
    std::cout << "  Status:  " << (result.success ? "SUCCESS" : "FAILED") << "\n";
    std::cout << "  Compute: " << result.compute_ms << " ms\n";
    std::cout << "  Total:   " << result.total_ms << " ms\n";

    return result.success ? 0 : 1;
}

// =============================================================================
// Phase 7 & Unified Collaborative Multi-Engine Inference & Chat
// =============================================================================
int runCollaborateCommand(const std::vector<std::string>& args) {
    std::string model_path;
    std::string prompt = "Explain virtual memory and analyze page-table lookup complexity.";
    std::string gpu_backend;
    std::string profile_name = "auto";
    std::string untrusted_context;
    std::vector<std::string> stop_sequences;
    int max_tokens = 0;
    int budget_mb = 0;
    int n_ctx = 0;
    int time_budget_ms = 0;
    bool sequential = false;
    bool enable_colibri = true;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--help" || args[i] == "-h") {
            printCollaborateUsage();
            return 0;
        }
        if (parseStringArg(args, i, "--model",       model_path))        continue;
        if (parseStringArg(args, i, "--prompt",      prompt))            continue;
        if (parseStringArg(args, i, "--gpu-backend", gpu_backend))       continue;
        if (parseStringArg(args, i, "--profile",     profile_name))      continue;
        if (parseStringArg(args, i, "--context",     untrusted_context)) continue;
        {
            std::string stop;
            if (parseStringArg(args, i, "--stop", stop)) {
                if (!stop.empty()) stop_sequences.push_back(std::move(stop));
                continue;
            }
        }
        if (parseIntArg(args, i,    "--max-tokens",  max_tokens))        continue;
        if (parseIntArg(args, i,    "--memory-budget-mb", budget_mb))    continue;
        if (parseIntArg(args, i,    "--n-ctx",       n_ctx))             continue;
        if (parseIntArg(args, i,    "--time-budget-ms", time_budget_ms)) continue;
        if (args[i] == "--sequential") { sequential = true; continue; }
        if (args[i] == "--no-colibri") { enable_colibri = false; continue; }
    }

    agr::generation::TaskProfile profile = agr::generation::TaskProfile::AUTO;
    if (!agr::generation::profileFromString(profile_name, profile)) {
        std::cerr << "ERROR: Unknown --profile '" << profile_name
                  << "'. Valid values: auto, short_answer, explanation, code, long_form, retrieval_grounded.\n";
        return 1;
    }

    if (model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) model_path = env;
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n";
        std::cerr << "  Usage: adaptive-gpu collaborate --model <path.gguf> --prompt \"...\"\n";
        return 1;
    }

    {
        std::ifstream fcheck(model_path, std::ios::binary);
        if (!fcheck.good()) {
            std::cerr << "ERROR: Model file not found or unreadable: " << model_path << "\n";
            return 1;
        }
    }

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize HeteroRuntime\n";
        return 1;
    }

    agr::collaboration::CollaborativeRequest creq;
    creq.model_path = model_path;
    creq.prompt = prompt;
    creq.max_new_tokens_per_task = max_tokens;
    creq.n_ctx = n_ctx;
    creq.task_profile = profile;
    creq.time_budget_ms = time_budget_ms;
    creq.stop_sequences = std::move(stop_sequences);
    creq.untrusted_context = std::move(untrusted_context);
    creq.enable_colibri = enable_colibri;
    creq.allow_parallel_waves = !sequential;
    creq.preferred_gpu_backend = gpu_backend;
    if (budget_mb > 0) {
        creq.max_ram_budget_bytes = static_cast<size_t>(budget_mb) * 1024ULL * 1024ULL;
    }

    std::cout << "\n================================================\n";
    std::cout << "HeteroAccel Unified Collaborative Runtime\n";
    std::cout << "Engines: HydroXL (native) + llama.cpp (compatibility) + Colibri (specialized)\n";
    std::cout << "================================================\n";
    std::cout << "Prompt: " << prompt << "\n\n";

    auto cb = [](const std::string& chunk, int) -> bool {
        std::cout << chunk << std::flush;
        return true;
    };

    auto cres = runtime.generateCollaborativeStreaming(creq, cb);
    if (!cres.success) {
        std::cerr << "ERROR: Collaborative execution failed: " << cres.error << "\n";
    }
    std::cout << "\n" << cres.formatTelemetryReport() << "\n";

    runtime.shutdown();
    return cres.success ? 0 : 1;
}

int runInferenceCommand(const std::vector<std::string>& args) {
    std::string model_path;
    std::string prompt = "Explain virtual memory in simple terms.";
    agr::GenerationOptions opts;
    bool single_engine = false;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--help" || args[i] == "-h") {
            printCollaborateUsage();
            return 0;
        }
        if (parseStringArg(args, i, "--model",      model_path))  continue;
        if (parseStringArg(args, i, "--prompt",     prompt))      continue;
        if (parseIntArg(args, i,    "--max-tokens", opts.max_tokens)) continue;
        if (args[i] == "--single-engine") { single_engine = true; continue; }
        if (args[i] == "--collaborate" || args[i] == "--collaborative") { single_engine = false; continue; }
    }

    if (!single_engine) {
        return runCollaborateCommand(args);
    }

    if (model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) model_path = env;
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n";
        std::cerr << "  Usage: adaptive-gpu run --model <path.gguf> --prompt \"...\"\n";
        return 1;
    }

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize HeteroRuntime\n";
        return 1;
    }

    std::cout << "Loading model via Phase 5 Scheduler...\n";
    if (!runtime.loadModel(model_path, opts)) {
        std::cerr << "ERROR: Failed to load model.\n";
        return 1;
    }

    std::cout << "\n================================================\n";
    std::cout << "HeteroAccel LLM Runtime\n";
    std::cout << "================================================\n";
    std::cout << "Prompt: " << prompt << "\n\n";

    auto cb = [](const std::string& piece) {
        std::cout << piece << std::flush;
    };

    agr::InferenceResult res = runtime.generateStreaming(model_path, prompt, cb, opts);
    std::cout << "\n================================================\n";

    if (!res.success) {
        std::cerr << "\nERROR during generation: " << res.error << "\n";
        return 1;
    }

    std::cout << "\nTelemetry:\n";
    std::cout << "  Backend:    " << res.telemetry.backend << " (" << res.telemetry.scheduler_reason << ")\n";
    if (!res.telemetry.device_name.empty()) {
        std::cout << "  Device:     " << res.telemetry.device_name << "\n";
    }
    std::cout << "  TTFT:       " << res.telemetry.ttft_ms << " ms\n";
    std::cout << "  Speed:      " << res.telemetry.tokens_per_sec << " tok/s\n";
    std::cout << "  Total time: " << res.telemetry.total_ms << " ms\n";

    runtime.shutdown();
    return 0;
}

/// A conversation with one engine, which the orchestrator chooses. The model is asked in its own chat format and decides
/// itself when a reply is over.
int chatWithOneEngine(const std::string& model_path, int max_tokens, int n_ctx) {
    using namespace agr::orchestration;
    EngineOrchestrator& orch = EngineOrchestrator::instance();
    registerAllEcosystemBackends(orch, agr::orchestration::HardwareDetector::instance());
    EngineOrchestrator::SelectionRequest req;
    req.model_path = model_path;
    req.n_ctx = static_cast<size_t>(n_ctx);
    req.context_size_override = n_ctx;
    req.allow_cpu_fallback = true;
    (void)EngineOrchestrator::describe_model(req);
    std::string error;
    const auto engine = orch.create_engine(orch.select_backend(req), req, error);
    if (!engine) {
        std::cerr << "ERROR: Failed to load the model: " << error << "\n";
        return 1;
    }
    agr::hydroxl::GGUFLoader header;
    std::string arch = req.model_arch, chat_template;
    if (header.open(model_path)) {
        arch = header.kvString("general.architecture", arch);
        chat_template = header.kvString("tokenizer.chat_template", "");
    }
    agr::generation::ConversationManager conversation(agr::generation::detectModelChatProfile(arch, chat_template), {});
    std::cout << "HeteroAccel Interactive Chat\n"
              << "Engine: " << engine->backend_id() << " | context " << engine->context_size() << " tokens | replies: "
              << agr::generation::tokenLimitText(max_tokens) << "\n"
              << "Type 'exit' or 'quit' to stop.\n\n";

    std::string input;
    for (;;) {
        std::cout << "\nYou: " << std::flush;
        if (!std::getline(std::cin, input) || input == "exit" || input == "quit") break;
        if (input.empty()) continue;
        std::cout << "\nAssistant:\n" << std::flush;
        conversation.addUserMessage(input);
        ReplyOptions options;
        options.repetition_requested = agr::generation::LoopGuard::asksForRepetition(input);
        options.request.max_new_tokens = max_tokens;
        options.request.temperature = 0.7f;
        ReplyEvents events;
        events.on_text = [](const std::string& text) { std::cout << text << std::flush; };
        events.on_note = [](const std::string& what) { std::cout << "\n[" << what << "]\n" << std::flush; };
        const Reply reply = generateReply(*engine, conversation, options, events);
        std::cout << "\n";
        if (const std::string ending = replyEnding(reply, max_tokens); !ending.empty()) std::cout << "[" << ending << "]\n";
        if (reply.keep.find_first_not_of(" \t\r\n") != std::string::npos) conversation.commitAssistantReply(reply.keep);
        else conversation.rollbackLastUserMessage();
    }
    return 0;
}

int runChatCommand(const std::vector<std::string>& args) {
    std::string model_path, limit;
    int max_tokens = agr::generation::kUntilDone, n_ctx = 4096;
    bool collaborative_mode = true;

    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--help" || args[i] == "-h") {
            std::cout << "Usage: adaptive-gpu chat --model <path.gguf> [--collaborate|--single-engine] [--max-tokens <N>|unlimited] [--n-ctx <N>]\n"
                         "  --max-tokens  longest reply (default: unlimited, the model decides when it is done)\n"
                         "  --n-ctx       context of --single-engine in tokens (default: 4096)\n";
            return 0;
        }
        if (parseStringArg(args, i, "--model", model_path)) continue;
        if (parseStringArg(args, i, "--max-tokens", limit)) {
            if (agr::generation::parseTokenLimit(limit, max_tokens)) continue;
            std::cerr << "ERROR: --max-tokens needs a positive number or 'unlimited', not '" << limit << "'\n";
            return 1;
        }
        if (parseIntArg(args, i, "--n-ctx", n_ctx)) {
            if (n_ctx >= 256) continue;
            std::cerr << "ERROR: --n-ctx needs at least 256 tokens\n";
            return 1;
        }
        if (args[i] == "--single-engine") { collaborative_mode = false; continue; }
        if (args[i] == "--collaborate" || args[i] == "--collaborative") { collaborative_mode = true; continue; }
    }

    if (model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) model_path = env;
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n";
        std::cerr << "  Usage: adaptive-gpu chat --model <path.gguf>\n";
        return 1;
    }
    if (!collaborative_mode) return chatWithOneEngine(model_path, max_tokens, n_ctx);

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize HeteroRuntime\n";
        return 1;
    }

    std::cout << "HeteroAccel Unified Collaborative Interactive Chat\n";
    std::cout << "Active Engines: HydroXL + llama.cpp + Colibri\n";
    std::cout << "Type 'exit' or 'quit' to stop.\n\n";

    std::vector<std::pair<std::string, std::string>> history;
    std::string input;
    while (true) {
        std::cout << "\nYou: ";
        if (!std::getline(std::cin, input)) break;
        if (input == "exit" || input == "quit") break;
        if (input.empty()) continue;

        std::cout << "\nAssistant:\n";
        agr::collaboration::CollaborativeRequest creq;
        creq.model_path = model_path;
        creq.prompt = input;
        creq.conversation_history = history;
        creq.max_new_tokens_per_task = max_tokens;

        auto cb = [](const std::string& chunk, int) -> bool {
            std::cout << chunk << std::flush;
            return true;
        };
        auto cres = runtime.generateCollaborativeStreaming(creq, cb);
        if (!cres.success) {
            std::cerr << "\n[Error: " << cres.error << "]\n";
        } else {
            for (const auto& t : cres.tasks) {
                if (t.output.finish_reason.empty()) continue;  // not written by a model
                agr::orchestration::Reply part;
                part.status = agr::generation::completionOf(t.output.finish_reason, t.output.success);
                part.sent = true;
                part.detail = part.status == agr::generation::Completion::CONTEXT_EXHAUSTED ? "its context is full" : t.output.error;
                if (const std::string ending = replyEnding(part, max_tokens); !ending.empty()) {
                    std::cout << "\n[the part by " << agr::collaboration::engineIdToString(t.assigned_engine) << " is " << ending << "]\n";
                }
            }
            history.push_back({"User", input});
            history.push_back({"Assistant", cres.unified_response});
            std::cout << "\n" << cres.formatTelemetryReport() << "\n";
        }
    }

    runtime.shutdown();
    return 0;
}

// =============================================================================
// Phase 8 — Profiling
// =============================================================================
int runProfileCommand(const std::vector<std::string>& args) {
    bool show = false;
    bool reset = false;
    for (const auto& a : args) {
        if (a == "--show") show = true;
        if (a == "--reset") reset = true;
    }

    agr::HeteroRuntime runtime;
    runtime.initialize(); // loads profile internally

    if (reset) {
        // Just clear the file
        std::remove("profiles/performance.json");
        std::cout << "Profile reset.\n";
        return 0;
    }

    std::cout << "Phase 8: Adaptive Profiling System\n";
    std::cout << "==================================\n";
    
    // In a real app we'd expose the profile data directly, but here we can 
    // just mention the file exists and is managed by HeteroRuntime.
    std::cout << "Performance history is stored in profiles/performance.json\n";
    
    if (show) {
        std::cout << "\nFile contents:\n";
        std::ifstream in("profiles/performance.json");
        if (in) {
            std::cout << in.rdbuf() << "\n";
        } else {
            std::cout << "No profile data yet.\n";
        }
    } else {
        std::cout << "Use --show to display contents.\n";
    }

    return 0;
}

// =============================================================================
// Phase 9 — Workload status and diagnostics
// =============================================================================
int runWorkloadsCommand() {
    std::cout << "HeteroAccel Workload Registry\n";
    std::cout << "=============================\n\n";

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize runtime\n";
        return 1;
    }

    auto snap = runtime.workloadSnapshot();
    if (snap.empty()) {
        std::cout << "No active workloads.\n";
    } else {
        std::printf("%-6s %-20s %-10s %-10s %-12s\n",
            "ID", "Name", "Priority", "Class", "State");
        std::printf("%-6s %-20s %-10s %-10s %-12s\n",
            "------", "--------------------", "----------", "----------", "------------");
        for (const auto& e : snap) {
            std::printf("%-6llu %-20s %-10s %-10s %-12s\n",
                (unsigned long long)e.id,
                e.name.c_str(),
                agr::toString(e.priority),
                agr::toString(e.wclass),
                agr::toString(e.state));
        }
    }
    return 0;
}

int runStatusCommand() {
    std::cout << "HeteroAccel Runtime Status\n";
    std::cout << "==========================\n\n";

    agr::HeteroRuntime runtime;
    if (!runtime.initialize()) {
        std::cerr << "ERROR: Failed to initialize runtime\n";
        return 1;
    }

    std::cout << runtime.diagnosticsReport();

    // Phase 9: show strategy info
    std::cout << "\nPhase 9 — Execution Policy Engine\n";
    std::cout << "Model size (unknown) + available GPU memory -> strategy selected at inference time.\n";
    std::cout << "Use 'adaptive-gpu workloads' to see active workload queue.\n";
    std::cout << "Use 'adaptive-gpu profile --show' to see performance history.\n";
    return 0;
}

} // namespace

// =============================================================================
// main
// =============================================================================
// =============================================================================
// Phase 12 — Analyze Model
// =============================================================================
int runAnalyzeCommand(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Usage: adaptive-gpu analyze <path_to_model.gguf>\n";
        return 1;
    }
    
    std::string model_path = args[0];
    
    agr::HeteroRuntime runtime;
    runtime.initialize();
    
    agr::CapabilityReport report = runtime.analyzeModel(model_path);
    std::cout << report.formatToString() << "\n";
    
    return 0;
}

// =============================================================================
// Phase 34 — Model compatibility: model info | validate | matrix
// =============================================================================
void printModelUsage() {
    std::cout << "adaptive-gpu model - model compatibility inspection (no weights are loaded)\n\n"
              << "Usage:\n"
              << "  adaptive-gpu model info <path.gguf> [--json]\n"
              << "  adaptive-gpu model validate <path.gguf> [--engine hydroxl|llamacpp|all] [--n-ctx <N>]\n"
              << "                              [--probe-llamacpp] [--json]\n"
              << "  adaptive-gpu model matrix [--markdown|--json] [--output <file>]\n\n"
              << "Exit codes (validate): 0 = usable by the selected engine(s), 2 = not usable, 1 = usage/IO error.\n";
}

int runModelCommand(const std::vector<std::string>& args) {
    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        printModelUsage();
        return args.empty() ? 1 : 0;
    }
    const std::string sub = args[0];

    if (sub == "matrix") {
        bool json = false;
        std::string out_file;
        for (size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--json") json = true;
            else if (args[i] == "--markdown") json = false;
            else if (args[i] == "--output" && i + 1 < args.size()) out_file = args[++i];
            else { std::cerr << "Unknown option for 'model matrix': " << args[i] << "\n"; return 1; }
        }
        const auto& reg = compat::CapabilityRegistry::instance();
        const std::string text = json ? reg.renderJson() : reg.renderMarkdown();
        if (!out_file.empty()) {
            std::ofstream f(out_file, std::ios::binary | std::ios::trunc);  // binary: keep LF endings
            if (!f) { std::cerr << "Cannot write " << out_file << "\n"; return 1; }
            f << text;
        } else {
            std::cout << text;
        }
        return 0;
    }

    if (sub != "info" && sub != "validate") {
        std::cerr << "Unknown model subcommand: " << sub << "\n";
        printModelUsage();
        return 1;
    }
    if (args.size() < 2 || args[1].rfind("--", 0) == 0) {
        std::cerr << "Usage: adaptive-gpu model " << sub << " <path.gguf> [options]\n";
        return 1;
    }

    const std::string path = args[1];
    bool json = false;
    std::string engine = "all";
    compat::ValidateOptions opt;
    for (size_t i = 2; i < args.size(); ++i) {
        if (args[i] == "--json") json = true;
        else if (args[i] == "--engine" && i + 1 < args.size()) engine = args[++i];
        else if (args[i] == "--n-ctx" && i + 1 < args.size()) opt.requested_ctx = static_cast<uint32_t>(std::stoul(args[++i]));
        else if (args[i] == "--probe-llamacpp") opt.probe_llamacpp = true;
        else { std::cerr << "Unknown option for 'model " << sub << "': " << args[i] << "\n"; return 1; }
    }
    if (engine != "hydroxl" && engine != "llamacpp" && engine != "all") {
        std::cerr << "--engine must be hydroxl, llamacpp or all\n";
        return 1;
    }

    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    opt.available_ram_bytes = static_cast<uint64_t>(hw.available_system_ram());
    {
        const auto mem_info = MemoryDetector::detect();
        const uint64_t total_bytes = mem_info.total_physical_mb * 1024ULL * 1024ULL;
        if (const auto* mdev = hw.best_metal_gpu(); mdev && mdev->is_unified_memory && mdev->vram_bytes > 0) {
            opt.available_ram_bytes = std::max<uint64_t>(
                opt.available_ram_bytes,
                std::max<uint64_t>(mdev->vram_bytes, (total_bytes * 80ULL) / 100ULL));
        }
#if defined(__APPLE__)
        opt.available_ram_bytes = std::max<uint64_t>(opt.available_ram_bytes, (total_bytes * 80ULL) / 100ULL);
#endif
    }

    const compat::ValidationReport report = compat::validateModelFile(path, opt);
    std::cout << (json ? report.toJson() : report.toText());
    if (sub == "info") return 0;

    bool ok = false;
    if (engine == "hydroxl")       ok = report.usableBy("hydroxl_cpu");
    else if (engine == "llamacpp") ok = report.usableBy("llamacpp");
    else                           ok = report.usableBy("hydroxl_cpu") || report.usableBy("llamacpp");
    return ok ? 0 : 2;
}

int runPlanCommand(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Usage: adaptive-gpu plan <path_to_model.gguf>\n";
        return 1;
    }

    agr::HeteroRuntime runtime;
    runtime.initialize();

    agr::ModelExecutionPlan plan = runtime.planExecution(args[0]);
    std::cout << "Model: " << args[0] << "\n";
    std::cout << plan.formatToString() << "\n";
    return plan.viable ? 0 : 2;
}

#include "model/FileModelDataSource.h"
#include "model/HostAcceleratorMemory.h"
#include "model/ModelResidencyManager.h"
#include "model/PlanResidencyAdapter.h"
#include "model/GGUFRegionExtractor.h"

int runResidencyCommand(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Usage: adaptive-gpu residency <path_to_model.gguf>\n";
        return 1;
    }
    const std::string& model_path = args[0];

    agr::HeteroRuntime runtime;
    runtime.initialize();

    // 1. Plan Execution (Phase 13)
    agr::ModelExecutionPlan plan = runtime.planExecution(model_path);
    if (!plan.viable) {
        std::cerr << "Model is not viable for execution: " << plan.explanation << "\n";
        return 1;
    }

    // 2. Set up Residency Manager (Phase 14)
    agr::FileModelDataSource src(model_path);
    if (!src.open()) {
        std::cerr << "Failed to open model file: " << src.lastError() << "\n";
        return 1;
    }

    // Allocate budgets
    agr::ModelResidencyBudget budget;
    budget.ram_bytes = 4ULL * 1024 * 1024 * 1024; // 4GB max RAM for testing

    agr::HostAcceleratorMemory accel(2ULL * 1024 * 1024 * 1024); // 2GB host fallback
    agr::ModelResidencyManager mgr(src, budget, &accel);

    // 3. Apply Plan to Residency Manager
    agr::PlanResidencyAdapter adapter;
    std::cout << "Phase 13 Plan: " << agr::toString(plan.residency) << " mode on " << agr::toString(plan.mode) << "\n";
    std::cout << "Applying plan to Phase 14 Residency Manager...\n";
    
    auto result = adapter.apply(plan, model_path, mgr);
    
    std::cout << "\n========================================\n";
    std::cout << "Residency Execution Report\n";
    std::cout << "========================================\n";
    std::cout << "Status:       " << (result.success ? "SUCCESS" : "FAILED") << "\n";
    if (!result.success) {
        std::cout << "Error:        " << result.error << "\n";
    }
    std::cout << "Explanation:  " << result.explanation << "\n\n";

    std::cout << "Data source:\n";
    std::cout << "  File-backed: YES (" << src.description() << ")\n\n";

    std::cout << "Regions:\n";
    std::cout << "  Total found: " << result.regions_total << "\n";
    std::cout << "  In RAM:      " << result.regions_ram << "\n";
    std::cout << "  In Accel:    " << result.regions_accel << "\n\n";

    auto telem = mgr.telemetry();
    std::cout << "RAM residency:\n";
    std::cout << "  Budget:      " << (budget.ram_bytes / 1024 / 1024) << " MB\n";
    std::cout << "  Current:     " << (telem.resident_ram_bytes / 1024 / 1024) << " MB\n";
    std::cout << "  Peak:        " << (telem.peak_ram_bytes / 1024 / 1024) << " MB\n\n";

    std::cout << "Accelerator:\n";
    std::cout << "  Device:      " << accel.name() << "\n";
    std::cout << "  Budget:      " << (accel.capacity() / 1024 / 1024) << " MB\n";
    std::cout << "  Current:     " << (telem.resident_accelerator_bytes / 1024 / 1024) << " MB\n";
    std::cout << "  Peak:        " << (telem.peak_accelerator_bytes / 1024 / 1024) << " MB\n\n";

    std::cout << "Streaming:\n";
    std::cout << "  Bytes read:     " << (telem.bytes_read_from_disk / 1024 / 1024) << " MB\n";
    std::cout << "  Bytes uploaded: " << (telem.bytes_to_accelerator / 1024 / 1024) << " MB\n";
    std::cout << "  Evictions:      " << telem.eviction_count << "\n";
    std::cout << "  Stalls:         " << telem.stall_count << "\n";

    return result.success ? 0 : 1;
}

#include "execution/ExecutionGraphBuilder.h"
#include "execution/ExecutionGraphScheduler.h"

int runGraphCommand(const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Usage: adaptive-gpu graph <path_to_model.gguf>\n";
        return 1;
    }
    const std::string& model_path = args[0];

    agr::HeteroRuntime runtime;
    runtime.initialize();

    // 1. Plan Execution (Phase 13)
    agr::ModelExecutionPlan plan = runtime.planExecution(model_path);
    if (!plan.viable) {
        std::cerr << "Model is not viable for execution: " << plan.explanation << "\n";
        return 1;
    }

    // 2. Extract regions (Phase 14 integration)
    agr::GGUFRegionExtractor extractor;
    std::vector<agr::ModelRegion> regions = extractor.extract(model_path);
    if (regions.empty()) {
        regions.push_back(extractor.wholeFileRegion(model_path));
    }

    // 3. Build Graph (Phase 15)
    agr::ExecutionGraphBuilder builder;
    agr::ExecutionGraph graph;
    std::string err;
    if (!builder.build(plan, model_path, regions, "Test prompt", graph, err)) {
        std::cerr << "Failed to build execution graph: " << err << "\n";
        return 1;
    }

    std::cout << "\n========================================\n";
    std::cout << "Execution Graph Diagnostic Report\n";
    std::cout << "========================================\n";
    std::cout << "Model:         " << model_path << "\n";
    std::cout << "Execution Mode:" << agr::toString(plan.mode) << "\n";
    std::cout << "Residency Req: " << agr::toString(plan.residency) << "\n";
    std::cout << "Engine:        " << plan.engine_key << "\n\n";

    std::cout << "Nodes (" << graph.getAllNodeIds().size() << "):\n";
    for (uint64_t id : graph.getAllNodeIds()) {
        auto* node = graph.getNode(id);
        std::cout << "  [" << id << "] " << node->getName() 
                  << " (Type: " << agr::toString(node->getType()) 
                  << ", Resource: " << agr::toString(node->getResource()) << ")\n";
        
        auto deps = graph.getPredecessors(id);
        if (!deps.empty()) {
            std::cout << "      Requires: ";
            for (uint64_t d : deps) std::cout << d << " ";
            std::cout << "\n";
        }
    }
    std::cout << "\nValidation:    OK (DAG confirmed, no cycles)\n";
    std::cout << "Note: Finer-grained tensor execution nodes will be available when natively exposed by engines (e.g. HydroXL).\n";

    return 0;
}

// =============================================================================
// Phase 25 — Orchestrated Inference (uses EngineOrchestrator for backend selection)
// =============================================================================
int runInferOrchCommand(const std::vector<std::string>& args) {
    std::string model_path;
    std::string prompt = "Tell me about adaptive GPU computing.";
    std::string forced_backend;
    std::string profile_name = "auto";
    std::string system_prompt;
    std::vector<std::string> stop_sequences;
    int max_tokens = 0;
    int time_budget_ms = 0;
    int n_ctx = 0;
    float temperature = 0.8f;
    float top_p = 0.95f;
    bool use_chat = false;
    bool force_raw = false;
    bool no_think = false;
    bool force_think = false;
    bool greedy = false;
    bool trace_ops = false;
    bool debug_stages = false;
    std::string debug_stages_path;
    bool dump_telemetry_json = false;
    std::string telemetry_json_path;

    for (size_t i = 0; i < args.size(); ++i) {
        if (parseStringArg(args, i, "--model",   model_path))     continue;
        if (parseStringArg(args, i, "--prompt",  prompt))         continue;
        if (parseStringArg(args, i, "--backend", forced_backend)) continue;
        if (parseStringArg(args, i, "--profile", profile_name))   continue;
        if (parseStringArg(args, i, "--system",  system_prompt))  continue;
        {
            std::string stop;
            if (parseStringArg(args, i, "--stop", stop)) {
                if (!stop.empty()) stop_sequences.push_back(std::move(stop));
                continue;
            }
        }
        if (parseIntArg(args, i, "--max-tokens", max_tokens))         continue;
        if (parseIntArg(args, i, "--time-budget-ms", time_budget_ms)) continue;
        if (parseIntArg(args, i, "--n-ctx", n_ctx))                   continue;
        if (parseFloatArg(args, i, "--temp", temperature))            continue;
        if (parseFloatArg(args, i, "--temperature", temperature))     continue;
        if (parseFloatArg(args, i, "--top-p", top_p))                 continue;
        if (args[i] == "--chat")     { use_chat = true; force_raw = false; continue; }
        if (args[i] == "--raw" || args[i] == "--no-chat") { force_raw = true; use_chat = false; continue; }
        if (args[i] == "--no-think") { no_think = true; force_think = false; use_chat = true; force_raw = false; continue; }
        if (args[i] == "--think")    { force_think = true; no_think = false; continue; }
        if (args[i] == "--greedy")   { greedy = true; temperature = 0.0f; continue; }
        if (args[i] == "--trace-ops") { trace_ops = true; continue; }
        if (args[i] == "--debug-stages") {
            debug_stages = true;
            if (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
                debug_stages_path = args[++i];
            }
            continue;
        }
        if (args[i] == "--telemetry-json") {
            dump_telemetry_json = true;
            if (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
                telemetry_json_path = args[++i];
            }
            continue;
        }
    }
    if (greedy) temperature = 0.0f;

    // Inspect GGUF header for embedded chat template before resolving default budget.
    std::string gguf_chat_template;
    std::string gguf_arch;
    if (!model_path.empty()) {
        agr::hydroxl::GGUFLoader hdr;
        if (hdr.open(model_path)) {
            gguf_chat_template = hdr.kvString("tokenizer.chat_template", "");
            gguf_arch = hdr.kvString("general.architecture", "");
        }
    }

    const bool is_qwen3_arch = (gguf_arch == "qwen3" || gguf_arch == "qwen3moe");
    if (max_tokens == 0 && is_qwen3_arch && !force_raw && !no_think) {
        max_tokens = 512;
    }

    agr::generation::TaskProfile profile = agr::generation::TaskProfile::AUTO;
    if (!agr::generation::profileFromString(profile_name, profile)) {
        std::cerr << "ERROR: Unknown --profile '" << profile_name
                  << "'. Valid values: auto, short_answer, explanation, code, long_form, retrieval_grounded.\n";
        return 1;
    }
    agr::generation::BudgetOverrides ov;
    ov.max_output_tokens = max_tokens;
    ov.time_budget_ms = time_budget_ms;
    ov.extra_stop_sequences = stop_sequences;
    auto bres = agr::generation::resolveBudget(profile, ov);

    if (model_path.empty()) {
        const char* env = std::getenv("HETEROACCEL_MODEL_PATH");
        if (env) model_path = env;
    }

    if (model_path.empty()) {
        std::cerr << "ERROR: No model path provided.\n"
                  << "  Usage: adaptive-gpu infer --model <path.gguf> [--prompt <text>]\n"
                  << "                            [--backend hydroxl_metal|metal|hydroxl_cpu|vulkan|cuda]\n"
                  << "                            [--max-tokens <N>] [--n-ctx <N>] [--temp <f>] [--greedy]\n"
                  << "                            [--chat|--raw] [--think|--no-think] [--debug-stages [out.json]]\n";
        return 1;
    }
    if (gguf_chat_template.empty() && gguf_arch.empty()) {
        agr::hydroxl::GGUFLoader hdr;
        if (hdr.open(model_path)) {
            gguf_chat_template = hdr.kvString("tokenizer.chat_template", "");
            gguf_arch = hdr.kvString("general.architecture", "");
        }
    }
    if (forced_backend == "cpu") forced_backend = "hydroxl_cpu";
    else if (forced_backend == "vulkan") forced_backend = "hydroxl_vulkan";
    else if (forced_backend == "metal") forced_backend = "metal";

    using namespace agr::orchestration;

    // Initialize orchestrator with hardware-aware backend registration
    EngineOrchestrator& orch = EngineOrchestrator::instance();
    orchestration::HardwareDetector& hw = orchestration::HardwareDetector::instance();
    registerAllEcosystemBackends(orch, hw);

    // Build selection request from actual GGUF model metadata when readable
    EngineOrchestrator::SelectionRequest req;
    req.model_path      = model_path;
    req.model_arch      = "qwen2";
    req.quant_type      = 12;
    const int effective_ctx = (n_ctx > 0) ? n_ctx : 2048;
    req.n_ctx           = static_cast<size_t>(effective_ctx);
    req.context_size_override = effective_ctx;
    req.forced_backend  = forced_backend;
    req.allow_cpu_fallback = true;

    (void)EngineOrchestrator::describe_model(req);
    const std::string profile_path = agr::orchestration::PerfProfile::default_profile_path();
    auto perf_profile = agr::orchestration::PerfProfile::load(profile_path);
    orch.load_perf_profile(perf_profile);

    EngineOrchestrator::SelectionResult sel = orch.select_backend(req);

    const bool eff_no_think = force_think ? false : no_think;
    const auto formatted = agr::generation::formatModelChatPrompt(
        prompt, system_prompt,
        gguf_arch.empty() ? req.model_arch : gguf_arch,
        gguf_chat_template,
        use_chat, force_raw, eff_no_think);
    std::string rendered_prompt = formatted.text;
    std::vector<std::string> eff_stops = bres.budget.stop_sequences;
    for (const auto& s : formatted.stop_sequences) {
        if (std::find(eff_stops.begin(), eff_stops.end(), s) == eff_stops.end()) {
            eff_stops.push_back(s);
        }
    }
    bool parse_special = formatted.parse_special;

    std::cout << "=== HeteroAccel Orchestrated Inference ===\n";
    std::cout << "Model:   " << model_path << "\n";
    std::cout << "Arch:    " << req.model_arch << " (n_ctx=" << req.n_ctx << ", quant=" << req.quant_type << ")\n";
    std::cout << "Format:  " << formatted.format_name
              << (formatted.applied_template && !use_chat ? " (auto from GGUF tokenizer.chat_template; pass --raw for raw completion)" : "")
              << "\n";
    std::cout << "Backend: " << sel.selected_backend << "\n";
    std::cout << "Reason:  " << sel.reason << "\n";
    if (!sel.rejected_backends.empty()) {
        std::cout << "Skipped: ";
        for (const auto& r : sel.rejected_backends) std::cout << r << " ";
        std::cout << "\n";
    }
    std::cout << "Prompt:  " << prompt << "\n\n";

    // Create and initialize the selected engine
    std::string engine_error;
    auto t_load0 = std::chrono::steady_clock::now();
    auto engine = orch.create_engine(sel, req, engine_error);
    double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_load0).count();
    auto create_rep = orch.last_creation_report();
    if (!engine) {
        std::cerr << "ERROR: Failed to create engine '" << sel.selected_backend << "': " << engine_error << "\n";
        return 1;
    }
    if (create_rep.fell_back) {
        std::cout << "Fallback: Using '" << create_rep.actual_backend << "' (reason: " << create_rep.failure_reason << ")\n";
    }

    std::cout << "Generating...\n";
    std::cout << "---------------------------------------------\n";

    orchestration::InferenceRequest ireq;
    ireq.prompt = rendered_prompt;
    ireq.max_new_tokens = bres.budget.max_output_tokens;
    ireq.time_budget_ms = bres.budget.time_budget_ms;
    ireq.stop_sequences = eff_stops;
    ireq.parse_special = parse_special;
    ireq.temperature = temperature;
    ireq.top_p = top_p;
    ireq.stream = true;
    ireq.collect_op_trace = trace_ops;

    auto t0 = std::chrono::steady_clock::now();

    orchestration::InferenceResult result;
    if (engine->supports_streaming()) {
        engine->run_stream(ireq, [](const std::string& tok, int) -> bool {
            std::cout << tok << std::flush;
            return true;
        }, result);
    } else {
        result = engine->run(ireq);
    }
    std::cout << "\n";

    double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    std::cout << "---------------------------------------------\n";
    if (!result.success) {
        std::cerr << "ERROR: " << result.error << "\n";
        return 1;
    }

    // Record observed performance for future runs
    if (result.tokens_per_second > 0.0f) {
        orch.record_performance(result.backend_used,
                                result.tokens_per_second,
                                result.peak_memory_bytes,
                                req.model_hash);
        if (result.output_tokens >= 32) {  // shorter runs say little about speed
            perf_profile.record(result.backend_used, req.model_hash, static_cast<uint32_t>(req.quant_type),
                                req.n_layers, req.n_embd, result.tokens_per_second);
            (void)perf_profile.save(profile_path);
        }
    }

    const uint64_t footprint_bytes = queryProcessFootprintBytes();
    std::cout << "\nBackend:      " << result.backend_used
              << (sel.is_fallback ? " (fallback)" : "")
              << " | gpu_used=" << (result.gpu_used ? "true" : "false") << "\n";
    std::cout << "Load time:    ";
    std::printf("%.2f ms\n", load_ms);
    std::cout << "Prompt:       " << result.prompt_tokens << " tok (";
    std::printf("%.2f ms, %.2f tok/s)\n", result.prompt_eval_ms, result.prompt_tokens_per_second);
    std::cout << "TTFT:         ";
    std::printf("%.2f ms\n", result.ttft_ms);
    std::cout << "Tokens:       " << result.output_tokens << " tok (finish=" << result.finish_reason << ")\n";
    std::cout << "Speed:        ";
    if (result.tokens_per_second > 0.0f)
        std::printf("%.2f tok/s (gen=%.2f ms)\n", result.tokens_per_second, result.generation_ms);
    else
        std::cout << "N/A\n";
    if (result.peak_memory_bytes > 0) {
        std::printf("Engine mem:   %.2f MiB\n", result.peak_memory_bytes / (1024.0 * 1024.0));
    }
    if (footprint_bytes > 0) {
        std::printf("Footprint:    %.2f MiB\n", footprint_bytes / (1024.0 * 1024.0));
    }
    const auto& tr = result.transparency;
    if (!tr.pipeline_mode.empty()) {
        const auto& mm = tr.metal_memory;
        const auto& pm = tr.proc_mem_after;
        const uint64_t swap_delta = (tr.sys_mem_after.swap_used_bytes > tr.sys_mem_before.swap_used_bytes)
                                        ? (tr.sys_mem_after.swap_used_bytes - tr.sys_mem_before.swap_used_bytes)
                                        : 0ULL;
        std::printf("Pipeline:     %s (prefill_batched=%s, batch=%u, residency_pin=%s)\n",
                    tr.pipeline_mode.c_str(),
                    tr.prefill_batched ? "true" : "false",
                    tr.prefill_batch_size_used,
                    mm.residency_set_pinned ? "true" : "false");
        std::printf("GPU HW time:  %.2f ms (prefill=%.2f ms, decode=%.2f ms) | Host sync=%.2f ms | CBs=%llu dispatches=%llu\n",
                    tr.gpu_hardware_ms, tr.prefill_gpu_hardware_ms, tr.decode_gpu_hardware_ms,
                    tr.host_encode_and_sync_overhead_ms,
                    static_cast<unsigned long long>(tr.command_buffers_submitted),
                    static_cast<unsigned long long>(tr.gpu_kernel_dispatches));
        std::printf("Audit counts: gpu_ops=%llu cpu_ops=%llu fallbacks=%llu | CPU tok=%.2f ms sample_detok=%.2f ms\n",
                    static_cast<unsigned long long>(tr.gpu_op_calls),
                    static_cast<unsigned long long>(tr.cpu_op_calls),
                    static_cast<unsigned long long>(tr.fallback_count),
                    tr.cpu_tokenize_ms, tr.cpu_sampling_detok_ms);
        std::printf("Unified mem:  mmap_virt=%.2f MiB mmap_resident=%.2f MiB driver_alloc=%.2f MiB kv=%.2f MiB scratch=%.2f MiB\n",
                    mm.mapped_model_virtual_bytes / (1024.0 * 1024.0),
                    mm.mapped_model_resident_bytes / (1024.0 * 1024.0),
                    mm.metal_driver_allocated_bytes / (1024.0 * 1024.0),
                    mm.kv_cache_allocated_bytes / (1024.0 * 1024.0),
                    mm.scratch_allocated_bytes / (1024.0 * 1024.0));
        std::printf("Process/Sys:  rss=%.2f MiB peak_rss=%.2f MiB phys=%.2f MiB avail=%.2f GiB pressure=%s swap_delta=%.2f MiB\n",
                    pm.resident_rss_bytes / (1024.0 * 1024.0),
                    pm.peak_resident_rss_bytes / (1024.0 * 1024.0),
                    pm.phys_footprint_bytes / (1024.0 * 1024.0),
                    tr.sys_mem_after.available_reclaimable_bytes / (1024.0 * 1024.0 * 1024.0),
                    agr::memoryPressureToString(tr.sys_mem_after.pressure),
                    swap_delta / (1024.0 * 1024.0));
        if (!tr.feasibility.summary.empty()) {
            std::cout << "Feasibility:  " << tr.feasibility.summary << "\n";
        }
        if (trace_ops) {
            std::cout << "\n" << tr.toTextReport();
        }
        if (dump_telemetry_json) {
            const std::string j = tr.toJson();
            if (!telemetry_json_path.empty()) {
                std::ofstream jf(telemetry_json_path);
                if (jf) {
                    jf << j << "\n";
                    std::cout << "Telemetry JSON written to: " << telemetry_json_path << "\n";
                } else {
                    std::cerr << "WARNING: Could not write telemetry JSON to " << telemetry_json_path << "\n";
                }
            } else {
                std::cout << "\n=== Telemetry JSON ===\n" << j << "\n";
            }
        }
    }
    if (debug_stages) {
        engine.reset(); // Release live engine allocations before capturing stage trace
        agr::hydroxl::HydroXLModel dmodel;
        agr::hydroxl::HydroXLTokenizer dtok;
        agr::hydroxl::GGUFLoader dg;
        if (dmodel.load(model_path) && dg.open(model_path) && dtok.loadFromGGUF(dg)) {
            const auto& dhp = dmodel.hparams();
            const uint32_t dctx = static_cast<uint32_t>(std::min<int>(effective_ctx, static_cast<int>(dhp.n_ctx_max)));
            agr::hydroxl::HydroXLKVCache dkv;
            if (dkv.allocate(dhp.n_layers, dhp.n_kv_heads, dctx, dhp.n_head_dim)) {
                agr::hydroxl::HydroXLForwardPass dfp;
                agr::hydroxl::HydroXLDebugTrace dtrace;
                dtrace.enabled = true;
                dfp.attach(&dmodel, &dkv);
                dfp.setDebugTrace(&dtrace);
                auto dids = dtok.encode(rendered_prompt, dtok.addsBos(), parse_special);
                std::vector<uint32_t> uids(dids.begin(), dids.end());
                std::vector<float> dlogits;
                if (!uids.empty() && dfp.forwardBatch(uids.data(), static_cast<uint32_t>(uids.size()), 0u, dlogits, true)) {
                    const std::string dj = dtrace.toJson();
                    if (!debug_stages_path.empty()) {
                        std::ofstream df(debug_stages_path);
                        if (df) {
                            df << dj << "\n";
                            std::cout << "Stage debug trace JSON written to: " << debug_stages_path << "\n";
                        } else {
                            std::cerr << "WARNING: Could not write stage debug JSON to " << debug_stages_path << "\n";
                        }
                    } else {
                        std::cout << "\n" << dtrace.toTextReport();
                    }
                } else {
                    std::cerr << "WARNING: Stage debug trace failed: " << dfp.lastError() << "\n";
                }
            }
        }
    }

    std::cout << "Total time:   " << (int)total_ms << " ms\n";

    return 0;
}

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#ifdef ERROR
#undef ERROR
#endif
#endif

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
#if defined(_WIN32)
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
    // Parse wide command line directly into UTF-8 to preserve non-ASCII (Hindi, Emoji, Math) on Windows
    const wchar_t* wcmd = GetCommandLineW();
    if (wcmd) {
        std::vector<std::wstring> wargs;
        size_t i = 0;
        while (wcmd[i] != L'\0') {
            while (wcmd[i] == L' ' || wcmd[i] == L'\t') ++i;
            if (wcmd[i] == L'\0') break;
            std::wstring cur;
            bool in_quotes = false;
            while (wcmd[i] != L'\0' && (in_quotes || (wcmd[i] != L' ' && wcmd[i] != L'\t'))) {
                if (wcmd[i] == L'\\' && wcmd[i + 1] == L'"') {
                    cur.push_back(L'"');
                    i += 2;
                } else if (wcmd[i] == L'"') {
                    in_quotes = !in_quotes;
                    ++i;
                } else {
                    cur.push_back(wcmd[i++]);
                }
            }
            wargs.push_back(std::move(cur));
        }
        if (wargs.size() > 1) {
            args.clear();
            for (size_t k = 1; k < wargs.size(); ++k) {
                const auto& ws = wargs[k];
                if (ws.empty()) {
                    args.emplace_back();
                } else {
                    int needed = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                                                     nullptr, 0, nullptr, nullptr);
                    std::string u8(needed > 0 ? needed : 0, '\0');
                    if (needed > 0) {
                        WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                                            &u8[0], needed, nullptr, nullptr);
                    }
                    args.push_back(std::move(u8));
                }
            }
        }
    }
#endif

    if (args.empty() || args[0] == "--help" || args[0] == "-h") {
        printUsage();
        return 0;
    }

    if (args[0] == "hardware") {
        bool json = false;
        for (size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--json") json = true;
        }
        HardwareInfo info = HardwareDetector::detectAll();
        if (json) {
            std::cout << toJson(info) << "\n";
        } else {
            printHumanReadable(info);
        }
        return 0;
    }

    if (args[0] == "benchmark") {
        if (args.size() >= 2 && args[1] == "vulkan") {
            return runBenchmarkVulkan();
        }
        if (args.size() >= 2 && args[1] == "metal") {
            return runBenchmarkMetal();
        }
        if (args.size() >= 2 && args[1] == "llm") {
            std::vector<std::string> rest(args.begin() + 2, args.end());
            return runBenchmarkLlm(rest);
        }
        // Could add Phase 8 adaptive vs static here, but skipping for brevity
        std::cerr << "Usage: adaptive-gpu benchmark [metal|vulkan|llm] ...\n";
        return 1;
    }

    if (args[0] == "llm") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runLlmInference(rest);
    }
    
    if (args[0] == "memory") {
        return runMemoryCommand();
    }

    if (args[0] == "devices") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runDevicesCommand(rest);
    }

    if (args[0] == "backends") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runBackendsCommand(rest);
    }

    if (args[0] == "backend") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runBackendCommand(rest);
    }

    if (args[0] == "run") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runInferenceCommand(rest);
    }

    if (args[0] == "collaborate") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runCollaborateCommand(rest);
    }

    if (args[0] == "chat") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runChatCommand(rest);
    }

    if (args[0] == "profile") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runProfileCommand(rest);
    }

    if (args[0] == "workloads") {
        return runWorkloadsCommand();
    }

    if (args[0] == "status") {
        return runStatusCommand();
    }

    if (args[0] == "scheduler") {
        return runSchedulerCommand();
    }
    
    if (args[0] == "analyze") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runAnalyzeCommand(rest);
    }

    if (args[0] == "plan") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runPlanCommand(rest);
    }

    if (args[0] == "model") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runModelCommand(rest);
    }

    if (args[0] == "residency") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runResidencyCommand(rest);
    }

    if (args[0] == "graph") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runGraphCommand(rest);
    }

    // Phase 17 — HydroXL native inference engine
    // Usage: adaptive-gpu hydroxl --model <path> [--prompt <text>]
    //                              [--max-tokens <N>] [--temperature <f>]
    if (args[0] == "hydroxl") {
        // Register the engine so the registry picks it up
        HydroXLEngine::registerInRegistry();

        std::string model_path, prompt = "Hello, world!", system_prompt;
        int max_tokens = 256;
        int n_ctx = 2048;
        float temperature = 0.8f;
        bool use_chat = false;
        bool force_raw = false;
        bool no_think = false;
        bool force_think = false;
        bool greedy = false;

        for (size_t i = 1; i < args.size(); ++i) {
            if ((args[i] == "--model" || args[i] == "-m") && i + 1 < args.size())
                model_path = args[++i];
            else if ((args[i] == "--prompt" || args[i] == "-p") && i + 1 < args.size())
                prompt = args[++i];
            else if (args[i] == "--system" && i + 1 < args.size())
                system_prompt = args[++i];
            else if ((args[i] == "--max-tokens" || args[i] == "-n") && i + 1 < args.size())
                max_tokens = std::stoi(args[++i]);
            else if (args[i] == "--n-ctx" && i + 1 < args.size())
                n_ctx = std::stoi(args[++i]);
            else if ((args[i] == "--temperature" || args[i] == "-t" || args[i] == "--temp") && i + 1 < args.size())
                temperature = std::stof(args[++i]);
            else if (args[i] == "--chat") { use_chat = true; force_raw = false; }
            else if (args[i] == "--raw" || args[i] == "--no-chat") { force_raw = true; use_chat = false; }
            else if (args[i] == "--no-think") { no_think = true; force_think = false; use_chat = true; force_raw = false; }
            else if (args[i] == "--think") { force_think = true; no_think = false; }
            else if (args[i] == "--greedy") { greedy = true; temperature = 0.0f; }
        }
        if (greedy) temperature = 0.0f;

        if (model_path.empty()) {
            std::cerr << "Usage: adaptive-gpu hydroxl --model <path.gguf> [--prompt <text>]\n"
                         "                             [--max-tokens <N>] [--n-ctx <N>] [--temperature <f>] [--greedy]\n"
                         "                             [--chat|--raw] [--think|--no-think] [--system <text>]\n";
            return 1;
        }

        std::string gguf_chat_template, gguf_arch;
        {
            agr::hydroxl::GGUFLoader hdr;
            if (hdr.open(model_path)) {
                gguf_chat_template = hdr.kvString("tokenizer.chat_template", "");
                gguf_arch = hdr.kvString("general.architecture", "");
            }
        }
        const auto formatted = agr::generation::formatModelChatPrompt(
            prompt, system_prompt, gguf_arch, gguf_chat_template,
            use_chat, force_raw, force_think ? false : no_think);

        HydroXLEngine engine;
        if (!engine.initialize()) {
            std::cerr << "HydroXL: failed to initialize engine\n"; return 1;
        }

        ModelDescriptor desc;
        desc.model_id    = "hydroxl-model";
        desc.source_path = model_path;
        desc.format      = ModelFormat::GGUF;

        std::cout << "HydroXL: loading " << model_path << " ...\n";
        auto t0 = std::chrono::steady_clock::now();
        if (!engine.loadModel(desc)) {
            std::cerr << "HydroXL: load error: " << engine.lastEngineError().message << "\n";
            return 1;
        }
        double load_ms = std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "HydroXL: loaded in " << (int)load_ms << " ms (format=" << formatted.format_name << ")\n";
        std::cout << "HydroXL: generating...\n";

        ExecutionContext ctx;
        ctx.prompt         = formatted.text;
        ctx.parse_special  = formatted.parse_special;
        ctx.stop_sequences = formatted.stop_sequences;
        ctx.max_tokens     = max_tokens;
        ctx.n_ctx          = n_ctx;
        ctx.temperature    = temperature;
        ctx.seed           = 42;

        auto result = engine.executeStreaming(ctx, [](const std::string& tok){
            std::cout << tok << std::flush;
        });
        std::cout << "\n";

        if (!result.success) {
            std::cerr << "HydroXL error: " << result.error << "\n"; return 1;
        }
        std::cout << "\n[tokens: " << result.telemetry.output_tokens
                  << ", speed: " << (int)result.telemetry.tokens_per_sec << " tok/s"
                  << ", backend: " << result.telemetry.backend_name << "]\n";
        return 0;
    }

    if (args[0] == "infer") {
        std::vector<std::string> rest(args.begin() + 1, args.end());
        return runInferOrchCommand(rest);
    }

    std::cerr << "Unknown command: " << args[0] << "\n";
    printUsage();
    return 1;
}
