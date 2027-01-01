// src/orchestration/EngineOrchestrator.cpp
// Phase 21: Engine Orchestrator

#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/LlamaCppEngineAdapter.h"
#include "orchestration/MemoryEstimator.h"
#include "collaboration/CollaborativeResourceManager.h"
#include "hardware/MemoryDetector.h"
#include "colibri/ColibriEngine.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>

namespace agr {
namespace orchestration {

namespace {
// Registers the built-in engine factories. The "cuda" factory exists only in
// binaries compiled with HETEROACCEL_ENABLE_CUDA (llama.cpp GGML_CUDA).
void register_builtin_factories(std::map<std::string, EngineOrchestrator::EngineFactory>& f) {
    f["hydroxl_cpu"] = []() {
        return std::make_shared<HydroXLCpuEngineAdapter>();
    };
    f["hydroxl_vulkan"] = []() {
        return std::make_shared<HydroXLVulkanEngineAdapter>();
    };
    f["llamacpp_cpu"] = []() -> std::shared_ptr<IInferenceEngine> {
        return std::make_shared<LlamaCppEngineAdapter>("llamacpp_cpu", "cpu", 0);
    };
    f["llamacpp_vulkan"] = []() -> std::shared_ptr<IInferenceEngine> {
        return std::make_shared<LlamaCppEngineAdapter>("llamacpp_vulkan", "vulkan", 0);
    };
    f["colibri_cpu"] = []() -> std::shared_ptr<IInferenceEngine> {
        return std::make_shared<ColibriEngineAdapter>();
    };
#if defined(HETEROACCEL_METAL_ENABLED) && HETEROACCEL_METAL_ENABLED
    f["hydroxl_metal"] = []() -> std::shared_ptr<IInferenceEngine> {
        int dev = 0;
        if (const auto* g = HardwareDetector::instance().best_metal_gpu()) {
            if (g->metal_device_index >= 0) dev = g->metal_device_index;
        }
        return std::make_shared<HydroXLMetalEngineAdapter>(dev);
    };
    f["metal"] = []() -> std::shared_ptr<IInferenceEngine> {
        int dev = 0;
        if (const auto* g = HardwareDetector::instance().best_metal_gpu()) {
            if (g->metal_device_index >= 0) dev = g->metal_device_index;
        }
        return std::make_shared<LlamaCppEngineAdapter>("metal", "metal", dev);
    };
    f["llamacpp_metal"] = []() -> std::shared_ptr<IInferenceEngine> {
        int dev = 0;
        if (const auto* g = HardwareDetector::instance().best_metal_gpu()) {
            if (g->metal_device_index >= 0) dev = g->metal_device_index;
        }
        return std::make_shared<LlamaCppEngineAdapter>("llamacpp_metal", "metal", dev);
    };
#endif
#if defined(HETEROACCEL_CUDA_ENABLED) && HETEROACCEL_CUDA_ENABLED
    f["cuda"] = []() -> std::shared_ptr<IInferenceEngine> {
        int dev = 0;
        if (const auto* g = HardwareDetector::instance().best_cuda_gpu()) {
            if (g->cuda_device_index >= 0) dev = g->cuda_device_index;
        }
        return std::make_shared<LlamaCppEngineAdapter>("cuda", "cuda", dev);
    };
    f["llamacpp_cuda"] = f["cuda"];
#endif
}
} // namespace

EngineOrchestrator& EngineOrchestrator::instance() {
    static EngineOrchestrator inst;
    return inst;
}

EngineOrchestrator::EngineOrchestrator() {
    // Register default built-in engine factories
    register_builtin_factories(factories_);
}

void EngineOrchestrator::register_backend(BackendCapabilities caps) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.backend_id == caps.backend_id) {
            b = caps;
            return;
        }
    }
    backends_.push_back(std::move(caps));
}

bool EngineOrchestrator::unregister_backend(const std::string& backend_id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = backends_.begin(); it != backends_.end(); ++it) {
        if (it->backend_id == backend_id) {
            backends_.erase(it);
            return true;
        }
    }
    return false;
}

bool EngineOrchestrator::set_backend_health(const std::string& backend_id, bool healthy, const std::string& status) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& b : backends_) {
        if (b.backend_id == backend_id) {
            b.healthy = healthy;
            b.health_status = status;
            return true;
        }
    }
    return false;
}

bool EngineOrchestrator::get_backend(const std::string& backend_id, BackendCapabilities& out) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& b : backends_) {
        if (b.backend_id == backend_id) {
            out = b;
            return true;
        }
    }
    return false;
}

void EngineOrchestrator::load_perf_profile(const PerfProfile& profile) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& rec : profile.records()) {
        if (rec.tokens_per_second > 0.0f) {
            perf_history_[rec.backend_id] = (std::max)(perf_history_[rec.backend_id], rec.tokens_per_second);
            if (!rec.model_hash.empty()) model_history_[rec.model_hash][rec.backend_id] = rec.tokens_per_second;
        }
    }
}

void EngineOrchestrator::register_engine_factory(const std::string& backend_id, EngineFactory factory) {
    std::lock_guard<std::mutex> lk(mu_);
    factories_[backend_id] = std::move(factory);
}

void EngineOrchestrator::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    backends_.clear();
    perf_history_.clear();
    model_history_.clear();
    rss_history_.clear();
    factories_.clear();
    register_builtin_factories(factories_);
    last_report_ = CreationReport{};
}

std::vector<BackendCapabilities> EngineOrchestrator::backends() const {
    std::lock_guard<std::mutex> lk(mu_);
    return backends_;
}

std::map<std::string, float> EngineOrchestrator::perf_history() const {
    std::lock_guard<std::mutex> lk(mu_);
    return perf_history_;
}

EngineOrchestrator::SelectionResult EngineOrchestrator::select_backend(const SelectionRequest& req) const {
    std::lock_guard<std::mutex> lk(mu_);

    SelectionResult res;
    res.is_fallback = false;
    res.used_benchmark_history = false;

    const auto& hw = HardwareDetector::instance();

    // 1. Forced backend override
    if (!req.forced_backend.empty()) {
        const BackendCapabilities* forced_cap = nullptr;
        for (const auto& b : backends_) {
            if (b.backend_id == req.forced_backend) {
                forced_cap = &b;
                break;
            }
        }

        if (forced_cap) {
            bool avail = forced_cap->is_available(hw);
            bool ops_ok = forced_cap->supports_ops(req.required_ops);
            bool quant_ok = forced_cap->supports_quant(req.quant_type);
            bool arch_ok = forced_cap->supports_arch(req.model_arch);

            if (avail && ops_ok && quant_ok && arch_ok) {
                res.selected_backend = req.forced_backend;
                res.selected_device_index = forced_cap->target_device_index;
                const DeviceInfo* dev = forced_cap->requires_cuda ? hw.best_cuda_gpu()
                                      : (forced_cap->requires_metal ? hw.best_metal_gpu()
                                      : (forced_cap->requires_vulkan ? hw.best_vulkan_gpu() : nullptr));
                if (dev) res.selected_device_name = dev->name;
                res.reason = "Forced backend override matched and verified";
                return res;
            } else {
                std::string rej = req.forced_backend + ": forced backend incompatible (";
                if (!forced_cap->healthy) rej += "unhealthy: " + forced_cap->health_status + "; ";
                else if (!avail) rej += "hardware unavailable; ";
                if (!ops_ok) rej += "missing required ops; ";
                if (!quant_ok) rej += "unsupported quant " + std::to_string(req.quant_type) + "; ";
                if (!arch_ok) rej += "unsupported arch " + req.model_arch + "; ";
                rej += ")";
                res.rejected_backends.push_back(rej);

                if (req.allow_cpu_fallback) {
                    res.selected_backend = "hydroxl_cpu";
                    res.is_fallback = true;
                    res.reason = "Forced backend '" + req.forced_backend + "' unavailable; falling back to hydroxl_cpu";
                    return res;
                } else {
                    res.selected_backend = "";
                    res.reason = "Forced backend '" + req.forced_backend + "' is unavailable and fallback disallowed";
                    return res;
                }
            }
        } else {
            std::string nreg = req.forced_backend + ": backend not registered";
            if (req.forced_backend == "cuda") {
                nreg += HardwareDetector::cuda_inference_compiled()
                            ? " (CUDA inference is compiled in but no usable CUDA device was detected: " + hw.cuda_unavailable_reason() + ")"
                            : " (binary built without HETEROACCEL_ENABLE_CUDA)";
            } else if (req.forced_backend == "metal" || req.forced_backend == "hydroxl_metal") {
                nreg += HardwareDetector::metal_inference_compiled()
                            ? " (Metal inference is compiled in but no usable Metal device was detected: " + hw.metal_unavailable_reason() + ")"
                            : " (binary built without HETEROACCEL_ENABLE_METAL)";
            }
            res.rejected_backends.push_back(nreg);
            if (req.allow_cpu_fallback) {
                res.selected_backend = "hydroxl_cpu";
                res.is_fallback = true;
                res.reason = "Forced backend '" + req.forced_backend + "' not found; falling back to hydroxl_cpu";
                return res;
            } else {
                res.selected_backend = "";
                res.reason = "Forced backend '" + req.forced_backend + "' is not registered";
                return res;
            }
        }
    }

    // 2. Filter and score candidate backends using objective, vendor-neutral hardware metrics
    struct Candidate {
        const BackendCapabilities* caps;
        const DeviceInfo* device;
        float score;
        bool used_history;
        size_t mem_needed;
        std::string breakdown;
    };
    std::vector<Candidate> candidates;

    size_t f32_memory_needed = 0;
    size_t kv_only_bytes = 0;
    if (req.n_layers > 0 && req.n_embd > 0 && req.vocab_size > 0) {
        auto est = MemoryEstimator::estimate(
            req.n_layers, req.n_embd, req.n_heads, req.n_kv_heads,
            req.n_ff, req.vocab_size, static_cast<uint32_t>(req.n_ctx)
        );
        f32_memory_needed = est.total_estimated;
        kv_only_bytes = est.kv_cache_bytes + est.activations_bytes;
        res.estimated_memory_bytes = est.total_estimated;
    } else {
        f32_memory_needed = static_cast<size_t>(req.model_size_bytes * 1.2);
        res.estimated_memory_bytes = f32_memory_needed;
    }

    size_t avail_ram = hw.is_mocked()
        ? hw.available_system_ram()
        : MemoryEstimator::available_ram_bytes();
    if (avail_ram == 0) {
        avail_ram = hw.available_system_ram();
    }

    auto targetDeviceFor = [&](const BackendCapabilities& b) -> const DeviceInfo* {
        if (b.requires_cuda) {
            auto devs = hw.devices_for_api(DeviceInfo::APISupport::CUDA);
            for (const auto* d : devs) {
                if (d->cuda_device_index == b.target_device_index) return d;
            }
            return hw.best_cuda_gpu();
        }
        if (b.requires_metal) {
            auto devs = hw.devices_for_api(DeviceInfo::APISupport::Metal);
            for (const auto* d : devs) {
                if (d->metal_device_index == b.target_device_index) return d;
            }
            return hw.best_metal_gpu();
        }
        if (b.requires_vulkan) {
            auto devs = hw.devices_for_api(DeviceInfo::APISupport::Vulkan);
            for (const auto* d : devs) {
                if (d->vulkan_device_index == b.target_device_index) return d;
            }
            return hw.best_vulkan_gpu();
        }
        for (const auto& d : hw.devices()) {
            if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) return &d;
        }
        return nullptr;
    };

    // What a backend should reach relative to the others, from its class and the device's bandwidth.
    const auto expected = [&](const BackendCapabilities& b, const DeviceInfo* dev) {
        float throughput = b.relative_throughput;
        if (!dev) return throughput;
        if (dev->is_software_emulated) return throughput * 0.15f;  // e.g. llvmpipe is slower than the native CPU
        if ((b.requires_vulkan || b.requires_cuda || b.requires_metal) && dev->estimated_memory_bandwidth_gbps > 0.0) {
            const double ref_bw = (req.measured_host_bw_gbps > 0.0) ? req.measured_host_bw_gbps : 50.0;
            throughput *= (std::min)(4.0f, (std::max)(0.5f, static_cast<float>(dev->estimated_memory_bandwidth_gbps / ref_bw)));
        }
        return throughput;
    };
    // With speeds measured for this very model, those decide. Backends not tried yet are put on the
    // same scale, so that one which should be faster still gets its turn.
    const std::map<std::string, float>* measured = nullptr;
    float tokens_per_unit = 0.0f;
    if (const auto it = model_history_.find(req.model_hash); !req.model_hash.empty() && it != model_history_.end()) {
        uint32_t n = 0;
        for (const auto& b : backends_) {
            const auto m = it->second.find(b.backend_id);
            if (m == it->second.end() || m->second <= 0.0f) continue;
            tokens_per_unit += m->second / expected(b, targetDeviceFor(b));
            ++n;
        }
        if (n > 0) {
            measured = &it->second;
            tokens_per_unit /= static_cast<float>(n);
        }
    }

    for (const auto& b : backends_) {
        if (!req.engine_family.empty() && b.engine_family != req.engine_family) continue;
        CandidateEvaluation eval;
        eval.backend_id = b.backend_id;

        const bool is_gpu = (b.requires_vulkan || b.requires_cuda || b.requires_metal);
        const DeviceInfo* dev = targetDeviceFor(b);

        // Per-backend memory estimate: quantized backends keep disk weights quantized + KV cache,
        // whereas F32 engines (small HydroXL dense) dequantize weights into float32.
        size_t backend_mem_needed = f32_memory_needed;
        if (b.uses_quantized_weights && req.model_size_bytes > 0) {
            const bool is_zero_copy_unified = b.supports_unified_memory || (dev && dev->is_unified_memory);
            const double weight_mult = is_zero_copy_unified ? 1.00 : 1.20;
            const size_t kv_effective = is_zero_copy_unified ? (kv_only_bytes / 2) : kv_only_bytes;
            backend_mem_needed = static_cast<size_t>(req.model_size_bytes * weight_mult) + kv_effective + (64ULL * 1024 * 1024);
        }

        // A backend that pages experts holds everything else plus at least a small cache of them.
        const size_t ram = hw.is_mocked() ? hw.available_system_ram()
                                          : static_cast<size_t>(MemoryDetector::detect().total_physical_mb) * 1024ULL * 1024ULL;
        const bool pages = b.pages_experts(req.model_arch) && req.expert_bytes > 0 && req.model_size_bytes >= req.expert_bytes &&
                           req.model_size_bytes > ram / 10 * 7;
        if (pages) {
            backend_mem_needed = req.model_size_bytes - req.expert_bytes + kv_only_bytes + (64ULL * 1024 * 1024) +
                                 (std::min)(req.expert_bytes, (std::min)(ram / 16, avail_ram / 3));
        }

        size_t mem_ceiling = avail_ram;
        if (b.supports_unified_memory || (dev && dev->is_unified_memory)) {
            if (!hw.is_mocked()) {
                const size_t total_ram = static_cast<size_t>(MemoryDetector::detect().total_physical_mb) * 1024ULL * 1024ULL;
                if (total_ram > 0) {
                    mem_ceiling = (std::max)(avail_ram, static_cast<size_t>(total_ram * 0.90));
                }
            } else if (dev && dev->vram_bytes > avail_ram) {
                // Unified memory pool can reclaim file-backed pages up to 90% of pool
                mem_ceiling = (std::max)(avail_ram, static_cast<size_t>(dev->vram_bytes * 0.90));
            }
        }

        bool high_memory_pressure = (mem_ceiling > 0 && backend_mem_needed > static_cast<size_t>(mem_ceiling * 0.92));
        if (high_memory_pressure && is_gpu) {
            std::string msg = b.backend_id + ": memory footprint exceeds 90% available RAM; CPU prioritized";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }

        // Check health & hardware availability
        if (!b.healthy) {
            std::string msg = b.backend_id + ": backend unhealthy (" + b.health_status + ")";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }
        if (!b.is_available(hw)) {
            std::string msg = b.backend_id + ": hardware requirements not satisfied";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }

        // Check required tensor operations
        if (!b.supports_ops(req.required_ops)) {
            std::string msg = b.backend_id + ": missing required tensor operations";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }

        // Check quantization support
        if (!b.supports_quant(req.quant_type)) {
            std::string msg = b.backend_id + ": quant type " + std::to_string(req.quant_type) + " not supported";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }

        // Check architecture support
        if (!b.supports_arch(req.model_arch)) {
            std::string msg = b.backend_id + ": architecture '" + req.model_arch + "' not supported";
            res.rejected_backends.push_back(msg);
            eval.detail = msg;
            res.evaluations.push_back(std::move(eval));
            continue;
        }

        // Check RAM / VRAM requirement
        if (backend_mem_needed > 0) {
            if (is_gpu) {
                if (dev && dev->vram_bytes > 0 && dev->vram_bytes < backend_mem_needed) {
                    std::string msg = b.backend_id + ": insufficient VRAM (have " +
                                      std::to_string(dev->vram_bytes / (1024 * 1024)) + " MB, need " +
                                      std::to_string(backend_mem_needed / (1024 * 1024)) + " MB)";
                    res.rejected_backends.push_back(msg);
                    eval.detail = msg;
                    res.evaluations.push_back(std::move(eval));
                    continue;
                }
            } else {
                if (hw.available_system_ram() < backend_mem_needed) {
                    std::string msg = b.backend_id + ": insufficient system RAM (have " +
                                      std::to_string(hw.available_system_ram() / (1024 * 1024)) + " MB, need " +
                                      std::to_string(backend_mem_needed / (1024 * 1024)) + " MB)";
                    res.rejected_backends.push_back(msg);
                    eval.detail = msg;
                    res.evaluations.push_back(std::move(eval));
                    continue;
                }
            }
        }

        // Hardware-grounded, vendor-neutral scoring:
        // 1. Observed execution history takes precedence when available.
        float throughput = expected(b, dev);
        bool used_hist = false;
        if (measured) {
            const auto m = measured->find(b.backend_id);
            used_hist = m != measured->end() && m->second > 0.0f;
            throughput = used_hist ? m->second : throughput * tokens_per_unit;
        } else if (req.model_hash.empty()) {  // the caller does not say which model: any observation counts
            const auto hist_it = perf_history_.find(b.backend_id);
            if (hist_it != perf_history_.end() && hist_it->second > 0.0f) {
                throughput = hist_it->second;
                used_hist = true;
            }
        }

        // 2. Startup + transfer overhead, amortized by workload size.
        double transfer_ms = b.estimated_transfer_overhead_ms;
        if (is_gpu) {
            bool unified = b.supports_unified_memory || (dev && dev->is_unified_memory);
            if (!unified && transfer_ms <= 0.0 && req.model_size_bytes > 0) {
                // Conservative PCIe host->device copy estimate (~12 GB/s effective)
                transfer_ms = (static_cast<double>(req.model_size_bytes) / (12.0 * 1e9)) * 1000.0;
            }
        }
        float init_cost = (std::max)(50.0f, b.init_cost_ms) + static_cast<float>(transfer_ms);
        size_t clamped_tokens = (std::max)(size_t{16}, (std::min)(req.workload_tokens, size_t{2048}));
        float workload_scale = 128.0f / static_cast<float>(clamped_tokens);
        float init_cost_factor = 1.0f + (init_cost / 1000.0f) * workload_scale;
        if (req.prefer_latency) {
            init_cost_factor *= 2.0f;
        }

        // 3. Memory headroom factor (1.0x to 2.0x)
        size_t avail_pool = is_gpu && dev && dev->vram_bytes > 0 ? dev->vram_bytes : hw.available_system_ram();
        float ram_headroom_factor = 1.0f;
        if (backend_mem_needed > 0 && avail_pool > 0) {
            float ratio = static_cast<float>(avail_pool) / static_cast<float>(backend_mem_needed);
            ram_headroom_factor = (std::min)(2.0f, (std::max)(1.0f, ratio / 2.0f));
        }

        float score = (throughput * ram_headroom_factor) / init_cost_factor + (b.priority * 0.001f);

        std::ostringstream bld;
        bld << std::fixed << std::setprecision(2)
            << "eff_thr=" << throughput << (used_hist ? "(hist)" : "")
            << ", headroom=" << ram_headroom_factor
            << ", overhead_f=" << init_cost_factor
            << ", transfer_ms=" << transfer_ms
            << ", mem_mb=" << (backend_mem_needed / (1024 * 1024)) << (pages ? " (pages experts)" : "");

        eval.eligible = true;
        eval.score = score;
        eval.detail = bld.str();
        res.evaluations.push_back(eval);

        candidates.push_back({&b, dev, score, used_hist, backend_mem_needed, bld.str()});
    }

    if (!candidates.empty()) {
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.score > b.score;
        });

        const auto& win = candidates.front();
        res.selected_backend = win.caps->backend_id;
        res.used_benchmark_history = win.used_history;
        res.selected_device_index = win.caps->target_device_index;
        if (win.device) res.selected_device_name = win.device->name;
        res.score = win.score;
        res.score_breakdown = win.breakdown;
        if (win.mem_needed > 0) res.estimated_memory_bytes = win.mem_needed;

        std::ostringstream oss;
        oss << "Auto-selected backend '" << res.selected_backend << "' (score="
            << std::fixed << std::setprecision(2) << win.score << "; " << win.breakdown << ")";
        res.reason = oss.str();
        return res;
    }

    // 3. Fallback to CPU if allowed
    if (req.allow_cpu_fallback) {
        for (const auto& b : backends_) {
            if (b.backend_id == "hydroxl_cpu" || (!b.requires_vulkan && !b.requires_cuda && !b.requires_metal)) {
                res.selected_backend = b.backend_id;
                res.is_fallback = true;
                res.reason = "Fallback to " + b.backend_id + " (no candidate passed all primary constraints)";
                return res;
            }
        }
    }

    res.selected_backend = "";
    res.reason = "No candidate backend satisfied model and hardware constraints";
    return res;
}

std::shared_ptr<IInferenceEngine> EngineOrchestrator::create_engine(
    const SelectionResult& sel,
    const SelectionRequest& req,
    std::string& error_out
) {
    std::lock_guard<std::mutex> lk(mu_);

    CreationReport report;
    report.requested_backend = req.forced_backend.empty() ? sel.selected_backend : req.forced_backend;
    report.selected_backend  = sel.selected_backend;
    report.fell_back         = sel.is_fallback;
    if (sel.is_fallback) {
        report.failure_reason = sel.reason;
        for (const auto& r : sel.rejected_backends) report.failure_reason += "; " + r;
    }

    if (sel.selected_backend.empty()) {
        error_out = "Cannot create engine: no backend was selected (" + sel.reason + ")";
        report.failure_reason = error_out;
        last_report_ = report;
        return nullptr;
    }

    auto create_named = [&](const std::string& name) -> std::shared_ptr<IInferenceEngine> {
        auto it = factories_.find(name);
        if (it != factories_.end() && it->second) {
            return it->second();
        }
        return nullptr;
    };

    auto try_cpu_fallback = [&](const std::string& primary_failure) -> std::shared_ptr<IInferenceEngine> {
        std::string hydroxl_err;
        std::string lc_err;
        for (const char* cpu_id : {"hydroxl_cpu", "llamacpp_cpu"}) {
            auto fallback = create_named(cpu_id);
            std::string& err_ref = (std::string(cpu_id) == "hydroxl_cpu") ? hydroxl_err : lc_err;
            if (fallback) {
                if (req.context_size_override > 0) fallback->set_context_size(req.context_size_override);
                if (fallback->initialize(req.model_path, err_ref)) {
                    error_out.clear();
                    report.fell_back = true;
                    report.failure_reason = primary_failure;
                    report.actual_backend = fallback->backend_id();
                    last_report_ = report;
                    return fallback;
                }
            }
        }
        std::string combined_err = hydroxl_err;
        if (!lc_err.empty()) {
            if (!combined_err.empty()) combined_err += "; ";
            combined_err += lc_err;
        }
        error_out = "Primary backend '" + sel.selected_backend + "' failed (" + primary_failure +
                    "); CPU fallback also failed (" + combined_err + ")";
        report.failure_reason = error_out;
        last_report_ = report;
        return nullptr;
    };

    auto engine = create_named(sel.selected_backend);
    if (!engine) {
        std::string why = "Factory for backend '" + sel.selected_backend + "' is not registered";
        if (sel.selected_backend == "cuda") {
            why += " (this binary was built without HETEROACCEL_ENABLE_CUDA)";
        }
        error_out = why;
        if (req.allow_cpu_fallback && sel.selected_backend != "hydroxl_cpu") {
            return try_cpu_fallback(why);
        }
        report.failure_reason = why;
        last_report_ = report;
        return nullptr;
    }

    if (req.context_size_override > 0) {
        engine->set_context_size(req.context_size_override);
    }
    std::string init_err;
    if (engine->initialize(req.model_path, init_err)) {
        error_out.clear();
        report.actual_backend = engine->backend_id();
        last_report_ = report;
        return engine;
    }
    error_out = init_err;

    // Primary initialization failed: try CPU fallback if permitted
    if (req.allow_cpu_fallback && sel.selected_backend != "hydroxl_cpu") {
        return try_cpu_fallback(init_err);
    }

    report.failure_reason = init_err;
    last_report_ = report;
    return nullptr;
}

bool EngineOrchestrator::describe_model(SelectionRequest& req) {
    const auto m = collaboration::CollaborativeResourceManager::estimateModelMemory(req.model_path, static_cast<uint32_t>(req.n_ctx));
    if (m.file_size_bytes == 0) return false;
    req.model_size_bytes = m.file_size_bytes;
    req.expert_bytes = m.expert_bytes;
    req.model_hash = PerfProfile::compute_model_hash(req.model_path);
    if (m.arch.empty()) return false;
    req.model_arch = m.arch;
    req.quant_type = m.quant_type;
    req.n_layers   = m.n_layers;
    req.n_embd     = m.n_embd;
    req.n_heads    = m.n_heads;
    req.n_kv_heads = m.n_kv_heads;
    req.n_ff       = m.n_ff;
    req.vocab_size = m.vocab_size;
    return true;
}

EngineOrchestrator::CreationReport EngineOrchestrator::last_creation_report() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_report_;
}
void EngineOrchestrator::record_performance(const std::string& backend_id,
                                            float tokens_per_second,
                                            size_t peak_rss_bytes,
                                            const std::string& model_hash) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!model_hash.empty() && tokens_per_second > 0.0f) model_history_[model_hash][backend_id] = tokens_per_second;
    float current = perf_history_[backend_id];
    perf_history_[backend_id] = (std::max)(current, tokens_per_second);
    rss_history_[backend_id] = (std::max)(rss_history_[backend_id], peak_rss_bytes);
}

void EngineOrchestrator::print_diagnostics(std::ostream& out) const {
    std::lock_guard<std::mutex> lk(mu_);

    out << "========================================================\n";
    out << " Engine Orchestrator Diagnostics\n";
    out << "========================================================\n";
    out << " Registered Backends (" << backends_.size() << "):\n";
    for (const auto& b : backends_) {
        out << "   * ID: " << b.backend_id << " (" << b.backend_family << " / " << b.engine_family << ")\n";
        out << "     Health: " << (b.healthy ? "OK" : "UNHEALTHY") << " (" << b.health_status << ")\n";
        out << "     Requires Vulkan: " << (b.requires_vulkan ? "YES" : "NO")
            << ", CUDA: " << (b.requires_cuda ? "YES" : "NO")
            << ", Metal: " << (b.requires_metal ? "YES" : "NO") << "\n";
        out << "     Unified Memory: " << (b.supports_unified_memory ? "YES" : "NO")
            << ", Multi-GPU: " << (b.supports_multi_gpu ? "YES" : "NO") << "\n";
        out << "     Relative Throughput: " << b.relative_throughput
            << ", Init Cost: " << b.init_cost_ms << " ms\n";
        out << "     Priority: " << b.priority << "\n";
        if (!b.supported_ops.empty()) {
            out << "     Ops: ";
            for (const auto& op : b.supported_ops) out << op << " ";
            out << "\n";
        }
        if (!b.execution_features.empty()) {
            out << "     Features: ";
            for (const auto& ft : b.execution_features) out << ft << " ";
            out << "\n";
        }
        if (!b.supported_quant_types.empty()) {
            out << "     Quant Types: ";
            for (int q : b.supported_quant_types) out << q << " ";
            out << "\n";
        }
        if (!b.supported_arch.empty()) {
            out << "     Architectures: ";
            for (const auto& a : b.supported_arch) out << a << " ";
            out << "\n";
        }
    }

    out << "\n Observed Performance History (" << perf_history_.size() << " entries):\n";
    for (const auto& [id, tok_s] : perf_history_) {
        out << "   * " << id << " -> " << tok_s << " tok/s";
        auto it = rss_history_.find(id);
        if (it != rss_history_.end() && it->second > 0) {
            out << " (Peak RSS: " << (it->second / (1024 * 1024)) << " MB)";
        }
        out << "\n";
    }
    out << "========================================================\n";
}

} // namespace orchestration
} // namespace agr
