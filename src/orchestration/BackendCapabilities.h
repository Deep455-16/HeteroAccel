// src/orchestration/BackendCapabilities.h
// Phase 21: Backend Capability Descriptor

#pragma once

#include "orchestration/HardwareDetector.h"
#include <cctype>
#include <string>
#include <vector>
#include <algorithm>

namespace agr {
namespace orchestration {

struct BackendCapabilities {
    std::string backend_id;      // "hydroxl_cpu", "hydroxl_vulkan", "hydroxl_metal", "metal", "cuda", "plugin:<name>"
    std::string backend_family;  // "CPU", "Vulkan", "Metal", "CUDA", "Plugin"
    std::string engine_family;   // "HydroXL", "llama.cpp", "Colibri", "Plugin"

    // Supported quantization types (GGML type IDs)
    std::vector<int> supported_quant_types;

    // Supported model architectures
    std::vector<std::string> supported_arch;  // "llama", "qwen2", "phi3", etc.

    // Standardized Phase 36 capabilities
    std::vector<std::string> supported_ops;      // e.g. "matvec", "rmsnorm", "attention", ...
    std::vector<std::string> supported_dtypes;   // e.g. "F32", "F16", "Q4_K", "Q8_0"
    std::vector<std::string> execution_features; // e.g. "streaming", "unified_memory", "multi_gpu"

    // Hardware requirements
    bool requires_cuda = false;
    bool requires_vulkan = false;
    bool requires_metal = false;
    int target_device_index = 0;
    size_t min_vram_bytes = 0;    // 0 for CPU backends
    size_t min_ram_bytes = 0;
    bool supports_unified_memory = false;
    bool supports_multi_gpu = false;
    bool uses_quantized_weights = false;
    /// Architectures whose expert weights this backend keeps partly on disk when memory is short.
    std::vector<std::string> expert_paging_arch;
    bool pages_experts(const std::string& arch) const {
        return std::find(expert_paging_arch.begin(), expert_paging_arch.end(), arch) != expert_paging_arch.end();
    }

    // Health and lifecycle status
    bool healthy = true;
    std::string health_status = "OK";

    // Performance characteristics (from benchmark history or heuristics)
    float relative_throughput = 1.0f;  // normalized, 1.0 = baseline CPU
    float init_cost_ms = 1000.0f;      // estimated cold-start cost
    double estimated_transfer_overhead_ms = 0.0;

    // Priority for tie-breaking
    int priority = 0;

    bool is_available(const HardwareDetector& hw) const {
        if (!healthy) {
            return false;
        }
        if (requires_cuda && !hw.has_cuda()) {
            return false;
        }
        if (requires_vulkan && !hw.has_vulkan()) {
            return false;
        }
        if (requires_metal && !hw.has_metal()) {
            return false;
        }
        if (min_vram_bytes > 0) {
            const auto* gpu = requires_cuda ? hw.best_cuda_gpu()
                            : (requires_metal ? hw.best_metal_gpu()
                            : (requires_vulkan ? hw.best_vulkan_gpu() : nullptr));
            if (!gpu) gpu = hw.best_gpu();
            if (!gpu || gpu->vram_bytes < min_vram_bytes) {
                return false;
            }
        }
        if (min_ram_bytes > 0) {
            if (hw.available_system_ram() < min_ram_bytes) {
                return false;
            }
        }
        return true;
    }

    bool supports_ops(const std::vector<std::string>& required_ops) const {
        if (required_ops.empty() || supported_ops.empty()) return true;
        for (const auto& req_op : required_ops) {
            std::string lr = req_op;
            std::transform(lr.begin(), lr.end(), lr.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            bool found = false;
            for (const auto& sup_op : supported_ops) {
                std::string ls = sup_op;
                std::transform(ls.begin(), ls.end(), ls.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ls == lr) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    bool supports_quant(int quant_type) const {
        if (supported_quant_types.empty()) return true; // empty = wildcard
        for (int q : supported_quant_types) {
            if (q == quant_type) return true;
        }
        return false;
    }

    bool supports_arch(const std::string& arch) const {
        if (arch.empty() || supported_arch.empty()) return true; // empty = wildcard
        std::string lower_arch = arch;
        std::transform(lower_arch.begin(), lower_arch.end(), lower_arch.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        for (const auto& a : supported_arch) {
            std::string lower_a = a;
            std::transform(lower_a.begin(), lower_a.end(), lower_a.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (lower_a == lower_arch) return true;
        }
        return false;
    }
};

} // namespace orchestration
} // namespace agr
