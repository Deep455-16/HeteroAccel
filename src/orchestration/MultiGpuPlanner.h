// src/orchestration/MultiGpuPlanner.h
// Phase 36: Multi-GPU & Heterogeneous Execution Placement Foundation
#pragma once

#include "orchestration/HardwareDetector.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace agr {
namespace orchestration {

enum class PlacementMode {
    SingleGpu,
    MultiGpuLayerSplit,
    CpuGpuHybrid,
    CpuOnly
};

inline const char* placementModeToString(PlacementMode m) noexcept {
    switch (m) {
        case PlacementMode::SingleGpu:          return "single_gpu";
        case PlacementMode::MultiGpuLayerSplit: return "multi_gpu_layer_split";
        case PlacementMode::CpuGpuHybrid:       return "cpu_gpu_hybrid";
        case PlacementMode::CpuOnly:            return "cpu_only";
    }
    return "cpu_only";
}

struct DeviceSlice {
    std::string backend_id;
    std::string device_name;
    std::string api;           // "CUDA", "Metal", "Vulkan", "CPU"
    int device_index = 0;
    uint32_t layer_start = 0;  // inclusive
    uint32_t layer_end = 0;    // exclusive
    size_t assigned_bytes = 0;
    size_t device_available_bytes = 0;
    float split_ratio = 0.0f;
    bool is_cpu = false;
    bool is_unified_memory = false;
};

struct ExecutionPlacementPlan {
    PlacementMode mode = PlacementMode::CpuOnly;
    std::vector<DeviceSlice> slices;
    std::vector<float> tensor_split; // proportions across GPU slices when >= 2 GPUs
    uint32_t total_layers = 0;
    uint32_t gpu_layers = 0;
    uint32_t cpu_layers = 0;
    size_t total_estimated_bytes = 0;
    bool valid = false;
    std::string summary;
    std::vector<std::string> warnings;
};

struct PlacementRequest {
    uint32_t n_layers = 0;
    size_t model_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t activation_bytes = 0;
    std::string preferred_api;          // empty = auto; else "CUDA", "Metal", "Vulkan", "CPU"
    bool allow_multi_gpu = true;
    bool allow_cpu_gpu_hybrid = true;
    float memory_utilization_limit = 0.85f;
};

struct TaskPlacementNeed {
    std::string task_id;
    size_t required_bytes = 0;
    bool prefer_gpu = true;
    std::string preferred_api;
};

struct TaskDeviceAssignment {
    std::string task_id;
    std::string api;
    std::string device_name;
    int device_index = 0;
    bool is_gpu = false;
    bool fits = false;
    std::string reason;
};

class MultiGpuPlanner {
public:
    static ExecutionPlacementPlan plan(const PlacementRequest& req, const HardwareDetector& hw);

    static std::vector<TaskDeviceAssignment> planHeterogeneousTasks(
        const std::vector<TaskPlacementNeed>& tasks,
        const HardwareDetector& hw);
};

} // namespace orchestration
} // namespace agr
