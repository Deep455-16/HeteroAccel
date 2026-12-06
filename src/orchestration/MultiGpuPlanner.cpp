// src/orchestration/MultiGpuPlanner.cpp
// Phase 36: Multi-GPU & Heterogeneous Execution Placement Foundation
#include "orchestration/MultiGpuPlanner.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <numeric>
#include <sstream>
#include <vector>

namespace agr {
namespace orchestration {

namespace {

std::string lowerStr(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

struct GpuCandidate {
    const DeviceInfo* dev = nullptr;
    std::string api;
    std::string backend_id;
    int api_index = 0;
    size_t usable_bytes = 0;
};

std::vector<GpuCandidate> collectGpuCandidates(const HardwareDetector& hw,
                                               const std::string& preferred_api,
                                               float util_limit) {
    std::vector<GpuCandidate> out;
    const std::string pref = lowerStr(preferred_api);
    if (pref == "cpu") return out;

    const float util = std::clamp(util_limit, 0.25f, 0.98f);
    for (const auto* d : hw.gpu_devices()) {
        if (!d || d->is_software_emulated) continue;

        auto add = [&](const char* api, const char* bid, int idx) {
            GpuCandidate c;
            c.dev = d;
            c.api = api;
            c.backend_id = bid;
            c.api_index = idx;
            size_t cap = d->vram_bytes > 0 ? d->vram_bytes : hw.available_system_ram();
            c.usable_bytes = static_cast<size_t>(static_cast<double>(cap) * util);
            out.push_back(std::move(c));
        };

        if ((pref.empty() || pref == "cuda") &&
            (d->cuda_ok || (d->api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CUDA)))) {
            add("CUDA", "cuda", d->cuda_device_index >= 0 ? d->cuda_device_index : 0);
        } else if ((pref.empty() || pref == "metal") &&
                   (d->metal_ok || (d->api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal)))) {
            add("Metal", "metal", d->metal_device_index >= 0 ? d->metal_device_index : 0);
        } else if ((pref.empty() || pref == "vulkan") &&
                   (d->vulkan_ok || (d->api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan)))) {
            add("Vulkan", "llamacpp_vulkan", d->vulkan_device_index >= 0 ? d->vulkan_device_index : 0);
        }
    }

    std::sort(out.begin(), out.end(), [](const GpuCandidate& a, const GpuCandidate& b) {
        return a.usable_bytes > b.usable_bytes;
    });
    return out;
}

} // namespace

ExecutionPlacementPlan MultiGpuPlanner::plan(const PlacementRequest& req,
                                             const HardwareDetector& hw) {
    ExecutionPlacementPlan out;
    out.total_layers = req.n_layers;
    out.total_estimated_bytes = req.model_bytes + req.kv_cache_bytes + req.activation_bytes;

    if (req.n_layers == 0) {
        out.valid = false;
        out.summary = "Invalid placement request: n_layers must be > 0";
        return out;
    }

    size_t host_usable_ram = static_cast<size_t>(
        static_cast<double>(hw.available_system_ram()) * std::clamp(req.memory_utilization_limit, 0.25f, 0.98f));

    std::string host_cpu_name = "Host CPU";
    for (const auto& d : hw.devices()) {
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) {
            host_cpu_name = d.name;
            break;
        }
    }

    auto gpus = collectGpuCandidates(hw, req.preferred_api, req.memory_utilization_limit);

    // 1. Single GPU fit
    for (const auto& g : gpus) {
        if (out.total_estimated_bytes <= g.usable_bytes) {
            out.mode = PlacementMode::SingleGpu;
            out.gpu_layers = req.n_layers;
            out.cpu_layers = 0;
            out.valid = true;

            DeviceSlice s;
            s.backend_id = g.backend_id;
            s.device_name = g.dev->name;
            s.api = g.api;
            s.device_index = g.api_index;
            s.layer_start = 0;
            s.layer_end = req.n_layers;
            s.assigned_bytes = out.total_estimated_bytes;
            s.device_available_bytes = g.usable_bytes;
            s.split_ratio = 1.0f;
            s.is_cpu = false;
            s.is_unified_memory = g.dev->is_unified_memory;
            out.slices.push_back(std::move(s));

            std::ostringstream ss;
            ss << "Single GPU placement on " << g.api << " (" << g.dev->name << "): all "
               << req.n_layers << " layers fit within " << (g.usable_bytes / (1024 * 1024)) << " MB usable budget";
            out.summary = ss.str();
            return out;
        }
    }

    // 2. Multi-GPU layer split across same-API GPUs
    if (req.allow_multi_gpu && gpus.size() >= 2) {
        std::map<std::string, std::vector<GpuCandidate>> by_api;
        for (const auto& g : gpus) by_api[g.api].push_back(g);

        std::vector<GpuCandidate> best_group;
        size_t best_sum = 0;
        for (const auto& kv : by_api) {
            if (kv.second.size() < 2) continue;
            size_t sum = 0;
            for (const auto& c : kv.second) sum += c.usable_bytes;
            if (sum >= out.total_estimated_bytes && sum > best_sum) {
                best_sum = sum;
                best_group = kv.second;
            }
        }

        if (best_group.size() >= 2) {
            out.mode = PlacementMode::MultiGpuLayerSplit;
            out.gpu_layers = req.n_layers;
            out.cpu_layers = 0;
            out.valid = true;

            uint32_t cursor = 0;
            size_t total_usable = 0;
            for (const auto& c : best_group) total_usable += c.usable_bytes;

            for (size_t i = 0; i < best_group.size(); ++i) {
                const auto& c = best_group[i];
                float ratio = total_usable > 0
                                  ? static_cast<float>(static_cast<double>(c.usable_bytes) / static_cast<double>(total_usable))
                                  : (1.0f / static_cast<float>(best_group.size()));
                uint32_t count = (i + 1 == best_group.size())
                                     ? (req.n_layers - cursor)
                                     : std::min<uint32_t>(req.n_layers - cursor,
                                                          std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(ratio * req.n_layers))));
                DeviceSlice s;
                s.backend_id = c.backend_id;
                s.device_name = c.dev->name;
                s.api = c.api;
                s.device_index = c.api_index;
                s.layer_start = cursor;
                s.layer_end = cursor + count;
                s.assigned_bytes = static_cast<size_t>(
                    static_cast<double>(out.total_estimated_bytes) * (static_cast<double>(count) / req.n_layers));
                s.device_available_bytes = c.usable_bytes;
                s.split_ratio = ratio;
                s.is_cpu = false;
                s.is_unified_memory = c.dev->is_unified_memory;
                out.slices.push_back(std::move(s));
                out.tensor_split.push_back(ratio);
                cursor += count;
            }

            std::ostringstream ss;
            ss << "Multi-GPU layer split across " << best_group.size() << " " << best_group[0].api
               << " devices (" << req.n_layers << " layers total)";
            out.summary = ss.str();
            return out;
        }
    }

    // 3. CPU-GPU Hybrid placement (partial GPU offload + CPU remainder)
    const size_t bytes_per_layer = std::max<size_t>(1, out.total_estimated_bytes / req.n_layers);
    if (req.allow_cpu_gpu_hybrid && !gpus.empty()) {
        const auto& g = gpus.front();
        uint32_t fit_layers = static_cast<uint32_t>(g.usable_bytes / bytes_per_layer);
        if (fit_layers >= 1 && fit_layers < req.n_layers) {
            uint32_t rem_layers = req.n_layers - fit_layers;
            size_t gpu_bytes = static_cast<size_t>(fit_layers) * bytes_per_layer;
            size_t cpu_bytes = out.total_estimated_bytes - gpu_bytes;
            if (host_usable_ram == 0 || cpu_bytes <= host_usable_ram) {
                out.mode = PlacementMode::CpuGpuHybrid;
                out.gpu_layers = fit_layers;
                out.cpu_layers = rem_layers;
                out.valid = true;

                DeviceSlice gs;
                gs.backend_id = g.backend_id;
                gs.device_name = g.dev->name;
                gs.api = g.api;
                gs.device_index = g.api_index;
                gs.layer_start = 0;
                gs.layer_end = fit_layers;
                gs.assigned_bytes = gpu_bytes;
                gs.device_available_bytes = g.usable_bytes;
                gs.split_ratio = static_cast<float>(fit_layers) / static_cast<float>(req.n_layers);
                gs.is_cpu = false;
                gs.is_unified_memory = g.dev->is_unified_memory;
                out.slices.push_back(std::move(gs));

                DeviceSlice cs;
                cs.backend_id = "llamacpp_cpu";
                cs.device_name = host_cpu_name;
                cs.api = "CPU";
                cs.device_index = 0;
                cs.layer_start = fit_layers;
                cs.layer_end = req.n_layers;
                cs.assigned_bytes = cpu_bytes;
                cs.device_available_bytes = host_usable_ram;
                cs.split_ratio = static_cast<float>(rem_layers) / static_cast<float>(req.n_layers);
                cs.is_cpu = true;
                out.slices.push_back(std::move(cs));

                std::ostringstream ss;
                ss << "CPU-GPU hybrid placement: " << fit_layers << "/" << req.n_layers << " layers on "
                   << g.api << " (" << g.dev->name << "), remaining " << rem_layers << " layers on CPU";
                out.summary = ss.str();
                return out;
            }
        }
    }

    // 4. CPU-only fallback
    if (host_usable_ram == 0 || out.total_estimated_bytes <= host_usable_ram) {
        out.mode = PlacementMode::CpuOnly;
        out.gpu_layers = 0;
        out.cpu_layers = req.n_layers;
        out.valid = true;

        DeviceSlice cs;
        cs.backend_id = "hydroxl_cpu";
        cs.device_name = host_cpu_name;
        cs.api = "CPU";
        cs.device_index = 0;
        cs.layer_start = 0;
        cs.layer_end = req.n_layers;
        cs.assigned_bytes = out.total_estimated_bytes;
        cs.device_available_bytes = host_usable_ram;
        cs.split_ratio = 1.0f;
        cs.is_cpu = true;
        out.slices.push_back(std::move(cs));

        out.summary = "CPU-only placement (" + std::to_string(req.n_layers) + " layers on " + host_cpu_name + ")";
        if (!gpus.empty()) {
            out.warnings.push_back("Available GPU VRAM insufficient for layer placement; fell back to host CPU");
        }
        return out;
    }

    out.valid = false;
    out.mode = PlacementMode::CpuOnly;
    std::ostringstream err;
    err << "Insufficient memory across all GPUs and host RAM (need "
        << (out.total_estimated_bytes / (1024 * 1024)) << " MB, host usable "
        << (host_usable_ram / (1024 * 1024)) << " MB)";
    out.summary = err.str();
    return out;
}

std::vector<TaskDeviceAssignment> MultiGpuPlanner::planHeterogeneousTasks(
    const std::vector<TaskPlacementNeed>& tasks,
    const HardwareDetector& hw) {
    std::vector<TaskDeviceAssignment> out;
    auto gpus = collectGpuCandidates(hw, "", 0.90f);
    std::vector<size_t> gpu_free(gpus.size());
    for (size_t i = 0; i < gpus.size(); ++i) gpu_free[i] = gpus[i].usable_bytes;
    std::vector<bool> gpu_busy(gpus.size(), false);

    size_t cpu_free = hw.available_system_ram();
    std::string cpu_name = "Host CPU";
    for (const auto& d : hw.devices()) {
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) {
            cpu_name = d.name;
            break;
        }
    }

    for (const auto& t : tasks) {
        TaskDeviceAssignment a;
        a.task_id = t.task_id;
        const std::string pref = lowerStr(t.preferred_api);

        int chosen_gpu = -1;
        if (t.prefer_gpu && pref != "cpu") {
            // First pass: idle GPU that matches preference and fits memory
            for (size_t i = 0; i < gpus.size(); ++i) {
                if (gpu_busy[i]) continue;
                if (!pref.empty() && lowerStr(gpus[i].api) != pref) continue;
                if (gpu_free[i] >= t.required_bytes) {
                    chosen_gpu = static_cast<int>(i);
                    break;
                }
            }
            // Second pass: any GPU with remaining free memory if all GPUs already have tasks
            if (chosen_gpu < 0) {
                for (size_t i = 0; i < gpus.size(); ++i) {
                    if (!pref.empty() && lowerStr(gpus[i].api) != pref) continue;
                    if (gpu_free[i] >= t.required_bytes) {
                        chosen_gpu = static_cast<int>(i);
                        break;
                    }
                }
            }
        }

        if (chosen_gpu >= 0) {
            size_t gi = static_cast<size_t>(chosen_gpu);
            gpu_busy[gi] = true;
            if (gpu_free[gi] >= t.required_bytes) gpu_free[gi] -= t.required_bytes;
            a.api = gpus[gi].api;
            a.device_name = gpus[gi].dev->name;
            a.device_index = gpus[gi].api_index;
            a.is_gpu = true;
            a.fits = true;
            a.reason = "Assigned to " + a.api + " device #" + std::to_string(a.device_index) + " (" + a.device_name + ")";
        } else {
            a.api = "CPU";
            a.device_name = cpu_name;
            a.device_index = 0;
            a.is_gpu = false;
            a.fits = (cpu_free == 0 || cpu_free >= t.required_bytes);
            if (a.fits && cpu_free >= t.required_bytes) cpu_free -= t.required_bytes;
            a.reason = t.prefer_gpu
                           ? "Assigned to CPU (no idle/fitting GPU available)"
                           : "Assigned to CPU per task preference";
        }
        out.push_back(std::move(a));
    }
    return out;
}

} // namespace orchestration
} // namespace agr
