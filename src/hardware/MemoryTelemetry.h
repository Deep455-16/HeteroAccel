// src/hardware/MemoryTelemetry.h
// Phase 38: Cross-platform unified memory, process residency, mincore() mmap
// page tracking, and model execution feasibility telemetry.
// Keep this header strictly platform-independent C++17 (no OS/Metal headers).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace agr {

enum class SystemMemoryPressure {
    NORMAL = 0,
    WARNING = 1,
    CRITICAL = 2
};

inline const char* memoryPressureToString(SystemMemoryPressure p) noexcept {
    switch (p) {
        case SystemMemoryPressure::NORMAL:   return "NORMAL";
        case SystemMemoryPressure::WARNING:  return "WARNING";
        case SystemMemoryPressure::CRITICAL: return "CRITICAL";
    }
    return "UNKNOWN";
}

/// What the user reads when the GPU has no room for a model's work, even after waiting and giving memory back.
inline constexpr const char* kGpuOutOfMemory =
    "the GPU is out of memory. Another program is probably using a lot of it, for example a second model: close it and try again";

struct SystemMemorySnapshot {
    uint64_t total_physical_bytes = 0;
    uint64_t available_reclaimable_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t wired_bytes = 0;
    uint64_t compressed_bytes = 0;
    uint64_t system_anonymous_bytes = 0;
    uint64_t system_file_backed_bytes = 0;
    uint64_t swap_total_bytes = 0;
    uint64_t swap_used_bytes = 0;
    SystemMemoryPressure pressure = SystemMemoryPressure::NORMAL;
    SystemMemoryPressure os_pressure = SystemMemoryPressure::NORMAL;
    bool os_pressure_queried = false;
    bool pressure_from_heuristic = false;
    bool simulated_override = false;
};

struct ProcessMemorySnapshot {
    uint64_t virtual_bytes = 0;
    uint64_t resident_rss_bytes = 0;
    uint64_t peak_resident_rss_bytes = 0;
    uint64_t phys_footprint_bytes = 0;
    uint64_t peak_phys_footprint_bytes = 0;
    uint64_t anonymous_resident_bytes = 0;
    uint64_t file_backed_resident_bytes = 0;
    uint64_t compressed_bytes = 0;
    uint64_t decompressed_bytes = 0;  ///< Since the process started; 0 where the system does not say
};

struct MappedRegionResidency {
    uint64_t virtual_mapped_bytes = 0;
    uint64_t resident_incore_bytes = 0;
    uint64_t total_pages = 0;
    uint64_t resident_pages = 0;
    uint32_t page_size_bytes = 0;
    bool measured = false;
};

struct ModelMemoryInputs {
    uint64_t file_size_bytes = 0;
    uint64_t quantized_mmap_virtual_bytes = 0;
    uint64_t uploaded_f32_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t active_weights_per_token_bytes = 0; // dense = all quant weights; MoE = attn + (k_used/n_experts)*moe + lm_head
    uint64_t already_incore_bytes = 0;
    uint64_t gpu_recommended_working_set_bytes = 0;
    bool unified_memory = false;
};

struct ModelExecutionFeasibility {
    uint64_t file_size_bytes = 0;
    uint64_t quantized_mmap_virtual_bytes = 0;
    uint64_t uploaded_f32_bytes = 0;
    uint64_t kv_cache_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t active_weights_per_token_bytes = 0;
    uint64_t minimum_execution_bytes = 0;
    uint64_t full_residency_working_set_bytes = 0;
    uint64_t host_available_bytes = 0;
    uint64_t gpu_recommended_working_set_bytes = 0;
    bool unified_memory = false;
    bool loadable = false;
    bool execution_feasible = false;
    bool full_residency_feasible = false;
    bool performance_feasible = false;
    uint32_t recommended_prefill_batch = 32;
    SystemMemoryPressure pressure = SystemMemoryPressure::NORMAL;
    std::string warning_message;
    std::string summary;
};

class MemoryTelemetry {
public:
    static SystemMemorySnapshot captureSystem();

    /// macOS answers frequent callers with a copy of its memory statistics that can be a second old. When that copy
    /// is clearly out of date, as after closing a model, this waits until it is renewed (1.5 s at most); otherwise
    /// it returns at once. Call it before deciding how much to load, not for every token.
    static void awaitCurrentReading();

    static ProcessMemorySnapshot captureProcess();
    static MappedRegionResidency inspectMappedRegion(const void* addr, size_t len);

    static ModelExecutionFeasibility assessFeasibility(const ModelMemoryInputs& in);

    // Deterministic testing hook for simulating constrained RAM and memory pressure.
    // Pass 0 to restore real OS queries.
    static void setSimulatedAvailableBytesForTesting(uint64_t bytes,
                                                     SystemMemoryPressure pressure_override = SystemMemoryPressure::NORMAL);
    static void clearSimulatedAvailableBytesForTesting();
    /// Adds to what captureProcess() reports as decompressed. Pass 0 to stop.
    static void setSimulatedDecompressedBytesForTesting(uint64_t bytes);
    /// After `skip` more command buffers, the next `count` are treated as failed for lack of GPU memory. They did run, so
    /// whatever they changed has to be undone. Pass 0, 0 to stop.
    static void setSimulatedGpuMemoryFailuresForTesting(uint32_t skip, uint32_t count);
    /// For the GPU engines: whether the command buffer just finished is one of those.
    static bool takeSimulatedGpuMemoryFailure();
};

} // namespace agr
