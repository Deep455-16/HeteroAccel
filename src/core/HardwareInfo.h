#pragma once
//
// HardwareInfo.h
//
// Clean, API-agnostic representation of everything Phase 1 detects.
// Nothing in this file depends on Windows headers, Vulkan headers, or
// CUDA headers -- those live only inside the detector .cpp files.
//

#include <cstdint>
#include <string>
#include <vector>

namespace agr {

// ---------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------
struct CPUInfo {
    std::string vendor;          // e.g. "GenuineIntel", "AuthenticAMD", "Apple"
    std::string model_name;      // e.g. "Intel(R) Core(TM) i5-1235U"
    uint32_t logical_processors = 0;
    uint32_t physical_cores = 0; // 0 if it could not be determined
    std::string architecture;    // "x86_64", "arm64", "unknown"

    // Phase 39: Performance-oriented topology & SIMD/ISA feature detection (additive)
    uint32_t performance_cores = 0;   // Super+Performance cores on Apple Silicon; else physical_cores
    uint32_t cache_line_bytes = 64;   // 128 on Apple Silicon, 64 typical x86
    bool has_neon = false;
    bool has_arm_dotprod = false;
    bool has_arm_i8mm = false;
    bool has_fp16 = false;
    bool has_apple_accelerate = false;
    bool has_avx = false;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_f16c = false;
    bool has_avx512f = false;
    bool has_avx512bw = false;
    bool has_avx512vnni = false;
    bool has_cblas = false;
};

// ---------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------
struct MemoryInfo {
    uint64_t total_physical_mb = 0;
    uint64_t available_physical_mb = 0;
};

// ---------------------------------------------------------------------
// GPU enumeration (vendor-neutral)
// ---------------------------------------------------------------------
enum class GPUVendor { Unknown, Intel, AMD, NVIDIA, Apple };
enum class GPUKind { Unknown, Integrated, Dedicated };

struct GPUInfo {
    std::string name;
    GPUVendor vendor = GPUVendor::Unknown;
    GPUKind kind = GPUKind::Unknown;
    uint64_t dedicated_vram_mb = 0;          // 0 if none / not applicable
    uint64_t shared_system_memory_mb = 0;    // 0 if none / not applicable
    uint64_t total_accessible_memory_mb = 0; // best-effort sum
    // True only when this record came from a real enumeration API
    // (DXGI on Windows). Never fabricated.
    bool detected_via_native_api = false;
};

// ---------------------------------------------------------------------
// Vulkan
// ---------------------------------------------------------------------
struct VulkanQueueFamilyInfo {
    uint32_t index = 0;
    uint32_t queue_count = 0;
    bool supports_graphics = false;
    bool supports_compute = false;
    bool supports_transfer = false;
};

struct VulkanDeviceInfo {
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string device_type; // "Discrete GPU","Integrated GPU","CPU","Virtual GPU","Other"
    uint32_t api_version_major = 0;
    uint32_t api_version_minor = 0;
    uint32_t api_version_patch = 0;
    uint32_t driver_version_raw = 0;
    uint64_t device_local_memory_mb = 0;
    uint64_t host_visible_memory_mb = 0;
    std::vector<VulkanQueueFamilyInfo> queue_families;
    bool has_compute_capable_queue = false;
    // True for CPU-based Vulkan implementations (llvmpipe, lavapipe, SwiftShader, ...).
    // These must never be treated as evidence of physical GPU acceleration.
    bool is_software_emulated = false;
};

// Classifies a Vulkan device as a software rasterizer from its type string
// ("CPU") and/or driver-reported name. Pure function, unit-testable.
inline bool isSoftwareVulkanDevice(const std::string& device_type, const std::string& name) {
    if (device_type == "CPU") return true;
    std::string lower;
    lower.reserve(name.size());
    for (char c : name) lower.push_back(static_cast<char>((c >= 'A' && c <= 'Z') ? c + 32 : c));
    static const char* const kMarkers[] = {"llvmpipe", "lavapipe", "swiftshader", "softpipe",
                                           "software rasterizer", "microsoft basic render"};
    for (const char* m : kMarkers) {
        if (lower.find(m) != std::string::npos) return true;
    }
    return false;
}

struct VulkanInfo {
    bool available = false;
    bool has_physical_gpu = false;  // true only when a non-software physical GPU has a compute queue
    std::string unavailable_reason; // populated when available == false
    uint32_t instance_api_version_major = 0;
    uint32_t instance_api_version_minor = 0;
    uint32_t instance_api_version_patch = 0;
    std::vector<VulkanDeviceInfo> devices;
};

// ---------------------------------------------------------------------
// CUDA (optional)
// ---------------------------------------------------------------------
struct CUDADeviceInfo {
    int index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    size_t total_memory_bytes = 0;
    size_t free_memory_bytes = 0;      // live driver query; 0 if unknown
    int multiprocessor_count = 0;
    bool integrated = false;
    bool meets_min_capability = false; // compute capability >= 5.0 (GGML_CUDA minimum)
};

struct CUDAInfo {
    bool available = false;
    std::string unavailable_reason;
    int driver_version = 0; // e.g. 12040 == 12.4, 0 if unknown
    std::vector<CUDADeviceInfo> devices;
};

// ---------------------------------------------------------------------
// Apple Metal (optional)
// ---------------------------------------------------------------------
struct MetalDeviceInfo {
    int index = 0;
    std::string name;
    uint64_t registry_id = 0;
    bool has_unified_memory = false;
    bool is_low_power = false;
    bool is_removable = false;
    bool is_headless = false;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length_bytes = 0;
    uint32_t max_threads_per_threadgroup = 0;
    std::string gpu_family;
    bool supports_float16 = true;
    bool supports_bfloat16 = false;
    bool supports_simdgroup_matrix = false;
};

struct MetalInfo {
    bool available = false;
    std::string unavailable_reason;
    std::vector<MetalDeviceInfo> devices;
};

// ---------------------------------------------------------------------
// Aggregate
// ---------------------------------------------------------------------
struct HardwareInfo {
    CPUInfo cpu;
    MemoryInfo memory;
    std::vector<GPUInfo> gpus;
    VulkanInfo vulkan;
    CUDAInfo cuda;
    MetalInfo metal;
};

inline const char* toString(GPUVendor v) {
    switch (v) {
        case GPUVendor::Intel: return "Intel";
        case GPUVendor::AMD: return "AMD";
        case GPUVendor::NVIDIA: return "NVIDIA";
        case GPUVendor::Apple: return "Apple";
        default: return "Unknown";
    }
}

inline const char* toString(GPUKind k) {
    switch (k) {
        case GPUKind::Integrated: return "Integrated";
        case GPUKind::Dedicated: return "Dedicated";
        default: return "Unknown";
    }
}

} // namespace agr
