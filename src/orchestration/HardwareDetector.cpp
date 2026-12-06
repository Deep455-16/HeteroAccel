// src/orchestration/HardwareDetector.cpp
// Phase 21: Hardware Detection & Capability Registry

#include "orchestration/HardwareDetector.h"
#include "hardware/CPUDetector.h"
#include "hardware/MemoryDetector.h"
#include "hardware/GPUDetector.h"
#include "hardware/VulkanDetector.h"
#include "hardware/CUDADetector.h"
#include "hardware/MetalDetector.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// Vulkan macros for version parsing
#ifndef VK_API_VERSION_MAJOR
#define VK_API_VERSION_MAJOR(v) ((uint32_t)(v) >> 22)
#define VK_API_VERSION_MINOR(v) (((uint32_t)(v) >> 12) & 0x3FFU)
#define VK_API_VERSION_PATCH(v) ((uint32_t)(v) & 0xFFFU)
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iomanip>

namespace agr {
namespace orchestration {

static DeviceInfo::Vendor detectVendorFromIdOrName(uint32_t vendor_id, const std::string& name) {
    if (vendor_id == 0x8086) return DeviceInfo::Vendor::Intel;
    if (vendor_id == 0x10DE) return DeviceInfo::Vendor::NVIDIA;
    if (vendor_id == 0x1002) return DeviceInfo::Vendor::AMD;
    if (vendor_id == 0x13B5) return DeviceInfo::Vendor::ARM;
    if (vendor_id == 0x106B) return DeviceInfo::Vendor::Apple;

    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("intel") != std::string::npos) return DeviceInfo::Vendor::Intel;
    if (lower.find("nvidia") != std::string::npos || lower.find("geforce") != std::string::npos) return DeviceInfo::Vendor::NVIDIA;
    if (lower.find("amd") != std::string::npos || lower.find("radeon") != std::string::npos) return DeviceInfo::Vendor::AMD;
    if (lower.find("arm") != std::string::npos) return DeviceInfo::Vendor::ARM;
    if (lower.find("apple") != std::string::npos) return DeviceInfo::Vendor::Apple;

    return DeviceInfo::Vendor::Unknown;
}

HardwareDetector& HardwareDetector::instance() {
    static HardwareDetector inst;
    return inst;
}

void HardwareDetector::detect() {
    if (is_mocked_) {
        return;
    }

    devices_.clear();
    has_vulkan_ = false;
    has_physical_vulkan_gpu_ = false;
    has_cuda_ = false;
    has_metal_ = false;
    cuda_reason_.clear();
    metal_reason_.clear();

    // 1. Detect System RAM
    auto mem_info = MemoryDetector::detect();
    total_system_ram_ = static_cast<size_t>(mem_info.total_physical_mb) * 1024ULL * 1024ULL;

    // 2. Detect CPU
    auto cpu_info = CPUDetector::detect();
    DeviceInfo cpu_dev;
    cpu_dev.name = cpu_info.model_name.empty() ? "Host CPU" : cpu_info.model_name;
    cpu_dev.vendor = detectVendorFromIdOrName(0, cpu_info.vendor + " " + cpu_info.model_name);
    cpu_dev.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::CPU);
    cpu_dev.vram_bytes = 0;
    cpu_dev.system_ram_bytes = total_system_ram_;
    cpu_dev.vulkan_ok = false;
    cpu_dev.cuda_ok = false;
    cpu_dev.vulkan_queue_count = 0;
    cpu_dev.compute_units = cpu_info.physical_cores > 0 ? cpu_info.physical_cores : cpu_info.logical_processors;
    cpu_dev.driver_version = "Native OS";
    devices_.push_back(cpu_dev);

    // 3. Detect Vulkan GPUs
    auto vk_info = VulkanDetector::detect();
    if (!vk_info.devices.empty()) {
        int vk_idx = 0;
        for (const auto& dev : vk_info.devices) {
            DeviceInfo gpu_dev;
            gpu_dev.name = dev.name;
            gpu_dev.vulkan_device_name = dev.name;
            gpu_dev.vulkan_device_index = vk_idx++;
            gpu_dev.is_software_emulated = dev.is_software_emulated;
            gpu_dev.is_unified_memory = (dev.device_type == "Integrated GPU");
            gpu_dev.vendor = detectVendorFromIdOrName(dev.vendor_id, dev.name);
            gpu_dev.api_support = dev.has_compute_capable_queue
                ? static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan)
                : static_cast<uint32_t>(DeviceInfo::APISupport::None);
            gpu_dev.vram_bytes = static_cast<size_t>(dev.device_local_memory_mb) * 1024ULL * 1024ULL;
            gpu_dev.system_ram_bytes = total_system_ram_;
            gpu_dev.vulkan_ok = dev.has_compute_capable_queue;
            gpu_dev.cuda_ok = false;

            int total_queues = 0;
            for (const auto& qf : dev.queue_families) {
                total_queues += qf.queue_count;
            }
            gpu_dev.vulkan_queue_count = total_queues;

            char drv_buf[64];
            snprintf(drv_buf, sizeof(drv_buf), "%u.%u.%u",
                     VK_API_VERSION_MAJOR(dev.driver_version_raw),
                     VK_API_VERSION_MINOR(dev.driver_version_raw),
                     VK_API_VERSION_PATCH(dev.driver_version_raw));
            gpu_dev.driver_version = drv_buf;

            if (gpu_dev.vulkan_ok) {
                has_vulkan_ = true;
                if (!dev.is_software_emulated) {
                    has_physical_vulkan_gpu_ = true;
                }
            }
            devices_.push_back(gpu_dev);
        }
    } else {
        // Fall back to OS native GPU detection (DXGI on Windows, DRM on Linux, Metal on macOS)
        // Only run this fallback on non-macOS here because Metal is explicitly detected in Step 5.
#if !defined(__APPLE__)
        auto dxgi_gpus = GPUDetector::detect();
        for (const auto& g : dxgi_gpus) {
            DeviceInfo gpu_dev;
            gpu_dev.name = g.name;
            gpu_dev.vendor = detectVendorFromIdOrName(0, g.name);
            gpu_dev.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::None);
            gpu_dev.vram_bytes = static_cast<size_t>(g.dedicated_vram_mb) * 1024ULL * 1024ULL;
            gpu_dev.system_ram_bytes = total_system_ram_;
            gpu_dev.vulkan_ok = false;
            gpu_dev.cuda_ok = false;
            gpu_dev.vulkan_queue_count = 0;
            gpu_dev.is_unified_memory = (g.kind == GPUKind::Integrated);
            gpu_dev.driver_version = "Native OS";
            devices_.push_back(gpu_dev);
        }
#endif
    }

    // 4. Detect CUDA hardware. Detection always runs (it only needs the NVIDIA
    //    driver); whether CUDA *inference* is available additionally requires a
    //    binary built with HETEROACCEL_ENABLE_CUDA, which gates the "cuda" backend
    //    registration (see OrchestratorInit.cpp). Detection != inference.
    cuda_reason_.clear();
    auto cuda_info = CUDADetector::detect();
    if (cuda_info.available && !cuda_info.devices.empty()) {
        for (const auto& cdev : cuda_info.devices) {
            if (!cdev.meets_min_capability) {
                if (cuda_reason_.empty()) {
                    cuda_reason_ = "CUDA device '" + cdev.name + "' has compute capability " +
                                   std::to_string(cdev.compute_major) + "." +
                                   std::to_string(cdev.compute_minor) +
                                   " (< 5.0 required by ggml-cuda)";
                }
                continue;
            }
            has_cuda_ = true;
            bool found_existing = false;
            for (auto& existing : devices_) {
                if (existing.name.find(cdev.name) != std::string::npos ||
                    cdev.name.find(existing.name) != std::string::npos) {
                    existing.cuda_ok = true;
                    existing.api_support |= static_cast<uint32_t>(DeviceInfo::APISupport::CUDA);
                    existing.cuda_device_index = cdev.index;
                    existing.cuda_compute_major = cdev.compute_major;
                    existing.cuda_compute_minor = cdev.compute_minor;
                    existing.cuda_total_bytes = cdev.total_memory_bytes;
                    if (existing.vram_bytes == 0) existing.vram_bytes = cdev.total_memory_bytes;
                    found_existing = true;
                    break;
                }
            }
            if (!found_existing) {
                DeviceInfo cuda_dev;
                cuda_dev.name = cdev.name;
                cuda_dev.vendor = DeviceInfo::Vendor::NVIDIA;
                cuda_dev.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::CUDA);
                cuda_dev.vram_bytes = cdev.total_memory_bytes;
                cuda_dev.system_ram_bytes = total_system_ram_;
                cuda_dev.vulkan_ok = false;
                cuda_dev.cuda_ok = true;
                cuda_dev.vulkan_queue_count = 0;
                cuda_dev.driver_version = std::to_string(cuda_info.driver_version);
                cuda_dev.cuda_device_index = cdev.index;
                cuda_dev.cuda_compute_major = cdev.compute_major;
                cuda_dev.cuda_compute_minor = cdev.compute_minor;
                cuda_dev.cuda_total_bytes = cdev.total_memory_bytes;
                cuda_dev.compute_units = static_cast<uint32_t>((std::max)(0, cdev.multiprocessor_count));
                cuda_dev.is_unified_memory = cdev.integrated;
                devices_.push_back(cuda_dev);
            }
        }
    } else {
        cuda_reason_ = cuda_info.unavailable_reason;
    }

    // 5. Detect Apple Metal GPUs
    auto metal_info = MetalDetector::detect();
    if (metal_info.available && !metal_info.devices.empty()) {
        has_metal_ = true;
        for (const auto& mdev : metal_info.devices) {
            bool found_existing = false;
            for (auto& existing : devices_) {
                if (existing.api_support == static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) continue;
                if (existing.name == mdev.name ||
                    existing.name.find(mdev.name) != std::string::npos ||
                    mdev.name.find(existing.name) != std::string::npos) {
                    existing.metal_ok = true;
                    existing.api_support |= static_cast<uint32_t>(DeviceInfo::APISupport::Metal);
                    existing.metal_device_index = mdev.index;
                    existing.metal_gpu_family = mdev.gpu_family;
                    existing.is_unified_memory = mdev.has_unified_memory;
                    existing.max_buffer_bytes = static_cast<size_t>(mdev.max_buffer_length_bytes);
                    if (existing.vram_bytes == 0) {
                        existing.vram_bytes = static_cast<size_t>(mdev.recommended_max_working_set_bytes);
                    }
                    found_existing = true;
                    break;
                }
            }
            if (!found_existing) {
                DeviceInfo m_dev;
                m_dev.name = mdev.name;
                m_dev.vendor = detectVendorFromIdOrName(0, mdev.name);
                if (m_dev.vendor == DeviceInfo::Vendor::Unknown) {
                    m_dev.vendor = DeviceInfo::Vendor::Apple;
                }
                m_dev.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::Metal);
                m_dev.vram_bytes = static_cast<size_t>(mdev.recommended_max_working_set_bytes);
                m_dev.system_ram_bytes = total_system_ram_;
                m_dev.metal_ok = true;
                m_dev.is_unified_memory = mdev.has_unified_memory;
                m_dev.metal_device_index = mdev.index;
                m_dev.metal_gpu_family = mdev.gpu_family;
                m_dev.max_buffer_bytes = static_cast<size_t>(mdev.max_buffer_length_bytes);
                m_dev.driver_version = mdev.gpu_family.empty() ? "Metal" : ("Metal " + mdev.gpu_family);
                devices_.push_back(std::move(m_dev));
            }
        }
    } else {
        metal_reason_ = metal_info.unavailable_reason;
    }
    detected_ = true;
}

const std::vector<DeviceInfo>& HardwareDetector::devices() const {
    return devices_;
}

size_t HardwareDetector::available_system_ram() const {
    if (is_mocked_) {
        return mock_avail_ram_;
    }

#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        return static_cast<size_t>(status.ullAvailPhys);
    }
#endif
    auto mem_info = MemoryDetector::detect();
    return static_cast<size_t>(mem_info.available_physical_mb) * 1024ULL * 1024ULL;
}

bool HardwareDetector::has_vulkan() const {
    return has_vulkan_;
}

bool HardwareDetector::has_cuda() const {
    return has_cuda_;
}

bool HardwareDetector::has_metal() const {
    return has_metal_;
}

bool HardwareDetector::cuda_inference_compiled() {
#if defined(HETEROACCEL_CUDA_ENABLED) && HETEROACCEL_CUDA_ENABLED
    return true;
#else
    return false;
#endif
}

bool HardwareDetector::metal_inference_compiled() {
#if defined(HETEROACCEL_METAL_ENABLED) && HETEROACCEL_METAL_ENABLED
    return true;
#else
    return false;
#endif
}

const DeviceInfo* HardwareDetector::best_cuda_gpu() const {
    const DeviceInfo* best = nullptr;
    for (const auto& dev : devices_) {
        if (!dev.cuda_ok && !(dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CUDA))) continue;
        if (!best || dev.vram_bytes > best->vram_bytes) best = &dev;
    }
    return best;
}

const DeviceInfo* HardwareDetector::best_metal_gpu() const {
    const DeviceInfo* best = nullptr;
    for (const auto& dev : devices_) {
        if (!dev.metal_ok && !(dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal))) continue;
        if (!best || dev.vram_bytes > best->vram_bytes) best = &dev;
    }
    return best;
}

const DeviceInfo* HardwareDetector::best_vulkan_gpu() const {
    const DeviceInfo* best = nullptr;
    for (const auto& dev : devices_) {
        if (dev.is_software_emulated) continue;
        if (!dev.vulkan_ok && !(dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan))) continue;
        if (!best || dev.vram_bytes > best->vram_bytes) best = &dev;
    }
    if (!best && has_vulkan_) {
        for (const auto& dev : devices_) {
            if (dev.vulkan_ok && (!best || dev.vram_bytes > best->vram_bytes)) best = &dev;
        }
    }
    return best;
}

std::vector<const DeviceInfo*> HardwareDetector::gpu_devices() const {
    std::vector<const DeviceInfo*> out;
    for (const auto& dev : devices_) {
        if (dev.is_software_emulated) continue;
        if (dev.api_support == static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) continue;
        bool is_gpu = (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan)) ||
                      (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CUDA)) ||
                      (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal)) ||
                      dev.vulkan_ok || dev.cuda_ok || dev.metal_ok || (dev.vram_bytes > 0);
        if (is_gpu) out.push_back(&dev);
    }
    return out;
}

std::vector<const DeviceInfo*> HardwareDetector::devices_for_api(DeviceInfo::APISupport api) const {
    std::vector<const DeviceInfo*> out;
    uint32_t mask = static_cast<uint32_t>(api);
    for (const auto& dev : devices_) {
        if ((dev.api_support & mask) != 0) {
            out.push_back(&dev);
        }
    }
    return out;
}

const DeviceInfo* HardwareDetector::best_gpu() const {
    const DeviceInfo* best = nullptr;
    size_t max_vram = 0;

    // 1. Prefer physical GPUs (!is_software_emulated)
    for (const auto& dev : devices_) {
        if (dev.is_software_emulated) continue;
        bool is_gpu = (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan)) ||
                      (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CUDA)) ||
                      (dev.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal)) ||
                      dev.vulkan_ok || dev.cuda_ok || dev.metal_ok || (dev.vram_bytes > 0);

        if (dev.api_support == static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) {
            continue;
        }

        if (is_gpu) {
            if (!best || dev.vram_bytes > max_vram) {
                best = &dev;
                max_vram = dev.vram_bytes;
            }
        }
    }

    // 2. If only software Vulkan compute (e.g. llvmpipe in CI) is present and
    //    explicitly marked vulkan_ok, allow returning it as the active Vulkan
    //    device while keeping is_software_emulated == true.
    if (!best && has_vulkan_) {
        for (const auto& dev : devices_) {
            if (dev.vulkan_ok && (!best || dev.vram_bytes > max_vram)) {
                best = &dev;
                max_vram = dev.vram_bytes;
            }
        }
    }

    return best;
}

void HardwareDetector::print_summary(std::ostream& out) const {
    out << "========================================================\n";
    out << " HeteroAccel Phase 21 Hardware Capability Registry\n";
    out << "========================================================\n";
    out << " Total System RAM:     " << (total_system_ram_ / (1024 * 1024)) << " MB\n";
    out << " Available System RAM: " << (available_system_ram() / (1024 * 1024)) << " MB\n";
    out << " Vulkan Compute OK:    " << (has_vulkan_ ? "YES" : "NO") << "\n";
    out << " CUDA Compute OK:      " << (has_cuda_ ? "YES" : "NO") << "\n";
    out << " CUDA Inference Built: " << (cuda_inference_compiled() ? "YES" : "NO (configure with -DHETEROACCEL_ENABLE_CUDA=ON)") << "\n";
    if (!has_cuda_ && !cuda_reason_.empty()) {
        out << " CUDA Unavailable:     " << cuda_reason_ << "\n";
    }
    out << " Metal Compute OK:     " << (has_metal_ ? "YES" : "NO") << "\n";
    out << " Metal Inference Built:" << (metal_inference_compiled() ? " YES" : " NO") << "\n";
    if (!has_metal_ && !metal_reason_.empty()) {
        out << " Metal Unavailable:    " << metal_reason_ << "\n";
    }
    out << " Physical GPUs Found:  " << gpu_devices().size() << "\n";
    out << " Total Devices Found:  " << devices_.size() << "\n\n";

    for (size_t i = 0; i < devices_.size(); ++i) {
        const auto& d = devices_[i];
        out << " [" << i << "] Device: " << d.name
            << (d.is_software_emulated ? "  (SOFTWARE-EMULATED Vulkan; not a physical GPU)" : "") << "\n";
        out << "     Vendor:       " << vendorToString(d.vendor) << "\n";
        out << "     APIs:        ";
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CPU)) out << " CPU";
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan)) out << " Vulkan";
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::CUDA)) out << " CUDA";
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal)) out << " Metal";
        if (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::OpenCL)) out << " OpenCL";
        out << "\n";
        if (d.vram_bytes > 0) {
            out << "     Memory/VRAM:  " << (d.vram_bytes / (1024 * 1024)) << " MB"
                << (d.is_unified_memory ? " (Unified Memory)" : "") << "\n";
        }
        if (d.cuda_device_index >= 0) {
            out << "     CUDA Dev:     #" << d.cuda_device_index << ", compute capability "
                << d.cuda_compute_major << "." << d.cuda_compute_minor << "\n";
        }
        if (d.metal_device_index >= 0) {
            out << "     Metal Dev:    #" << d.metal_device_index
                << (d.metal_gpu_family.empty() ? "" : (", family " + d.metal_gpu_family)) << "\n";
        }
        if (!d.vulkan_device_name.empty()) {
            out << "     Vulkan Dev:   " << d.vulkan_device_name << "\n";
            out << "     Vulkan Queues:" << d.vulkan_queue_count << "\n";
            out << "     Driver Ver:   " << d.driver_version << "\n";
        }
        out << "\n";
    }

    const auto* best = best_gpu();
    if (best) {
        out << " Selected Best GPU: " << best->name << " (VRAM: "
            << (best->vram_bytes / (1024 * 1024)) << " MB)\n";
    } else {
        out << " Selected Best GPU: None (CPU Only mode)\n";
    }
    out << "========================================================\n";
}

void HardwareDetector::reset() {
    is_mocked_ = false;
    detected_ = false;
    devices_.clear();
    total_system_ram_ = 0;
    mock_avail_ram_ = 0;
    has_vulkan_ = false;
    has_physical_vulkan_gpu_ = false;
    has_cuda_ = false;
    has_metal_ = false;
    cuda_reason_.clear();
    metal_reason_.clear();
}

void HardwareDetector::set_mock_environment(const std::vector<DeviceInfo>& mock_devices,
                                            size_t mock_avail_ram,
                                            bool mock_has_vulkan,
                                            bool mock_has_cuda) {
    bool inferred_metal = false;
    for (const auto& d : mock_devices) {
        if (d.metal_ok || (d.api_support & static_cast<uint32_t>(DeviceInfo::APISupport::Metal))) {
            inferred_metal = true;
            break;
        }
    }
    set_mock_environment(mock_devices, mock_avail_ram, mock_has_vulkan, mock_has_cuda, inferred_metal);
}

void HardwareDetector::set_mock_environment(const std::vector<DeviceInfo>& mock_devices,
                                            size_t mock_avail_ram,
                                            bool mock_has_vulkan,
                                            bool mock_has_cuda,
                                            bool mock_has_metal) {
    is_mocked_ = true;
    detected_ = true;
    devices_ = mock_devices;
    mock_avail_ram_ = mock_avail_ram;
    total_system_ram_ = mock_avail_ram;
    has_vulkan_ = mock_has_vulkan;
    has_physical_vulkan_gpu_ = false;
    for (const auto& d : mock_devices) {
        if (d.vulkan_ok && !d.is_software_emulated) {
            has_physical_vulkan_gpu_ = true;
        }
    }
    has_cuda_ = mock_has_cuda;
    has_metal_ = mock_has_metal;
    cuda_reason_.clear();
    metal_reason_.clear();
}

} // namespace orchestration
} // namespace agr
