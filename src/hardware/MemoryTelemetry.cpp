// src/hardware/MemoryTelemetry.cpp
// Phase 38: Cross-platform unified memory, process residency, mincore() mmap
// page tracking, and model execution feasibility assessment.

#include "hardware/MemoryTelemetry.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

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
#include <psapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "psapi.lib")
#endif
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#else
#include <fstream>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/sysinfo.h>
#include <unistd.h>
#endif

namespace agr {

namespace {

std::atomic<uint64_t> g_sim_avail_bytes{0};
std::atomic<int>      g_sim_pressure{0};
std::atomic<uint64_t> g_sim_decompressed{0};
std::atomic<uint32_t> g_sim_gpu_skip{0}, g_sim_gpu_failures{0};

std::string fmtMiB(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    return std::string(buf);
}

std::string fmtGiB(uint64_t bytes) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    return std::string(buf);
}

} // namespace

void MemoryTelemetry::setSimulatedAvailableBytesForTesting(uint64_t bytes,
                                                           SystemMemoryPressure pressure_override) {
    g_sim_avail_bytes.store(bytes, std::memory_order_release);
    g_sim_pressure.store(static_cast<int>(pressure_override), std::memory_order_release);
}

void MemoryTelemetry::setSimulatedDecompressedBytesForTesting(uint64_t bytes) {
    g_sim_decompressed.store(bytes, std::memory_order_release);
}

void MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(uint32_t skip, uint32_t count) {
    g_sim_gpu_skip.store(skip, std::memory_order_relaxed);
    g_sim_gpu_failures.store(count, std::memory_order_release);
}

bool MemoryTelemetry::takeSimulatedGpuMemoryFailure() {
    if (g_sim_gpu_failures.load(std::memory_order_acquire) == 0) return false;
    if (g_sim_gpu_skip.load(std::memory_order_relaxed) > 0) {
        g_sim_gpu_skip.fetch_sub(1, std::memory_order_relaxed);
        return false;
    }
    g_sim_gpu_failures.fetch_sub(1, std::memory_order_acq_rel);
    return true;
}

void MemoryTelemetry::clearSimulatedAvailableBytesForTesting() {
    g_sim_avail_bytes.store(0, std::memory_order_release);
    g_sim_pressure.store(0, std::memory_order_release);
}

void MemoryTelemetry::awaitCurrentReading() {
#if defined(__APPLE__)
    if (g_sim_avail_bytes.load(std::memory_order_acquire) != 0) return;
    vm_size_t page = 16384;
    host_page_size(mach_host_self(), &page);
    const uint64_t tolerated = (256ull << 20) / page;
    for (int i = 0; i < 30; ++i) {
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        unsigned int now = 0;  // this counter is always current
        size_t len = sizeof(now);
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS ||
            sysctlbyname("vm.page_free_count", &now, &len, nullptr, 0) != 0) return;
        const uint64_t then = vm.free_count > vm.speculative_count ? vm.free_count - vm.speculative_count : 0;
        if ((then > now ? then - now : now - then) <= tolerated) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#endif
}

SystemMemorySnapshot MemoryTelemetry::captureSystem() {
    SystemMemorySnapshot s;

#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        s.total_physical_bytes = static_cast<uint64_t>(status.ullTotalPhys);
        s.available_reclaimable_bytes = static_cast<uint64_t>(status.ullAvailPhys);
        s.free_bytes = static_cast<uint64_t>(status.ullAvailPhys);
        if (status.ullTotalPageFile >= status.ullTotalPhys) {
            s.swap_total_bytes = static_cast<uint64_t>(status.ullTotalPageFile - status.ullTotalPhys);
            uint64_t used_pf = (status.ullTotalPageFile > status.ullAvailPageFile)
                                   ? (status.ullTotalPageFile - status.ullAvailPageFile)
                                   : 0ULL;
            uint64_t used_phys = (status.ullTotalPhys > status.ullAvailPhys)
                                     ? (status.ullTotalPhys - status.ullAvailPhys)
                                     : 0ULL;
            s.swap_used_bytes = (used_pf > used_phys) ? (used_pf - used_phys) : 0ULL;
        }
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        s.total_physical_bytes = memsize;
    }

    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page = 16384;
    host_page_size(mach_host_self(), &page);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        const uint64_t p = static_cast<uint64_t>(page);
        s.free_bytes = (static_cast<uint64_t>(vm.free_count) +
                        static_cast<uint64_t>(vm.speculative_count)) * p;
        s.wired_bytes = static_cast<uint64_t>(vm.wire_count) * p;
        s.compressed_bytes = static_cast<uint64_t>(vm.compressor_page_count) * p;
        s.system_anonymous_bytes = static_cast<uint64_t>(vm.internal_page_count) * p;
        s.system_file_backed_bytes = static_cast<uint64_t>(vm.external_page_count) * p;

        uint64_t non_purge_internal = (vm.internal_page_count > vm.purgeable_count)
                                          ? static_cast<uint64_t>(vm.internal_page_count - vm.purgeable_count)
                                          : 0ULL;
        uint64_t non_reclaim_bytes = (static_cast<uint64_t>(vm.wire_count) +
                                      static_cast<uint64_t>(vm.compressor_page_count) +
                                      non_purge_internal) * p;
        uint64_t reclaimable_bytes = (memsize > non_reclaim_bytes) ? (memsize - non_reclaim_bytes) : 0ULL;
        uint64_t free_inactive_bytes = (static_cast<uint64_t>(vm.free_count) +
                                        static_cast<uint64_t>(vm.inactive_count) +
                                        static_cast<uint64_t>(vm.speculative_count)) * p;
        s.available_reclaimable_bytes = std::min<uint64_t>(
            memsize, std::max<uint64_t>(reclaimable_bytes, free_inactive_bytes));
    }

    struct xsw_usage xsw{};
    size_t xlen = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &xlen, nullptr, 0) == 0) {
        s.swap_total_bytes = static_cast<uint64_t>(xsw.xsu_total);
        s.swap_used_bytes = static_cast<uint64_t>(xsw.xsu_used);
    }

    int pressure_lvl = 0;
    size_t plen = sizeof(pressure_lvl);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure_lvl, &plen, nullptr, 0) == 0) {
        s.os_pressure_queried = true;
        if (pressure_lvl >= 4) {
            s.os_pressure = SystemMemoryPressure::CRITICAL;
        } else if (pressure_lvl >= 2) {
            s.os_pressure = SystemMemoryPressure::WARNING;
        } else {
            s.os_pressure = SystemMemoryPressure::NORMAL;
        }
        s.pressure = s.os_pressure;
    }
#else
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t val = 0;
        std::string unit;
        uint64_t swap_free = 0;
        while (meminfo >> key >> val) {
            std::getline(meminfo, unit);
            const uint64_t bytes = val * 1024ULL;
            if (key == "MemTotal:") s.total_physical_bytes = bytes;
            else if (key == "MemAvailable:") s.available_reclaimable_bytes = bytes;
            else if (key == "MemFree:") s.free_bytes = bytes;
            else if (key == "Cached:") s.system_file_backed_bytes = bytes;
            else if (key == "AnonPages:") s.system_anonymous_bytes = bytes;
            else if (key == "SwapTotal:") s.swap_total_bytes = bytes;
            else if (key == "SwapFree:") swap_free = bytes;
        }
        s.swap_used_bytes = (s.swap_total_bytes > swap_free) ? (s.swap_total_bytes - swap_free) : 0ULL;
    }
    if (s.total_physical_bytes == 0 || s.available_reclaimable_bytes == 0) {
        struct sysinfo si{};
        if (sysinfo(&si) == 0) {
            uint64_t u = static_cast<uint64_t>(si.mem_unit > 0 ? si.mem_unit : 1);
            if (s.total_physical_bytes == 0) s.total_physical_bytes = static_cast<uint64_t>(si.totalram) * u;
            if (s.free_bytes == 0) s.free_bytes = static_cast<uint64_t>(si.freeram) * u;
            if (s.available_reclaimable_bytes == 0) s.available_reclaimable_bytes = s.free_bytes;
        }
    }
#endif

    // Apply percentage-of-RAM fallback heuristic ONLY when the OS does not
    // provide a native kernel VM pressure signal (e.g. Linux / Windows).
    // On macOS, kern.memorystatus_vm_pressure_level is authoritative so we do
    // not fabricate CRITICAL pressure when the kernel reports NORMAL/WARNING.
    if (!s.os_pressure_queried && s.total_physical_bytes > 0) {
        const double avail_ratio = static_cast<double>(s.available_reclaimable_bytes) /
                                   static_cast<double>(s.total_physical_bytes);
        if (avail_ratio < 0.08 && s.pressure < SystemMemoryPressure::CRITICAL) {
            s.pressure = SystemMemoryPressure::CRITICAL;
            s.pressure_from_heuristic = true;
        } else if (avail_ratio < 0.16 && s.pressure < SystemMemoryPressure::WARNING) {
            s.pressure = SystemMemoryPressure::WARNING;
            s.pressure_from_heuristic = true;
        }
    }

    const uint64_t sim = g_sim_avail_bytes.load(std::memory_order_acquire);
    if (sim > 0) {
        s.available_reclaimable_bytes = sim;
        s.free_bytes = std::min<uint64_t>(s.free_bytes, sim);
        s.pressure = static_cast<SystemMemoryPressure>(g_sim_pressure.load(std::memory_order_acquire));
        s.simulated_override = true;
    }
    return s;
}

ProcessMemorySnapshot MemoryTelemetry::captureProcess() {
    ProcessMemorySnapshot p;

#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                             sizeof(pmc))) {
        p.resident_rss_bytes = static_cast<uint64_t>(pmc.WorkingSetSize);
        p.peak_resident_rss_bytes = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
        p.phys_footprint_bytes = static_cast<uint64_t>(pmc.PrivateUsage);
        p.peak_phys_footprint_bytes = static_cast<uint64_t>(pmc.PeakPagefileUsage);
        p.virtual_bytes = static_cast<uint64_t>(pmc.PrivateUsage + pmc.WorkingSetSize);
    }
#elif defined(__APPLE__)
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS) {
        p.virtual_bytes = static_cast<uint64_t>(vm.virtual_size);
        p.resident_rss_bytes = static_cast<uint64_t>(vm.resident_size);
        p.peak_resident_rss_bytes = static_cast<uint64_t>(vm.resident_size_peak);
        p.phys_footprint_bytes = static_cast<uint64_t>(vm.phys_footprint);
        p.peak_phys_footprint_bytes = (vm.ledger_phys_footprint_peak > 0)
                                          ? static_cast<uint64_t>(vm.ledger_phys_footprint_peak)
                                          : static_cast<uint64_t>(vm.phys_footprint);
        p.anonymous_resident_bytes = static_cast<uint64_t>(vm.internal);
        p.file_backed_resident_bytes = static_cast<uint64_t>(vm.external);
        p.compressed_bytes = static_cast<uint64_t>(vm.compressed);
#if defined(TASK_VM_INFO_REV5_COUNT)
        if (count >= TASK_VM_INFO_REV5_COUNT) {
            p.decompressed_bytes = static_cast<uint64_t>(static_cast<uint32_t>(vm.decompressions)) * static_cast<uint64_t>(vm.page_size);
        }
#endif
    } else {
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            p.peak_resident_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss);
            p.resident_rss_bytes = p.peak_resident_rss_bytes;
        }
    }
#else
    {
        std::ifstream st("/proc/self/status");
        std::string line;
        while (std::getline(st, line)) {
            auto parseKb = [&](const char* prefix, uint64_t& dst) -> bool {
                size_t plen = std::strlen(prefix);
                if (line.rfind(prefix, 0) == 0) {
                    std::istringstream iss(line.substr(plen));
                    uint64_t kb = 0;
                    iss >> kb;
                    dst = kb * 1024ULL;
                    return true;
                }
                return false;
            };
            if (parseKb("VmSize:", p.virtual_bytes)) continue;
            if (parseKb("VmRSS:", p.resident_rss_bytes)) continue;
            if (parseKb("VmHWM:", p.peak_resident_rss_bytes)) continue;
            if (parseKb("RssAnon:", p.anonymous_resident_bytes)) continue;
            if (parseKb("RssFile:", p.file_backed_resident_bytes)) continue;
        }
        p.phys_footprint_bytes = p.anonymous_resident_bytes;
        p.peak_phys_footprint_bytes = p.anonymous_resident_bytes;
    }
    if (p.peak_resident_rss_bytes == 0) {
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            p.peak_resident_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
        }
    }
#endif
    p.decompressed_bytes += g_sim_decompressed.load(std::memory_order_acquire);
    return p;
}

MappedRegionResidency MemoryTelemetry::inspectMappedRegion(const void* addr, size_t len) {
    MappedRegionResidency r;
    if (!addr || len == 0) return r;
    r.virtual_mapped_bytes = static_cast<uint64_t>(len);

#if !defined(_WIN32)
    long ps = ::getpagesize();
    const size_t page_sz = (ps > 0) ? static_cast<size_t>(ps) : 4096ULL;
    r.page_size_bytes = static_cast<uint32_t>(page_sz);

    const uintptr_t raw = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t aligned_start = raw & ~(static_cast<uintptr_t>(page_sz) - 1);
    const size_t offset_in_page = static_cast<size_t>(raw - aligned_start);
    const size_t aligned_len = ((offset_in_page + len + page_sz - 1) / page_sz) * page_sz;
    const size_t n_pages = aligned_len / page_sz;
    r.total_pages = static_cast<uint64_t>(n_pages);

    // Query in bounded 64 MiB chunks (4096-byte or 16384-byte vec entries) to keep scratch tiny.
    constexpr size_t kChunkPages = 262144;
    std::vector<unsigned char> vec;
    vec.reserve(std::min<size_t>(n_pages, kChunkPages));

    uint64_t res_pages = 0;
    size_t done = 0;
    bool all_ok = true;
    while (done < n_pages) {
        size_t batch = std::min<size_t>(kChunkPages, n_pages - done);
        vec.resize(batch);
#if defined(__APPLE__)
        int rc = ::mincore(reinterpret_cast<const void*>(aligned_start + done * page_sz),
                           batch * page_sz,
                           reinterpret_cast<char*>(vec.data()));
        const unsigned char mask = MINCORE_INCORE;
#else
        int rc = ::mincore(reinterpret_cast<void*>(aligned_start + done * page_sz),
                           batch * page_sz,
                           vec.data());
        const unsigned char mask = 1;
#endif
        if (rc != 0) {
            all_ok = false;
            break;
        }
        for (size_t i = 0; i < batch; ++i) {
            if ((vec[i] & mask) != 0) ++res_pages;
        }
        done += batch;
    }

    if (all_ok) {
        r.resident_pages = res_pages;
        uint64_t raw_res_bytes = res_pages * static_cast<uint64_t>(page_sz);
        if (raw_res_bytes > offset_in_page) raw_res_bytes -= offset_in_page;
        else raw_res_bytes = 0;
        r.resident_incore_bytes = std::min<uint64_t>(r.virtual_mapped_bytes, raw_res_bytes);
        r.measured = true;
    }
#endif
    return r;
}

ModelExecutionFeasibility MemoryTelemetry::assessFeasibility(const ModelMemoryInputs& in) {
    const SystemMemorySnapshot sys = captureSystem();
    ModelExecutionFeasibility f;
    f.file_size_bytes = in.file_size_bytes;
    f.quantized_mmap_virtual_bytes = in.quantized_mmap_virtual_bytes > 0
                                         ? in.quantized_mmap_virtual_bytes
                                         : in.file_size_bytes;
    f.uploaded_f32_bytes = in.uploaded_f32_bytes;
    f.kv_cache_bytes = in.kv_cache_bytes;
    f.scratch_bytes = in.scratch_bytes;
    f.active_weights_per_token_bytes = in.active_weights_per_token_bytes > 0
                                           ? in.active_weights_per_token_bytes
                                           : f.quantized_mmap_virtual_bytes;
    f.host_available_bytes = sys.available_reclaimable_bytes;
    f.gpu_recommended_working_set_bytes = in.gpu_recommended_working_set_bytes;
    f.unified_memory = in.unified_memory;
    f.pressure = sys.pressure;

    // Anonymous allocations must always fit in physical headroom.
    const uint64_t anon_required = f.uploaded_f32_bytes + f.kv_cache_bytes + f.scratch_bytes;
    // Active per-token weights can fault through page cache even under tight RAM,
    // though thrashing happens if full active working set does not fit.
    const uint64_t streaming_window = std::min<uint64_t>(f.active_weights_per_token_bytes, 512ULL * 1024ULL * 1024ULL);
    f.minimum_execution_bytes = anon_required + streaming_window;
    f.full_residency_working_set_bytes = f.quantized_mmap_virtual_bytes + anon_required;

    // Note: clean mmap pages already in-core don't require allocating fresh RAM.
    const uint64_t effective_pool = sys.available_reclaimable_bytes + in.already_incore_bytes;
    const uint64_t gpu_budget = in.unified_memory && in.gpu_recommended_working_set_bytes > 0
                                    ? std::max<uint64_t>(effective_pool, in.gpu_recommended_working_set_bytes)
                                    : effective_pool;

    f.loadable = (f.file_size_bytes > 0);
    f.execution_feasible = f.loadable &&
                           (sys.pressure != SystemMemoryPressure::CRITICAL || f.minimum_execution_bytes <= (sys.available_reclaimable_bytes / 2ULL)) &&
                           (anon_required < effective_pool) &&
                           (f.minimum_execution_bytes <= gpu_budget);

    // True full residency fits without swap thrashing ONLY when the full working set
    // PLUS a 2 GiB OS/compressor reserve fits within reclaimable host memory (+ already in-core pages)
    // AND within Metal's recommendedMaxWorkingSetSize (if unified memory).
    constexpr uint64_t kPinningReserveBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    const uint64_t gpu_limit = (in.unified_memory && in.gpu_recommended_working_set_bytes > 0)
                                   ? in.gpu_recommended_working_set_bytes
                                   : effective_pool;
    f.full_residency_feasible = f.execution_feasible &&
                                (sys.pressure == SystemMemoryPressure::NORMAL) &&
                                (f.full_residency_working_set_bytes + kPinningReserveBytes <= effective_pool) &&
                                (f.full_residency_working_set_bytes <= gpu_limit);

    f.performance_feasible = f.full_residency_feasible && (sys.pressure == SystemMemoryPressure::NORMAL);

    if (!f.execution_feasible) {
        f.recommended_prefill_batch = 0;
        f.warning_message = "Execution infeasible under current memory budget/pressure (anon=" +
                            fmtMiB(anon_required) + ", avail=" + fmtGiB(sys.available_reclaimable_bytes) +
                            ", pressure=" + memoryPressureToString(sys.pressure) + ")";
    } else if (sys.pressure >= SystemMemoryPressure::WARNING) {
        f.recommended_prefill_batch = 8;
        f.warning_message = "Memory pressure elevated: disabling full-model residency pinning and capping prefill batch to 8 (full_ws=" +
                            fmtGiB(f.full_residency_working_set_bytes) + ", avail=" + fmtGiB(sys.available_reclaimable_bytes) +
                            ", pressure=" + memoryPressureToString(sys.pressure) + ")";
    } else {
        f.recommended_prefill_batch = 32;
        if (!f.full_residency_feasible) {
            f.warning_message = "Full model exceeds free host headroom (" +
                                fmtGiB(f.full_residency_working_set_bytes) + " > " + fmtGiB(effective_pool) +
                                "): using demand-paged mmap without forced residency pinning";
        }
    }

    std::ostringstream oss;
    oss << "loadable=" << (f.loadable ? "YES" : "NO")
        << ", execution_feasible=" << (f.execution_feasible ? "YES" : "NO")
        << ", full_residency_feasible=" << (f.full_residency_feasible ? "YES" : "NO")
        << ", performance_feasible=" << (f.performance_feasible ? "YES" : "NO")
        << ", prefill_batch=" << f.recommended_prefill_batch
        << ", anon=" << fmtMiB(anon_required)
        << ", active_per_tok=" << fmtGiB(f.active_weights_per_token_bytes)
        << ", full_ws=" << fmtGiB(f.full_residency_working_set_bytes)
        << ", avail=" << fmtGiB(sys.available_reclaimable_bytes)
        << ", pressure=" << memoryPressureToString(sys.pressure);
    f.summary = oss.str();
    return f;
}

} // namespace agr
