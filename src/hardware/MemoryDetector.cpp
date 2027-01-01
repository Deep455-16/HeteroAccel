#include "hardware/MemoryDetector.h"
#include "hardware/MemoryTelemetry.h"

#if defined(_WIN32)
    #include <windows.h>
#elif defined(__APPLE__)
    #include <algorithm>
    #include <mach/mach.h>
    #include <sys/sysctl.h>
    #include <sys/types.h>
#else
    #include <fstream>
    #include <sstream>
    #include <string>
    #include <sys/sysinfo.h>
#endif

namespace agr {

MemoryInfo MemoryDetector::detect() {
    MemoryInfo info;

#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        info.total_physical_mb = static_cast<uint64_t>(status.ullTotalPhys / (1024ULL * 1024ULL));
        info.available_physical_mb = static_cast<uint64_t>(status.ullAvailPhys / (1024ULL * 1024ULL));
    }
    // If GlobalMemoryStatusEx fails, info stays zero-initialized rather
    // than fabricating a value.
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        info.total_physical_mb = memsize / (1024ULL * 1024ULL);
    }
    MemoryTelemetry::awaitCurrentReading();
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        vm_size_t page = 0;
        host_page_size(mach_host_self(), &page);
        uint64_t non_purge_internal = (vm.internal_page_count > vm.purgeable_count)
                                          ? static_cast<uint64_t>(vm.internal_page_count - vm.purgeable_count)
                                          : 0ULL;
        uint64_t non_reclaim_pages = static_cast<uint64_t>(vm.wire_count) +
                                     static_cast<uint64_t>(vm.compressor_page_count) +
                                     non_purge_internal;
        uint64_t used_bytes = non_reclaim_pages * static_cast<uint64_t>(page);
        uint64_t reclaimable_bytes = (memsize > used_bytes) ? (memsize - used_bytes) : 0ULL;
        uint64_t free_inactive_bytes = (static_cast<uint64_t>(vm.free_count) +
                                        static_cast<uint64_t>(vm.inactive_count) +
                                        static_cast<uint64_t>(vm.speculative_count)) * static_cast<uint64_t>(page);
        uint64_t best_avail = std::min<uint64_t>(memsize, std::max<uint64_t>(reclaimable_bytes, free_inactive_bytes));
        info.available_physical_mb = best_avail / (1024ULL * 1024ULL);
    }
#else
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        uint64_t total_kb = 0;
        uint64_t avail_kb = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> total_kb;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                iss >> avail_kb;
            }
        }
        if (total_kb > 0) {
            info.total_physical_mb = total_kb / 1024ULL;
        }
        if (avail_kb > 0) {
            info.available_physical_mb = avail_kb / 1024ULL;
        }
    }
    if (info.total_physical_mb == 0 || info.available_physical_mb == 0) {
        struct sysinfo si;
        if (sysinfo(&si) == 0) {
            uint64_t unit = static_cast<uint64_t>(si.mem_unit > 0 ? si.mem_unit : 1);
            if (info.total_physical_mb == 0) {
                info.total_physical_mb = (static_cast<uint64_t>(si.totalram) * unit) / (1024ULL * 1024ULL);
            }
            if (info.available_physical_mb == 0) {
                info.available_physical_mb = (static_cast<uint64_t>(si.freeram) * unit) / (1024ULL * 1024ULL);
            }
        }
    }
#endif

    return info;
}

} // namespace agr
