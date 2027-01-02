#include "hardware/CPUDetector.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>
#include <vector>

#if defined(_WIN32)
    #define AGR_PLATFORM_WINDOWS 1
    #include <windows.h>
    #include <intrin.h>
#else
    #define AGR_PLATFORM_WINDOWS 0
    #include <fstream>
    #include <string>
    #include <thread>
    #include <unistd.h>
    #if defined(__APPLE__)
        #include <sys/sysctl.h>
        #include <sys/types.h>
    #elif defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
        #include <sys/auxv.h>
        #include <asm/hwcap.h>
    #endif
#endif

namespace agr {

namespace {

[[maybe_unused]] std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    size_t end = s.find_last_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    return s.substr(start, end - start + 1);
}

std::string detectArchitecture() {
#if defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#elif defined(_M_X64) || defined(__x86_64__) || defined(__amd64__)
    return "x86_64";
#elif defined(_M_IX86) || defined(__i386__)
    return "x86";
#else
    return "unknown";
#endif
}

#if AGR_PLATFORM_WINDOWS

std::string cpuidVendorString() {
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    char vendor[13];
    std::memcpy(vendor + 0, &regs[1], 4); // EBX
    std::memcpy(vendor + 4, &regs[3], 4); // EDX
    std::memcpy(vendor + 8, &regs[2], 4); // ECX
    vendor[12] = '\0';
    return std::string(vendor);
}

std::string cpuidBrandString() {
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0x80000000);
    unsigned int maxExtended = static_cast<unsigned int>(regs[0]);
    if (maxExtended < 0x80000004) {
        return "";
    }
    char brand[49] = {0};
    for (unsigned int i = 0; i < 3; ++i) {
        __cpuid(regs, static_cast<int>(0x80000002 + i));
        std::memcpy(brand + i * 16, regs, sizeof(regs));
    }
    return trim(std::string(brand));
}

uint32_t countLogicalProcessorsWindows() {
    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);
    return static_cast<uint32_t>(sysInfo.dwNumberOfProcessors);
}

uint32_t countPhysicalCoresWindows() {
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (length == 0) {
        return 0; // could not determine; caller falls back gracefully
    }

    std::vector<uint8_t> buffer(length);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length)) {
        return 0;
    }

    uint32_t physicalCores = 0;
    size_t offset = 0;
    while (offset < length) {
        auto* current = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
        if (current->Relationship == RelationProcessorCore) {
            ++physicalCores;
        }
        offset += current->Size;
    }
    return physicalCores;
}

#elif !defined(__APPLE__) // Linux / other POSIX

struct ProcCpuInfo {
    std::string vendor;
    std::string modelName;
    std::set<std::pair<int,int>> physicalCoreIds; // (physical_id, core_id)
};

/// ARM kernels give the maker as a number and no model name.
const char* armVendor(unsigned long implementer) {
    switch (implementer) {
        case 0x41: return "ARM";
        case 0x42: return "Broadcom";
        case 0x43: return "Cavium";
        case 0x46: return "Fujitsu";
        case 0x48: return "HiSilicon";
        case 0x4e: return "NVIDIA";
        case 0x51: return "Qualcomm";
        case 0x61: return "Apple";
        case 0x6d: return "Microsoft";
        case 0xc0: return "Ampere";
        default:   return "";
    }
}

const char* armCoreName(unsigned long part) {
    switch (part) {
        case 0xd03: return "Cortex-A53";
        case 0xd05: return "Cortex-A55";
        case 0xd08: return "Cortex-A72";
        case 0xd0b: return "Cortex-A76";
        case 0xd0c: return "Neoverse-N1";
        case 0xd40: return "Neoverse-V1";
        case 0xd49: return "Neoverse-N2";
        case 0xd4f: return "Neoverse-V2";
        default:    return "";
    }
}

ProcCpuInfo readProcCpuInfo() {
    ProcCpuInfo result;
    std::ifstream file("/proc/cpuinfo");
    if (!file.is_open()) {
        return result;
    }

    std::string line;
    int currentPhysicalId = 0;
    int currentCoreId = -1;
    bool haveCoreId = false;
    std::string implementer, part;

    auto flush = [&]() {
        if (haveCoreId) {
            result.physicalCoreIds.insert({currentPhysicalId, currentCoreId});
        }
    };

    while (std::getline(file, line)) {
        auto pos = line.find(':');
        if (pos == std::string::npos) {
            continue;
        }
        std::string key = trim(line.substr(0, pos));
        std::string value = trim(line.substr(pos + 1));

        if (key == "vendor_id" && result.vendor.empty()) {
            result.vendor = value;
        } else if (key == "model name" && result.modelName.empty()) {
            result.modelName = value;
        } else if (key == "CPU implementer" && implementer.empty()) {
            implementer = value;
        } else if (key == "CPU part" && part.empty()) {
            part = value;
        } else if (key == "physical id") {
            currentPhysicalId = std::atoi(value.c_str());
        } else if (key == "core id") {
            currentCoreId = std::atoi(value.c_str());
            haveCoreId = true;
        } else if (key == "processor") {
            // New logical processor block starting; flush the previous one.
            flush();
            haveCoreId = false;
        }
    }
    flush();

    if (!implementer.empty()) {
        const unsigned long maker = std::strtoul(implementer.c_str(), nullptr, 0);
        if (result.vendor.empty()) result.vendor = armVendor(maker);
        if (result.modelName.empty()) {
            const std::string core = maker == 0x41 ? armCoreName(std::strtoul(part.c_str(), nullptr, 0)) : "";
            result.modelName = (result.vendor.empty() || maker == 0x41 ? "" : result.vendor + " ") + "ARM "
                             + (core.empty() ? "CPU (part " + part + ")" : core);
        }
    }
    return result;
}

#endif

} // namespace

CPUInfo CPUDetector::detect() {
    CPUInfo info;
    info.architecture = detectArchitecture();

#if AGR_PLATFORM_WINDOWS
    info.vendor = cpuidVendorString();
    std::string brand = cpuidBrandString();
    info.model_name = brand.empty() ? "Unknown CPU" : brand;
    info.logical_processors = countLogicalProcessorsWindows();
    info.physical_cores = countPhysicalCoresWindows();
    if (info.physical_cores == 0) {
        // Graceful degradation: could not resolve physical topology.
        info.physical_cores = info.logical_processors;
    }
    info.performance_cores = info.physical_cores;
    info.cache_line_bytes = 64;
#if defined(_M_X64) || defined(_M_IX86)
    {
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        int max_leaf = regs[0];
        if (max_leaf >= 1) {
            __cpuid(regs, 1);
            const bool osxsave = (regs[2] & (1 << 27)) != 0;
            const bool avx_hw  = (regs[2] & (1 << 28)) != 0;
            info.has_fma  = (regs[2] & (1 << 12)) != 0;
            info.has_f16c = (regs[2] & (1 << 29)) != 0;
            bool ymm_os = false;
            bool zmm_os = false;
            if (osxsave) {
                unsigned long long xcr0 = _xgetbv(0);
                ymm_os = (xcr0 & 0x6ULL) == 0x6ULL;
                zmm_os = (xcr0 & 0xE6ULL) == 0xE6ULL;
            }
            info.has_avx = avx_hw && ymm_os;
            if (max_leaf >= 7) {
                __cpuidex(regs, 7, 0);
                info.has_avx2    = info.has_avx && ((regs[1] & (1 << 5)) != 0);
                info.has_avx512f = info.has_avx2 && zmm_os && ((regs[1] & (1 << 16)) != 0);
                info.has_avx512bw   = info.has_avx512f && ((regs[1] & (1 << 30)) != 0);
                info.has_avx512vnni = info.has_avx512f && ((regs[2] & (1 << 11)) != 0);
            }
        }
    }
#elif defined(_M_ARM64)
    info.has_neon = true;
    info.has_fp16 = true;
    info.cache_line_bytes = 64;
#endif
#elif defined(__APPLE__)
    auto sysctlStr = [](const char* name) {
        size_t len = 0;
        if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return std::string();
        std::string s(len, '\0');
        if (sysctlbyname(name, &s[0], &len, nullptr, 0) != 0) return std::string();
        if (!s.empty() && s.back() == '\0') s.pop_back();
        return s;
    };
    auto sysctlInt = [](const char* name) {
        int64_t v64 = 0;
        size_t len64 = sizeof(v64);
        if (sysctlbyname(name, &v64, &len64, nullptr, 0) == 0 && len64 == sizeof(v64)) {
            return (v64 < 0) ? 0 : static_cast<int>(v64);
        }
        int v = 0;
        size_t len = sizeof(v);
        if (sysctlbyname(name, &v, &len, nullptr, 0) != 0 || v < 0) return 0;
        return v;
    };
    std::string vendor = sysctlStr("machdep.cpu.vendor");
    if (vendor.empty()) vendor = "Apple";
    info.vendor = vendor;
    std::string brand = sysctlStr("machdep.cpu.brand_string");
    info.model_name = brand.empty() ? "Unknown CPU" : brand;
    info.logical_processors = static_cast<uint32_t>(sysctlInt("hw.logicalcpu"));
    info.physical_cores = static_cast<uint32_t>(sysctlInt("hw.physicalcpu"));
    if (info.physical_cores == 0) info.physical_cores = info.logical_processors;

    int cl = sysctlInt("hw.cachelinesize");
    if (cl > 0) info.cache_line_bytes = static_cast<uint32_t>(cl);

    // Count Apple Silicon "Super" + "Performance" cores; exclude "Efficiency" cores.
    int nperf = sysctlInt("hw.nperflevels");
    uint32_t perf_sum = 0;
    for (int lvl = 0; lvl < nperf; ++lvl) {
        char name_key[64];
        char cnt_key[64];
        std::snprintf(name_key, sizeof(name_key), "hw.perflevel%d.name", lvl);
        std::snprintf(cnt_key, sizeof(cnt_key), "hw.perflevel%d.physicalcpu", lvl);
        std::string lvl_name = sysctlStr(name_key);
        int cnt = sysctlInt(cnt_key);
        if (cnt > 0 && (lvl_name.find("Super") != std::string::npos ||
                        lvl_name.find("Performance") != std::string::npos)) {
            perf_sum += static_cast<uint32_t>(cnt);
        }
    }
    info.performance_cores = (perf_sum > 0) ? perf_sum : info.physical_cores;
    info.has_apple_accelerate = true;
#if defined(__aarch64__) || defined(__arm64__)
    info.has_neon = true;
    info.has_arm_dotprod = (sysctlInt("hw.optional.arm.FEAT_DotProd") > 0) ||
                           (sysctlInt("hw.optional.armv8_2_dotprod") > 0);
    info.has_arm_i8mm = (sysctlInt("hw.optional.arm.FEAT_I8MM") > 0);
    info.has_fp16 = (sysctlInt("hw.optional.arm.FEAT_FP16") > 0) ||
                    (sysctlInt("hw.optional.neon_fp16") > 0);
#elif defined(__x86_64__)
    info.has_avx = (sysctlInt("hw.optional.avx1_0") > 0);
    info.has_avx2 = (sysctlInt("hw.optional.avx2_0") > 0);
    info.has_fma = (sysctlInt("hw.optional.fma") > 0);
    info.has_f16c = (sysctlInt("hw.optional.f16c") > 0);
    info.has_avx512f = (sysctlInt("hw.optional.avx512f") > 0);
    info.has_avx512bw = (sysctlInt("hw.optional.avx512bw") > 0);
    info.has_avx512vnni = (sysctlInt("hw.optional.avx512vnni") > 0);
#endif
#else
    ProcCpuInfo proc = readProcCpuInfo();
    info.vendor = proc.vendor.empty() ? "Unknown" : proc.vendor;
    info.model_name = proc.modelName.empty() ? "Unknown CPU" : proc.modelName;

    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    info.logical_processors = nprocs > 0 ? static_cast<uint32_t>(nprocs) : 0;

    uint32_t uniqueCores = static_cast<uint32_t>(proc.physicalCoreIds.size());
    info.physical_cores = uniqueCores > 0 ? uniqueCores : info.logical_processors;
    info.performance_cores = info.physical_cores;
#if defined(_SC_LEVEL1_DCACHE_LINESIZE)
    long cl = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    if (cl > 0) info.cache_line_bytes = static_cast<uint32_t>(cl);
#endif
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    unsigned long hwcap = getauxval(AT_HWCAP);
#if defined(__aarch64__)
    info.has_neon = true;
#ifdef HWCAP_FPHP
    info.has_fp16 = (hwcap & HWCAP_FPHP) != 0;
#endif
#ifdef HWCAP_ASIMDDP
    info.has_arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
#endif
#ifdef HWCAP2_I8MM
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    info.has_arm_i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#endif
#else
    (void)hwcap;
#endif
#elif defined(__x86_64__) || defined(__i386__)
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("flags", 0) == 0) {
                auto hasFlag = [&](const char* fl) -> bool {
                    std::string needle = std::string(" ") + fl;
                    size_t pos = line.find(needle);
                    while (pos != std::string::npos) {
                        size_t end = pos + needle.size();
                        if (end == line.size() || line[end] == ' ' || line[end] == '\t' || line[end] == '\r') {
                            return true;
                        }
                        pos = line.find(needle, pos + 1);
                    }
                    return false;
                };
                info.has_avx = hasFlag("avx");
                info.has_avx2 = hasFlag("avx2");
                info.has_fma = hasFlag("fma");
                info.has_f16c = hasFlag("f16c");
                info.has_avx512f = hasFlag("avx512f");
                info.has_avx512bw = hasFlag("avx512bw");
                info.has_avx512vnni = hasFlag("avx512_vnni");
                break;
            }
        }
    }
#endif
#endif

    return info;
}

} // namespace agr
