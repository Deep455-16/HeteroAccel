// src/hydroxl/KernelSelector.h
// Phase 39: Deterministic, hardware- and telemetry-aware kernel selector.
// Exposes the exact kernel chosen and the reason it was selected.
#pragma once

#include "core/HardwareInfo.h"
#include "hardware/MemoryTelemetry.h"

#include <cstdint>
#include <string>

namespace agr {
namespace hydroxl {

enum class KernelBackend {
    CPU,
    METAL,
    VULKAN
};

enum class KernelOpKind {
    MATVEC_QUANT,
    MATMUL_QUANT,
    MATVEC_F32,
    MATMUL_F32,
    RMSNORM,
    RESIDUAL_RMSNORM,
    GQA_ATTENTION,
    MOE_ROUTER_TOPK,
    MOE_GATE_UP_SWIGLU,
    MOE_DOWN,
    MOE_GROUP_BUILD,
    ARGMAX,
    QK_NORM_ROPE_KV
};

struct KernelContext {
    KernelBackend backend = KernelBackend::CPU;
    KernelOpKind  op = KernelOpKind::MATVEC_QUANT;
    uint32_t      m_rows = 0;
    uint32_t      k_cols = 0;
    uint32_t      batch = 1;
    uint32_t      quant_type = 0;   // GGML type id (0=F32, 1=F16, 2=Q4_0, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, 23=IQ4_XS, ...)
    bool          has_metal_simdgroup_matrix = false;
    bool          is_vulkan_software_icd = false;
    bool          prefer_multiblock_ilp = false; // M2: opt-in llama.cpp-inspired multi-block matvec kernels
    SystemMemoryPressure pressure = SystemMemoryPressure::NORMAL;
    CPUInfo       cpu_info;
};

struct KernelDecision {
    std::string kernel_name;
    std::string reason;
    uint32_t    tile_m = 1;
    uint32_t    tile_n = 1;
    uint32_t    nr0 = 1;
    bool        uses_simdgroup_mma = false;
    bool        uses_q8_activation = false;
    bool        is_generic_fallback = false;
};

class KernelSelector {
public:
    static KernelDecision select(const KernelContext& ctx);

    // Optional online feedback hook recording measured effective GB/s.
    static void recordMeasuredBandwidth(KernelBackend backend,
                                        KernelOpKind op,
                                        uint32_t quant_type,
                                        const std::string& kernel_name,
                                        double gbps);

    static double getMeasuredBandwidth(KernelBackend backend,
                                       KernelOpKind op,
                                       uint32_t quant_type,
                                       const std::string& kernel_name);

    static void clearMeasuredBandwidths();

    static const char* backendName(KernelBackend b) noexcept;
    static const char* opName(KernelOpKind op) noexcept;
    static const char* quantName(uint32_t qt) noexcept;
};

} // namespace hydroxl
} // namespace agr
