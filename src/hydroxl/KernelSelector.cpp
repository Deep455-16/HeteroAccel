// src/hydroxl/KernelSelector.cpp
// Phase 39: Deterministic, explainable kernel selection across Metal, Vulkan, and CPU.

#include "hydroxl/KernelSelector.h"
#include "hydroxl/QuantTiles.h"

#include <mutex>
#include <sstream>
#include <unordered_map>

namespace agr {
namespace hydroxl {

namespace {

struct BwEntry {
    double gbps = 0.0;
    uint64_t samples = 0;
};

std::mutex& bwMutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<std::string, BwEntry>& bwTable() {
    static std::unordered_map<std::string, BwEntry> tbl;
    return tbl;
}

std::string makeKey(KernelBackend b, KernelOpKind op, uint32_t qt, const std::string& name) {
    std::ostringstream o;
    o << static_cast<int>(b) << ":" << static_cast<int>(op) << ":" << qt << ":" << name;
    return o.str();
}

bool isMmaQuantSupported(uint32_t qt) noexcept {
    // 0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, 23=IQ4_XS
    return qt == 0 || qt == 1 || qt == 8 || qt == 12 || qt == 13 || qt == 14 || qt == 23;
}

bool isQ8DotSupported(uint32_t qt) noexcept {
    // 2=Q4_0, 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 23=IQ4_XS
    return qt == 2 || qt == 8 || qt == 12 || qt == 13 || qt == 14 || qt == 20 || qt == 23;
}

bool isMetalNr2Quant(uint32_t qt) noexcept {
    return qt == 8 || qt == 12 || qt == 13 || qt == 14 || qt == 23;
}

} // namespace

const char* KernelSelector::backendName(KernelBackend b) noexcept {
    switch (b) {
        case KernelBackend::CPU:    return "cpu";
        case KernelBackend::METAL:  return "metal";
        case KernelBackend::VULKAN: return "vulkan";
    }
    return "unknown";
}

const char* KernelSelector::opName(KernelOpKind op) noexcept {
    switch (op) {
        case KernelOpKind::MATVEC_QUANT:       return "matvec_quant";
        case KernelOpKind::MATMUL_QUANT:       return "matmul_quant";
        case KernelOpKind::MATVEC_F32:         return "matvec_f32";
        case KernelOpKind::MATMUL_F32:         return "matmul_f32";
        case KernelOpKind::RMSNORM:            return "rmsnorm";
        case KernelOpKind::RESIDUAL_RMSNORM:   return "residual_rmsnorm";
        case KernelOpKind::GQA_ATTENTION:      return "gqa_attention";
        case KernelOpKind::MOE_ROUTER_TOPK:    return "moe_router_topk";
        case KernelOpKind::MOE_GATE_UP_SWIGLU: return "moe_gate_up_swiglu";
        case KernelOpKind::MOE_DOWN:           return "moe_down";
        case KernelOpKind::MOE_GROUP_BUILD:    return "moe_group_build";
        case KernelOpKind::ARGMAX:             return "argmax";
        case KernelOpKind::QK_NORM_ROPE_KV:    return "qk_norm_rope_kv";
    }
    return "unknown";
}

const char* KernelSelector::quantName(uint32_t qt) noexcept {
    switch (qt) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 20: return "IQ4_NL";
        case 23: return "IQ4_XS";
        case 30: return "BF16";
        default: return "OTHER";
    }
}

void KernelSelector::recordMeasuredBandwidth(KernelBackend backend,
                                             KernelOpKind op,
                                             uint32_t quant_type,
                                             const std::string& kernel_name,
                                             double gbps) {
    if (gbps <= 0.0) return;
    std::lock_guard<std::mutex> lock(bwMutex());
    auto& e = bwTable()[makeKey(backend, op, quant_type, kernel_name)];
    if (e.samples == 0) {
        e.gbps = gbps;
    } else {
        // Exponential moving average favoring recent steady-state measurements.
        e.gbps = 0.7 * e.gbps + 0.3 * gbps;
    }
    e.samples++;
}

double KernelSelector::getMeasuredBandwidth(KernelBackend backend,
                                            KernelOpKind op,
                                            uint32_t quant_type,
                                            const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(bwMutex());
    auto it = bwTable().find(makeKey(backend, op, quant_type, kernel_name));
    return (it == bwTable().end()) ? 0.0 : it->second.gbps;
}

void KernelSelector::clearMeasuredBandwidths() {
    std::lock_guard<std::mutex> lock(bwMutex());
    bwTable().clear();
}

KernelDecision KernelSelector::select(const KernelContext& ctx) {
    KernelDecision d;
    const std::string qn = quantName(ctx.quant_type);

    // -----------------------------------------------------------------------
    // Apple Metal GPU kernel selection
    // -----------------------------------------------------------------------
    if (ctx.backend == KernelBackend::METAL) {
        switch (ctx.op) {
            case KernelOpKind::MATVEC_QUANT:
                if (ctx.prefer_multiblock_ilp) {
                    if (ctx.quant_type == 23) {
                        if (ctx.m_rows >= 2048 && (ctx.m_rows % 4 == 0)) {
                            d.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr4_simd";
                            d.nr0 = 4;
                            d.reason = "M2 IQ4_XS 2-block-parallel NR0=4 (16 weights/scale decode)";
                        } else {
                            d.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr2_simd";
                            d.nr0 = 2;
                            d.reason = "M2 IQ4_XS 2-block-parallel NR0=2 (16 weights/scale decode)";
                        }
                        return d;
                    }
                    if (ctx.quant_type == 13) {
                        d.kernel_name = "hydroxl_qmatvec_q5k_4blk_nr1_simd";
                        d.nr0 = 1;
                        d.reason = "M2 Q5_K 4-block-parallel NR0=1 (16-bit scale unpack, low VGPR)";
                        return d;
                    }
                    if (ctx.quant_type == 14) {
                        d.kernel_name = "hydroxl_qmatvec_q6k_2blk_nr2_simd";
                        d.nr0 = 2;
                        d.reason = "M2 Q6_K 2-block-parallel NR0=2 (packed_uchar4 loads)";
                        return d;
                    }
                    if (ctx.quant_type == 8) {
                        d.kernel_name = "hydroxl_qmatvec_q8_0_vec_nr1_simd";
                        d.nr0 = 1;
                        d.reason = "M2 Q8_0 8-block vectorized NR0=1 (packed_char4, high TG occupancy)";
                        return d;
                    }
                }
                if (ctx.quant_type == 23) {
                    if (ctx.m_rows >= 2048 && (ctx.m_rows % 4 == 0)) {
                        d.kernel_name = "hydroxl_qmatvec_iq4xs_nr4_simd";
                        d.nr0 = 4;
                        d.reason = "IQ4_XS decode m>=2048: 4 rows/simdgroup with threadgroup LUT amortizes activation loads";
                    } else {
                        d.kernel_name = "hydroxl_qmatvec_iq4xs_nr2_simd";
                        d.nr0 = 2;
                        d.reason = "IQ4_XS decode: 2 rows/simdgroup with threadgroup LUT";
                    }
                    return d;
                }
                if (ctx.quant_type == 8) {
                    d.kernel_name = "hydroxl_qmatvec_q8_0_nr2_simd";
                    d.nr0 = 2;
                    d.reason = "Q8_0 decode: 2 rows/simdgroup with vectorized int8x4/half loads (optimal occupancy on m>=512)";
                    return d;
                }
                if (ctx.quant_type == 13) {
                    d.kernel_name = "hydroxl_qmatvec_q5k_nr2_simd";
                    d.nr0 = 2;
                    d.reason = "Q5_K decode: 2 rows/simdgroup with branchless high-bit unpack";
                    return d;
                }
                if (ctx.quant_type == 12) {
                    d.kernel_name = "hydroxl_qmatvec_q4k_nr2_simd";
                    d.nr0 = 2;
                    d.reason = "Q4_K decode: 2 rows/simdgroup reusing activation vector";
                    return d;
                }
                if (ctx.quant_type == 14) {
                    d.kernel_name = "hydroxl_qmatvec_q6k_nr2_simd";
                    d.nr0 = 2;
                    d.reason = "Q6_K decode: 2 rows/simdgroup with coalesced q-block loads";
                    return d;
                }
                d.kernel_name = "hydroxl_qmatvec_generic_simd";
                d.is_generic_fallback = true;
                d.reason = "No specialized NR0>=2 Metal kernel for quant " + qn;
                return d;

            case KernelOpKind::MATMUL_QUANT:
            case KernelOpKind::MATMUL_F32:
                if (ctx.has_metal_simdgroup_matrix && ctx.batch >= 16 &&
                    isMmaQuantSupported(ctx.quant_type) &&
                    ctx.k_cols >= 64 && ctx.m_rows >= 32) {
                    d.kernel_name = "hydroxl_qmatmul_mma_64x32";
                    d.tile_m = 64;
                    d.tile_n = 32;
                    d.uses_simdgroup_mma = true;
                    d.reason = "batch>=16 with simdgroup_matrix MMA support on " + qn;
                    return d;
                }
                if (ctx.quant_type == 23) {
                    d.kernel_name = "hydroxl_qmatmul_iq4xs_simd";
                    d.tile_n = 8;
                    d.reason = "batch<16 IQ4_XS: dedicated TILE_T=8 FP32 SIMD prefill kernel";
                    return d;
                }
                if (ctx.quant_type == 13) {
                    d.kernel_name = "hydroxl_qmatmul_q5k_simd";
                    d.tile_n = 8;
                    d.reason = "batch<16 Q5_K: dedicated TILE_T=8 FP32 SIMD prefill kernel";
                    return d;
                }
                if (ctx.quant_type == 8) {
                    d.kernel_name = "hydroxl_qmatmul_q8_0_simd";
                    d.tile_n = 8;
                    d.reason = "batch<16 Q8_0: dedicated TILE_T=8 FP32 SIMD prefill kernel";
                    return d;
                }
                if (ctx.quant_type == 0) {
                    d.kernel_name = "hydroxl_qmatmul_f32_simd";
                    d.tile_n = 8;
                    d.reason = "batch<16 F32: dedicated tiled F32 matmul";
                    return d;
                }
                d.kernel_name = "hydroxl_qmatmul_generic_simd";
                d.is_generic_fallback = true;
                d.reason = "Generic SIMD qmatmul fallback for quant " + qn + " batch=" + std::to_string(ctx.batch);
                return d;

            case KernelOpKind::MATVEC_F32:
                if (ctx.prefer_multiblock_ilp && ctx.m_rows > 0 && ctx.m_rows <= 256) {
                    d.kernel_name = "hydroxl_matvec_f32_router_hiocc";
                    d.nr0 = 1;
                    d.reason = "M2 F32 router high-occupancy: 1 row/TG (128 TGs for E=128)";
                    return d;
                }
                d.kernel_name = "hydroxl_matvec_f32_nr4_simd";
                d.nr0 = 4;
                d.reason = "F32 router/dense decode: 4 rows/simdgroup with float4 loads";
                return d;

            case KernelOpKind::RESIDUAL_RMSNORM:
                d.kernel_name = (ctx.batch > 1) ? "hydroxl_residual_rmsnorm_batch" : "hydroxl_residual_rmsnorm_simd";
                d.reason = "Fused residual add + RMSNorm eliminates 1 kernel launch and global read/write roundtrip";
                return d;

            case KernelOpKind::RMSNORM:
                d.kernel_name = (ctx.batch > 1) ? "hydroxl_rmsnorm_batch" : "hydroxl_rmsnorm_simd";
                d.reason = "SIMD-group reduction RMSNorm";
                return d;

            case KernelOpKind::GQA_ATTENTION:
                d.kernel_name = (ctx.batch > 1) ? "hydroxl_gqa_attention_f16kv_online_batch"
                                                : "hydroxl_gqa_attention_f16kv_online";
                d.reason = "Coalesced half4 online-softmax GQA without global scores buffer";
                return d;

            case KernelOpKind::MOE_ROUTER_TOPK:
                d.kernel_name = (ctx.batch > 1) ? "hydroxl_moe_route_topk_warp32_batch"
                                                : "hydroxl_moe_route_topk_warp32";
                d.reason = "Barrier-free 32-lane SIMD top-k selection (replaces 8-barrier thread-0 loop)";
                return d;

            case KernelOpKind::MOE_GROUP_BUILD:
                d.kernel_name = "hydroxl_moe_build_expert_groups_par";
                d.reason = "Parallel 128-thread expert group histogram + active-expert compaction";
                return d;

            case KernelOpKind::MOE_GATE_UP_SWIGLU:
                if (ctx.batch >= 256 && ctx.has_metal_simdgroup_matrix &&
                    isMmaQuantSupported(ctx.quant_type) && (ctx.k_cols % 32 == 0)) {
                    d.kernel_name = "hydroxl_moe_grouped_gate_up_swiglu_mma";
                    d.tile_m = 32;
                    d.tile_n = 16;
                    d.uses_simdgroup_mma = true;
                    d.reason = "Grouped MoE prefill batch>=256: single-buffered simdgroup_matrix MMA with active-expert compaction";
                } else if (ctx.batch > 1) {
                    d.kernel_name = "hydroxl_moe_grouped_gate_up_swiglu_tc8";
                    d.tile_n = 8;
                    d.nr0 = 2;
                    d.reason = "Grouped MoE prefill: zero-barrier TILE_C=8 NR0=2 with active-expert compaction";
                } else {
                    d.kernel_name = "hydroxl_moe_decode_gate_up_swiglu_nr2";
                    d.nr0 = 2;
                    d.reason = "Fused MoE decode: 2 gate + 2 up rows/simdgroup sharing activation & threadgroup LUT (optimal occupancy)";
                }
                return d;

            case KernelOpKind::MOE_DOWN:
                if (ctx.batch >= 256 && ctx.has_metal_simdgroup_matrix &&
                    isMmaQuantSupported(ctx.quant_type) && (ctx.k_cols % 32 == 0)) {
                    d.kernel_name = "hydroxl_moe_grouped_down_mma";
                    d.tile_m = 32;
                    d.tile_n = 16;
                    d.uses_simdgroup_mma = true;
                    d.reason = "Grouped MoE down prefill batch>=256: single-buffered simdgroup_matrix MMA with active-expert compaction";
                } else if (ctx.batch > 1) {
                    d.kernel_name = "hydroxl_moe_grouped_down_tc8";
                    d.tile_n = 8;
                    d.nr0 = 2;
                    d.reason = "Grouped MoE down prefill: zero-barrier TILE_C=8 NR0=2 with active-expert compaction for " + qn;
                } else {
                    d.kernel_name = "hydroxl_moe_decode_down_nr2";
                    d.nr0 = 2;
                    d.is_generic_fallback = !isMetalNr2Quant(ctx.quant_type);
                    d.reason = "Specialized MoE down NR0=2 decode path for " + qn + " (replaces dot_any_row)";
                }
                return d;

            case KernelOpKind::QK_NORM_ROPE_KV:
                d.kernel_name = (ctx.batch > 1) ? "hydroxl_qk_norm_rope_kv_batch" : "hydroxl_qk_norm_rope_kv";
                d.reason = "Fused per-head QK-norm + RoPE + F16 KV write";
                return d;

            case KernelOpKind::ARGMAX:
                d.kernel_name = "hydroxl_argmax_f32";
                d.reason = "GPU greedy argmax returning 4-byte token ID";
                return d;
        }
    }

    // -----------------------------------------------------------------------
    // Vulkan GPU kernel selection
    // -----------------------------------------------------------------------
    if (ctx.backend == KernelBackend::VULKAN) {
        const std::string icd_note = ctx.is_vulkan_software_icd ? " [SOFTWARE_ICD]" : "";
        switch (ctx.op) {
            case KernelOpKind::MATVEC_QUANT:
                d.kernel_name = "hydroxl_qmatvec.comp";
                d.reason = "Subgroup-style Vulkan quantized matvec for " + qn + icd_note;
                return d;
            case KernelOpKind::MATMUL_QUANT:
                d.kernel_name = "hydroxl_qmatmul.comp";
                d.tile_n = 8;
                d.reason = "Vulkan batched quantized matmul for " + qn + icd_note;
                return d;
            case KernelOpKind::GQA_ATTENTION:
                d.kernel_name = "hydroxl_gqa_attention.comp";
                d.reason = "Vulkan device-resident GQA attention" + icd_note;
                return d;
            case KernelOpKind::QK_NORM_ROPE_KV:
                d.kernel_name = "hydroxl_qknorm_rope_kv.comp";
                d.reason = "Vulkan fused QK-norm + RoPE + KV write" + icd_note;
                return d;
            case KernelOpKind::MOE_ROUTER_TOPK:
                d.kernel_name = "hydroxl_moe_topk.comp";
                d.reason = "Vulkan MoE softmax + top-k routing" + icd_note;
                return d;
            case KernelOpKind::ARGMAX:
                d.kernel_name = "hydroxl_argmax.comp";
                d.reason = "Vulkan GPU argmax reduction" + icd_note;
                return d;
            case KernelOpKind::RMSNORM:
            case KernelOpKind::RESIDUAL_RMSNORM:
                d.kernel_name = "hydroxl_rmsnorm.comp";
                d.reason = "Vulkan RMSNorm compute shader" + icd_note;
                return d;
            default:
                d.kernel_name = "hydroxl_matvec.comp";
                d.is_generic_fallback = true;
                d.reason = "Vulkan F32 matvec shader fallback" + icd_note;
                return d;
        }
    }

    // -----------------------------------------------------------------------
    // CPU SIMD kernel selection
    // -----------------------------------------------------------------------
    const bool use_neon_dp    = ctx.cpu_info.has_neon && ctx.cpu_info.has_arm_dotprod;
    const bool use_neon       = ctx.cpu_info.has_neon;
    const bool use_avx512bw   = ctx.cpu_info.has_avx512f && ctx.cpu_info.has_avx512bw;
    const bool use_avx2       = ctx.cpu_info.has_avx2 && ctx.cpu_info.has_fma;
    const bool use_accel      = ctx.cpu_info.has_apple_accelerate;
    const bool use_cblas      = ctx.cpu_info.has_cblas;

    switch (ctx.op) {
        case KernelOpKind::MATVEC_QUANT:
        case KernelOpKind::MATMUL_QUANT:
        case KernelOpKind::MOE_GATE_UP_SWIGLU:
        case KernelOpKind::MOE_DOWN:
            if (isQ8DotSupported(ctx.quant_type)) {
                d.uses_q8_activation = true;
                if (ctx.cpu_info.has_arm_i8mm && ctx.batch >= kFastBatch) {
                    d.kernel_name = "cpu_neon_i8mm_q8_tiles";
                    d.tile_n = 4;
                    d.reason = "ARM64 I8MM matrix products, 4 rows x 4 tokens, for " + qn;
                    return d;
                }
                if (use_neon_dp) {
                    d.kernel_name = (ctx.batch >= 4) ? "cpu_neon_dotprod_q8_batch4" : "cpu_neon_dotprod_q8";
                    d.tile_n = (ctx.batch >= 4) ? 4 : 1;
                    d.reason = "ARM64 NEON+DotProd integer Q8 dot for " + qn +
                               " (" + std::to_string(ctx.cpu_info.performance_cores) + " perf cores)";
                    return d;
                }
                if (use_neon) {
                    d.kernel_name = "cpu_neon_q8";
                    d.reason = "ARM64 NEON integer Q8 dot for " + qn;
                    return d;
                }
                if (use_avx512bw) {
                    d.kernel_name = "cpu_q8_avx512bw_dotprod";
                    d.tile_n = (ctx.batch >= 4) ? 4 : 1;
                    d.reason = "x86_64 AVX-512F+BW Q8 dot for " + qn;
                    return d;
                }
                if (use_avx2) {
                    d.kernel_name = "cpu_q8_avx2_maddubs";
                    d.tile_n = (ctx.batch >= 4) ? 4 : 1;
                    d.reason = "x86_64 AVX2+FMA Q8 dot for " + qn;
                    return d;
                }
                d.kernel_name = "cpu_q8_scalar_portable";
                d.is_generic_fallback = true;
                d.reason = "Portable scalar Q8 fallback for " + qn;
                return d;
            }
            if (ctx.quant_type == 0 && (use_accel || use_cblas) && ctx.batch >= 4) {
                d.kernel_name = use_accel ? "cpu_accelerate_cblas_sgemm" : "cpu_cblas_sgemm";
                d.tile_n = ctx.batch;
                d.reason = use_accel ? "Apple Accelerate AMX cblas_sgemm for batched F32 matmul"
                                     : "System CBLAS cblas_sgemm for batched F32 matmul";
                return d;
            }
            if (use_neon && (ctx.quant_type == 0 || ctx.quant_type == 1)) {
                d.kernel_name = "cpu_neon_fp_dot";
                d.reason = "ARM64 NEON vectorized " + qn + " dot product";
                return d;
            }
            if (use_avx2 && ctx.quant_type == 0) {
                d.kernel_name = "cpu_avx2_fma_f32_dot";
                d.reason = "x86_64 AVX2+FMA F32 dot product";
                return d;
            }
            d.kernel_name = "cpu_scalar_dequant_dot";
            d.is_generic_fallback = true;
            d.reason = "Portable scalar fallback for quant " + qn;
            return d;

        case KernelOpKind::MATMUL_F32:
            if ((use_accel || use_cblas) && ctx.batch >= 4) {
                d.kernel_name = use_accel ? "cpu_accelerate_cblas_sgemm" : "cpu_cblas_sgemm";
                d.tile_n = ctx.batch;
                d.reason = use_accel ? "Apple Accelerate AMX cblas_sgemm for F32 matmul"
                                     : "System CBLAS cblas_sgemm for F32 matmul";
                return d;
            }
            if (use_neon) {
                d.kernel_name = "cpu_neon_f32_matmul";
                d.reason = "ARM64 NEON tiled F32 matmul";
                return d;
            }
            if (use_avx2) {
                d.kernel_name = "cpu_avx2_fma_f32_matmul";
                d.reason = "x86_64 AVX2+FMA tiled F32 matmul";
                return d;
            }
            d.kernel_name = "cpu_sgemm_tiled_portable";
            d.is_generic_fallback = true;
            d.reason = "Portable tiled scalar F32 matmul";
            return d;

        default:
            if (use_neon) {
                d.kernel_name = "cpu_neon_" + std::string(opName(ctx.op));
                d.reason = "ARM64 NEON vectorized op";
            } else if (use_avx2) {
                d.kernel_name = "cpu_avx2_" + std::string(opName(ctx.op));
                d.reason = "x86_64 AVX2 vectorized op";
            } else {
                d.kernel_name = "cpu_scalar_" + std::string(opName(ctx.op));
                d.reason = "Portable scalar op";
            }
            return d;
    }
}

} // namespace hydroxl
} // namespace agr
