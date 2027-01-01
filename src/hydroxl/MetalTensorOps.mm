// src/hydroxl/MetalTensorOps.mm
// Phase 36-38: Native Apple Metal compute operations, zero-copy MAP_SHARED mmap
// residency binding, batched prefill, parallel fused MoE decode, GPU argmax,
// and trustworthy operation-level execution telemetry.
#include "hydroxl/MetalTensorOps.h"
#include "hydroxl/MetalError.h"
#include "hydroxl/MetalMatrixUnits.h"
#include "hydroxl/MetalProjections.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/KernelSelector.h"
#include "hardware/MemoryTelemetry.h"

#import <AvailabilityMacros.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace agr {
namespace hydroxl {

namespace {

static NSString* const kHydroXLMsl = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Metal's own tanh returns NaN for large arguments, which real models do produce.
template <typename T> inline T safe_tanh(T x) { return tanh(clamp(x, T(-15.0f), T(15.0f))); }

constant int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct MatvecPC {
    uint m_rows;
    uint k_cols;
};

struct RmsPC {
    uint  n;
    float eps;
};

struct ElemPC {
    uint  n;
    uint  op_type;
    float scale;
};

struct SoftmaxPC {
    uint n;
};

struct QMatvecPC {
    ulong byte_offset;
    ulong row_bytes;
    ulong slice_bytes;
    uint  m_rows;
    uint  k_cols;
    uint  qtype;
    uint  expert_slot;
};

struct QMatmulPC {
    ulong byte_offset;
    ulong row_bytes;
    uint  m_rows;
    uint  k_cols;
    uint  qtype;
    uint  batch_n;
};

struct EmbedPC {
    ulong byte_offset;
    ulong row_bytes;
    uint  token_id;
    uint  n_embd;
    uint  qtype;
    float embd_scale;
};

struct EmbedBatchPC {
    ulong byte_offset;
    ulong row_bytes;
    uint  n_tokens;
    uint  n_embd;
    uint  qtype;
    float embd_scale;
};

struct RmsBatchPC {
    uint  n;
    uint  batch_n;
    float eps;
};

struct QkNormRopeKVPC {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  rope_dim;
    uint  max_seq_len;
    uint  pos;
    uint  neox;
    uint  has_q_norm;
    uint  has_k_norm;
    uint  has_q_bias;
    uint  has_k_bias;
    uint  has_v_bias;
    float eps;
    float rope_base;
    float rope_scale;
    uint  layer_idx;
};

struct AttnF16PC {
    uint  seq_len;
    uint  start_t;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  max_seq_len;
    uint  layer_idx;
    float scale;
    float softcap;
};

struct AttnF16FlashPC {
    uint  seq_len;
    uint  start_t;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  max_seq_len;
    uint  layer_idx;
    uint  n_splits;
    float scale;
    float softcap;
};

struct RepeatPenaltyPC {
    uint  vocab_size;
    uint  n_recent;
    float repeat_penalty;
};

struct FilterLogitsPC {
    uint  vocab_size;
    float margin;
    uint  max_candidates;
};

struct AttnF16BatchPC {
    uint  start_pos;
    uint  batch_n;
    uint  sliding_window;
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  max_seq_len;
    uint  layer_idx;
    float scale;
    float softcap;
};

struct RouteTopKPC {
    uint  n_experts;
    uint  k_used;
    uint  norm_weights;
    float weight_scale;
};

struct MoeAccumPC {
    uint n;
    uint slot;
    uint zero_init;
};

struct MoeDecodeFusedPC {
    ulong gate_offset;
    ulong up_offset;
    ulong slice_bytes;
    ulong gate_row_bytes;
    ulong up_row_bytes;
    uint  n_ff;
    uint  k_cols;
    uint  gate_qtype;
    uint  up_qtype;
};

struct MoeDecodeReducePC {
    uint n_embd;
    uint k_used;
};

struct MoeGroupBuildPC {
    uint batch_n;
    uint k_used;
    uint n_experts;
};

struct MoeGroupedFusedPC {
    ulong gate_offset;
    ulong up_offset;
    ulong slice_bytes;
    ulong gate_row_bytes;
    ulong up_row_bytes;
    uint  n_ff;
    uint  k_cols;
    uint  gate_qtype;
    uint  up_qtype;
    uint  act_op; // 2 = swiglu, 3 = geglu
};

struct MoeGroupedDownPC {
    ulong byte_offset;
    ulong slice_bytes;
    ulong row_bytes;
    uint  m_rows;
    uint  k_cols;
    uint  qtype;
};

struct ArgmaxPC {
    uint n;
};

inline ushort read_u16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint read_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline ushort read_u16_a(device const uchar* p) {
    return *(device const ushort*)(p);
}

inline uint read_u32_a(device const uchar* p) {
    return *(device const uint*)(p);
}

inline float read_f16(device const uchar* p) {
    return float(as_type<half>(read_u16(p)));
}

inline float read_f32(device const uchar* p) {
    return as_type<float>(read_u32(p));
}

inline void get_scale_min_k4(int j, device const uchar* q, thread uint& sc, thread uint& m) {
    if (j < 4) {
        sc = q[j]     & 63u;
        m  = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

inline uint ggml_bs_for_qtype(uint qtype) {
    if (qtype == 2u || qtype == 3u || qtype == 6u || qtype == 7u || qtype == 8u || qtype == 20u) return 32u;
    return 256u;
}

inline uint ggml_bb_for_qtype(uint qtype) {
    switch (qtype) {
        case 2u:  return 18u;
        case 3u:  return 20u;
        case 6u:  return 22u;
        case 7u:  return 24u;
        case 8u:  return 34u;
        case 10u: return 84u;
        case 11u: return 110u;
        case 12u: return 144u;
        case 13u: return 176u;
        case 14u: return 210u;
        case 15u: return 292u;
        case 20u: return 18u;
        case 23u: return 136u;
        default:  return 0u;
    }
}

inline float dequant_block_dot_any(uint qtype, device const uchar* blk, device const float* xb, uint lane) {
    if (qtype == 2u) { // Q4_0
        float d = read_f16(blk);
        uint j = lane & 15u;
        uint hi = lane >> 4;
        uchar b = blk[2u + j];
        int q = hi ? int(b >> 4) : int(b & 0xFu);
        return d * float(q - 8) * xb[lane];
    }
    if (qtype == 3u) { // Q4_1
        float d = read_f16(blk);
        float m = read_f16(blk + 2u);
        uint j = lane & 15u;
        uint hi = lane >> 4;
        uchar b = blk[4u + j];
        uint qv = hi ? (b >> 4) : (b & 0xFu);
        return (d * float(qv) + m) * xb[lane];
    }
    if (qtype == 6u) { // Q5_0
        float d = read_f16(blk);
        uint qh = read_u32(blk + 2u);
        uint j = lane & 15u;
        uint hi = lane >> 4;
        uchar b = blk[6u + j];
        uint q4 = hi ? (b >> 4) : (b & 0xFu);
        uint hb = hi ? ((qh >> (j + 12u)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        return d * float(int(q4 | hb) - 16) * xb[lane];
    }
    if (qtype == 7u) { // Q5_1
        float d = read_f16(blk);
        float m = read_f16(blk + 2u);
        uint qh = read_u32(blk + 4u);
        uint j = lane & 15u;
        uint hi = lane >> 4;
        uchar b = blk[8u + j];
        uint q4 = hi ? (b >> 4) : (b & 0xFu);
        uint hb = hi ? ((qh >> (j + 12u)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        return (d * float(q4 | hb) + m) * xb[lane];
    }
    if (qtype == 8u) { // Q8_0
        float d = read_f16(blk);
        return d * float(as_type<char>(blk[2u + lane])) * xb[lane];
    }
    if (qtype == 20u) { // IQ4_NL
        float d = read_f16(blk);
        uint j = lane & 15u;
        uint hi = lane >> 4;
        uchar b = blk[2u + j];
        uint nib = hi ? (b >> 4) : (b & 0xFu);
        return d * float(kValuesIQ4NL[nib]) * xb[lane];
    }
    if (qtype == 23u) { // IQ4_XS
        uint sub = lane >> 2;
        uint r   = lane & 3u;
        float d = read_f16(blk);
        ushort sh = read_u16(blk + 2u);
        uchar  sl = blk[4u + (sub >> 1)];
        int ls = int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4);
        float dl = d * float(ls - 32);
        uint q4 = read_u32(blk + 8u + sub * 16u + r * 4u);
        device const float* xp = xb + sub * 32u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 16u);
        float dot = float(kValuesIQ4NL[q4 & 0xFu])         * xlo.x
                  + float(kValuesIQ4NL[(q4 >> 8)  & 0xFu]) * xlo.y
                  + float(kValuesIQ4NL[(q4 >> 16) & 0xFu]) * xlo.z
                  + float(kValuesIQ4NL[(q4 >> 24) & 0xFu]) * xlo.w
                  + float(kValuesIQ4NL[(q4 >> 4)  & 0xFu]) * xhi.x
                  + float(kValuesIQ4NL[(q4 >> 12) & 0xFu]) * xhi.y
                  + float(kValuesIQ4NL[(q4 >> 20) & 0xFu]) * xhi.z
                  + float(kValuesIQ4NL[(q4 >> 28) & 0xFu]) * xhi.w;
        return dl * dot;
    }
    if (qtype == 10u) { // Q2_K
        float d    = read_f16(blk + 80u);
        float dmin = read_f16(blk + 82u);
        uint n_half = lane >> 4;
        uint r = lane & 15u;
        float sum = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            uint is = n_half * 8u + j * 2u;
            uchar sc0 = blk[is];
            uchar sc1 = blk[is + 1u];
            uint qoff = 16u + n_half * 32u + r;
            uint shift = j * 2u;
            float dl0 = d * float(sc0 & 0xFu), ml0 = dmin * float(sc0 >> 4);
            float dl1 = d * float(sc1 & 0xFu), ml1 = dmin * float(sc1 >> 4);
            uint xbase = n_half * 128u + j * 32u + r;
            sum += (dl0 * float((blk[qoff]       >> shift) & 3u) - ml0) * xb[xbase]
                 + (dl1 * float((blk[qoff + 16u] >> shift) & 3u) - ml1) * xb[xbase + 16u];
        }
        return sum;
    }
    if (qtype == 11u) { // Q3_K
        float d_all = read_f16(blk + 108u);
        device const uchar* hm = blk;
        device const uchar* qs = blk + 32u;
        device const uchar* sc_raw = blk + 96u;
        uint aux0 = read_u32(sc_raw);
        uint aux1 = read_u32(sc_raw + 4u);
        uint tmp  = read_u32(sc_raw + 8u);
        uint a0 = (aux0 & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
        uint a1 = (aux1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        uint a2 = ((aux0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        uint a3 = ((aux1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        uint n_half = lane >> 4;
        uint r = lane & 15u;
        float sum = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            uint is0 = n_half * 8u + j * 2u;
            uint is1 = is0 + 1u;
            auto get_sc = [&](uint idx) -> int {
                uint word = (idx < 4u) ? a0 : ((idx < 8u) ? a1 : ((idx < 12u) ? a2 : a3));
                int raw = int((word >> ((idx & 3u) * 8u)) & 0xFFu);
                if (raw >= 128) raw -= 256;
                return raw;
            };
            float dl0 = d_all * float(get_sc(is0) - 32);
            float dl1 = d_all * float(get_sc(is1) - 32);
            uint m = 1u << (n_half * 4u + j);
            uint shift = j * 2u;
            uint qoff = n_half * 32u + r;
            uint xbase = n_half * 128u + j * 32u + r;
            int v0 = int((qs[qoff]       >> shift) & 3u) - ((hm[r]       & m) ? 0 : 4);
            int v1 = int((qs[qoff + 16u] >> shift) & 3u) - ((hm[r + 16u] & m) ? 0 : 4);
            sum += dl0 * float(v0) * xb[xbase] + dl1 * float(v1) * xb[xbase + 16u];
        }
        return sum;
    }
    if (qtype == 12u) { // Q4_K
        float d    = read_f16(blk);
        float dmin = read_f16(blk + 2u);
        uint chunk = lane >> 3;
        uint r     = lane & 7u;
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
        get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
        uint q4 = read_u32(blk + 16u + chunk * 32u + r * 4u);
        device const float* xp = xb + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        float s_lo   = float(q4 & 0xFu)*xlo.x + float((q4>>8)&0xFu)*xlo.y + float((q4>>16)&0xFu)*xlo.z + float((q4>>24)&0xFu)*xlo.w;
        float s_lo_x = xlo.x + xlo.y + xlo.z + xlo.w;
        float s_hi   = float((q4>>4)&0xFu)*xhi.x + float((q4>>12)&0xFu)*xhi.y + float((q4>>20)&0xFu)*xhi.z + float((q4>>28)&0xFu)*xhi.w;
        float s_hi_x = xhi.x + xhi.y + xhi.z + xhi.w;
        return (d * float(sc1)) * s_lo - (dmin * float(m1)) * s_lo_x
             + (d * float(sc2)) * s_hi - (dmin * float(m2)) * s_hi_x;
    }
    if (qtype == 13u) { // Q5_K
        float d    = read_f16(blk);
        float dmin = read_f16(blk + 2u);
        uint chunk = lane >> 3;
        uint r     = lane & 7u;
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
        get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
        uint u1 = 1u << (chunk * 2u);
        uint u2 = u1 << 1u;
        uint q4 = read_u32(blk + 48u + chunk * 32u + r * 4u);
        uint h4 = read_u32(blk + 16u + r * 4u);
        device const float* xp = xb + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        float v10 = float(((q4 >> 0)  & 0xFu) + (((h4 >> 0)  & u1) ? 16u : 0u));
        float v11 = float(((q4 >> 8)  & 0xFu) + (((h4 >> 8)  & u1) ? 16u : 0u));
        float v12 = float(((q4 >> 16) & 0xFu) + (((h4 >> 16) & u1) ? 16u : 0u));
        float v13 = float(((q4 >> 24) & 0xFu) + (((h4 >> 24) & u1) ? 16u : 0u));
        float v20 = float(((q4 >> 4)  & 0xFu) + (((h4 >> 0)  & u2) ? 16u : 0u));
        float v21 = float(((q4 >> 12) & 0xFu) + (((h4 >> 8)  & u2) ? 16u : 0u));
        float v22 = float(((q4 >> 20) & 0xFu) + (((h4 >> 16) & u2) ? 16u : 0u));
        float v23 = float(((q4 >> 28) & 0xFu) + (((h4 >> 24) & u2) ? 16u : 0u));
        float s_lo   = v10*xlo.x + v11*xlo.y + v12*xlo.z + v13*xlo.w;
        float s_lo_x = xlo.x + xlo.y + xlo.z + xlo.w;
        float s_hi   = v20*xhi.x + v21*xhi.y + v22*xhi.z + v23*xhi.w;
        float s_hi_x = xhi.x + xhi.y + xhi.z + xhi.w;
        return (d * float(sc1)) * s_lo - (dmin * float(m1)) * s_lo_x
             + (d * float(sc2)) * s_hi - (dmin * float(m2)) * s_hi_x;
    }
    if (qtype == 14u) { // Q6_K
        uint n_half = lane >> 4;
        uint l0     = lane & 15u;
        device const uchar* ql = blk + n_half * 64u;
        device const uchar* qh = blk + 128u + n_half * 32u;
        device const uchar* sc = blk + 192u + n_half * 8u;
        float d = read_f16(blk + 208u);
        device const float* xp = xb + n_half * 128u;
        float bsum = 0.0f;
        for (uint step = 0; step < 2u; ++step) {
            uint l = l0 + step * 16u;
            uchar ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
            int q1 = int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
            bsum += float(as_type<char>(sc[step + 0u])) * float(q1) * xp[l]
                  + float(as_type<char>(sc[step + 2u])) * float(q2) * xp[l + 32u]
                  + float(as_type<char>(sc[step + 4u])) * float(q3) * xp[l + 64u]
                  + float(as_type<char>(sc[step + 6u])) * float(q4) * xp[l + 96u];
        }
        return d * bsum;
    }
    if (qtype == 15u) { // Q8_K
        float d = read_f32(blk);
        float sum = 0.0f;
        for (uint j = 0; j < 8u; ++j) {
            uint idx = j * 32u + lane;
            sum += float(as_type<char>(blk[4u + idx])) * xb[idx];
        }
        return d * sum;
    }
    return 0.0f;
}

inline float dot_any_row(uint qtype, device const uchar* row_ptr, device const float* x, uint k_cols, uint lane) {
    float acc = 0.0f;
    if (qtype == 0u) {
        device const float* wf = (device const float*)row_ptr;
        for (uint k = lane; k < k_cols; k += 32u) acc += wf[k] * x[k];
    } else if (qtype == 1u) {
        for (uint k = lane; k < k_cols; k += 32u) acc += read_f16(row_ptr + ulong(k) * 2ul) * x[k];
    } else {
        uint bs = ggml_bs_for_qtype(qtype);
        uint bb = ggml_bb_for_qtype(qtype);
        uint nb = k_cols / bs;
        for (uint b = 0; b < nb; ++b) {
            acc += dequant_block_dot_any(qtype, row_ptr + ulong(b) * bb, x + b * bs, lane);
        }
    }
    return acc;
}

// =========================================================================
// Legacy Phase 36 FP32 kernels (retained for 100% compatibility)
// =========================================================================
kernel void hydroxl_matvec(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant MatvecPC&  pc [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= pc.m_rows) return;
    threadgroup float partials[256];
    float sum = 0.0f;
    uint base = row * pc.k_cols;
    for (uint k = tid; k < pc.k_cols; k += tg_size) sum += A[base + k] * x[k];
    partials[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[row] = partials[0];
}

kernel void hydroxl_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RmsPC&     pc [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[256];
    float sum_sq = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = x[i];
        sum_sq += v * v;
    }
    partials[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms_inv = rsqrt(partials[0] / float(pc.n) + pc.eps);
    for (uint i = tid; i < pc.n; i += tg_size) out[i] = x[i] * rms_inv * w[i];
}

kernel void hydroxl_elemwise(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant ElemPC&    pc [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pc.n) return;
    float va = a[gid];
    if (pc.op_type == 0) {
        out[gid] = va + b[gid];
    } else if (pc.op_type == 1) {
        out[gid] = va / (1.0f + exp(-va));
    } else if (pc.op_type == 2) {
        out[gid] = (va / (1.0f + exp(-va))) * b[gid];
    } else if (pc.op_type == 3) {
        constexpr float SQRT_2_OVER_PI = 0.79788456080286535588f;
        constexpr float GELU_COEF_A    = 0.044715f;
        float inner = SQRT_2_OVER_PI * (va + GELU_COEF_A * va * va * va);
        float gelu_val = 0.5f * va * (1.0f + safe_tanh(inner));
        out[gid] = gelu_val * b[gid];
    } else if (pc.op_type == 4) {
        out[gid] = va * pc.scale;
    }
}

kernel void hydroxl_softmax(
    device float*       x [[buffer(0)]],
    constant SoftmaxPC& pc [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[256];
    float local_max = -INFINITY;
    for (uint i = tid; i < pc.n; i += tg_size) local_max = max(local_max, x[i]);
    partials[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] = max(partials[tid], partials[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = partials[0];
    float local_sum = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float e = exp(x[i] - max_val);
        x[i] = e;
        local_sum += e;
    }
    partials[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (partials[0] > 0.0f) ? (1.0f / partials[0]) : 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) x[i] *= inv_sum;
}

// =========================================================================
// Unbatched Scalar Baseline Kernel (HETEROACCEL_METAL_UNBATCHED=1)
// =========================================================================
inline float dequant_elem_at(uint qtype, device const uchar* row_ptr, uint k) {
    if (qtype == 0u) return read_f32(row_ptr + ulong(k) * 4ul);
    if (qtype == 1u) return read_f16(row_ptr + ulong(k) * 2ul);
    if (qtype == 2u) {
        uint b = k >> 5, j = k & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uchar bv = blk[2u + (j & 15u)];
        int q = (j < 16u) ? int(bv & 0xFu) : int(bv >> 4);
        return read_f16(blk) * float(q - 8);
    }
    if (qtype == 8u) {
        uint b = k >> 5, j = k & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        return read_f16(blk) * float(as_type<char>(blk[2u + j]));
    }
    if (qtype == 20u) {
        uint b = k >> 5, j = k & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uchar bv = blk[2u + (j & 15u)];
        uint idx = (j < 16u) ? (bv & 0xFu) : (bv >> 4);
        return read_f16(blk) * float(kValuesIQ4NL[idx]);
    }
    if (qtype == 23u) {
        uint b = k >> 8, r = k & 255u, ib = r >> 5, j = r & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = read_f16(blk);
        ushort sh = read_u16(blk + 2u);
        int ls = int((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4);
        float dl = d * float(ls - 32);
        uchar bv = blk[8u + ib * 16u + (j & 15u)];
        uint idx = (j < 16u) ? (bv & 0xFu) : (bv >> 4);
        return dl * float(kValuesIQ4NL[idx]);
    }
    if (qtype == 12u) {
        uint b = k >> 8, r = k & 255u, chunk = r >> 6, sub = r & 63u, is = chunk * 2u + (sub >> 5);
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        uint sc, m;
        get_scale_min_k4(int(is), blk + 4u, sc, m);
        uchar bv = blk[16u + chunk * 32u + (sub & 31u)];
        uint q = (sub < 32u) ? (bv & 0xFu) : (bv >> 4);
        return (read_f16(blk) * float(sc)) * float(q) - (read_f16(blk + 2u) * float(m));
    }
    if (qtype == 13u) {
        uint b = k >> 8, r = k & 255u, chunk = r >> 6, sub = r & 63u, is = chunk * 2u + (sub >> 5), l = sub & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        uint sc, m;
        get_scale_min_k4(int(is), blk + 4u, sc, m);
        uchar bv = blk[48u + chunk * 32u + l];
        uchar qb = blk[16u + l];
        uint q4 = (sub < 32u) ? (bv & 0xFu) : (bv >> 4);
        uint hb = (qb & (1u << is)) ? 16u : 0u;
        return (read_f16(blk) * float(sc)) * float(q4 + hb) - (read_f16(blk + 2u) * float(m));
    }
    if (qtype == 14u) {
        uint b = k >> 8, r = k & 255u, n_half = r >> 7, in_half = r & 127u, q_grp = in_half >> 5, l = in_half & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        float d = read_f16(blk + 208u);
        uchar qlv = blk[n_half * 64u + ((q_grp & 1u) ? 32u : 0u) + l];
        uchar qhv = blk[128u + n_half * 32u + l];
        int8_t scv = as_type<char>(blk[192u + n_half * 8u + (q_grp * 2u + (l >> 4))]);
        uint low4 = (q_grp >= 2u) ? (qlv >> 4) : (qlv & 0xFu);
        uint hi2  = (qhv >> (q_grp * 2u)) & 3u;
        return d * float(scv) * float(int(low4 | (hi2 << 4)) - 32);
    }
    if (qtype == 3u || qtype == 6u || qtype == 7u) { // Q4_1, Q5_0, Q5_1
        uint b = k >> 5, j = k & 31u;
        device const uchar* blk = row_ptr + ulong(b) * (qtype == 3u ? 20ul : qtype == 6u ? 22ul : 24ul);
        uint at = qtype == 6u ? 2u : 4u;                       // after the scale and, except for Q5_0, the minimum
        uint high = qtype == 3u ? 0u : ((read_u32(blk + at) >> j) & 1u) << 4;
        uchar bv = blk[at + (qtype == 3u ? 0u : 4u) + (j & 15u)];
        uint q = ((j < 16u) ? (bv & 0xFu) : (bv >> 4)) | high;
        return qtype == 6u ? read_f16(blk) * float(int(q) - 16) : read_f16(blk) * float(q) + read_f16(blk + 2u);
    }
    if (qtype == 10u || qtype == 11u) { // Q2_K, Q3_K
        uint b = k >> 8, r = k & 255u, n_half = r >> 7, pair = (r & 127u) >> 5, l = r & 31u, is = r >> 4;
        device const uchar* blk = row_ptr + ulong(b) * (qtype == 10u ? 84ul : 110ul);
        uint low2 = (blk[(qtype == 10u ? 16u : 32u) + n_half * 32u + l] >> (pair * 2u)) & 3u;
        if (qtype == 10u) return read_f16(blk + 80u) * float(blk[is] & 0xFu) * float(low2) - read_f16(blk + 82u) * float(blk[is] >> 4);
        uint sc = ((blk[96u + (is & 7u)] >> (is < 8u ? 0u : 4u)) & 0xFu) | (((blk[104u + (is & 3u)] >> (2u * (is >> 2))) & 3u) << 4);
        int q = int(low2) - ((blk[l] & (1u << (n_half * 4u + pair))) ? 0 : 4);
        return read_f16(blk + 108u) * float(int(sc) - 32) * float(q);
    }
    return 0.0f;
}

kernel void hydroxl_qmatvec_scalar(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= pc.m_rows) return;
    threadgroup float partials[256];
    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    float sum = 0.0f;
    for (uint k = tid; k < pc.k_cols; k += tg_size) sum += dequant_elem_at(pc.qtype, row_ptr, k) * x[k];
    partials[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out[row] = partials[0];
}

// =========================================================================
// Single-Token Simdgroup Matvec Kernels (B = 1)
// =========================================================================
inline device const uchar* compute_matvec_row_ptr(
    device const uchar* W,
    constant QMatvecPC& pc,
    device const uint*  top_experts,
    uint row)
{
    ulong off = pc.byte_offset;
    if (pc.expert_slot != 0xFFFFFFFFu) {
        off += ulong(top_experts[pc.expert_slot]) * pc.slice_bytes;
    }
    return W + off + ulong(row) * pc.row_bytes;
}

kernel void hydroxl_qmatvec_iq4xs_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = float(as_type<half>(read_u16(blk)));
        ushort sh = read_u16(blk + 2u);
        uchar  sl = blk[4u + (sub >> 1)];
        int ls = int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4);
        float dl = d * float(ls - 32);
        uint q4 = read_u32(blk + 8u + sub * 16u + r * 4u);
        device const float* xb = x + b * 256u + sub * 32u + r * 4u;
        float4 xlo = *(device const float4*)(xb);
        float4 xhi = *(device const float4*)(xb + 16u);
        float dot = float(kValuesIQ4NL[q4 & 0xFu])         * xlo.x
                  + float(kValuesIQ4NL[(q4 >> 8)  & 0xFu]) * xlo.y
                  + float(kValuesIQ4NL[(q4 >> 16) & 0xFu]) * xlo.z
                  + float(kValuesIQ4NL[(q4 >> 24) & 0xFu]) * xlo.w
                  + float(kValuesIQ4NL[(q4 >> 4)  & 0xFu]) * xhi.x
                  + float(kValuesIQ4NL[(q4 >> 12) & 0xFu]) * xhi.y
                  + float(kValuesIQ4NL[(q4 >> 20) & 0xFu]) * xhi.z
                  + float(kValuesIQ4NL[(q4 >> 28) & 0xFu]) * xhi.w;
        acc += dl * dot;
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_q4k_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 8;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        acc += dequant_block_dot_any(12u, row_ptr + ulong(b) * 144ul, x + b * 256u, lane);
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_q5k_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 8;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        acc += dequant_block_dot_any(13u, row_ptr + ulong(b) * 176ul, x + b * 256u, lane);
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

// Phase 38: 8 rows/threadgroup (256 threads) maximizes L1 reuse of x for huge LM heads
kernel void hydroxl_qmatvec_q6k_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 8u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 8;
    uint n_half = lane >> 4;
    uint l0     = lane & 15u;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        device const uchar* ql  = blk + n_half * 64u;
        device const uchar* qh  = blk + 128u + n_half * 32u;
        device const uchar* sc  = blk + 192u + n_half * 8u;
        float d = read_f16(blk + 208u);
        device const float* xb  = x + b * 256u + n_half * 128u;
        float bsum = 0.0f;
        for (uint step = 0; step < 2u; ++step) {
            uint l = l0 + step * 16u;
            uchar ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
            int q1 = int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
            bsum += float(as_type<char>(sc[step + 0u])) * float(q1) * xb[l]
                  + float(as_type<char>(sc[step + 2u])) * float(q2) * xb[l + 32u]
                  + float(as_type<char>(sc[step + 4u])) * float(q3) * xb[l + 64u]
                  + float(as_type<char>(sc[step + 6u])) * float(q4) * xb[l + 96u];
        }
        acc += d * bsum;
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_q8_0_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 5;
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        acc += read_f16(blk) * float(as_type<char>(blk[2u + lane])) * x[b * 32u + lane];
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_q4_0_iq4nl_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 5, j = lane & 15u, hi = lane >> 4;
    bool is_nl = (pc.qtype == 20u);
    float acc = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 18ul;
        uchar qbyte = blk[2u + j];
        uint nib = hi ? (qbyte >> 4) : (qbyte & 0xFu);
        float w = is_nl ? float(kValuesIQ4NL[nib]) : float(int(nib) - 8);
        acc += read_f16(blk) * w * x[b * 32u + lane];
    }
    float total = simd_sum(acc);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_dense_or_generic_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* row_ptr = compute_matvec_row_ptr(W, pc, top_experts, row);
    float total = simd_sum(dot_any_row(pc.qtype, row_ptr, x, pc.k_cols, lane));
    if (lane == 0) out[row] = total;
}

// =========================================================================
// Phase 38 OPTIMIZED Multi-Token Tiled Quantized Matmul (Prefill, TILE_T = 8)
// Grid: (ceil(m_rows / 4), ceil(B / 8), 1), threads = (128, 1, 1)
// Loads each weight superblock ONCE for up to 8 tokens!
// =========================================================================
kernel void hydroxl_qmatmul_iq4xs_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;
    uint t_base = tgid.y * 8u;
    uint t_cnt  = min(8u, pc.batch_n - t_base);

    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = float(as_type<half>(read_u16(blk)));
        ushort sh = read_u16(blk + 2u);
        uchar  sl = blk[4u + (sub >> 1)];
        int ls = int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4);
        float dl = d * float(ls - 32);

        uint q4 = read_u32(blk + 8u + sub * 16u + r * 4u);
        float4 wlo = float4(float(kValuesIQ4NL[q4 & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 8)  & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 16) & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 24) & 0xFu])) * dl;
        float4 whi = float4(float(kValuesIQ4NL[(q4 >> 4)  & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 12) & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 20) & 0xFu]),
                            float(kValuesIQ4NL[(q4 >> 28) & 0xFu])) * dl;

        uint xoff = b * 256u + sub * 32u + r * 4u;
        for (uint t = 0; t < t_cnt; ++t) {
            device const float* xp = x + ulong(t_base + t) * ulong(pc.k_cols) + xoff;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            acc[t] += dot(wlo, xlo) + dot(whi, xhi);
        }
    }

    for (uint t = 0; t < t_cnt; ++t) {
        float tot = simd_sum(acc[t]);
        if (lane == 0) out[ulong(t_base + t) * ulong(pc.m_rows) + row] = tot;
    }
}

kernel void hydroxl_qmatmul_q5k_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;
    uint t_base = tgid.y * 8u;
    uint t_cnt  = min(8u, pc.batch_n - t_base);

    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;
    uint u1 = 1u << (chunk * 2u), u2 = u1 << 1u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d    = read_f16(blk);
        float dmin = read_f16(blk + 2u);
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
        get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
        float d1 = d * float(sc1), mm1 = dmin * float(m1);
        float d2 = d * float(sc2), mm2 = dmin * float(m2);
        uint q4 = read_u32(blk + 48u + chunk * 32u + r * 4u);
        uint h4 = read_u32(blk + 16u + r * 4u);
        float4 wlo = float4(float(((q4 >> 0)  & 0xFu) + (((h4 >> 0)  & u1) ? 16u : 0u)),
                            float(((q4 >> 8)  & 0xFu) + (((h4 >> 8)  & u1) ? 16u : 0u)),
                            float(((q4 >> 16) & 0xFu) + (((h4 >> 16) & u1) ? 16u : 0u)),
                            float(((q4 >> 24) & 0xFu) + (((h4 >> 24) & u1) ? 16u : 0u))) * d1 - mm1;
        float4 whi = float4(float(((q4 >> 4)  & 0xFu) + (((h4 >> 0)  & u2) ? 16u : 0u)),
                            float(((q4 >> 12) & 0xFu) + (((h4 >> 8)  & u2) ? 16u : 0u)),
                            float(((q4 >> 20) & 0xFu) + (((h4 >> 16) & u2) ? 16u : 0u)),
                            float(((q4 >> 28) & 0xFu) + (((h4 >> 24) & u2) ? 16u : 0u))) * d2 - mm2;

        uint xoff = b * 256u + chunk * 64u + r * 4u;
        for (uint t = 0; t < t_cnt; ++t) {
            device const float* xp = x + ulong(t_base + t) * ulong(pc.k_cols) + xoff;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            acc[t] += dot(wlo, xlo) + dot(whi, xhi);
        }
    }

    for (uint t = 0; t < t_cnt; ++t) {
        float tot = simd_sum(acc[t]);
        if (lane == 0) out[ulong(t_base + t) * ulong(pc.m_rows) + row] = tot;
    }
}

kernel void hydroxl_qmatmul_q4k_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;
    uint t_base = tgid.y * 8u;
    uint t_cnt  = min(8u, pc.batch_n - t_base);

    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint b = 0; b < nb; ++b) {
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d    = read_f16(blk);
        float dmin = read_f16(blk + 2u);
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
        get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
        float d1 = d * float(sc1), mm1 = dmin * float(m1);
        float d2 = d * float(sc2), mm2 = dmin * float(m2);
        uint q4 = read_u32(blk + 16u + chunk * 32u + r * 4u);
        float4 wlo = float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu), float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu)) * d1 - mm1;
        float4 whi = float4(float((q4 >> 4) & 0xFu), float((q4 >> 12) & 0xFu), float((q4 >> 20) & 0xFu), float((q4 >> 28) & 0xFu)) * d2 - mm2;
        uint xoff = b * 256u + chunk * 64u + r * 4u;
        for (uint t = 0; t < t_cnt; ++t) {
            device const float* xp = x + ulong(t_base + t) * ulong(pc.k_cols) + xoff;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            acc[t] += dot(wlo, xlo) + dot(whi, xhi);
        }
    }

    for (uint t = 0; t < t_cnt; ++t) {
        float tot = simd_sum(acc[t]);
        if (lane == 0) out[ulong(t_base + t) * ulong(pc.m_rows) + row] = tot;
    }
}

kernel void hydroxl_qmatmul_generic_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;
    uint t_base = tgid.y * 8u;
    uint t_cnt  = min(8u, pc.batch_n - t_base);

    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    for (uint t = 0; t < t_cnt; ++t) {
        device const float* xt = x + ulong(t_base + t) * ulong(pc.k_cols);
        float tot = simd_sum(dot_any_row(pc.qtype, row_ptr, xt, pc.k_cols, lane));
        if (lane == 0) out[ulong(t_base + t) * ulong(pc.m_rows) + row] = tot;
    }
}

// =========================================================================
// Single-Token Transformer Kernels & Parallel Decode MoE (B = 1)
// =========================================================================
kernel void hydroxl_embed_lookup_quant(
    device const uchar* W [[buffer(0)]],
    device float*       hidden [[buffer(1)]],
    constant EmbedPC&   pc [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= pc.n_embd) return;
    device const uchar* row_ptr = W + pc.byte_offset + ulong(pc.token_id) * pc.row_bytes;
    hidden[tid] = dequant_elem_at(pc.qtype, row_ptr, tid) * pc.embd_scale;
}

kernel void hydroxl_embed_lookup_quant_batch(
    device const uchar* W [[buffer(0)]],
    device const uint*  tokens [[buffer(1)]],
    device float*       hidden [[buffer(2)]],
    constant EmbedBatchPC& pc [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, tok_idx = gid.y;
    if (d >= pc.n_embd || tok_idx >= pc.n_tokens) return;
    uint tid = tokens[tok_idx];
    device const uchar* row_ptr = W + pc.byte_offset + ulong(tid) * pc.row_bytes;
    hidden[ulong(tok_idx) * ulong(pc.n_embd) + d] = dequant_elem_at(pc.qtype, row_ptr, d) * pc.embd_scale;
}

kernel void hydroxl_rmsnorm_simd(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RmsPC&     pc [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float sg_sums[8];
    float local_sq = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = x[i];
        local_sq += v * v;
    }
    float ssum = simd_sum(local_sq);
    if (lane == 0) sg_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float total_sq = simd_sum((lane < n_sg) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(total_sq / float(pc.n) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = sg_sums[0];
    for (uint i = tid; i < pc.n; i += tg_size) out[i] = x[i] * rms_inv * w[i];
}

kernel void hydroxl_rmsnorm_simd_batch(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RmsBatchPC& pc [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tgid >= pc.batch_n) return;
    threadgroup float sg_sums[8];
    device const float* xt = x + ulong(tgid) * ulong(pc.n);
    device float* ot = out + ulong(tgid) * ulong(pc.n);
    float local_sq = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = xt[i];
        local_sq += v * v;
    }
    float ssum = simd_sum(local_sq);
    if (lane == 0) sg_sums[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float total_sq = simd_sum((lane < n_sg) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(total_sq / float(pc.n) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms_inv = sg_sums[0];
    for (uint i = tid; i < pc.n; i += tg_size) ot[i] = xt[i] * rms_inv * w[i];
}

kernel void hydroxl_qk_norm_rope_kvwrite(
    device float*           q [[buffer(0)]],
    device float*           k [[buffer(1)]],
    device const float*     v [[buffer(2)]],
    device const float*     q_norm [[buffer(3)]],
    device const float*     k_norm [[buffer(4)]],
    device const float*     q_bias [[buffer(5)]],
    device const float*     k_bias [[buffer(6)]],
    device const float*     v_bias [[buffer(7)]],
    device half*            k_cache [[buffer(8)]],
    device half*            v_cache [[buffer(9)]],
    constant QkNormRopeKVPC& pc [[buffer(10)]],
    device const float*     frequency [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const bool is_q = (h < pc.n_heads);
    const uint head_idx = is_q ? h : (h - pc.n_heads);
    const uint hd = pc.head_dim;
    const uint half_rot = pc.rope_dim >> 1;
    device float* vec = is_q ? (q + head_idx * hd) : (k + head_idx * hd);

    if (is_q && pc.has_q_bias) {
        for (uint d = tid; d < hd; d += tg_size) vec[d] += q_bias[head_idx * hd + d];
    } else if (!is_q && pc.has_k_bias) {
        for (uint d = tid; d < hd; d += tg_size) vec[d] += k_bias[head_idx * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const bool do_norm = is_q ? (pc.has_q_norm != 0u) : (pc.has_k_norm != 0u);
    if (do_norm) {
        threadgroup float sg_sq[8];
        float lsq = 0.0f;
        for (uint d = tid; d < hd; d += tg_size) {
            float val = vec[d];
            lsq += val * val;
        }
        float ss = simd_sum(lsq);
        if (lane == 0) sg_sq[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = (tg_size + 31u) >> 5;
        if (sg == 0) {
            float tot = simd_sum((lane < n_sg) ? sg_sq[lane] : 0.0f);
            if (lane == 0) sg_sq[0] = rsqrt(tot / float(hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sg_sq[0];
        device const float* nw = is_q ? q_norm : k_norm;
        for (uint d = tid; d < hd; d += tg_size) vec[d] = vec[d] * inv * nw[d];
        threadgroup_barrier(mem_flags::mem_device);
    }

    for (uint i = tid; i < half_rot; i += tg_size) {
        float angle = float(pc.pos) * frequency[i];
        float ca = cos(angle), sa = sin(angle);
        if (pc.neox != 0u) {
            float v0 = vec[i], v1 = vec[i + half_rot];
            vec[i]            = v0 * ca - v1 * sa;
            vec[i + half_rot] = v0 * sa + v1 * ca;
        } else {
            float v0 = vec[2u * i], v1 = vec[2u * i + 1u];
            vec[2u * i]      = v0 * ca - v1 * sa;
            vec[2u * i + 1u] = v0 * sa + v1 * ca;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (!is_q) {
        ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
        ulong kv_off = ulong(pc.layer_idx) * layer_stride
                     + (ulong(head_idx) * ulong(pc.max_seq_len) + ulong(pc.pos)) * ulong(hd);
        device const float* vh = v + head_idx * hd;
        for (uint d = tid; d < hd; d += tg_size) {
            k_cache[kv_off + d] = half(vec[d]);
            float vv = vh[d] + (pc.has_v_bias ? v_bias[head_idx * hd + d] : 0.0f);
            v_cache[kv_off + d] = half(vv);
        }
    }
}

kernel void hydroxl_qk_norm_rope_kvwrite_batch(
    device float*           q [[buffer(0)]],
    device float*           k [[buffer(1)]],
    device const float*     v [[buffer(2)]],
    device const float*     q_norm [[buffer(3)]],
    device const float*     k_norm [[buffer(4)]],
    device const float*     q_bias [[buffer(5)]],
    device const float*     k_bias [[buffer(6)]],
    device const float*     v_bias [[buffer(7)]],
    device half*            k_cache [[buffer(8)]],
    device half*            v_cache [[buffer(9)]],
    constant QkNormRopeKVPC& pc [[buffer(10)]],
    device const float*     frequency [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    uint h = tgid.x, tok_idx = tgid.y;
    uint pos = pc.pos + tok_idx;
    const bool is_q = (h < pc.n_heads);
    const uint head_idx = is_q ? h : (h - pc.n_heads);
    const uint hd = pc.head_dim;
    const uint q_dim = pc.n_heads * hd;
    const uint kv_dim = pc.n_kv_heads * hd;
    const uint half_rot = pc.rope_dim >> 1;

    device float* vec = is_q
        ? (q + ulong(tok_idx) * ulong(q_dim) + head_idx * hd)
        : (k + ulong(tok_idx) * ulong(kv_dim) + head_idx * hd);

    if (is_q && pc.has_q_bias) {
        for (uint d = tid; d < hd; d += tg_size) vec[d] += q_bias[head_idx * hd + d];
    } else if (!is_q && pc.has_k_bias) {
        for (uint d = tid; d < hd; d += tg_size) vec[d] += k_bias[head_idx * hd + d];
    }
    threadgroup_barrier(mem_flags::mem_device);

    const bool do_norm = is_q ? (pc.has_q_norm != 0u) : (pc.has_k_norm != 0u);
    if (do_norm) {
        threadgroup float sg_sq[8];
        float lsq = 0.0f;
        for (uint d = tid; d < hd; d += tg_size) {
            float val = vec[d];
            lsq += val * val;
        }
        float ss = simd_sum(lsq);
        if (lane == 0) sg_sq[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = (tg_size + 31u) >> 5;
        if (sg == 0) {
            float tot = simd_sum((lane < n_sg) ? sg_sq[lane] : 0.0f);
            if (lane == 0) sg_sq[0] = rsqrt(tot / float(hd) + pc.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = sg_sq[0];
        device const float* nw = is_q ? q_norm : k_norm;
        for (uint d = tid; d < hd; d += tg_size) vec[d] = vec[d] * inv * nw[d];
        threadgroup_barrier(mem_flags::mem_device);
    }

    for (uint i = tid; i < half_rot; i += tg_size) {
        float angle = float(pos) * frequency[i];
        float ca = cos(angle), sa = sin(angle);
        if (pc.neox != 0u) {
            float v0 = vec[i], v1 = vec[i + half_rot];
            vec[i]            = v0 * ca - v1 * sa;
            vec[i + half_rot] = v0 * sa + v1 * ca;
        } else {
            float v0 = vec[2u * i], v1 = vec[2u * i + 1u];
            vec[2u * i]      = v0 * ca - v1 * sa;
            vec[2u * i + 1u] = v0 * sa + v1 * ca;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (!is_q) {
        ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
        ulong kv_off = ulong(pc.layer_idx) * layer_stride
                     + (ulong(head_idx) * ulong(pc.max_seq_len) + ulong(pos)) * ulong(hd);
        device const float* vh = v + ulong(tok_idx) * ulong(kv_dim) + head_idx * hd;
        for (uint d = tid; d < hd; d += tg_size) {
            k_cache[kv_off + d] = half(vec[d]);
            float vv = vh[d] + (pc.has_v_bias ? v_bias[head_idx * hd + d] : 0.0f);
            v_cache[kv_off + d] = half(vv);
        }
    }
}

kernel void hydroxl_gqa_attention_f16kv(
    device const float* q [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out [[buffer(3)]],
    device float*       scores [[buffer(4)]],
    constant AttnF16PC& pc [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (h >= pc.n_heads) return;
    uint hd = pc.head_dim;
    uint kv_h = h / (pc.n_heads / pc.n_kv_heads);
    uint active_len = pc.seq_len - pc.start_t;

    threadgroup float q_sh[256];
    threadgroup float sg_red[8];
    device const float* qh = q + h * hd;
    for (uint d = tid; d < hd; d += tg_size) q_sh[d] = qh[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
    ulong kv_base = ulong(pc.layer_idx) * layer_stride + ulong(kv_h) * ulong(pc.max_seq_len) * ulong(hd);
    ulong s_base  = ulong(h) * ulong(pc.max_seq_len);

    float local_max = -INFINITY;
    for (uint i = tid; i < active_len; i += tg_size) {
        uint t = pc.start_t + i;
        device const half* kt = k_cache + kv_base + ulong(t) * ulong(hd);
        float dot = 0.0f;
        for (uint d = 0; d < hd; ++d) dot += q_sh[d] * float(kt[d]);
        float s = dot * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
        scores[s_base + i] = s;
        local_max = max(local_max, s);
    }
    float sm = simd_max(local_max);
    if (lane == 0) sg_red[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float gmax = simd_max((lane < n_sg) ? sg_red[lane] : -INFINITY);
        if (lane == 0) sg_red[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = sg_red[0];

    float local_sum = 0.0f;
    for (uint i = tid; i < active_len; i += tg_size) {
        float e = exp(scores[s_base + i] - max_val);
        scores[s_base + i] = e;
        local_sum += e;
    }
    float ss = simd_sum(local_sum);
    if (lane == 0) sg_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gsum = simd_sum((lane < n_sg) ? sg_red[lane] : 0.0f);
        if (lane == 0) sg_red[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = sg_red[0];

    device float* outh = out + h * hd;
    for (uint d = tid; d < hd; d += tg_size) {
        float acc = 0.0f;
        for (uint i = 0; i < active_len; ++i) {
            uint t = pc.start_t + i;
            acc += (scores[s_base + i] * inv_sum) * float(v_cache[kv_base + ulong(t) * ulong(hd) + d]);
        }
        outh[d] = acc;
    }
}

kernel void hydroxl_gqa_attention_f16kv_batch(
    device const float* q [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out [[buffer(3)]],
    device float*       scores [[buffer(4)]],
    constant AttnF16BatchPC& pc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tid = tid2.x;
    uint tg_size = tg_size2.x;
    uint h = tgid.x, tok_idx = tgid.y;
    if (h >= pc.n_heads || tok_idx >= pc.batch_n) return;
    uint hd = pc.head_dim;
    uint q_dim = pc.n_heads * hd;
    uint kv_h = h / (pc.n_heads / pc.n_kv_heads);
    uint seq_len = pc.start_pos + tok_idx + 1u;
    uint start_t = (pc.sliding_window > 0u && seq_len > pc.sliding_window) ? (seq_len - pc.sliding_window) : 0u;
    uint active_len = seq_len - start_t;

    threadgroup float q_sh[256];
    threadgroup float sg_red[8];
    device const float* qh = q + ulong(tok_idx) * ulong(q_dim) + h * hd;
    for (uint d = tid; d < hd; d += tg_size) q_sh[d] = qh[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
    ulong kv_base = ulong(pc.layer_idx) * layer_stride + ulong(kv_h) * ulong(pc.max_seq_len) * ulong(hd);
    ulong s_base  = (ulong(tok_idx) * ulong(pc.n_heads) + ulong(h)) * ulong(pc.max_seq_len);

    float local_max = -INFINITY;
    for (uint i = tid; i < active_len; i += tg_size) {
        uint t = start_t + i;
        device const half* kt = k_cache + kv_base + ulong(t) * ulong(hd);
        float dot = 0.0f;
        for (uint d = 0; d < hd; ++d) dot += q_sh[d] * float(kt[d]);
        float s = dot * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
        scores[s_base + i] = s;
        local_max = max(local_max, s);
    }
    float sm = simd_max(local_max);
    if (lane == 0) sg_red[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float gmax = simd_max((lane < n_sg) ? sg_red[lane] : -INFINITY);
        if (lane == 0) sg_red[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = sg_red[0];

    float local_sum = 0.0f;
    for (uint i = tid; i < active_len; i += tg_size) {
        float e = exp(scores[s_base + i] - max_val);
        scores[s_base + i] = e;
        local_sum += e;
    }
    float ss = simd_sum(local_sum);
    if (lane == 0) sg_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gsum = simd_sum((lane < n_sg) ? sg_red[lane] : 0.0f);
        if (lane == 0) sg_red[0] = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = sg_red[0];

    device float* outh = out + ulong(tok_idx) * ulong(q_dim) + h * hd;
    for (uint d = tid; d < hd; d += tg_size) {
        float acc = 0.0f;
        for (uint i = 0; i < active_len; ++i) {
            uint t = start_t + i;
            acc += (scores[s_base + i] * inv_sum) * float(v_cache[kv_base + ulong(t) * ulong(hd) + d]);
        }
        outh[d] = acc;
    }
}

kernel void hydroxl_moe_route_topk(
    device float*        router_logits [[buffer(0)]],
    device uint*         top_experts [[buffer(1)]],
    device float*        top_weights [[buffer(2)]],
    constant RouteTopKPC& pc [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float probs[512];
    threadgroup float partials[128];
    float lmax = -INFINITY;
    for (uint i = tid; i < pc.n_experts; i += tg_size) lmax = max(lmax, router_logits[i]);
    partials[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] = max(partials[tid], partials[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = partials[0];
    float lsum = 0.0f;
    for (uint i = tid; i < pc.n_experts; i += tg_size) {
        float e = exp(router_logits[i] - mx);
        probs[i] = e;
        lsum += e;
    }
    partials[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = (partials[0] > 0.0f) ? (1.0f / partials[0]) : 0.0f;
    for (uint i = tid; i < pc.n_experts; i += tg_size) probs[i] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint k_used = min(pc.k_used, pc.n_experts);
        float wsum = 0.0f;
        for (uint slot = 0; slot < k_used; ++slot) {
            uint best_id = 0;
            float best_p = -1.0f;
            for (uint e = 0; e < pc.n_experts; ++e) {
                if (probs[e] > best_p) { best_p = probs[e]; best_id = e; }
            }
            top_experts[slot] = best_id;
            top_weights[slot] = best_p;
            wsum += best_p;
            probs[best_id] = -2.0f;
        }
        float div = (pc.norm_weights != 0u) ? max(wsum, 6.103515625e-5f) : 1.0f;
        for (uint slot = 0; slot < k_used; ++slot) {
            top_weights[slot] = (top_weights[slot] / div) * pc.weight_scale;
        }
    }
}

kernel void hydroxl_moe_route_topk_batch(
    device float*        router_logits [[buffer(0)]],
    device uint*         top_experts [[buffer(1)]],
    device float*        top_weights [[buffer(2)]],
    constant RouteTopKPC& pc [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float probs[512];
    threadgroup float partials[128];
    device const float* rl = router_logits + ulong(tok) * ulong(pc.n_experts);
    uint k_used = min(pc.k_used, pc.n_experts);

    float lmax = -INFINITY;
    for (uint i = tid; i < pc.n_experts; i += tg_size) lmax = max(lmax, rl[i]);
    partials[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] = max(partials[tid], partials[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mx = partials[0];
    float lsum = 0.0f;
    for (uint i = tid; i < pc.n_experts; i += tg_size) {
        float e = exp(rl[i] - mx);
        probs[i] = e;
        lsum += e;
    }
    partials[tid] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) partials[tid] += partials[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = (partials[0] > 0.0f) ? (1.0f / partials[0]) : 0.0f;
    for (uint i = tid; i < pc.n_experts; i += tg_size) probs[i] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float wsum = 0.0f;
        uint base = tok * k_used;
        for (uint slot = 0; slot < k_used; ++slot) {
            uint best_id = 0;
            float best_p = -1.0f;
            for (uint e = 0; e < pc.n_experts; ++e) {
                if (probs[e] > best_p) { best_p = probs[e]; best_id = e; }
            }
            top_experts[base + slot] = best_id;
            top_weights[base + slot] = best_p;
            wsum += best_p;
            probs[best_id] = -2.0f;
        }
        float div = (pc.norm_weights != 0u) ? max(wsum, 6.103515625e-5f) : 1.0f;
        for (uint slot = 0; slot < k_used; ++slot) {
            top_weights[base + slot] = (top_weights[base + slot] / div) * pc.weight_scale;
        }
    }
}

kernel void hydroxl_moe_accum(
    device float*       ffn_out [[buffer(0)]],
    device const float* exp_out [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    constant MoeAccumPC& pc [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pc.n) return;
    float w = top_weights[pc.slot];
    if (pc.zero_init != 0u) ffn_out[gid] = w * exp_out[gid];
    else ffn_out[gid] += w * exp_out[gid];
}

// =========================================================================
// Phase 38 Parallel Multi-Expert Decode Kernels (3 dispatches replace 40!)
// =========================================================================
kernel void hydroxl_moe_decode_gate_up_swiglu(
    device const uchar*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           moe_act [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc [[buffer(4)]],
    device const uchar*     W_up [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.n_ff) return;

    uint eid = top_experts[slot];
    device const uchar* grow = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row) * pc.gate_row_bytes;
    device const uchar* urow = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row) * pc.up_row_bytes;

    float g_acc = 0.0f, u_acc = 0.0f;
    if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
        uint nb = pc.k_cols >> 8;
        uint sub = lane >> 2, r = lane & 3u;
        for (uint b = 0; b < nb; ++b) {
            device const uchar* gblk = grow + ulong(b) * 136ul;
            device const uchar* ublk = urow + ulong(b) * 136ul;
            float gd = float(as_type<half>(read_u16(gblk)));
            float ud = float(as_type<half>(read_u16(ublk)));
            ushort gsh = read_u16(gblk + 2u), ush = read_u16(ublk + 2u);
            uchar  gsl = gblk[4u + (sub >> 1)], usl = ublk[4u + (sub >> 1)];
            float gdl = gd * float((int((gsl >> (4u * (sub & 1u))) & 0xFu) | (int((gsh >> (2u * sub)) & 3u) << 4)) - 32);
            float udl = ud * float((int((usl >> (4u * (sub & 1u))) & 0xFu) | (int((ush >> (2u * sub)) & 3u) << 4)) - 32);

            uint gq4 = read_u32(gblk + 8u + sub * 16u + r * 4u);
            uint uq4 = read_u32(ublk + 8u + sub * 16u + r * 4u);

            device const float* xp = x + b * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);

            g_acc += gdl * (float(kValuesIQ4NL[gq4 & 0xFu])         * xlo.x
                          + float(kValuesIQ4NL[(gq4 >> 8)  & 0xFu]) * xlo.y
                          + float(kValuesIQ4NL[(gq4 >> 16) & 0xFu]) * xlo.z
                          + float(kValuesIQ4NL[(gq4 >> 24) & 0xFu]) * xlo.w
                          + float(kValuesIQ4NL[(gq4 >> 4)  & 0xFu]) * xhi.x
                          + float(kValuesIQ4NL[(gq4 >> 12) & 0xFu]) * xhi.y
                          + float(kValuesIQ4NL[(gq4 >> 20) & 0xFu]) * xhi.z
                          + float(kValuesIQ4NL[(gq4 >> 28) & 0xFu]) * xhi.w);

            u_acc += udl * (float(kValuesIQ4NL[uq4 & 0xFu])         * xlo.x
                          + float(kValuesIQ4NL[(uq4 >> 8)  & 0xFu]) * xlo.y
                          + float(kValuesIQ4NL[(uq4 >> 16) & 0xFu]) * xlo.z
                          + float(kValuesIQ4NL[(uq4 >> 24) & 0xFu]) * xlo.w
                          + float(kValuesIQ4NL[(uq4 >> 4)  & 0xFu]) * xhi.x
                          + float(kValuesIQ4NL[(uq4 >> 12) & 0xFu]) * xhi.y
                          + float(kValuesIQ4NL[(uq4 >> 20) & 0xFu]) * xhi.z
                          + float(kValuesIQ4NL[(uq4 >> 28) & 0xFu]) * xhi.w);
        }
    } else {
        g_acc = dot_any_row(pc.gate_qtype, grow, x, pc.k_cols, lane);
        u_acc = dot_any_row(pc.up_qtype,   urow, x, pc.k_cols, lane);
    }

    float g_tot = simd_sum(g_acc);
    float u_tot = simd_sum(u_acc);
    if (lane == 0) {
        moe_act[ulong(slot) * ulong(pc.n_ff) + row] = (g_tot / (1.0f + exp(-g_tot))) * u_tot;
    }
}

kernel void hydroxl_moe_decode_down(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device float*           moe_out [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.m_rows) return;
    uint eid = top_experts[slot];
    device const uchar* row_ptr = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row) * pc.row_bytes;
    device const float* xp = moe_act + ulong(slot) * ulong(pc.k_cols);
    float total = simd_sum(dot_any_row(pc.qtype, row_ptr, xp, pc.k_cols, lane));
    if (lane == 0) moe_out[ulong(slot) * ulong(pc.m_rows) + row] = total;
}

kernel void hydroxl_moe_decode_reduce_residual(
    device float*       hidden [[buffer(0)]],
    device const float* moe_out [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    constant MoeDecodeReducePC& pc [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pc.n_embd) return;
    float sum = 0.0f;
    for (uint s = 0; s < pc.k_used; ++s) {
        sum += top_weights[s] * moe_out[ulong(s) * ulong(pc.n_embd) + gid];
    }
    hidden[gid] += sum;
}

// =========================================================================
// Phase 38 Expert-Grouped Batched MoE Kernels (Zero Unused Experts Computed!)
// =========================================================================
kernel void hydroxl_moe_build_expert_groups(
    device const uint*  top_experts [[buffer(0)]],
    device uint*        expert_counts [[buffer(1)]],
    device uint*        expert_offsets [[buffer(2)]],
    device uint*        grouped_tok [[buffer(3)]],
    device uint*        tok_pair_offset [[buffer(4)]],
    constant MoeGroupBuildPC& pc [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0) return;
    for (uint e = 0; e < pc.n_experts; ++e) expert_counts[e] = 0u;
    uint n_pairs = pc.batch_n * pc.k_used;
    for (uint i = 0; i < n_pairs; ++i) {
        uint eid = top_experts[i];
        if (eid < pc.n_experts) expert_counts[eid] += 1u;
    }
    uint acc = 0u;
    for (uint e = 0; e < pc.n_experts; ++e) {
        expert_offsets[e] = acc;
        acc += expert_counts[e];
        expert_counts[e] = 0u;
    }
    for (uint tok = 0; tok < pc.batch_n; ++tok) {
        for (uint slot = 0; slot < pc.k_used; ++slot) {
            uint pidx = tok * pc.k_used + slot;
            uint eid = top_experts[pidx];
            if (eid < pc.n_experts) {
                uint pos = expert_offsets[eid] + expert_counts[eid];
                expert_counts[eid] += 1u;
                grouped_tok[pos] = tok;
                tok_pair_offset[pidx] = pos;
            } else {
                tok_pair_offset[pidx] = 0u;
            }
        }
    }
}

kernel void hydroxl_moe_grouped_gate_up_swiglu(
    device const uchar*     W [[buffer(0)]],
    device const float*     normed [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device const uint*      grouped_tok [[buffer(4)]],
    device float*           moe_act [[buffer(5)]],
    constant MoeGroupedFusedPC& pc [[buffer(6)]],
    device const uchar*     W_up [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint eid = tgid.y;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row = tgid.x * 4u + sg;
    if (row >= pc.n_ff) return;

    uint exp_off = expert_offsets[eid];
    device const uchar* grow = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row) * pc.gate_row_bytes;
    device const uchar* urow = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row) * pc.up_row_bytes;

    for (uint base_c = 0; base_c < cnt; base_c += 4u) {
        uint tc = min(4u, cnt - base_c);
        uint toks[4] = {0u, 0u, 0u, 0u};
        for (uint c = 0; c < tc; ++c) toks[c] = grouped_tok[exp_off + base_c + c];

        float ga[4] = {0.f, 0.f, 0.f, 0.f};
        float ua[4] = {0.f, 0.f, 0.f, 0.f};

        // Clean fast tiled execution:
        if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
            uint nb = pc.k_cols >> 8;
            uint sub = lane >> 2, r = lane & 3u;
            for (uint b = 0; b < nb; ++b) {
                device const uchar* gblk = grow + ulong(b) * 136ul;
                device const uchar* ublk = urow + ulong(b) * 136ul;
                float gd = float(as_type<half>(read_u16(gblk)));
                float ud = float(as_type<half>(read_u16(ublk)));
                ushort gsh = read_u16(gblk + 2u), ush = read_u16(ublk + 2u);
                uchar  gsl = gblk[4u + (sub >> 1)], usl = ublk[4u + (sub >> 1)];
                float gdl = gd * float((int((gsl >> (4u * (sub & 1u))) & 0xFu) | (int((gsh >> (2u * sub)) & 3u) << 4)) - 32);
                float udl = ud * float((int((usl >> (4u * (sub & 1u))) & 0xFu) | (int((ush >> (2u * sub)) & 3u) << 4)) - 32);
                uint gq4 = read_u32(gblk + 8u + sub * 16u + r * 4u);
                uint uq4 = read_u32(ublk + 8u + sub * 16u + r * 4u);

                float4 gwlo = float4(float(kValuesIQ4NL[gq4 & 0xFu]), float(kValuesIQ4NL[(gq4>>8)&0xFu]),
                                     float(kValuesIQ4NL[(gq4>>16)&0xFu]), float(kValuesIQ4NL[(gq4>>24)&0xFu])) * gdl;
                float4 gwhi = float4(float(kValuesIQ4NL[(gq4>>4)&0xFu]), float(kValuesIQ4NL[(gq4>>12)&0xFu]),
                                     float(kValuesIQ4NL[(gq4>>20)&0xFu]), float(kValuesIQ4NL[(gq4>>28)&0xFu])) * gdl;
                float4 uwlo = float4(float(kValuesIQ4NL[uq4 & 0xFu]), float(kValuesIQ4NL[(uq4>>8)&0xFu]),
                                     float(kValuesIQ4NL[(uq4>>16)&0xFu]), float(kValuesIQ4NL[(uq4>>24)&0xFu])) * udl;
                float4 uwhi = float4(float(kValuesIQ4NL[(uq4>>4)&0xFu]), float(kValuesIQ4NL[(uq4>>12)&0xFu]),
                                     float(kValuesIQ4NL[(uq4>>20)&0xFu]), float(kValuesIQ4NL[(uq4>>28)&0xFu])) * udl;

                uint xoff = b * 256u + sub * 32u + r * 4u;
                for (uint c = 0; c < tc; ++c) {
                    device const float* xp = normed + ulong(toks[c]) * ulong(pc.k_cols) + xoff;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    ga[c] += dot(gwlo, xlo) + dot(gwhi, xhi);
                    ua[c] += dot(uwlo, xlo) + dot(uwhi, xhi);
                }
            }
        } else {
            for (uint c = 0; c < tc; ++c) {
                device const float* xp = normed + ulong(toks[c]) * ulong(pc.k_cols);
                ga[c] = dot_any_row(pc.gate_qtype, grow, xp, pc.k_cols, lane);
                ua[c] = dot_any_row(pc.up_qtype,   urow, xp, pc.k_cols, lane);
            }
        }

        for (uint c = 0; c < tc; ++c) {
            float g = simd_sum(ga[c]);
            float u = simd_sum(ua[c]);
            if (lane == 0) {
                moe_act[ulong(exp_off + base_c + c) * ulong(pc.n_ff) + row] = (g / (1.0f + exp(-g))) * u;
            }
        }
    }
}

kernel void hydroxl_moe_grouped_down(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device float*           moe_out [[buffer(4)]],
    constant MoeGroupedDownPC& pc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint eid = tgid.y;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;

    uint exp_off = expert_offsets[eid];
    device const uchar* row_ptr = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row) * pc.row_bytes;

    for (uint base_c = 0; base_c < cnt; base_c += 4u) {
        uint tc = min(4u, cnt - base_c);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        if (pc.qtype == 23u) {
            uint nb = pc.k_cols >> 8;
            uint sub = lane >> 2, r = lane & 3u;
            for (uint b = 0; b < nb; ++b) {
                device const uchar* blk = row_ptr + ulong(b) * 136ul;
                float d = float(as_type<half>(read_u16(blk)));
                ushort sh = read_u16(blk + 2u);
                uchar  sl = blk[4u + (sub >> 1)];
                float dl = d * float((int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4)) - 32);
                uint q4 = read_u32(blk + 8u + sub * 16u + r * 4u);
                float4 wlo = float4(float(kValuesIQ4NL[q4 & 0xFu]), float(kValuesIQ4NL[(q4>>8)&0xFu]),
                                    float(kValuesIQ4NL[(q4>>16)&0xFu]), float(kValuesIQ4NL[(q4>>24)&0xFu])) * dl;
                float4 whi = float4(float(kValuesIQ4NL[(q4>>4)&0xFu]), float(kValuesIQ4NL[(q4>>12)&0xFu]),
                                    float(kValuesIQ4NL[(q4>>20)&0xFu]), float(kValuesIQ4NL[(q4>>28)&0xFu])) * dl;
                uint xoff = b * 256u + sub * 32u + r * 4u;
                for (uint c = 0; c < tc; ++c) {
                    device const float* xp = moe_act + ulong(exp_off + base_c + c) * ulong(pc.k_cols) + xoff;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    acc[c] += dot(wlo, xlo) + dot(whi, xhi);
                }
            }
        } else {
            for (uint c = 0; c < tc; ++c) {
                device const float* xp = moe_act + ulong(exp_off + base_c + c) * ulong(pc.k_cols);
                acc[c] = dot_any_row(pc.qtype, row_ptr, xp, pc.k_cols, lane);
            }
        }

        for (uint c = 0; c < tc; ++c) {
            float tot = simd_sum(acc[c]);
            if (lane == 0) moe_out[ulong(exp_off + base_c + c) * ulong(pc.m_rows) + row] = tot;
        }
    }
}

kernel void hydroxl_moe_batch_reduce_residual(
    device float*       hidden [[buffer(0)]],
    device const float* moe_out [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    device const uint*  tok_pair_offset [[buffer(3)]],
    constant MoeDecodeReducePC& pc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, tok = gid.y;
    if (d >= pc.n_embd) return;
    float sum = 0.0f;
    uint base = tok * pc.k_used;
    for (uint slot = 0; slot < pc.k_used; ++slot) {
        uint p = tok_pair_offset[base + slot];
        sum += top_weights[base + slot] * moe_out[ulong(p) * ulong(pc.n_embd) + d];
    }
    hidden[ulong(tok) * ulong(pc.n_embd) + d] += sum;
}

// =========================================================================
// Phase 38 Deterministic Greedy GPU Argmax Kernel (Avoids 608 KiB memcpy)
// Tie-breaks identically to HydroXLSampler::argmax (lowest index wins)
// =========================================================================
kernel void hydroxl_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint*        best_token [[buffer(1)]],
    constant ArgmaxPC&  pc [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tv[256];
    threadgroup uint  ti[256];

    float bv = -INFINITY;
    uint  bi = 0u;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    tv[tid] = bv;
    ti[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = tv[tid + s];
            uint  ri = ti[tid + s];
            if (rv > tv[tid] || (rv == tv[tid] && ri < ti[tid])) {
                tv[tid] = rv;
                ti[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) best_token[0] = ti[0];
}

// =========================================================================
// Phase 39 High-Performance Metal Kernels:
//   - Multi-row NR0=2/4 decode with threadgroup IQ4_NL LUT & aligned loads
//   - F32 NR0=4 router/dense matvec
//   - Barrier-free 32-lane SIMD MoE top-k router (single & batch)
//   - NR0=2 fused MoE gate/up/swiglu & specialized IQ4_XS/K-quant MoE down
//   - Parallel 128-thread expert group builder
//   - TILE_C=8 NR0=2 grouped MoE prefill kernels
//   - Coalesced half4 online-softmax GQA attention (zero global scores buffer)
//   - Fused residual_add + RMSNorm (single & batch)
//   - Dedicated Q8_0 TILE_T=8 prefill matmul
//   - Hardware simdgroup_matrix 64x32 MMA quantized matmul (7 formats)
// =========================================================================

inline float dot_iq4xs_lane_tg(device const uchar* blk, float4 xlo, float4 xhi,
                               uint sub, uint r, threadgroup const float* lut) {
    float d = float(as_type<half>(read_u16_a(blk)));
    ushort sh = read_u16_a(blk + 2u);
    uchar  sl = blk[4u + (sub >> 1)];
    int ls = int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4);
    float dl = d * float(ls - 32);
    uint q4 = read_u32_a(blk + 8u + sub * 16u + r * 4u);
    return dl * (lut[q4 & 0xFu]         * xlo.x
               + lut[(q4 >> 8)  & 0xFu] * xlo.y
               + lut[(q4 >> 16) & 0xFu] * xlo.z
               + lut[(q4 >> 24) & 0xFu] * xlo.w
               + lut[(q4 >> 4)  & 0xFu] * xhi.x
               + lut[(q4 >> 12) & 0xFu] * xhi.y
               + lut[(q4 >> 20) & 0xFu] * xhi.z
               + lut[(q4 >> 28) & 0xFu] * xhi.w);
}

inline float dot_q4k_lane(device const uchar* blk, float4 xlo, float4 xhi, uint chunk, uint r) {
    float d    = float(as_type<half>(read_u16_a(blk)));
    float dmin = float(as_type<half>(read_u16_a(blk + 2u)));
    uint sc1, m1, sc2, m2;
    get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
    get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
    uint q4 = read_u32_a(blk + 16u + chunk * 32u + r * 4u);
    float s_lo = float(q4 & 0xFu)*xlo.x + float((q4>>8)&0xFu)*xlo.y + float((q4>>16)&0xFu)*xlo.z + float((q4>>24)&0xFu)*xlo.w;
    float s_hi = float((q4>>4)&0xFu)*xhi.x + float((q4>>12)&0xFu)*xhi.y + float((q4>>20)&0xFu)*xhi.z + float((q4>>28)&0xFu)*xhi.w;
    return (d * float(sc1)) * s_lo - (dmin * float(m1)) * (xlo.x + xlo.y + xlo.z + xlo.w)
         + (d * float(sc2)) * s_hi - (dmin * float(m2)) * (xhi.x + xhi.y + xhi.z + xhi.w);
}

inline float dot_q5k_lane(device const uchar* blk, float4 xlo, float4 xhi, uint chunk, uint r) {
    float d    = float(as_type<half>(read_u16_a(blk)));
    float dmin = float(as_type<half>(read_u16_a(blk + 2u)));
    uint sc1, m1, sc2, m2;
    get_scale_min_k4(int(chunk * 2u),      blk + 4u, sc1, m1);
    get_scale_min_k4(int(chunk * 2u + 1u), blk + 4u, sc2, m2);
    uint sh1 = chunk * 2u;
    uint sh2 = sh1 + 1u;
    uint q4 = read_u32_a(blk + 48u + chunk * 32u + r * 4u);
    uint h4 = read_u32_a(blk + 16u + r * 4u);
    float s_lo = float(((q4>>0)&0xFu)  | (((h4>>(0u+sh1))&1u)<<4)) * xlo.x
               + float(((q4>>8)&0xFu)  | (((h4>>(8u+sh1))&1u)<<4)) * xlo.y
               + float(((q4>>16)&0xFu) | (((h4>>(16u+sh1))&1u)<<4)) * xlo.z
               + float(((q4>>24)&0xFu) | (((h4>>(24u+sh1))&1u)<<4)) * xlo.w;
    float s_hi = float(((q4>>4)&0xFu)  | (((h4>>(0u+sh2))&1u)<<4)) * xhi.x
               + float(((q4>>12)&0xFu) | (((h4>>(8u+sh2))&1u)<<4)) * xhi.y
               + float(((q4>>20)&0xFu) | (((h4>>(16u+sh2))&1u)<<4)) * xhi.z
               + float(((q4>>28)&0xFu) | (((h4>>(24u+sh2))&1u)<<4)) * xhi.w;
    return (d * float(sc1)) * s_lo - (dmin * float(m1)) * (xlo.x + xlo.y + xlo.z + xlo.w)
         + (d * float(sc2)) * s_hi - (dmin * float(m2)) * (xhi.x + xhi.y + xhi.z + xhi.w);
}

kernel void hydroxl_qmatvec_iq4xs_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + sub * 32u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 16u);
        ulong off = ulong(b) * 136ul;
        a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
        if (has1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_iq4xs_nr4_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = r0 + pc.row_bytes;
    device const uchar* r2 = r1 + pc.row_bytes;
    device const uchar* r3 = r2 + pc.row_bytes;

    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + sub * 32u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 16u);
        ulong off = ulong(b) * 136ul;
        a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
        a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
        a2 += dot_iq4xs_lane_tg(r2 + off, xlo, xhi, sub, r, shmem_lut);
        a3 += dot_iq4xs_lane_tg(r3 + off, xlo, xhi, sub, r, shmem_lut);
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0) {
        out[row0 + 0u] = t0;
        if (row0 + 1u < pc.m_rows) out[row0 + 1u] = t1;
        if (row0 + 2u < pc.m_rows) out[row0 + 2u] = t2;
        if (row0 + 3u < pc.m_rows) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_qmatvec_q8_0_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 5;
    uint blk_g = lane >> 3;  // 0..3 -> 4 blocks processed in parallel per iteration!
    uint sub   = (lane & 7u) * 4u;
    float a0 = 0.0f, a1 = 0.0f;
    uint b = blk_g;
    for (; b < nb; b += 4u) {
        device const float* xp = x + b * 32u + sub;
        float4 xv = *(device const float4*)(xp);
        ulong off = ulong(b) * 34ul;
        {
            device const uchar* b0 = r0 + off;
            float d0 = float(as_type<half>(read_u16_a(b0)));
            device const char* q0 = reinterpret_cast<device const char*>(b0 + 2u + sub);
            a0 += d0 * (float(q0[0])*xv.x + float(q0[1])*xv.y + float(q0[2])*xv.z + float(q0[3])*xv.w);
        }
        if (has1) {
            device const uchar* b1 = r1 + off;
            float d1 = float(as_type<half>(read_u16_a(b1)));
            device const char* q1 = reinterpret_cast<device const char*>(b1 + 2u + sub);
            a1 += d1 * (float(q1[0])*xv.x + float(q1[1])*xv.y + float(q1[2])*xv.z + float(q1[3])*xv.w);
        }
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_q4k_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        ulong off = ulong(b) * 144ul;
        a0 += dot_q4k_lane(r0 + off, xlo, xhi, chunk, r);
        if (has1) a1 += dot_q4k_lane(r1 + off, xlo, xhi, chunk, r);
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_q5k_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        ulong off = ulong(b) * 176ul;
        a0 += dot_q5k_lane(r0 + off, xlo, xhi, chunk, r);
        if (has1) a1 += dot_q5k_lane(r1 + off, xlo, xhi, chunk, r);
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_q6k_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 8u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint n_half = lane >> 4;
    uint l0 = lane & 15u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        ulong off = ulong(b) * 210ul;
        device const uchar* b0 = r0 + off;
        device const uchar* b1 = r1 + off;
        float d0 = float(as_type<half>(read_u16_a(b0 + 208u)));
        float d1 = has1 ? float(as_type<half>(read_u16_a(b1 + 208u))) : 0.0f;
        device const float* xb = x + b * 256u + n_half * 128u;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint step = 0; step < 2u; ++step) {
            uint l = l0 + step * 16u;
            float x0 = xb[l], x1 = xb[l + 32u], x2 = xb[l + 64u], x3 = xb[l + 96u];
            {
                device const uchar* ql = b0 + n_half * 64u;
                device const uchar* qh = b0 + 128u + n_half * 32u;
                device const uchar* sc = b0 + 192u + n_half * 8u;
                uchar ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
                s0 += float(as_type<char>(sc[step + 0u])) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32) * x0
                    + float(as_type<char>(sc[step + 2u])) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32) * x1
                    + float(as_type<char>(sc[step + 4u])) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32) * x2
                    + float(as_type<char>(sc[step + 6u])) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32) * x3;
            }
            if (has1) {
                device const uchar* ql = b1 + n_half * 64u;
                device const uchar* qh = b1 + 128u + n_half * 32u;
                device const uchar* sc = b1 + 192u + n_half * 8u;
                uchar ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
                s1 += float(as_type<char>(sc[step + 0u])) * float(int((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32) * x0
                    + float(as_type<char>(sc[step + 2u])) * float(int((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32) * x1
                    + float(as_type<char>(sc[step + 4u])) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32) * x2
                    + float(as_type<char>(sc[step + 6u])) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32) * x3;
            }
        }
        a0 += d0 * s0;
        if (has1) a1 += d1 * s1;
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_matvec_f32_nr4_simd(
    device const float* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    bool h1 = (row0 + 1u < pc.m_rows);
    bool h2 = (row0 + 2u < pc.m_rows);
    bool h3 = (row0 + 3u < pc.m_rows);
    uint k4 = pc.k_cols >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    device const float4* r0 = reinterpret_cast<device const float4*>(W + ulong(row0) * pc.k_cols);
    device const float4* r1 = r0 + k4;
    device const float4* r2 = r1 + k4;
    device const float4* r3 = r2 + k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        a0 += dot(r0[i], xv);
        if (h1) a1 += dot(r1[i], xv);
        if (h2) a2 += dot(r2[i], xv);
        if (h3) a3 += dot(r3[i], xv);
    }
    uint tail = k4 << 2;
    if (tail + lane < pc.k_cols) {
        float xv = x[tail + lane];
        a0 += W[ulong(row0) * pc.k_cols + tail + lane] * xv;
        if (h1) a1 += W[ulong(row0 + 1u) * pc.k_cols + tail + lane] * xv;
        if (h2) a2 += W[ulong(row0 + 2u) * pc.k_cols + tail + lane] * xv;
        if (h3) a3 += W[ulong(row0 + 3u) * pc.k_cols + tail + lane] * xv;
    }
    float t0 = simd_sum(a0);
    float t1 = h1 ? simd_sum(a1) : 0.0f;
    float t2 = h2 ? simd_sum(a2) : 0.0f;
    float t3 = h3 ? simd_sum(a3) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (h1) out[row0 + 1u] = t1;
        if (h2) out[row0 + 2u] = t2;
        if (h3) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_moe_route_topk_warp32(
    device const float*  router_logits [[buffer(0)]],
    device uint*         top_experts [[buffer(1)]],
    device float*        top_weights [[buffer(2)]],
    constant RouteTopKPC& pc [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ne = pc.n_experts;
    uint k_used = min(pc.k_used, ne);
    float vals[16];
    uint n_loc = (ne + 31u) >> 5;
    if (n_loc > 16u) n_loc = 16u;

    float lmax = -INFINITY;
    for (uint j = 0; j < n_loc; ++j) {
        uint idx = j * 32u + lane;
        float v = (idx < ne) ? router_logits[idx] : -INFINITY;
        vals[j] = v;
        lmax = max(lmax, v);
    }
    float mx = simd_max(lmax);

    float lsum = 0.0f;
    for (uint j = 0; j < n_loc; ++j) {
        uint idx = j * 32u + lane;
        if (idx < ne) {
            float e = exp(vals[j] - mx);
            vals[j] = e;
            lsum += e;
        } else {
            vals[j] = -2.0f;
        }
    }
    float inv = 1.0f / max(simd_sum(lsum), 1e-20f);
    for (uint j = 0; j < n_loc; ++j) {
        if (j * 32u + lane < ne) vals[j] *= inv;
    }

    float wsum = 0.0f;
    float chosen_w[16];
    uint  chosen_i[16];
    for (uint slot = 0; slot < k_used; ++slot) {
        float bv = -1.0f;
        uint  bi = 0xFFFFFFFFu;
        uint  bj = 0u;
        for (uint j = 0; j < n_loc; ++j) {
            uint idx = j * 32u + lane;
            if (idx < ne && vals[j] > bv) {
                bv = vals[j];
                bi = idx;
                bj = j;
            }
        }
        float gmax = simd_max(bv);
        uint cand = (bv == gmax) ? bi : 0xFFFFFFFFu;
        uint best_idx = simd_min(cand);
        if (bi == best_idx && bj < n_loc) {
            vals[bj] = -2.0f;
        }
        chosen_w[slot] = gmax;
        chosen_i[slot] = best_idx;
        wsum += gmax;
    }
    if (lane == 0) {
        float div = (pc.norm_weights != 0u) ? max(wsum, 6.103515625e-5f) : 1.0f;
        for (uint slot = 0; slot < k_used; ++slot) {
            top_experts[slot] = chosen_i[slot];
            top_weights[slot] = (chosen_w[slot] / div) * pc.weight_scale;
        }
    }
}

kernel void hydroxl_moe_route_topk_warp32_batch(
    device const float*  router_logits [[buffer(0)]],
    device uint*         top_experts [[buffer(1)]],
    device float*        top_weights [[buffer(2)]],
    constant RouteTopKPC& pc [[buffer(3)]],
    uint tok  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ne = pc.n_experts;
    uint k_used = min(pc.k_used, ne);
    device const float* rl = router_logits + ulong(tok) * ulong(ne);
    float vals[16];
    uint n_loc = (ne + 31u) >> 5;
    if (n_loc > 16u) n_loc = 16u;

    float lmax = -INFINITY;
    for (uint j = 0; j < n_loc; ++j) {
        uint idx = j * 32u + lane;
        float v = (idx < ne) ? rl[idx] : -INFINITY;
        vals[j] = v;
        lmax = max(lmax, v);
    }
    float mx = simd_max(lmax);

    float lsum = 0.0f;
    for (uint j = 0; j < n_loc; ++j) {
        uint idx = j * 32u + lane;
        if (idx < ne) {
            float e = exp(vals[j] - mx);
            vals[j] = e;
            lsum += e;
        } else {
            vals[j] = -2.0f;
        }
    }
    float inv = 1.0f / max(simd_sum(lsum), 1e-20f);
    for (uint j = 0; j < n_loc; ++j) {
        if (j * 32u + lane < ne) vals[j] *= inv;
    }

    float wsum = 0.0f;
    float chosen_w[16];
    uint  chosen_i[16];
    for (uint slot = 0; slot < k_used; ++slot) {
        float bv = -1.0f;
        uint  bi = 0xFFFFFFFFu;
        uint  bj = 0u;
        for (uint j = 0; j < n_loc; ++j) {
            uint idx = j * 32u + lane;
            if (idx < ne && vals[j] > bv) {
                bv = vals[j];
                bi = idx;
                bj = j;
            }
        }
        float gmax = simd_max(bv);
        uint cand = (bv == gmax) ? bi : 0xFFFFFFFFu;
        uint best_idx = simd_min(cand);
        if (bi == best_idx && bj < n_loc) vals[bj] = -2.0f;
        chosen_w[slot] = gmax;
        chosen_i[slot] = best_idx;
        wsum += gmax;
    }
    if (lane == 0) {
        uint base = tok * k_used;
        float div = (pc.norm_weights != 0u) ? max(wsum, 6.103515625e-5f) : 1.0f;
        for (uint slot = 0; slot < k_used; ++slot) {
            top_experts[base + slot] = chosen_i[slot];
            top_weights[base + slot] = (chosen_w[slot] / div) * pc.weight_scale;
        }
    }
}

kernel void hydroxl_moe_decode_gate_up_swiglu_nr2(
    device const uchar*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           moe_act [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc [[buffer(4)]],
    device const uchar*     W_up [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.n_ff) return;
    bool has1 = (row0 + 1u < pc.n_ff);

    uint eid = top_experts[slot];
    device const uchar* g0 = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.gate_row_bytes;
    device const uchar* u0 = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.up_row_bytes;
    device const uchar* g1 = has1 ? (g0 + pc.gate_row_bytes) : g0;
    device const uchar* u1 = has1 ? (u0 + pc.up_row_bytes)   : u0;

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
        uint nb = pc.k_cols >> 8;
        uint sub = lane >> 2, r = lane & 3u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            ulong off = ulong(b) * 136ul;
            ga0 += dot_iq4xs_lane_tg(g0 + off, xlo, xhi, sub, r, shmem_lut);
            ua0 += dot_iq4xs_lane_tg(u0 + off, xlo, xhi, sub, r, shmem_lut);
            if (has1) {
                ga1 += dot_iq4xs_lane_tg(g1 + off, xlo, xhi, sub, r, shmem_lut);
                ua1 += dot_iq4xs_lane_tg(u1 + off, xlo, xhi, sub, r, shmem_lut);
            }
        }
    } else if (pc.gate_qtype == 12u && pc.up_qtype == 12u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 144ul;
            ga0 += dot_q4k_lane(g0 + off, xlo, xhi, chunk, r);
            ua0 += dot_q4k_lane(u0 + off, xlo, xhi, chunk, r);
            if (has1) {
                ga1 += dot_q4k_lane(g1 + off, xlo, xhi, chunk, r);
                ua1 += dot_q4k_lane(u1 + off, xlo, xhi, chunk, r);
            }
        }
    } else if (pc.gate_qtype == 13u && pc.up_qtype == 13u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 176ul;
            ga0 += dot_q5k_lane(g0 + off, xlo, xhi, chunk, r);
            ua0 += dot_q5k_lane(u0 + off, xlo, xhi, chunk, r);
            if (has1) {
                ga1 += dot_q5k_lane(g1 + off, xlo, xhi, chunk, r);
                ua1 += dot_q5k_lane(u1 + off, xlo, xhi, chunk, r);
            }
        }
    } else {
        ga0 = dot_any_row(pc.gate_qtype, g0, x, pc.k_cols, lane);
        ua0 = dot_any_row(pc.up_qtype,   u0, x, pc.k_cols, lane);
        if (has1) {
            ga1 = dot_any_row(pc.gate_qtype, g1, x, pc.k_cols, lane);
            ua1 = dot_any_row(pc.up_qtype,   u1, x, pc.k_cols, lane);
        }
    }
    float gt0 = simd_sum(ga0), ut0 = simd_sum(ua0);
    float gt1 = has1 ? simd_sum(ga1) : 0.0f;
    float ut1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.n_ff);
        moe_act[base + row0] = (gt0 / (1.0f + exp(-gt0))) * ut0;
        if (has1) moe_act[base + row0 + 1u] = (gt1 / (1.0f + exp(-gt1))) * ut1;
    }
}

kernel void hydroxl_moe_decode_down_nr2(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device float*           moe_out [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint eid = top_experts[slot];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
    device const float* x = moe_act + ulong(slot) * ulong(pc.k_cols);

    float a0 = 0.0f, a1 = 0.0f;
    if (pc.qtype == 23u) {
        uint nb = pc.k_cols >> 8;
        uint sub = lane >> 2, r = lane & 3u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            ulong off = ulong(b) * 136ul;
            a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
            if (has1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
        }
    } else if (pc.qtype == 12u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 144ul;
            a0 += dot_q4k_lane(r0 + off, xlo, xhi, chunk, r);
            if (has1) a1 += dot_q4k_lane(r1 + off, xlo, xhi, chunk, r);
        }
    } else if (pc.qtype == 13u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 176ul;
            a0 += dot_q5k_lane(r0 + off, xlo, xhi, chunk, r);
            if (has1) a1 += dot_q5k_lane(r1 + off, xlo, xhi, chunk, r);
        }
    } else if (pc.qtype == 8u) {
        uint nb = pc.k_cols >> 5;
        uint blk_g = lane >> 3, sub = (lane & 7u) * 4u;
        for (uint b = blk_g; b < nb; b += 4u) {
            float4 xv = *(device const float4*)(x + b * 32u + sub);
            ulong off = ulong(b) * 34ul;
            device const uchar* b0 = r0 + off;
            device const char* q0 = reinterpret_cast<device const char*>(b0 + 2u + sub);
            a0 += float(as_type<half>(read_u16_a(b0))) * (float(q0[0])*xv.x + float(q0[1])*xv.y + float(q0[2])*xv.z + float(q0[3])*xv.w);
            if (has1) {
                device const uchar* b1 = r1 + off;
                device const char* q1 = reinterpret_cast<device const char*>(b1 + 2u + sub);
                a1 += float(as_type<half>(read_u16_a(b1))) * (float(q1[0])*xv.x + float(q1[1])*xv.y + float(q1[2])*xv.z + float(q1[3])*xv.w);
            }
        }
    } else {
        a0 = dot_any_row(pc.qtype, r0, x, pc.k_cols, lane);
        if (has1) a1 = dot_any_row(pc.qtype, r1, x, pc.k_cols, lane);
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.m_rows);
        moe_out[base + row0] = t0;
        if (has1) moe_out[base + row0 + 1u] = t1;
    }
}

kernel void hydroxl_moe_build_expert_groups_par(
    device const uint*  top_experts [[buffer(0)]],
    device uint*        expert_counts [[buffer(1)]],
    device uint*        expert_offsets [[buffer(2)]],
    device uint*        grouped_tok [[buffer(3)]],
    device uint*        tok_pair_offset [[buffer(4)]],
    constant MoeGroupBuildPC& pc [[buffer(5)]],
    device uint*        active_experts [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts_sh[512];
    threadgroup atomic_uint cursors_sh[512];
    threadgroup uint offsets_sh[512];

    uint ne = min(pc.n_experts, 512u);
    for (uint e = tid; e < ne; e += tg_size) {
        atomic_store_explicit(&counts_sh[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursors_sh[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_pairs = pc.batch_n * pc.k_used;
    for (uint i = tid; i < n_pairs; i += tg_size) {
        uint eid = top_experts[i];
        if (eid < ne) atomic_fetch_add_explicit(&counts_sh[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        uint n_act = 0u;
        for (uint e = 0; e < ne; ++e) {
            uint c = atomic_load_explicit(&counts_sh[e], memory_order_relaxed);
            offsets_sh[e] = acc;
            expert_offsets[e] = acc;
            expert_counts[e] = c;
            if (c > 0u) active_experts[n_act++] = e;
            acc += c;
        }
        for (uint i = n_act; i < ne; ++i) active_experts[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pidx = tid; pidx < n_pairs; pidx += tg_size) {
        uint eid = top_experts[pidx];
        if (eid < ne) {
            uint rel = atomic_fetch_add_explicit(&cursors_sh[eid], 1u, memory_order_relaxed);
            uint pos = offsets_sh[eid] + rel;
            grouped_tok[pos] = pidx / pc.k_used;
            tok_pair_offset[pidx] = pos;
        } else {
            tok_pair_offset[pidx] = 0u;
        }
    }
}

inline void load_iq4xs_w_tg(device const uchar* blk, uint sub, uint r,
                            threadgroup const float* shmem_lut,
                            thread float4& wlo, thread float4& whi) {
    float d = float(as_type<half>(read_u16_a(blk)));
    ushort sh = read_u16_a(blk + 2u);
    uchar  sl = blk[4u + (sub >> 1)];
    float dl = d * float((int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4)) - 32);
    uint q4 = read_u32_a(blk + 8u + sub * 16u + r * 4u);
    wlo = float4(shmem_lut[q4 & 0xFu], shmem_lut[(q4>>8)&0xFu], shmem_lut[(q4>>16)&0xFu], shmem_lut[(q4>>24)&0xFu]) * dl;
    whi = float4(shmem_lut[(q4>>4)&0xFu], shmem_lut[(q4>>12)&0xFu], shmem_lut[(q4>>20)&0xFu], shmem_lut[(q4>>28)&0xFu]) * dl;
}

kernel void hydroxl_moe_grouped_gate_up_swiglu_tc8(
    device const uchar*     W [[buffer(0)]],
    device const float*     normed [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device const uint*      grouped_tok [[buffer(4)]],
    device float*           moe_act [[buffer(5)]],
    constant MoeGroupedFusedPC& pc [[buffer(6)]],
    device const uchar*     W_up [[buffer(7)]],
    device const uint*      active_experts [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    (void)active_experts;
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint eid = tgid.y;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row0 = (tgid.x * 4u + sg) * 2u;
    if (row0 >= pc.n_ff) return;
    bool has1 = (row0 + 1u < pc.n_ff);

    uint exp_off = expert_offsets[eid];
    device const uchar* g0 = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.gate_row_bytes;
    device const uchar* u0 = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.up_row_bytes;
    device const uchar* g1 = has1 ? (g0 + pc.gate_row_bytes) : g0;
    device const uchar* u1 = has1 ? (u0 + pc.up_row_bytes)   : u0;

    for (uint base_c = 0; base_c < cnt; base_c += 8u) {
        uint tc = min(8u, cnt - base_c);
        uint toks[8];
        for (uint c = 0; c < tc; ++c) toks[c] = grouped_tok[exp_off + base_c + c];

        float ga0[8] = {0,0,0,0,0,0,0,0}, ua0[8] = {0,0,0,0,0,0,0,0};
        float ga1[8] = {0,0,0,0,0,0,0,0}, ua1[8] = {0,0,0,0,0,0,0,0};

        if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
            uint nb = pc.k_cols >> 8;
            uint sub = lane >> 2, r = lane & 3u;
            for (uint b = 0; b < nb; ++b) {
                ulong off = ulong(b) * 136ul;
                float4 gw0l, gw0h, uw0l, uw0h, gw1l, gw1h, uw1l, uw1h;
                load_iq4xs_w_tg(g0 + off, sub, r, shmem_lut, gw0l, gw0h);
                load_iq4xs_w_tg(u0 + off, sub, r, shmem_lut, uw0l, uw0h);
                if (has1) {
                    load_iq4xs_w_tg(g1 + off, sub, r, shmem_lut, gw1l, gw1h);
                    load_iq4xs_w_tg(u1 + off, sub, r, shmem_lut, uw1l, uw1h);
                }
                uint xoff = b * 256u + sub * 32u + r * 4u;
                for (uint c = 0; c < tc; ++c) {
                    device const float* xp = normed + ulong(toks[c]) * ulong(pc.k_cols) + xoff;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    ga0[c] += dot(gw0l, xlo) + dot(gw0h, xhi);
                    ua0[c] += dot(uw0l, xlo) + dot(uw0h, xhi);
                    if (has1) {
                        ga1[c] += dot(gw1l, xlo) + dot(gw1h, xhi);
                        ua1[c] += dot(uw1l, xlo) + dot(uw1h, xhi);
                    }
                }
            }
        } else {
            for (uint c = 0; c < tc; ++c) {
                device const float* xp = normed + ulong(toks[c]) * ulong(pc.k_cols);
                ga0[c] = dot_any_row(pc.gate_qtype, g0, xp, pc.k_cols, lane);
                ua0[c] = dot_any_row(pc.up_qtype,   u0, xp, pc.k_cols, lane);
                if (has1) {
                    ga1[c] = dot_any_row(pc.gate_qtype, g1, xp, pc.k_cols, lane);
                    ua1[c] = dot_any_row(pc.up_qtype,   u1, xp, pc.k_cols, lane);
                }
            }
        }

        for (uint c = 0; c < tc; ++c) {
            float gs0 = simd_sum(ga0[c]), us0 = simd_sum(ua0[c]);
            float gs1 = has1 ? simd_sum(ga1[c]) : 0.0f;
            float us1 = has1 ? simd_sum(ua1[c]) : 0.0f;
            if (lane == 0) {
                ulong dst = ulong(exp_off + base_c + c) * ulong(pc.n_ff);
                moe_act[dst + row0] = (gs0 / (1.0f + exp(-gs0))) * us0;
                if (has1) moe_act[dst + row0 + 1u] = (gs1 / (1.0f + exp(-gs1))) * us1;
            }
        }
    }
}

kernel void hydroxl_moe_grouped_down_tc8(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device float*           moe_out [[buffer(4)]],
    constant MoeGroupedDownPC& pc [[buffer(5)]],
    device const uint*      active_experts [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    (void)active_experts;
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint eid = tgid.y;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row0 = (tgid.x * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);

    uint exp_off = expert_offsets[eid];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    for (uint base_c = 0; base_c < cnt; base_c += 8u) {
        uint tc = min(8u, cnt - base_c);
        float a0[8] = {0,0,0,0,0,0,0,0};
        float a1[8] = {0,0,0,0,0,0,0,0};

        if (pc.qtype == 23u) {
            uint nb = pc.k_cols >> 8;
            uint sub = lane >> 2, r = lane & 3u;
            for (uint b = 0; b < nb; ++b) {
                ulong off = ulong(b) * 136ul;
                float4 w0l, w0h, w1l, w1h;
                load_iq4xs_w_tg(r0 + off, sub, r, shmem_lut, w0l, w0h);
                if (has1) load_iq4xs_w_tg(r1 + off, sub, r, shmem_lut, w1l, w1h);
                uint xoff = b * 256u + sub * 32u + r * 4u;
                for (uint c = 0; c < tc; ++c) {
                    device const float* xp = moe_act + ulong(exp_off + base_c + c) * ulong(pc.k_cols) + xoff;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    a0[c] += dot(w0l, xlo) + dot(w0h, xhi);
                    if (has1) a1[c] += dot(w1l, xlo) + dot(w1h, xhi);
                }
            }
        } else {
            for (uint c = 0; c < tc; ++c) {
                device const float* xp = moe_act + ulong(exp_off + base_c + c) * ulong(pc.k_cols);
                a0[c] = dot_any_row(pc.qtype, r0, xp, pc.k_cols, lane);
                if (has1) a1[c] = dot_any_row(pc.qtype, r1, xp, pc.k_cols, lane);
            }
        }

        for (uint c = 0; c < tc; ++c) {
            float t0 = simd_sum(a0[c]);
            float t1 = has1 ? simd_sum(a1[c]) : 0.0f;
            if (lane == 0) {
                ulong dst = ulong(exp_off + base_c + c) * ulong(pc.m_rows);
                moe_out[dst + row0] = t0;
                if (has1) moe_out[dst + row0 + 1u] = t1;
            }
        }
    }
}

kernel void hydroxl_gqa_attention_f16kv_online(
    device const float* q [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant AttnF16PC& pc [[buffer(4)]],
    uint h [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= pc.n_heads) return;
    uint hd = pc.head_dim;
    uint kv_h = h / (pc.n_heads / pc.n_kv_heads);
    ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
    ulong kv_base = ulong(pc.layer_idx) * layer_stride + ulong(kv_h) * ulong(pc.max_seq_len) * ulong(hd);
    device const float* qh = q + ulong(h) * ulong(hd);

    // 4 simdgroups split timesteps; each lane holds 4 contiguous dims (8 B half4 coalesced!)
    // Supports head_dim <= 256 (up to 2 chunks of 128 dims per lane).
    uint d4_0 = lane * 4u;
    uint d4_1 = d4_0 + 128u;
    bool has0 = (d4_0 < hd);
    bool has1 = (d4_1 < hd);
    float4 q0 = has0 ? *(device const float4*)(qh + d4_0) : float4(0.0f);
    float4 q1 = has1 ? *(device const float4*)(qh + d4_1) : float4(0.0f);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint t = pc.start_t + sg; t < pc.seq_len; t += 4u) {
        ulong row_off = kv_base + ulong(t) * ulong(hd);
        float p_dot = 0.0f;
        if (has0) {
            half4 k0 = *(device const half4*)(k_cache + row_off + d4_0);
            p_dot += dot(q0, float4(k0));
        }
        if (has1) {
            half4 k1 = *(device const half4*)(k_cache + row_off + d4_1);
            p_dot += dot(q1, float4(k1));
        }
        float s = simd_sum(p_dot) * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;

        float nm = max(m, s);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - nm);
        float p = exp(s - nm);
        l = l * alpha + p;
        if (has0) {
            half4 v0 = *(device const half4*)(v_cache + row_off + d4_0);
            acc0 = acc0 * alpha + p * float4(v0);
        }
        if (has1) {
            half4 v1 = *(device const half4*)(v_cache + row_off + d4_1);
            acc1 = acc1 * alpha + p * float4(v1);
        }
        m = nm;
    }

    threadgroup float m_sh[4];
    threadgroup float l_sh[4];
    threadgroup float4 o0_sh[4][32];
    threadgroup float4 o1_sh[4][32];

    if (lane == 0) { m_sh[sg] = m; l_sh[sg] = l; }
    o0_sh[sg][lane] = acc0;
    if (has1) o1_sh[sg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = max(max(m_sh[0], m_sh[1]), max(m_sh[2], m_sh[3]));
        float w0 = (l_sh[0] > 0.0f) ? exp(m_sh[0] - gm) : 0.0f;
        float w1 = (l_sh[1] > 0.0f) ? exp(m_sh[1] - gm) : 0.0f;
        float w2 = (l_sh[2] > 0.0f) ? exp(m_sh[2] - gm) : 0.0f;
        float w3 = (l_sh[3] > 0.0f) ? exp(m_sh[3] - gm) : 0.0f;
        float gl = l_sh[0]*w0 + l_sh[1]*w1 + l_sh[2]*w2 + l_sh[3]*w3;
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device float* outh = out + ulong(h) * ulong(hd);
        if (has0) {
            float4 o = (o0_sh[0][lane]*w0 + o0_sh[1][lane]*w1 + o0_sh[2][lane]*w2 + o0_sh[3][lane]*w3) * inv;
            *(device float4*)(outh + d4_0) = o;
        }
        if (has1) {
            float4 o = (o1_sh[0][lane]*w0 + o1_sh[1][lane]*w1 + o1_sh[2][lane]*w2 + o1_sh[3][lane]*w3) * inv;
            *(device float4*)(outh + d4_1) = o;
        }
    }
}

kernel void hydroxl_gqa_attention_f16kv_online_batch(
    device const float* q [[buffer(0)]],
    device const half*  k_cache [[buffer(1)]],
    device const half*  v_cache [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant AttnF16BatchPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, tok_idx = tgid.y;
    if (h >= pc.n_heads || tok_idx >= pc.batch_n) return;
    uint hd = pc.head_dim;
    uint q_dim = pc.n_heads * hd;
    uint kv_h = h / (pc.n_heads / pc.n_kv_heads);
    uint seq_len = pc.start_pos + tok_idx + 1u;
    uint start_t = (pc.sliding_window > 0u && seq_len > pc.sliding_window) ? (seq_len - pc.sliding_window) : 0u;
    ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
    ulong kv_base = ulong(pc.layer_idx) * layer_stride + ulong(kv_h) * ulong(pc.max_seq_len) * ulong(hd);
    device const float* qh = q + ulong(tok_idx) * ulong(q_dim) + ulong(h) * ulong(hd);

    uint d4_0 = lane * 4u;
    uint d4_1 = d4_0 + 128u;
    bool has0 = (d4_0 < hd);
    bool has1 = (d4_1 < hd);
    float4 q0 = has0 ? *(device const float4*)(qh + d4_0) : float4(0.0f);
    float4 q1 = has1 ? *(device const float4*)(qh + d4_1) : float4(0.0f);

    float m = -INFINITY;
    float l = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint t = start_t + sg; t < seq_len; t += 4u) {
        ulong row_off = kv_base + ulong(t) * ulong(hd);
        float p_dot = 0.0f;
        if (has0) p_dot += dot(q0, float4(*(device const half4*)(k_cache + row_off + d4_0)));
        if (has1) p_dot += dot(q1, float4(*(device const half4*)(k_cache + row_off + d4_1)));
        float s = simd_sum(p_dot) * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
        float nm = max(m, s);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - nm);
        float p = exp(s - nm);
        l = l * alpha + p;
        if (has0) acc0 = acc0 * alpha + p * float4(*(device const half4*)(v_cache + row_off + d4_0));
        if (has1) acc1 = acc1 * alpha + p * float4(*(device const half4*)(v_cache + row_off + d4_1));
        m = nm;
    }

    threadgroup float m_sh[4];
    threadgroup float l_sh[4];
    threadgroup float4 o0_sh[4][32];
    threadgroup float4 o1_sh[4][32];

    if (lane == 0) { m_sh[sg] = m; l_sh[sg] = l; }
    o0_sh[sg][lane] = acc0;
    if (has1) o1_sh[sg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = max(max(m_sh[0], m_sh[1]), max(m_sh[2], m_sh[3]));
        float w0 = (l_sh[0] > 0.0f) ? exp(m_sh[0] - gm) : 0.0f;
        float w1 = (l_sh[1] > 0.0f) ? exp(m_sh[1] - gm) : 0.0f;
        float w2 = (l_sh[2] > 0.0f) ? exp(m_sh[2] - gm) : 0.0f;
        float w3 = (l_sh[3] > 0.0f) ? exp(m_sh[3] - gm) : 0.0f;
        float gl = l_sh[0]*w0 + l_sh[1]*w1 + l_sh[2]*w2 + l_sh[3]*w3;
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device float* outh = out + ulong(tok_idx) * ulong(q_dim) + ulong(h) * ulong(hd);
        if (has0) {
            *(device float4*)(outh + d4_0) = (o0_sh[0][lane]*w0 + o0_sh[1][lane]*w1 + o0_sh[2][lane]*w2 + o0_sh[3][lane]*w3) * inv;
        }
        if (has1) {
            *(device float4*)(outh + d4_1) = (o1_sh[0][lane]*w0 + o1_sh[1][lane]*w1 + o1_sh[2][lane]*w2 + o1_sh[3][lane]*w3) * inv;
        }
    }
}

kernel void hydroxl_residual_rmsnorm_simd(
    device float*       hidden [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant RmsPC&     pc [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[8];
    float ss = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = hidden[i] + proj[i];
        hidden[i] = v;
        ss += v * v;
    }
    float ssum = simd_sum(ss);
    if (lane == 0) partials[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float tot = simd_sum((lane < n_sg) ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(tot / float(pc.n) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    for (uint i = tid; i < pc.n; i += tg_size) {
        out[i] = hidden[i] * inv * weight[i];
    }
}

kernel void hydroxl_residual_rmsnorm_simd_batch(
    device float*       hidden [[buffer(0)]],
    device const float* proj [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float*       out [[buffer(3)]],
    constant RmsBatchPC& pc [[buffer(4)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (tok >= pc.batch_n) return;
    threadgroup float partials[8];
    ulong base = ulong(tok) * ulong(pc.n);
    float ss = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = hidden[base + i] + proj[base + i];
        hidden[base + i] = v;
        ss += v * v;
    }
    float ssum = simd_sum(ss);
    if (lane == 0) partials[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float tot = simd_sum((lane < n_sg) ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(tot / float(pc.n) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    for (uint i = tid; i < pc.n; i += tg_size) {
        out[base + i] = hidden[base + i] * inv * weight[i];
    }
}

kernel void hydroxl_qmatmul_q8_0_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.m_rows) return;
    uint t_base = tgid.y * 8u;
    uint t_cnt  = min(8u, pc.batch_n - t_base);
    device const uchar* row_ptr = W + pc.byte_offset + ulong(row) * pc.row_bytes;
    uint nb = pc.k_cols >> 5;
    uint blk_g = lane >> 3, sub = (lane & 7u) * 4u;

    float acc[8] = {0,0,0,0,0,0,0,0};
    for (uint b = blk_g; b < nb; b += 4u) {
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        device const char* q = reinterpret_cast<device const char*>(blk + 2u + sub);
        float4 w = float4(float(q[0]), float(q[1]), float(q[2]), float(q[3])) * d;
        uint xoff = b * 32u + sub;
        for (uint t = 0; t < t_cnt; ++t) {
            float4 xv = *(device const float4*)(x + ulong(t_base + t) * ulong(pc.k_cols) + xoff);
            acc[t] += dot(w, xv);
        }
    }
    for (uint t = 0; t < t_cnt; ++t) {
        float tot = simd_sum(acc[t]);
        if (lane == 0) out[ulong(t_base + t) * ulong(pc.m_rows) + row] = tot;
    }
}

// Helper: vectorized dequantization of 16 contiguous elements starting at k (k % 16 == 0, k + 16 <= k_cols).
// Respects exact GGUF alignments: 4-byte reads only on 4-byte-aligned blocks (IQ4_XS=136B, Q4_K=144B, Q5_K=176B);
// 2-byte / byte reads on 2-byte-aligned blocks (Q8_0=34B, Q6_K=210B).
inline void dequant16_to_half(uint qtype, device const uchar* row_ptr, uint k,
                              threadgroup const float* iq4_lut, threadgroup half* dst16) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst16);
    if (qtype == 23u) { // IQ4_XS (256 elems, 136 B, 4B aligned)
        uint b = k >> 8;
        uint rem = k & 255u;
        uint sub = rem >> 5;
        uint hi_sh = (rem & 16u) >> 2; // 0 or 4
        device const uchar* blk = row_ptr + ulong(b) * 136ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        ushort sh = read_u16_a(blk + 2u);
        uchar  sl = blk[4u + (sub >> 1)];
        float dl = d * float((int((sl >> (4u * (sub & 1u))) & 0xFu) | (int((sh >> (2u * sub)) & 3u) << 4)) - 32);
        device const uchar* qs = blk + 8u + sub * 16u;
        for (uint g = 0; g < 4u; ++g) {
            uint q4 = read_u32_a(qs + g * 4u) >> hi_sh;
            d4[g] = half4(float4(iq4_lut[q4 & 0xFu], iq4_lut[(q4 >> 8) & 0xFu],
                                 iq4_lut[(q4 >> 16) & 0xFu], iq4_lut[(q4 >> 24) & 0xFu]) * dl);
        }
        return;
    }
    if (qtype == 8u) { // Q8_0 (32 elems, 34 B, 2B aligned - no read_u32_a!)
        uint b = k >> 5;
        uint rem = k & 31u;
        device const uchar* blk = row_ptr + ulong(b) * 34ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        device const char* qs = reinterpret_cast<device const char*>(blk + 2u + rem);
        for (uint g = 0; g < 4u; ++g) {
            uint j = g * 4u;
            d4[g] = half4(float4(float(qs[j]), float(qs[j + 1u]), float(qs[j + 2u]), float(qs[j + 3u])) * d);
        }
        return;
    }
    if (qtype == 12u) { // Q4_K (256 elems, 144 B, 4B aligned)
        uint b = k >> 8;
        uint rem = k & 255u;
        uint chunk = rem >> 6;
        uint sub = (rem & 63u) >> 5;
        uint base16 = rem & 16u;
        device const uchar* blk = row_ptr + ulong(b) * 144ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        float dm = float(as_type<half>(read_u16_a(blk + 2u)));
        uint sc, m;
        get_scale_min_k4(int(chunk * 2u + sub), blk + 4u, sc, m);
        float dl = d * float(sc), ml = dm * float(m);
        device const uchar* qs = blk + 16u + chunk * 32u + base16;
        uint hi_sh = sub << 2;
        for (uint g = 0; g < 4u; ++g) {
            uint q4 = read_u32_a(qs + g * 4u) >> hi_sh;
            d4[g] = half4(float4(float(q4 & 0xFu), float((q4 >> 8) & 0xFu),
                                 float((q4 >> 16) & 0xFu), float((q4 >> 24) & 0xFu)) * dl - ml);
        }
        return;
    }
    if (qtype == 13u) { // Q5_K (256 elems, 176 B, 4B aligned)
        uint b = k >> 8;
        uint rem = k & 255u;
        uint chunk = rem >> 6;
        uint sub = (rem & 63u) >> 5;
        uint base16 = rem & 16u;
        device const uchar* blk = row_ptr + ulong(b) * 176ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        float dm = float(as_type<half>(read_u16_a(blk + 2u)));
        uint sc, m;
        get_scale_min_k4(int(chunk * 2u + sub), blk + 4u, sc, m);
        float dl = d * float(sc), ml = dm * float(m);
        uint bit_sh = chunk * 2u + sub;
        uint hi_sh = sub << 2;
        device const uchar* qh = blk + 16u + base16;
        device const uchar* ql = blk + 48u + chunk * 32u + base16;
        for (uint g = 0; g < 4u; ++g) {
            uint q4 = read_u32_a(ql + g * 4u) >> hi_sh;
            uint h4 = read_u32_a(qh + g * 4u);
            float v0 = float((q4 & 0xFu)         | (((h4 >> (0u + bit_sh))  & 1u) << 4));
            float v1 = float(((q4 >> 8) & 0xFu)  | (((h4 >> (8u + bit_sh))  & 1u) << 4));
            float v2 = float(((q4 >> 16) & 0xFu) | (((h4 >> (16u + bit_sh)) & 1u) << 4));
            float v3 = float(((q4 >> 24) & 0xFu) | (((h4 >> (24u + bit_sh)) & 1u) << 4));
            d4[g] = half4(float4(v0, v1, v2, v3) * dl - ml);
        }
        return;
    }
    if (qtype == 14u) { // Q6_K (256 elems, 210 B, 2B aligned - no read_u32_a!)
        uint b = k >> 8;
        uint rem = k & 255u;
        uint n_half = rem >> 7;
        uint r128 = rem & 127u;
        uint qgrp = r128 >> 5;
        uint base16 = r128 & 16u;
        device const uchar* blk = row_ptr + ulong(b) * 210ul;
        device const uchar* ql = blk + n_half * 64u + ((qgrp & 1u) ? 32u : 0u) + base16;
        device const uchar* qh = blk + 128u + n_half * 32u + base16;
        device const uchar* sc = blk + 192u + n_half * 8u + qgrp * 2u + (base16 >> 4);
        float d = float(as_type<half>(read_u16_a(blk + 208u)));
        float dl = d * float(as_type<char>(sc[0]));
        uint shift = qgrp * 2u;
        uint hi_sh = (qgrp >= 2u) ? 4u : 0u;
        for (uint g = 0; g < 4u; ++g) {
            uint j = g * 4u;
            float4 v;
            v.x = float(int(((ql[j + 0u] >> hi_sh) & 0xFu) | (((qh[j + 0u] >> shift) & 3u) << 4)) - 32);
            v.y = float(int(((ql[j + 1u] >> hi_sh) & 0xFu) | (((qh[j + 1u] >> shift) & 3u) << 4)) - 32);
            v.z = float(int(((ql[j + 2u] >> hi_sh) & 0xFu) | (((qh[j + 2u] >> shift) & 3u) << 4)) - 32);
            v.w = float(int(((ql[j + 3u] >> hi_sh) & 0xFu) | (((qh[j + 3u] >> shift) & 3u) << 4)) - 32);
            d4[g] = half4(v * dl);
        }
        return;
    }
    if (qtype == 1u) { // F16
        device const half* hp = reinterpret_cast<device const half*>(row_ptr) + k;
        d4[0] = *(device const half4*)(hp + 0u);
        d4[1] = *(device const half4*)(hp + 4u);
        d4[2] = *(device const half4*)(hp + 8u);
        d4[3] = *(device const half4*)(hp + 12u);
        return;
    }
    // F32
    device const float* fp = reinterpret_cast<device const float*>(row_ptr) + k;
    d4[0] = half4(*(device const float4*)(fp + 0u));
    d4[1] = half4(*(device const float4*)(fp + 4u));
    d4[2] = half4(*(device const float4*)(fp + 8u));
    d4[3] = half4(*(device const float4*)(fp + 12u));
}

// Hardware simdgroup_matrix 64x32 MMA quantized matmul (single-buffered, 64B-aligned B_sh)
// Grid: (ceil(m_rows / 64), ceil(batch_n / 32), 1), threads = (128, 1, 1)
kernel void hydroxl_qmatmul_mma_64x32(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatmulPC& pc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    uint tid = tid2.x;
    threadgroup float iq4_lut[16];
    threadgroup half  A_sh[64 * 32]; // 4 KiB [64 rows, 32 k]
    threadgroup half  B_sh[32 * 32]; // 2 KiB [32 k, 32 tokens] (64 B power-of-2 aligned)
    threadgroup float C_tmp[4][64];  // 1 KiB tail tile scratch

    if (tid < 16u) iq4_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_base = tgid.x * 64u;
    uint tok_base = tgid.y * 32u;

    simdgroup_float8x8 acc[2][4];
    for (uint mi = 0u; mi < 2u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint w_row_loc = tid >> 1;          // 0..63
    uint w_k_half  = (tid & 1u) * 16u;  // 0 or 16
    uint w_row = row_base + w_row_loc;
    bool w_valid = (w_row < pc.m_rows);
    device const uchar* w_ptr = w_valid ? (W + pc.byte_offset + ulong(w_row) * pc.row_bytes) : W;

    uint sg_row = sg * 16u;
    for (uint k0 = 0u; k0 < pc.k_cols; k0 += 32u) {
        threadgroup half* a_dst = A_sh + w_row_loc * 32u + w_k_half;
        if (w_valid && (k0 + w_k_half + 16u <= pc.k_cols)) {
            dequant16_to_half(pc.qtype, w_ptr, k0 + w_k_half, iq4_lut, a_dst);
        } else {
            for (uint j = 0; j < 16u; ++j) a_dst[j] = half(0.0f);
        }
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint t_loc = idx >> 5;
            uint k_loc = idx & 31u;
            uint t_g = tok_base + t_loc;
            uint k_g = k0 + k_loc;
            half hv = (t_g < pc.batch_n && k_g < pc.k_cols)
                          ? half(X[ulong(t_g) * ulong(pc.k_cols) + k_g])
                          : half(0.0f);
            B_sh[k_loc * 32u + t_loc] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 4u; ++kk) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, A_sh + (sg_row + 0u) * 32u + kk * 8u, 32ul);
            simdgroup_load(a1, A_sh + (sg_row + 8u) * 32u + kk * 8u, 32ul);
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_half8x8 b;
                simdgroup_load(b, B_sh + (kk * 8u) * 32u + ni * 8u, 32ul);
                simdgroup_multiply_accumulate(acc[0][ni], a0, b, acc[0][ni]);
                simdgroup_multiply_accumulate(acc[1][ni], a1, b, acc[1][ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sg_row_g = row_base + sg * 16u;
    bool full_tile = (row_base + 64u <= pc.m_rows) && (tok_base + 32u <= pc.batch_n);
    if (full_tile) {
        for (uint mi = 0; mi < 2u; ++mi) {
            for (uint ni = 0; ni < 4u; ++ni) {
                device float* dst = out + ulong(tok_base + ni * 8u) * ulong(pc.m_rows) + (sg_row_g + mi * 8u);
                simdgroup_store(acc[mi][ni], dst, ulong(pc.m_rows), ulong2(0, 0), true);
            }
        }
    } else {
        uint lane = tid & 31u;
        for (uint mi = 0u; mi < 2u; ++mi) {
            for (uint ni = 0u; ni < 4u; ++ni) {
                if (tok_base + ni * 8u >= pc.batch_n) continue;
                simdgroup_store(acc[mi][ni], C_tmp[sg], 8ul, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < 64u; i += 32u) {
                    uint lr = i >> 3;
                    uint lt = i & 7u;
                    uint gr = sg_row_g + mi * 8u + lr;
                    uint gt = tok_base + ni * 8u + lt;
                    if (gr < pc.m_rows && gt < pc.batch_n) {
                        out[ulong(gt) * ulong(pc.m_rows) + gr] = C_tmp[sg][i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// =========================================================================
// Phase 39 Finalization Kernels:
//   - NR0=4 decode matvecs (Q8_0, Q4_K, Q5_K)
//   - NR0=4 fused MoE decode gate+up+SwiGLU and down
//   - Active-expert double-buffered simdgroup_matrix grouped MoE prefill
//   - Cross-layer fused MoE reduce + residual + next RMSNorm (single & batch)
// =========================================================================

kernel void hydroxl_qmatvec_q8_0_nr4_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = r0 + pc.row_bytes;
    device const uchar* r2 = r1 + pc.row_bytes;
    device const uchar* r3 = r2 + pc.row_bytes;

    uint nb = pc.k_cols >> 5;
    uint blk_g = lane >> 3;
    uint sub   = (lane & 7u) * 4u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = blk_g; b < nb; b += 4u) {
        float4 xv = *(device const float4*)(x + b * 32u + sub);
        ulong off = ulong(b) * 34ul;
        device const uchar* b0 = r0 + off;
        device const char* q0 = reinterpret_cast<device const char*>(b0 + 2u + sub);
        a0 += float(as_type<half>(read_u16_a(b0))) * (float(q0[0])*xv.x + float(q0[1])*xv.y + float(q0[2])*xv.z + float(q0[3])*xv.w);
        if (row0 + 1u < pc.m_rows) {
            device const uchar* b1 = r1 + off;
            device const char* q1 = reinterpret_cast<device const char*>(b1 + 2u + sub);
            a1 += float(as_type<half>(read_u16_a(b1))) * (float(q1[0])*xv.x + float(q1[1])*xv.y + float(q1[2])*xv.z + float(q1[3])*xv.w);
        }
        if (row0 + 2u < pc.m_rows) {
            device const uchar* b2 = r2 + off;
            device const char* q2 = reinterpret_cast<device const char*>(b2 + 2u + sub);
            a2 += float(as_type<half>(read_u16_a(b2))) * (float(q2[0])*xv.x + float(q2[1])*xv.y + float(q2[2])*xv.z + float(q2[3])*xv.w);
        }
        if (row0 + 3u < pc.m_rows) {
            device const uchar* b3 = r3 + off;
            device const char* q3 = reinterpret_cast<device const char*>(b3 + 2u + sub);
            a3 += float(as_type<half>(read_u16_a(b3))) * (float(q3[0])*xv.x + float(q3[1])*xv.y + float(q3[2])*xv.z + float(q3[3])*xv.w);
        }
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0) {
        out[row0 + 0u] = t0;
        if (row0 + 1u < pc.m_rows) out[row0 + 1u] = t1;
        if (row0 + 2u < pc.m_rows) out[row0 + 2u] = t2;
        if (row0 + 3u < pc.m_rows) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_qmatvec_q4k_nr4_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = r0 + pc.row_bytes;
    device const uchar* r2 = r1 + pc.row_bytes;
    device const uchar* r3 = r2 + pc.row_bytes;

    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        ulong off = ulong(b) * 144ul;
        a0 += dot_q4k_lane(r0 + off, xlo, xhi, chunk, r);
        if (row0 + 1u < pc.m_rows) a1 += dot_q4k_lane(r1 + off, xlo, xhi, chunk, r);
        if (row0 + 2u < pc.m_rows) a2 += dot_q4k_lane(r2 + off, xlo, xhi, chunk, r);
        if (row0 + 3u < pc.m_rows) a3 += dot_q4k_lane(r3 + off, xlo, xhi, chunk, r);
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0) {
        out[row0 + 0u] = t0;
        if (row0 + 1u < pc.m_rows) out[row0 + 1u] = t1;
        if (row0 + 2u < pc.m_rows) out[row0 + 2u] = t2;
        if (row0 + 3u < pc.m_rows) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_qmatvec_q5k_nr4_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = r0 + pc.row_bytes;
    device const uchar* r2 = r1 + pc.row_bytes;
    device const uchar* r3 = r2 + pc.row_bytes;

    uint nb = pc.k_cols >> 8;
    uint chunk = lane >> 3, r = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0; b < nb; ++b) {
        device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 32u);
        ulong off = ulong(b) * 176ul;
        a0 += dot_q5k_lane(r0 + off, xlo, xhi, chunk, r);
        if (row0 + 1u < pc.m_rows) a1 += dot_q5k_lane(r1 + off, xlo, xhi, chunk, r);
        if (row0 + 2u < pc.m_rows) a2 += dot_q5k_lane(r2 + off, xlo, xhi, chunk, r);
        if (row0 + 3u < pc.m_rows) a3 += dot_q5k_lane(r3 + off, xlo, xhi, chunk, r);
    }
    float t0 = simd_sum(a0), t1 = simd_sum(a1), t2 = simd_sum(a2), t3 = simd_sum(a3);
    if (lane == 0) {
        out[row0 + 0u] = t0;
        if (row0 + 1u < pc.m_rows) out[row0 + 1u] = t1;
        if (row0 + 2u < pc.m_rows) out[row0 + 2u] = t2;
        if (row0 + 3u < pc.m_rows) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_moe_decode_gate_up_swiglu_nr4(
    device const uchar*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           moe_act [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc [[buffer(4)]],
    device const uchar*     W_up [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 4u;
    uint slot = tgid.y;
    if (row0 >= pc.n_ff) return;
    bool h1 = (row0 + 1u < pc.n_ff);
    bool h2 = (row0 + 2u < pc.n_ff);
    bool h3 = (row0 + 3u < pc.n_ff);

    uint eid = top_experts[slot];
    device const uchar* g0 = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.gate_row_bytes;
    device const uchar* u0 = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.up_row_bytes;
    device const uchar* g1 = h1 ? (g0 + pc.gate_row_bytes) : g0;
    device const uchar* u1 = h1 ? (u0 + pc.up_row_bytes)   : u0;
    device const uchar* g2 = h2 ? (g1 + pc.gate_row_bytes) : g0;
    device const uchar* u2 = h2 ? (u1 + pc.up_row_bytes)   : u0;
    device const uchar* g3 = h3 ? (g2 + pc.gate_row_bytes) : g0;
    device const uchar* u3 = h3 ? (u2 + pc.up_row_bytes)   : u0;

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
    if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
        uint nb = pc.k_cols >> 8;
        uint sub = lane >> 2, r = lane & 3u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            ulong off = ulong(b) * 136ul;
            ga0 += dot_iq4xs_lane_tg(g0 + off, xlo, xhi, sub, r, shmem_lut);
            ua0 += dot_iq4xs_lane_tg(u0 + off, xlo, xhi, sub, r, shmem_lut);
            if (h1) { ga1 += dot_iq4xs_lane_tg(g1 + off, xlo, xhi, sub, r, shmem_lut); ua1 += dot_iq4xs_lane_tg(u1 + off, xlo, xhi, sub, r, shmem_lut); }
            if (h2) { ga2 += dot_iq4xs_lane_tg(g2 + off, xlo, xhi, sub, r, shmem_lut); ua2 += dot_iq4xs_lane_tg(u2 + off, xlo, xhi, sub, r, shmem_lut); }
            if (h3) { ga3 += dot_iq4xs_lane_tg(g3 + off, xlo, xhi, sub, r, shmem_lut); ua3 += dot_iq4xs_lane_tg(u3 + off, xlo, xhi, sub, r, shmem_lut); }
        }
    } else if (pc.gate_qtype == 12u && pc.up_qtype == 12u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 144ul;
            ga0 += dot_q4k_lane(g0 + off, xlo, xhi, chunk, r);
            ua0 += dot_q4k_lane(u0 + off, xlo, xhi, chunk, r);
            if (h1) { ga1 += dot_q4k_lane(g1 + off, xlo, xhi, chunk, r); ua1 += dot_q4k_lane(u1 + off, xlo, xhi, chunk, r); }
            if (h2) { ga2 += dot_q4k_lane(g2 + off, xlo, xhi, chunk, r); ua2 += dot_q4k_lane(u2 + off, xlo, xhi, chunk, r); }
            if (h3) { ga3 += dot_q4k_lane(g3 + off, xlo, xhi, chunk, r); ua3 += dot_q4k_lane(u3 + off, xlo, xhi, chunk, r); }
        }
    } else if (pc.gate_qtype == 13u && pc.up_qtype == 13u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 176ul;
            ga0 += dot_q5k_lane(g0 + off, xlo, xhi, chunk, r);
            ua0 += dot_q5k_lane(u0 + off, xlo, xhi, chunk, r);
            if (h1) { ga1 += dot_q5k_lane(g1 + off, xlo, xhi, chunk, r); ua1 += dot_q5k_lane(u1 + off, xlo, xhi, chunk, r); }
            if (h2) { ga2 += dot_q5k_lane(g2 + off, xlo, xhi, chunk, r); ua2 += dot_q5k_lane(u2 + off, xlo, xhi, chunk, r); }
            if (h3) { ga3 += dot_q5k_lane(g3 + off, xlo, xhi, chunk, r); ua3 += dot_q5k_lane(u3 + off, xlo, xhi, chunk, r); }
        }
    } else {
        ga0 = dot_any_row(pc.gate_qtype, g0, x, pc.k_cols, lane); ua0 = dot_any_row(pc.up_qtype, u0, x, pc.k_cols, lane);
        if (h1) { ga1 = dot_any_row(pc.gate_qtype, g1, x, pc.k_cols, lane); ua1 = dot_any_row(pc.up_qtype, u1, x, pc.k_cols, lane); }
        if (h2) { ga2 = dot_any_row(pc.gate_qtype, g2, x, pc.k_cols, lane); ua2 = dot_any_row(pc.up_qtype, u2, x, pc.k_cols, lane); }
        if (h3) { ga3 = dot_any_row(pc.gate_qtype, g3, x, pc.k_cols, lane); ua3 = dot_any_row(pc.up_qtype, u3, x, pc.k_cols, lane); }
    }
    float gt0 = simd_sum(ga0), ut0 = simd_sum(ua0);
    float gt1 = h1 ? simd_sum(ga1) : 0.0f, ut1 = h1 ? simd_sum(ua1) : 0.0f;
    float gt2 = h2 ? simd_sum(ga2) : 0.0f, ut2 = h2 ? simd_sum(ua2) : 0.0f;
    float gt3 = h3 ? simd_sum(ga3) : 0.0f, ut3 = h3 ? simd_sum(ua3) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.n_ff);
        moe_act[base + row0 + 0u] = (gt0 / (1.0f + exp(-gt0))) * ut0;
        if (h1) moe_act[base + row0 + 1u] = (gt1 / (1.0f + exp(-gt1))) * ut1;
        if (h2) moe_act[base + row0 + 2u] = (gt2 / (1.0f + exp(-gt2))) * ut2;
        if (h3) moe_act[base + row0 + 3u] = (gt3 / (1.0f + exp(-gt3))) * ut3;
    }
}

kernel void hydroxl_moe_decode_down_nr4(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device float*           moe_out [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint tid = tid2.x;
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 4u;
    uint slot = tgid.y;
    if (row0 >= pc.m_rows) return;
    bool h1 = (row0 + 1u < pc.m_rows);
    bool h2 = (row0 + 2u < pc.m_rows);
    bool h3 = (row0 + 3u < pc.m_rows);

    uint eid = top_experts[slot];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = h1 ? (r0 + pc.row_bytes) : r0;
    device const uchar* r2 = h2 ? (r1 + pc.row_bytes) : r0;
    device const uchar* r3 = h3 ? (r2 + pc.row_bytes) : r0;
    device const float* x = moe_act + ulong(slot) * ulong(pc.k_cols);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (pc.qtype == 23u) {
        uint nb = pc.k_cols >> 8;
        uint sub = lane >> 2, r = lane & 3u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            ulong off = ulong(b) * 136ul;
            a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
            if (h1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
            if (h2) a2 += dot_iq4xs_lane_tg(r2 + off, xlo, xhi, sub, r, shmem_lut);
            if (h3) a3 += dot_iq4xs_lane_tg(r3 + off, xlo, xhi, sub, r, shmem_lut);
        }
    } else if (pc.qtype == 12u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 144ul;
            a0 += dot_q4k_lane(r0 + off, xlo, xhi, chunk, r);
            if (h1) a1 += dot_q4k_lane(r1 + off, xlo, xhi, chunk, r);
            if (h2) a2 += dot_q4k_lane(r2 + off, xlo, xhi, chunk, r);
            if (h3) a3 += dot_q4k_lane(r3 + off, xlo, xhi, chunk, r);
        }
    } else if (pc.qtype == 13u) {
        uint nb = pc.k_cols >> 8;
        uint chunk = lane >> 3, r = lane & 7u;
        for (uint b = 0; b < nb; ++b) {
            device const float* xp = x + b * 256u + chunk * 64u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 32u);
            ulong off = ulong(b) * 176ul;
            a0 += dot_q5k_lane(r0 + off, xlo, xhi, chunk, r);
            if (h1) a1 += dot_q5k_lane(r1 + off, xlo, xhi, chunk, r);
            if (h2) a2 += dot_q5k_lane(r2 + off, xlo, xhi, chunk, r);
            if (h3) a3 += dot_q5k_lane(r3 + off, xlo, xhi, chunk, r);
        }
    } else if (pc.qtype == 8u) {
        uint nb = pc.k_cols >> 5;
        uint blk_g = lane >> 3, sub = (lane & 7u) * 4u;
        for (uint b = blk_g; b < nb; b += 4u) {
            float4 xv = *(device const float4*)(x + b * 32u + sub);
            ulong off = ulong(b) * 34ul;
            device const uchar* b0 = r0 + off;
            device const char* q0 = reinterpret_cast<device const char*>(b0 + 2u + sub);
            a0 += float(as_type<half>(read_u16_a(b0))) * (float(q0[0])*xv.x + float(q0[1])*xv.y + float(q0[2])*xv.z + float(q0[3])*xv.w);
            if (h1) { device const uchar* b1 = r1 + off; device const char* q1 = reinterpret_cast<device const char*>(b1 + 2u + sub);
                      a1 += float(as_type<half>(read_u16_a(b1))) * (float(q1[0])*xv.x + float(q1[1])*xv.y + float(q1[2])*xv.z + float(q1[3])*xv.w); }
            if (h2) { device const uchar* b2 = r2 + off; device const char* q2 = reinterpret_cast<device const char*>(b2 + 2u + sub);
                      a2 += float(as_type<half>(read_u16_a(b2))) * (float(q2[0])*xv.x + float(q2[1])*xv.y + float(q2[2])*xv.z + float(q2[3])*xv.w); }
            if (h3) { device const uchar* b3 = r3 + off; device const char* q3 = reinterpret_cast<device const char*>(b3 + 2u + sub);
                      a3 += float(as_type<half>(read_u16_a(b3))) * (float(q3[0])*xv.x + float(q3[1])*xv.y + float(q3[2])*xv.z + float(q3[3])*xv.w); }
        }
    } else {
        a0 = dot_any_row(pc.qtype, r0, x, pc.k_cols, lane);
        if (h1) a1 = dot_any_row(pc.qtype, r1, x, pc.k_cols, lane);
        if (h2) a2 = dot_any_row(pc.qtype, r2, x, pc.k_cols, lane);
        if (h3) a3 = dot_any_row(pc.qtype, r3, x, pc.k_cols, lane);
    }
    float t0 = simd_sum(a0), t1 = h1 ? simd_sum(a1) : 0.0f;
    float t2 = h2 ? simd_sum(a2) : 0.0f, t3 = h3 ? simd_sum(a3) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.m_rows);
        moe_out[base + row0 + 0u] = t0;
        if (h1) moe_out[base + row0 + 1u] = t1;
        if (h2) moe_out[base + row0 + 2u] = t2;
        if (h3) moe_out[base + row0 + 3u] = t3;
    }
}

// Active-expert compacted, double-buffered simdgroup_matrix MMA grouped MoE gate+up+SwiGLU.
// Grid: (ceil(n_ff / 32), n_experts, 1), threads = (128, 1, 1)
kernel void hydroxl_moe_grouped_gate_up_swiglu_mma(
    device const uchar*     W [[buffer(0)]],
    device const float*     normed [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device const uint*      grouped_tok [[buffer(4)]],
    device float*           moe_act [[buffer(5)]],
    constant MoeGroupedFusedPC& pc [[buffer(6)]],
    device const uchar*     W_up [[buffer(7)]],
    device const uint*      active_experts [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint eid = active_experts[tgid.y];
    if (eid == 0xFFFFFFFFu) return;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row_base = tgid.x * 32u;
    if (row_base >= pc.n_ff) return;

    uint tid = tid2.x;
    threadgroup float iq4_lut[16];
    if (tid < 16u) iq4_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint exp_off = expert_offsets[eid];

    // Fast path for single-token expert group (zero MMA overhead, 2 x NR0=4 per simdgroup)
    if (cnt == 1u) {
        device const float* x = normed + ulong(grouped_tok[exp_off]) * ulong(pc.k_cols);
        ulong dst = ulong(exp_off) * ulong(pc.n_ff);
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row0 = row_base + sg * 8u + pass * 4u;
            if (row0 >= pc.n_ff) continue;
            bool h1 = (row0 + 1u < pc.n_ff), h2 = (row0 + 2u < pc.n_ff), h3 = (row0 + 3u < pc.n_ff);
            device const uchar* g0 = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.gate_row_bytes;
            device const uchar* u0 = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.up_row_bytes;
            device const uchar* g1 = h1 ? (g0 + pc.gate_row_bytes) : g0;
            device const uchar* u1 = h1 ? (u0 + pc.up_row_bytes)   : u0;
            device const uchar* g2 = h2 ? (g1 + pc.gate_row_bytes) : g0;
            device const uchar* u2 = h2 ? (u1 + pc.up_row_bytes)   : u0;
            device const uchar* g3 = h3 ? (g2 + pc.gate_row_bytes) : g0;
            device const uchar* u3 = h3 ? (u2 + pc.up_row_bytes)   : u0;
            float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
            float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
            if (pc.gate_qtype == 23u && pc.up_qtype == 23u) {
                uint nb = pc.k_cols >> 8;
                uint sub = lane >> 2, r = lane & 3u;
                for (uint b = 0; b < nb; ++b) {
                    device const float* xp = x + b * 256u + sub * 32u + r * 4u;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    ulong off = ulong(b) * 136ul;
                    ga0 += dot_iq4xs_lane_tg(g0 + off, xlo, xhi, sub, r, iq4_lut);
                    ua0 += dot_iq4xs_lane_tg(u0 + off, xlo, xhi, sub, r, iq4_lut);
                    if (h1) { ga1 += dot_iq4xs_lane_tg(g1 + off, xlo, xhi, sub, r, iq4_lut); ua1 += dot_iq4xs_lane_tg(u1 + off, xlo, xhi, sub, r, iq4_lut); }
                    if (h2) { ga2 += dot_iq4xs_lane_tg(g2 + off, xlo, xhi, sub, r, iq4_lut); ua2 += dot_iq4xs_lane_tg(u2 + off, xlo, xhi, sub, r, iq4_lut); }
                    if (h3) { ga3 += dot_iq4xs_lane_tg(g3 + off, xlo, xhi, sub, r, iq4_lut); ua3 += dot_iq4xs_lane_tg(u3 + off, xlo, xhi, sub, r, iq4_lut); }
                }
            } else {
                ga0 = dot_any_row(pc.gate_qtype, g0, x, pc.k_cols, lane); ua0 = dot_any_row(pc.up_qtype, u0, x, pc.k_cols, lane);
                if (h1) { ga1 = dot_any_row(pc.gate_qtype, g1, x, pc.k_cols, lane); ua1 = dot_any_row(pc.up_qtype, u1, x, pc.k_cols, lane); }
                if (h2) { ga2 = dot_any_row(pc.gate_qtype, g2, x, pc.k_cols, lane); ua2 = dot_any_row(pc.up_qtype, u2, x, pc.k_cols, lane); }
                if (h3) { ga3 = dot_any_row(pc.gate_qtype, g3, x, pc.k_cols, lane); ua3 = dot_any_row(pc.up_qtype, u3, x, pc.k_cols, lane); }
            }
            float gt0 = simd_sum(ga0), ut0 = simd_sum(ua0);
            float gt1 = h1 ? simd_sum(ga1) : 0.0f, ut1 = h1 ? simd_sum(ua1) : 0.0f;
            float gt2 = h2 ? simd_sum(ga2) : 0.0f, ut2 = h2 ? simd_sum(ua2) : 0.0f;
            float gt3 = h3 ? simd_sum(ga3) : 0.0f, ut3 = h3 ? simd_sum(ua3) : 0.0f;
            if (lane == 0) {
                moe_act[dst + row0 + 0u] = (gt0 / (1.0f + exp(-gt0))) * ut0;
                if (h1) moe_act[dst + row0 + 1u] = (gt1 / (1.0f + exp(-gt1))) * ut1;
                if (h2) moe_act[dst + row0 + 2u] = (gt2 / (1.0f + exp(-gt2))) * ut2;
                if (h3) moe_act[dst + row0 + 3u] = (gt3 / (1.0f + exp(-gt3))) * ut3;
            }
        }
        return;
    }

    // Single-buffered simdgroup_matrix MMA path with bank-conflict-padded B_sh (stride 20)
    threadgroup half  Ag_sh[32 * 32]; // 2 KiB
    threadgroup half  Au_sh[32 * 32]; // 2 KiB
    threadgroup half  B_sh[32 * 20];  // 1.25 KiB
    threadgroup uint  toks_sh[16];
    threadgroup float Cg_tmp[4][64];
    threadgroup float Cu_tmp[4][64];

    bool is_up = (tid >= 64u);
    uint lt_tid = tid & 63u;
    uint w_row_loc = lt_tid >> 1;          // 0..31
    uint w_k_half  = (lt_tid & 1u) * 16u;  // 0 or 16
    uint w_row = row_base + w_row_loc;
    bool w_valid = (w_row < pc.n_ff);
    device const uchar* w_ptr = w_valid
        ? (is_up ? (W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(w_row) * pc.up_row_bytes)
                 : (W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(w_row) * pc.gate_row_bytes))
        : W;
    uint w_qtype = is_up ? pc.up_qtype : pc.gate_qtype;

    for (uint base_c = 0u; base_c < cnt; base_c += 16u) {
        uint tc = min(16u, cnt - base_c);
        uint n_tiles = (tc > 8u) ? 2u : 1u;
        if (tid < tc) toks_sh[tid] = grouped_tok[exp_off + base_c + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc_g[2], acc_u[2];
        for (uint ni = 0u; ni < n_tiles; ++ni) {
            acc_g[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        uint sg_row = sg * 8u;
        for (uint k0 = 0u; k0 < pc.k_cols; k0 += 32u) {
            threadgroup half* a_dst = (is_up ? Au_sh : Ag_sh) + w_row_loc * 32u + w_k_half;
            if (w_valid && (k0 + w_k_half + 16u <= pc.k_cols)) {
                dequant16_to_half(w_qtype, w_ptr, k0 + w_k_half, iq4_lut, a_dst);
            } else {
                for (uint j = 0; j < 16u; ++j) a_dst[j] = half(0.0f);
            }
            for (uint idx = tid; idx < 512u; idx += 128u) {
                uint t_loc = idx >> 5;
                uint k_loc = idx & 31u;
                uint k_g = k0 + k_loc;
                half hv = (t_loc < tc && k_g < pc.k_cols)
                              ? half(normed[ulong(toks_sh[t_loc]) * ulong(pc.k_cols) + k_g])
                              : half(0.0f);
                B_sh[k_loc * 20u + t_loc] = hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 4u; ++kk) {
                simdgroup_half8x8 ag, au;
                simdgroup_load(ag, Ag_sh + sg_row * 32u + kk * 8u, 32ul);
                simdgroup_load(au, Au_sh + sg_row * 32u + kk * 8u, 32ul);
                for (uint ni = 0u; ni < n_tiles; ++ni) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, B_sh + (kk * 8u) * 20u + ni * 8u, 20ul);
                    simdgroup_multiply_accumulate(acc_g[ni], ag, b, acc_g[ni]);
                    simdgroup_multiply_accumulate(acc_u[ni], au, b, acc_u[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint sg_row_g = row_base + sg * 8u;
        for (uint ni = 0u; ni < n_tiles; ++ni) {
            simdgroup_store(acc_g[ni], Cg_tmp[sg], 8ul, ulong2(0, 0), false);
            simdgroup_store(acc_u[ni], Cu_tmp[sg], 8ul, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64u; i += 32u) {
                uint lr = i >> 3;
                uint lt = ni * 8u + (i & 7u);
                uint gr = sg_row_g + lr;
                if (gr < pc.n_ff && lt < tc) {
                    float gv = Cg_tmp[sg][i];
                    float uv = Cu_tmp[sg][i];
                    moe_act[ulong(exp_off + base_c + lt) * ulong(pc.n_ff) + gr] =
                        (gv / (1.0f + exp(-gv))) * uv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Active-expert compacted, double-buffered simdgroup_matrix MMA grouped MoE down.
// Grid: (ceil(m_rows / 32), n_experts, 1), threads = (128, 1, 1)
kernel void hydroxl_moe_grouped_down_mma(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device const uint*      expert_counts [[buffer(2)]],
    device const uint*      expert_offsets [[buffer(3)]],
    device float*           moe_out [[buffer(4)]],
    constant MoeGroupedDownPC& pc [[buffer(5)]],
    device const uint*      active_experts [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint eid = active_experts[tgid.y];
    if (eid == 0xFFFFFFFFu) return;
    uint cnt = expert_counts[eid];
    if (cnt == 0u) return;
    uint row_base = tgid.x * 32u;
    if (row_base >= pc.m_rows) return;

    uint tid = tid2.x;
    threadgroup float iq4_lut[16];
    if (tid < 16u) iq4_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint exp_off = expert_offsets[eid];

    // Fast path for single-token expert group (zero MMA overhead, 2 x NR0=4 per simdgroup)
    if (cnt == 1u) {
        device const float* x = moe_act + ulong(exp_off) * ulong(pc.k_cols);
        ulong dst = ulong(exp_off) * ulong(pc.m_rows);
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row0 = row_base + sg * 8u + pass * 4u;
            if (row0 >= pc.m_rows) continue;
            bool h1 = (row0 + 1u < pc.m_rows), h2 = (row0 + 2u < pc.m_rows), h3 = (row0 + 3u < pc.m_rows);
            device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
            device const uchar* r1 = h1 ? (r0 + pc.row_bytes) : r0;
            device const uchar* r2 = h2 ? (r1 + pc.row_bytes) : r0;
            device const uchar* r3 = h3 ? (r2 + pc.row_bytes) : r0;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (pc.qtype == 23u) {
                uint nb = pc.k_cols >> 8;
                uint sub = lane >> 2, r = lane & 3u;
                for (uint b = 0; b < nb; ++b) {
                    device const float* xp = x + b * 256u + sub * 32u + r * 4u;
                    float4 xlo = *(device const float4*)(xp);
                    float4 xhi = *(device const float4*)(xp + 16u);
                    ulong off = ulong(b) * 136ul;
                    a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, iq4_lut);
                    if (h1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, iq4_lut);
                    if (h2) a2 += dot_iq4xs_lane_tg(r2 + off, xlo, xhi, sub, r, iq4_lut);
                    if (h3) a3 += dot_iq4xs_lane_tg(r3 + off, xlo, xhi, sub, r, iq4_lut);
                }
            } else {
                a0 = dot_any_row(pc.qtype, r0, x, pc.k_cols, lane);
                if (h1) a1 = dot_any_row(pc.qtype, r1, x, pc.k_cols, lane);
                if (h2) a2 = dot_any_row(pc.qtype, r2, x, pc.k_cols, lane);
                if (h3) a3 = dot_any_row(pc.qtype, r3, x, pc.k_cols, lane);
            }
            float t0 = simd_sum(a0), t1 = h1 ? simd_sum(a1) : 0.0f;
            float t2 = h2 ? simd_sum(a2) : 0.0f, t3 = h3 ? simd_sum(a3) : 0.0f;
            if (lane == 0) {
                moe_out[dst + row0 + 0u] = t0;
                if (h1) moe_out[dst + row0 + 1u] = t1;
                if (h2) moe_out[dst + row0 + 2u] = t2;
                if (h3) moe_out[dst + row0 + 3u] = t3;
            }
        }
        return;
    }

    // Single-buffered simdgroup_matrix MMA with bank-conflict-padded B_sh (stride 20)
    threadgroup half  A_sh[32 * 32]; // 2 KiB
    threadgroup half  B_sh[32 * 20]; // 1.25 KiB
    threadgroup float C_tmp[4][64];

    // Dequantize 16 elems using threads 0..63
    uint dq_row_loc = tid >> 1;
    uint dq_k_half  = (tid & 1u) * 16u;
    uint dq_row = row_base + dq_row_loc;
    bool dq_valid = (tid < 64u) && (dq_row < pc.m_rows);
    device const uchar* w_ptr = dq_valid
        ? (W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(dq_row) * pc.row_bytes)
        : W;

    for (uint base_c = 0u; base_c < cnt; base_c += 16u) {
        uint tc = min(16u, cnt - base_c);
        uint n_tiles = (tc > 8u) ? 2u : 1u;

        simdgroup_float8x8 acc[2];
        for (uint ni = 0u; ni < n_tiles; ++ni) {
            acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        uint sg_row = sg * 8u;
        for (uint k0 = 0u; k0 < pc.k_cols; k0 += 32u) {
            if (tid < 64u) {
                threadgroup half* a_dst = A_sh + dq_row_loc * 32u + dq_k_half;
                if (dq_valid && (k0 + dq_k_half + 16u <= pc.k_cols)) {
                    dequant16_to_half(pc.qtype, w_ptr, k0 + dq_k_half, iq4_lut, a_dst);
                } else {
                    for (uint j = 0; j < 16u; ++j) a_dst[j] = half(0.0f);
                }
            }
            for (uint idx = tid; idx < 512u; idx += 128u) {
                uint t_loc = idx >> 5;
                uint k_loc = idx & 31u;
                uint k_g = k0 + k_loc;
                half hv = (t_loc < tc && k_g < pc.k_cols)
                              ? half(moe_act[ulong(exp_off + base_c + t_loc) * ulong(pc.k_cols) + k_g])
                              : half(0.0f);
                B_sh[k_loc * 20u + t_loc] = hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 4u; ++kk) {
                simdgroup_half8x8 a;
                simdgroup_load(a, A_sh + sg_row * 32u + kk * 8u, 32ul);
                for (uint ni = 0u; ni < n_tiles; ++ni) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, B_sh + (kk * 8u) * 20u + ni * 8u, 20ul);
                    simdgroup_multiply_accumulate(acc[ni], a, b, acc[ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint sg_row_g = row_base + sg * 8u;
        for (uint ni = 0u; ni < n_tiles; ++ni) {
            simdgroup_store(acc[ni], C_tmp[sg], 8ul, ulong2(0, 0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = lane; i < 64u; i += 32u) {
                uint lr = i >> 3;
                uint lt = ni * 8u + (i & 7u);
                uint gr = sg_row_g + lr;
                if (gr < pc.m_rows && lt < tc) {
                    moe_out[ulong(exp_off + base_c + lt) * ulong(pc.m_rows) + gr] = C_tmp[sg][i];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct MoeReduceRmsPC {
    uint  n_embd;
    uint  k_used;
    float eps;
};

// Cross-layer fused MoE reduce + residual add + next RMSNorm (single token)
kernel void hydroxl_moe_reduce_residual_rmsnorm_simd(
    device float*       hidden [[buffer(0)]],
    device const float* moe_out [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    device const float* next_weight [[buffer(3)]],
    device float*       normed_out [[buffer(4)]],
    constant MoeReduceRmsPC& pc [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[8];
    float ss = 0.0f;
    for (uint i = tid; i < pc.n_embd; i += tg_size) {
        float acc = 0.0f;
        for (uint s = 0u; s < pc.k_used; ++s) {
            acc += top_weights[s] * moe_out[ulong(s) * ulong(pc.n_embd) + i];
        }
        float v = hidden[i] + acc;
        hidden[i] = v;
        ss += v * v;
    }
    float ssum = simd_sum(ss);
    if (lane == 0) partials[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float tot = simd_sum((lane < n_sg) ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(tot / float(pc.n_embd) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    for (uint i = tid; i < pc.n_embd; i += tg_size) {
        normed_out[i] = hidden[i] * inv * next_weight[i];
    }
}

// The same two steps with a thread for every four values, so that no thread waits for memory twice in a row.
// One threadgroup of up to 1,024 threads; needs n_embd % 4 == 0.
inline float wide_inverse_rms(float sum, threadgroup float* partials, uint n, float eps, uint sg, uint lane, uint n_sg) {
    float s = simd_sum(sum);
    if (lane == 0) partials[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < n_sg ? partials[lane] : 0.0f);
    return rsqrt(total / float(n) + eps);
}

kernel void hydroxl_residual_rmsnorm_wide(
    device float4*       hidden [[buffer(0)]],
    device const float4* proj [[buffer(1)]],
    device const float4* weight [[buffer(2)]],
    device float4*       out [[buffer(3)]],
    constant RmsPC&      pc [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[32];
    const uint n4 = pc.n >> 2;
    float4 first = 0.0f;
    float sum = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = hidden[i] + proj[i];
        hidden[i] = v;
        if (i == tid) first = v;
        sum += dot(v, v);
    }
    const float inv = wide_inverse_rms(sum, partials, pc.n, pc.eps, sg, lane, n_sg);
    if (tid < n4) out[tid] = first * inv * weight[tid];
    for (uint i = tid + tg_size; i < n4; i += tg_size) out[i] = hidden[i] * inv * weight[i];
}

kernel void hydroxl_moe_reduce_residual_rmsnorm_wide(
    device float4*       hidden [[buffer(0)]],
    device const float4* moe_out [[buffer(1)]],
    device const float*  top_weights [[buffer(2)]],
    device const float4* weight [[buffer(3)]],
    device float4*       out [[buffer(4)]],
    constant MoeReduceRmsPC& pc [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint n_sg [[simdgroups_per_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[32];
    const uint n4 = pc.n_embd >> 2;
    float4 first = 0.0f;
    float sum = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = hidden[i];
        for (uint s = 0u; s < pc.k_used; ++s) v += top_weights[s] * moe_out[s * n4 + i];
        hidden[i] = v;
        if (i == tid) first = v;
        sum += dot(v, v);
    }
    const float inv = wide_inverse_rms(sum, partials, pc.n_embd, pc.eps, sg, lane, n_sg);
    if (tid < n4) out[tid] = first * inv * weight[tid];
    for (uint i = tid + tg_size; i < n4; i += tg_size) out[i] = hidden[i] * inv * weight[i];
}

// Cross-layer fused MoE reduce + residual add + next RMSNorm (batched prefill)
kernel void hydroxl_moe_batch_reduce_residual_rmsnorm_simd(
    device float*       hidden [[buffer(0)]],
    device const float* moe_out [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    device const uint*  tok_pair_offset [[buffer(3)]],
    device const float* next_weight [[buffer(4)]],
    device float*       normed_out [[buffer(5)]],
    constant MoeReduceRmsPC& pc [[buffer(6)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[8];
    ulong hbase = ulong(tok) * ulong(pc.n_embd);
    uint pbase = tok * pc.k_used;
    float ss = 0.0f;
    for (uint i = tid; i < pc.n_embd; i += tg_size) {
        float acc = 0.0f;
        for (uint s = 0u; s < pc.k_used; ++s) {
            uint pos = tok_pair_offset[pbase + s];
            acc += top_weights[pbase + s] * moe_out[ulong(pos) * ulong(pc.n_embd) + i];
        }
        float v = hidden[hbase + i] + acc;
        hidden[hbase + i] = v;
        ss += v * v;
    }
    float ssum = simd_sum(ss);
    if (lane == 0) partials[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0) {
        float tot = simd_sum((lane < n_sg) ? partials[lane] : 0.0f);
        if (lane == 0) partials[0] = rsqrt(tot / float(pc.n_embd) + pc.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partials[0];
    for (uint i = tid; i < pc.n_embd; i += tg_size) {
        normed_out[hbase + i] = hidden[hbase + i] * inv * next_weight[i];
    }
}

// =========================================================================
// M2 Multi-Block ILP Quantized Metal Kernels (llama.cpp-inspired)
//   - IQ4_XS 2-block-parallel (ix = lane/16, 16 weights per scale decode)
//   - Q5_K   4-block-parallel (ix = lane%4, 16-bit bitwise scale unpack)
//   - Q6_K   2-block-parallel (ix = lane%2, packed_uchar4 alignment-safe)
//   - Q8_0   8-block vectorized (packed_char4 alignment-safe, NR0=1/2)
//   - High-occupancy F32 MoE router (1 row/TG -> 128 TGs for E=128)
//   - Grid-partitioned fused QKV (single dispatch across IQ4_XS/Q8_0/Q5_K)
// =========================================================================

inline float lut_dot4_lo(uint q, float4 y, threadgroup const float* lut) {
    return lut[q & 0xFu] * y.x + lut[(q >> 8) & 0xFu] * y.y
         + lut[(q >> 16) & 0xFu] * y.z + lut[(q >> 24) & 0xFu] * y.w;
}
inline float lut_dot4_hi(uint q, float4 y, threadgroup const float* lut) {
    return lut[(q >> 4) & 0xFu] * y.x + lut[(q >> 12) & 0xFu] * y.y
         + lut[(q >> 20) & 0xFu] * y.z + lut[(q >> 28) & 0xFu] * y.w;
}

inline float dot_iq4xs_2blk_16(device const uchar* blk, device const float* yb,
                               uint ib, uint il, threadgroup const float* lut) {
    device const float4* y4 = reinterpret_cast<device const float4*>(yb);
    float4 yl0 = y4[0];
    float4 yl1 = y4[4];
    float4 yl2 = y4[1];
    float4 yl3 = y4[5];
    uint q0 = read_u32_a(blk + 8u + 16u * ib + 8u * il);
    uint q1 = read_u32_a(blk + 8u + 16u * ib + 8u * il + 4u);
    float s0 = lut[q0 & 0xFu]         * yl0.x
             + lut[(q0 >> 8)  & 0xFu] * yl0.y
             + lut[(q0 >> 16) & 0xFu] * yl0.z
             + lut[(q0 >> 24) & 0xFu] * yl0.w
             + lut[(q0 >> 4)  & 0xFu] * yl1.x
             + lut[(q0 >> 12) & 0xFu] * yl1.y
             + lut[(q0 >> 20) & 0xFu] * yl1.z
             + lut[(q0 >> 28) & 0xFu] * yl1.w;
    float s1 = lut[q1 & 0xFu]         * yl2.x
             + lut[(q1 >> 8)  & 0xFu] * yl2.y
             + lut[(q1 >> 16) & 0xFu] * yl2.z
             + lut[(q1 >> 24) & 0xFu] * yl2.w
             + lut[(q1 >> 4)  & 0xFu] * yl3.x
             + lut[(q1 >> 12) & 0xFu] * yl3.y
             + lut[(q1 >> 20) & 0xFu] * yl3.z
             + lut[(q1 >> 28) & 0xFu] * yl3.w;
    ushort sh = read_u16_a(blk + 2u);
    uchar  sl = blk[4u + (ib >> 1)];
    int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
    float d = float(as_type<half>(read_u16_a(blk)));
    return (d * float(ls)) * (s0 + s1);
}

kernel void hydroxl_qmatvec_iq4xs_2blk_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 4u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4;         // 0 or 1
    uint it = lane & 15u;        // 0..15
    uint ib = it >> 1;           // 0..7
    uint il = it & 1u;           // 0 or 1
    float a0 = 0.0f, a1 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        ulong off = ulong(ibl) * 136ul;
        a0 += dot_iq4xs_2blk_16(r0 + off, yb, ib, il, shmem_lut);
        if (has1) a1 += dot_iq4xs_2blk_16(r1 + off, yb, ib, il, shmem_lut);
        yb += 512u;
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_iq4xs_2blk_nr4_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    bool h1 = (row0 + 1u < pc.m_rows);
    bool h2 = (row0 + 2u < pc.m_rows);
    bool h3 = (row0 + 3u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = r0 + pc.row_bytes;
    device const uchar* r2 = r1 + pc.row_bytes;
    device const uchar* r3 = r2 + pc.row_bytes;

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4;
    uint it = lane & 15u;
    uint ib = it >> 1;
    uint il = it & 1u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0];
        float4 yl1 = y4[4];
        float4 yl2 = y4[1];
        float4 yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        auto accRow = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + off;
            uint q0 = read_u32_a(rp + qoff);
            uint q1 = read_u32_a(rp + qoff + 4ul);
            float s0 = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                     + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s0;
        };
        a0 += accRow(r0);
        if (h1) a1 += accRow(r1);
        if (h2) a2 += accRow(r2);
        if (h3) a3 += accRow(r3);
        yb += 512u;
    }
    float t0 = simd_sum(a0);
    float t1 = h1 ? simd_sum(a1) : 0.0f;
    float t2 = h2 ? simd_sum(a2) : 0.0f;
    float t3 = h3 ? simd_sum(a3) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (h1) out[row0 + 1u] = t1;
        if (h2) out[row0 + 2u] = t2;
        if (h3) out[row0 + 3u] = t3;
    }
}

kernel void hydroxl_moe_decode_gate_up_swiglu_iq4xs_2blk(
    device const uchar*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           moe_act [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc [[buffer(4)]],
    device const uchar*     W_up [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid2.x < 16u) shmem_lut[tid2.x] = float(kValuesIQ4NL[tid2.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.n_ff) return;
    bool has1 = (row0 + 1u < pc.n_ff);

    uint eid = top_experts[slot];
    device const uchar* g0 = W    + pc.gate_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.gate_row_bytes;
    device const uchar* u0 = W_up + pc.up_offset   + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.up_row_bytes;
    device const uchar* g1 = has1 ? (g0 + pc.gate_row_bytes) : g0;
    device const uchar* u1 = has1 ? (u0 + pc.up_row_bytes)   : u0;

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4;
    uint it = lane & 15u;
    uint ib = it >> 1;
    uint il = it & 1u;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        auto acc = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + off;
            uint q0 = read_u32_a(rp + qoff);
            uint q1 = read_u32_a(rp + qoff + 4ul);
            float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                    + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
        };
        ga0 += acc(g0);
        ua0 += acc(u0);
        if (has1) { ga1 += acc(g1); ua1 += acc(u1); }
        yb += 512u;
    }
    float gt0 = simd_sum(ga0), ut0 = simd_sum(ua0);
    float gt1 = has1 ? simd_sum(ga1) : 0.0f;
    float ut1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.n_ff);
        moe_act[base + row0] = (gt0 / (1.0f + exp(-gt0))) * ut0;
        if (has1) moe_act[base + row0 + 1u] = (gt1 / (1.0f + exp(-gt1))) * ut1;
    }
}

// Experts in IQ4_XS, tuned for reading from memory at full speed. In a sub-block of 32 weights, byte j holds
// weight j in its low and weight j + 16 in its high four bits.
inline float iq4xs_scale(device const uchar* blk, uint sub) {
    uint2 h = *reinterpret_cast<device const uint2*>(blk);  // d (half), 8 x 2 high bits, 8 x 4 low bits of the scales
    int scale = int(((h.y >> (4u * sub)) & 15u) | (((h.x >> (16u + 2u * sub)) & 3u) << 4)) - 32;
    return float(as_type<half2>(h.x).x) * float(scale);
}

// Gate and up, one row per SIMD group.
kernel void hydroxl_moe_decode_gate_up_iq4xs_row(
    device const uchar*     W [[buffer(0)]],
    device const float*     x [[buffer(1)]],
    device float*           moe_act [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc [[buffer(4)]],
    device const uchar*     W_up [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float values[16];
    if (tid.x < 16u) values[tid.x] = float(kValuesIQ4NL[tid.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgid.x * 4u + sg;
    if (row >= pc.n_ff) return;
    const ulong expert = ulong(top_experts[tgid.y]) * pc.slice_bytes;
    device const uchar* g = W + pc.gate_offset + expert + ulong(row) * pc.gate_row_bytes;
    device const uchar* u = W_up + pc.up_offset + expert + ulong(row) * pc.up_row_bytes;
    const uint first = lane >> 4, sub = (lane & 15u) >> 1, part = lane & 1u, nb = pc.k_cols >> 8;
    device const float4* y = reinterpret_cast<device const float4*>(x + first * 256u + sub * 32u + part * 8u);
    float gate = 0.0f, up = 0.0f;
    for (uint b = first; b < nb; b += 2u) {
        float4 y0 = y[0], y1 = y[4], y2 = y[1], y3 = y[5];
        y += 128;
        auto add = [&](device const uchar* blk) {
            device const uint* q = reinterpret_cast<device const uint*>(blk + 8u + 16u * sub + 8u * part);
            uint q0 = q[0], q1 = q[1];
            return iq4xs_scale(blk, sub) * (lut_dot4_lo(q0, y0, values) + lut_dot4_hi(q0, y1, values) +
                                            lut_dot4_lo(q1, y2, values) + lut_dot4_hi(q1, y3, values));
        };
        gate += add(g + b * 136u);
        up   += add(u + b * 136u);
    }
    gate = simd_sum(gate);
    up = simd_sum(up);
    if (lane == 0) moe_act[ulong(tgid.y) * ulong(pc.n_ff) + row] = gate / (1.0f + exp(-gate)) * up;
}

// Down, four rows per SIMD group. Its rows are short (three blocks for 768 columns), so every lane takes eight weights
// of every block, and the table holds pairs of weights. Needs m_rows % 4 == 0: a check per row costs a fifth of the speed.
kernel void hydroxl_moe_decode_down_iq4xs_row4(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device float*           moe_out [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half2 pairs[256];
    for (uint i = tid.x; i < 256u; i += threads.x)
        pairs[i] = half2(half(kValuesIQ4NL[i & 15u]), half(kValuesIQ4NL[i >> 4]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tgid.x * 4u + sg) * 4u;
    if (row0 >= pc.m_rows) return;
    device const uchar* w = W + pc.byte_offset + ulong(top_experts[tgid.y]) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    const uint sub = lane >> 2, part = lane & 3u, nb = pc.k_cols >> 8;
    device const float4* y = reinterpret_cast<device const float4*>(moe_act + ulong(tgid.y) * ulong(pc.k_cols) +
                                                                    sub * 32u + part * 4u);
    device const uchar* row[4] = {w, w + pc.row_bytes, w + 2u * pc.row_bytes, w + 3u * pc.row_bytes};
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint b = 0; b < nb; ++b) {
        float4 lo = y[0], hi = y[4];
        y += 64;
        for (int r = 0; r < 4; ++r) {
            device const uchar* blk = row[r] + b * 136u;
            uint q = *reinterpret_cast<device const uint*>(blk + 8u + 16u * sub + 4u * part);
            half2 a0 = pairs[q & 255u], a1 = pairs[(q >> 8) & 255u], a2 = pairs[(q >> 16) & 255u], a3 = pairs[q >> 24];
            sums[r] += iq4xs_scale(blk, sub) * (dot(float4(a0.x, a1.x, a2.x, a3.x), lo) +
                                                dot(float4(a0.y, a1.y, a2.y, a3.y), hi));
        }
    }
    device float* out = moe_out + ulong(tgid.y) * ulong(pc.m_rows) + row0;
    for (int r = 0; r < 4; ++r) {
        float total = simd_sum(sums[r]);
        if (lane == 0) out[r] = total;
    }
}

kernel void hydroxl_moe_decode_down_iq4xs_2blk(
    device const uchar*     W [[buffer(0)]],
    device const float*     moe_act [[buffer(1)]],
    device float*           moe_out [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid2.x < 16u) shmem_lut[tid2.x] = float(kValuesIQ4NL[tid2.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 4u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint eid = top_experts[slot];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
    device const float* x = moe_act + ulong(slot) * ulong(pc.k_cols);

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4;
    uint it = lane & 15u;
    uint ib = it >> 1;
    uint il = it & 1u;
    float a0 = 0.0f, a1 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        auto acc = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + off;
            uint q0 = read_u32_a(rp + qoff);
            uint q1 = read_u32_a(rp + qoff + 4ul);
            float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                    + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
        };
        a0 += acc(r0);
        if (has1) a1 += acc(r1);
        yb += 512u;
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.m_rows);
        moe_out[base + row0] = t0;
        if (has1) moe_out[base + row0 + 1u] = t1;
    }
}

template <int NR0>
inline void qmatvec_q5k_4blk_impl(
    device const uchar* W,
    device const float* x,
    device float*       out,
    QMatvecPC           pc,
    device const uint*  top_experts,
    uint tgid, uint sg, uint lane)
{
    uint row0 = (tgid * 4u + sg) * uint(NR0);
    if (row0 >= pc.m_rows) return;
    uint nb = pc.k_cols >> 8;

    uint tid = lane >> 2;  // 0..7
    uint ix  = lane & 3u;  // 0..3
    uint iq  = tid >> 2;   // 0 or 1
    uint ir  = tid & 3u;   // 0..3
    uint l0  = 8u * ir;
    uint q_off = 32u * iq + l0;
    uint y_off = 64u * iq + l0;
    uchar hm1 = uchar(1u << (2u * iq));
    uchar hm2 = uchar(hm1 << 1);
    uchar hm3 = uchar(hm1 << 4);
    uchar hm4 = uchar(hm2 << 4);
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;

    device const uchar* rp[NR0];
    float sumf[NR0];
    ulong q5_base = pc.byte_offset + ((pc.expert_slot != 0xFFFFFFFFu)
        ? (ulong(top_experts[pc.expert_slot]) * pc.slice_bytes) : 0ul);
    for (int r = 0; r < NR0; ++r) {
        rp[r] = (row0 + uint(r) < pc.m_rows)
            ? (W + q5_base + ulong(row0 + uint(r)) * pc.row_bytes) : W;
        sumf[r] = 0.0f;
    }

    device const float* y1 = x + ix * 256u + y_off;
    for (uint i = ix; i < nb; i += 4u) {
        device const float* y2 = y1 + 128u;
        float yl[16], yh[16];
        float4 sumy = float4(0.0f);
        for (uint l = 0; l < 8u; ++l) {
            yl[l + 0u] = y1[l + 0u];  sumy.x += yl[l + 0u];
            yl[l + 8u] = y1[l + 32u]; sumy.y += yl[l + 8u];
            yh[l + 0u] = y2[l + 0u];  sumy.z += yh[l + 0u];
            yh[l + 8u] = y2[l + 32u]; sumy.w += yh[l + 8u];
        }
        ulong boff = ulong(i) * 176ul;
        for (int r = 0; r < NR0; ++r) {
            if (row0 + uint(r) >= pc.m_rows) continue;
            device const uchar* blk = rp[r] + boff;
            float d    = float(as_type<half>(read_u16_a(blk)));
            float dmin = float(as_type<half>(read_u16_a(blk + 2u)));
            device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4u) + iq;
            ushort sc16[4];
            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
            thread const uchar* sc8 = reinterpret_cast<thread const uchar*>(sc16);
            device const uchar* qh = blk + 16u + l0;
            device const uchar* q1 = blk + 48u + q_off;
            device const uchar* q2 = q1 + 64u;
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            for (uint l = 0; l < 8u; ++l) {
                uchar h = qh[l];
                acc1.x += yl[l + 0u] * float(q1[l] & 0x0Fu);
                acc1.y += yl[l + 8u] * float(q1[l] >> 4);
                acc1.z += yh[l + 0u] * float(q2[l] & 0x0Fu);
                acc1.w += yh[l + 8u] * float(q2[l] >> 4);
                acc2.x += float((h & hm1) != 0u) * yl[l + 0u];
                acc2.y += float((h & hm2) != 0u) * yl[l + 8u];
                acc2.z += float((h & hm3) != 0u) * yh[l + 0u];
                acc2.w += float((h & hm4) != 0u) * yh[l + 8u];
            }
            sumf[r] += d * (float(sc8[0]) * (acc1.x + 16.0f * acc2.x)
                          + float(sc8[1]) * (acc1.y + 16.0f * acc2.y)
                          + float(sc8[4]) * (acc1.z + 16.0f * acc2.z)
                          + float(sc8[5]) * (acc1.w + 16.0f * acc2.w))
                     - dmin * (sumy.x * float(sc8[2]) + sumy.y * float(sc8[3])
                             + sumy.z * float(sc8[6]) + sumy.w * float(sc8[7]));
        }
        y1 += 1024u;
    }
    for (int r = 0; r < NR0; ++r) {
        if (row0 + uint(r) < pc.m_rows) {
            float tot = simd_sum(sumf[r]);
            if (lane == 0) out[row0 + uint(r)] = tot;
        }
    }
}

kernel void hydroxl_qmatvec_q5k_4blk_nr1_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qmatvec_q5k_4blk_impl<1>(W, x, out, pc, top_experts, tgid, sg, lane);
}

kernel void hydroxl_qmatvec_q5k_4blk_nr2_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qmatvec_q5k_4blk_impl<2>(W, x, out, pc, top_experts, tgid, sg, lane);
}

// Q6_K 2-block-parallel (block_q6_K = 210 B, 2-byte aligned ONLY -> packed_uchar4!)
template <uint NSG>
inline void qmatvec_q6k_2blk_nr2_impl(
    device const uchar* W,
    device const float* x,
    device float*       out,
    constant QMatvecPC& pc,
    device const uint*  top_experts,
    uint tgid, uint sg, uint lane)
{
    uint row0 = (tgid * NSG + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;

    uint nb = pc.k_cols >> 8;
    uint tid = lane >> 1;  // 0..15
    uint ix  = lane & 1u;  // 0 or 1
    uint ip  = tid >> 3;   // 0 or 1
    uint il  = tid & 7u;   // 0..7
    uint l0  = 4u * il;
    uint is  = 8u * ip + (l0 >> 4);
    uint y_off  = 128u * ip + l0;
    uint ql_off =  64u * ip + l0;
    uint qh_off =  32u * ip + l0;

    float a0 = 0.0f, a1 = 0.0f;
    device const float* yb = x + ix * 256u + y_off;
    for (uint i = ix; i < nb; i += 2u) {
        float4 y0 = *(device const float4*)(yb +  0u);
        float4 y1 = *(device const float4*)(yb + 32u);
        float4 y2 = *(device const float4*)(yb + 64u);
        float4 y3 = *(device const float4*)(yb + 96u);
        ulong boff = ulong(i) * 210ul;
        auto acc = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + boff;
            float d = float(as_type<half>(read_u16_a(blk + 208u)));
            packed_uchar4 q1v = *(device const packed_uchar4*)(blk + ql_off);
            packed_uchar4 q2v = *(device const packed_uchar4*)(blk + ql_off + 32u);
            packed_uchar4 qhv = *(device const packed_uchar4*)(blk + 128u + qh_off);
            device const char* sc = reinterpret_cast<device const char*>(blk + 192u + is);
            float s0 = y0.x * float(int((q1v[0] & 0xFu) | ((qhv[0] & 0x03u) << 4)) - 32)
                     + y0.y * float(int((q1v[1] & 0xFu) | ((qhv[1] & 0x03u) << 4)) - 32)
                     + y0.z * float(int((q1v[2] & 0xFu) | ((qhv[2] & 0x03u) << 4)) - 32)
                     + y0.w * float(int((q1v[3] & 0xFu) | ((qhv[3] & 0x03u) << 4)) - 32);
            float s1 = y1.x * float(int((q2v[0] & 0xFu) | ((qhv[0] & 0x0Cu) << 2)) - 32)
                     + y1.y * float(int((q2v[1] & 0xFu) | ((qhv[1] & 0x0Cu) << 2)) - 32)
                     + y1.z * float(int((q2v[2] & 0xFu) | ((qhv[2] & 0x0Cu) << 2)) - 32)
                     + y1.w * float(int((q2v[3] & 0xFu) | ((qhv[3] & 0x0Cu) << 2)) - 32);
            float s2 = y2.x * float(int((q1v[0] >> 4)   |  (qhv[0] & 0x30u))       - 32)
                     + y2.y * float(int((q1v[1] >> 4)   |  (qhv[1] & 0x30u))       - 32)
                     + y2.z * float(int((q1v[2] >> 4)   |  (qhv[2] & 0x30u))       - 32)
                     + y2.w * float(int((q1v[3] >> 4)   |  (qhv[3] & 0x30u))       - 32);
            float s3 = y3.x * float(int((q2v[0] >> 4)   | ((qhv[0] & 0xC0u) >> 2)) - 32)
                     + y3.y * float(int((q2v[1] >> 4)   | ((qhv[1] & 0xC0u) >> 2)) - 32)
                     + y3.z * float(int((q2v[2] >> 4)   | ((qhv[2] & 0xC0u) >> 2)) - 32)
                     + y3.w * float(int((q2v[3] >> 4)   | ((qhv[3] & 0xC0u) >> 2)) - 32);
            return d * (s0 * float(sc[0]) + s1 * float(sc[2]) + s2 * float(sc[4]) + s3 * float(sc[6]));
        };
        a0 += acc(r0);
        if (has1) a1 += acc(r1);
        yb += 512u;
    }
    float t0 = simd_sum(a0);
    float t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        out[row0] = t0;
        if (has1) out[row0 + 1u] = t1;
    }
}

kernel void hydroxl_qmatvec_q6k_2blk_nr2_sg4(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qmatvec_q6k_2blk_nr2_impl<4u>(W, x, out, pc, top_experts, tgid, sg, lane);
}

kernel void hydroxl_qmatvec_q6k_2blk_nr2_sg8(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qmatvec_q6k_2blk_nr2_impl<8u>(W, x, out, pc, top_experts, tgid, sg, lane);
}

// Q8_0 8-block vectorized NR0=1 (block_q8_0 = 34 B, 2-byte aligned ONLY -> packed_char4!)
kernel void hydroxl_qmatvec_q8_0_vec_nr1_simd(
    device const uchar* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 5;
    uint ix = lane >> 2;        // 0..7 -> 8 blocks per iteration
    uint il = (lane & 3u) * 8u; // 0, 8, 16, 24
    float acc = 0.0f;
    for (uint b = ix; b < nb; b += 8u) {
        device const uchar* blk = r0 + ulong(b) * 34ul;
        float d = float(as_type<half>(read_u16_a(blk)));
        packed_char4 q0 = *(device const packed_char4*)(blk + 2u + il);
        packed_char4 q1 = *(device const packed_char4*)(blk + 6u + il);
        device const float* xp = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4u);
        acc += d * (dot(float4(q0), x0) + dot(float4(q1), x1));
    }
    float t = simd_sum(acc);
    if (lane == 0) out[row] = t;
}

// High-occupancy F32 MoE router: 1 row / threadgroup (32 threads/TG -> 128 TGs for E=128!)
kernel void hydroxl_matvec_f32_router_hiocc(
    device const float* W [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= pc.m_rows) return;
    uint k4 = pc.k_cols >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    device const float4* r0 = reinterpret_cast<device const float4*>(W + ulong(row) * pc.k_cols);
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(r0[i], x4[i]);
    }
    uint tail = k4 << 2;
    if (tail + lane < pc.k_cols) {
        acc += W[ulong(row) * pc.k_cols + tail + lane] * x[tail + lane];
    }
    float t = simd_sum(acc);
    if (lane == 0) out[row] = t;
}

// Fused mixed-quant QKV decode (IQ4_XS Q, Q8_0 K, Q5_K V) in one grid-partitioned dispatch.
struct FusedQkvPC {
    ulong q_off, q_row_bytes;
    ulong k_off, k_row_bytes;
    ulong v_off, v_row_bytes;
    uint  m_q, m_k, m_v, k_cols;
    uint  tg_q, tg_k;
};

kernel void hydroxl_qkv_fused_iq4xs_q8_q5k(
    device const uchar* Wq [[buffer(0)]],
    device const uchar* Wk [[buffer(1)]],
    device const uchar* Wv [[buffer(2)]],
    device const float* x  [[buffer(3)]],
    device float*       oq [[buffer(4)]],
    device float*       ok [[buffer(5)]],
    device float*       ov [[buffer(6)]],
    constant FusedQkvPC& pc [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tgid < pc.tg_q) {
        if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row0 = (tgid * 4u + sg) * 4u;
        if (row0 >= pc.m_q) return;
        bool h1 = (row0 + 1u < pc.m_q), h2 = (row0 + 2u < pc.m_q), h3 = (row0 + 3u < pc.m_q);
        device const uchar* r0 = Wq + pc.q_off + ulong(row0) * pc.q_row_bytes;
        device const uchar* r1 = r0 + pc.q_row_bytes;
        device const uchar* r2 = r1 + pc.q_row_bytes;
        device const uchar* r3 = r2 + pc.q_row_bytes;
        uint nb = pc.k_cols >> 8;
        uint ix = lane >> 4, it = lane & 15u, ib = it >> 1, il = it & 1u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
        for (uint ibl = ix; ibl < nb; ibl += 2u) {
            device const float4* y4 = reinterpret_cast<device const float4*>(yb);
            float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
            ulong off = ulong(ibl) * 136ul;
            ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
            auto acc = [&](device const uchar* rp) -> float {
                device const uchar* blk = rp + off;
                uint q0 = read_u32_a(rp + qoff), q1 = read_u32_a(rp + qoff + 4ul);
                float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                        + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
                ushort sh = read_u16_a(blk + 2u);
                uchar  sl = blk[4u + (ib >> 1)];
                int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
                return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
            };
            a0 += acc(r0);
            if (h1) a1 += acc(r1);
            if (h2) a2 += acc(r2);
            if (h3) a3 += acc(r3);
            yb += 512u;
        }
        float t0 = simd_sum(a0), t1 = h1 ? simd_sum(a1) : 0.0f, t2 = h2 ? simd_sum(a2) : 0.0f, t3 = h3 ? simd_sum(a3) : 0.0f;
        if (lane == 0) {
            oq[row0] = t0;
            if (h1) oq[row0 + 1u] = t1;
            if (h2) oq[row0 + 2u] = t2;
            if (h3) oq[row0 + 3u] = t3;
        }
    } else if (tgid < pc.tg_q + pc.tg_k) {
        uint row = (tgid - pc.tg_q) * 4u + sg;
        if (row >= pc.m_k) return;
        device const uchar* r0 = Wk + pc.k_off + ulong(row) * pc.k_row_bytes;
        uint nb = pc.k_cols >> 5;
        uint ix = lane >> 2;
        uint il = (lane & 3u) * 8u;
        float acc = 0.0f;
        for (uint b = ix; b < nb; b += 8u) {
            device const uchar* blk = r0 + ulong(b) * 34ul;
            float d = float(as_type<half>(read_u16_a(blk)));
            packed_char4 q0 = *(device const packed_char4*)(blk + 2u + il);
            packed_char4 q1 = *(device const packed_char4*)(blk + 6u + il);
            device const float* xp = x + b * 32u + il;
            float4 x0 = *(device const float4*)(xp);
            float4 x1 = *(device const float4*)(xp + 4u);
            acc += d * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
        float t = simd_sum(acc);
        if (lane == 0) ok[row] = t;
    } else {
        uint row = (tgid - pc.tg_q - pc.tg_k) * 4u + sg;
        if (row >= pc.m_v) return;
        // Call from fused QKV kernel: explicit thread-address-space copy
        QMatvecPC vpc{pc.v_off, pc.v_row_bytes, 0ul, pc.m_v, pc.k_cols, 13u, 0xFFFFFFFFu};
        qmatvec_q5k_4blk_impl<1>(Wv, x, ov, vpc, nullptr, tgid - pc.tg_q - pc.tg_k, sg, lane);
    }
}

// =========================================================================
// M2.5 Kernels: 2-stage parallel argmax, Split-K F32/Q8_0, NSG=2 Q5_K/Q6_K/
// IQ4_XS, and NSG=2 MoE IQ4_XS (nb=3 exact-utilization + fused down+reduce)
// =========================================================================
kernel void hydroxl_argmax_f32_stage1(
    device const float* logits      [[buffer(0)]],
    device float*       partial_val [[buffer(1)]],
    device uint*        partial_idx [[buffer(2)]],
    constant ArgmaxPC&  pc          [[buffer(3)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint n_tg    [[threadgroups_per_grid]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tv[256];
    threadgroup uint  ti[256];
    float bv = -INFINITY;
    uint  bi = 0u;
    uint stride = n_tg * tg_size;
    for (uint i = tgid * tg_size + tid; i < pc.n; i += stride) {
        float v = logits[i];
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    tv[tid] = bv;
    ti[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = tv[tid + s];
            uint  ri = ti[tid + s];
            if (rv > tv[tid] || (rv == tv[tid] && ri < ti[tid])) {
                tv[tid] = rv;
                ti[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        partial_val[tgid] = tv[0];
        partial_idx[tgid] = ti[0];
    }
}

kernel void hydroxl_argmax_f32_stage2(
    device const float* partial_val [[buffer(0)]],
    device const uint*  partial_idx [[buffer(1)]],
    device uint*        best_token  [[buffer(2)]],
    constant ArgmaxPC&  pc          [[buffer(3)]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tv[128];
    threadgroup uint  ti[128];
    float bv = (tid < pc.n) ? partial_val[tid] : -INFINITY;
    uint  bi = (tid < pc.n) ? partial_idx[tid] : 0u;
    tv[tid] = bv;
    ti[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = tv[tid + s];
            uint  ri = ti[tid + s];
            if (rv > tv[tid] || (rv == tv[tid] && ri < ti[tid])) {
                tv[tid] = rv;
                ti[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) best_token[0] = ti[0];
}

// Split-K F32 matvec: NSG=4 simdgroups split K across 2 rows/TG (64 TGs for M=128!)
kernel void hydroxl_matvec_f32_splitk_nr2(
    device const float* W   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh0[4];
    threadgroup float sh1[4];
    uint row0 = tgid * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint k4 = pc.k_cols >> 2;
    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    device const float4* r0 = reinterpret_cast<device const float4*>(W + ulong(row0) * pc.k_cols);
    device const float4* r1 = has1 ? (r0 + k4) : r0;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = sg * 32u + lane; i < k4; i += 128u) {
        float4 xv = x4[i];
        a0 += dot(r0[i], xv);
        if (has1) a1 += dot(r1[i], xv);
    }
    uint tail = k4 << 2;
    if (sg == 0 && tail + lane < pc.k_cols) {
        float xv = x[tail + lane];
        a0 += W[ulong(row0) * pc.k_cols + tail + lane] * xv;
        if (has1) a1 += W[ulong(row0 + 1u) * pc.k_cols + tail + lane] * xv;
    }
    float s0 = simd_sum(a0);
    float s1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        sh0[sg] = s0;
        sh1[sg] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        out[row0] = sh0[0] + sh0[1] + sh0[2] + sh0[3];
        if (has1) out[row0 + 1u] = sh1[0] + sh1[1] + sh1[2] + sh1[3];
    }
}

// Split-K Q8_0 matvec: NSG=4 simdgroups split K across 2 rows/TG (256 TGs for M=512!)
// block_q8_0 = 34 B (2-byte aligned ONLY -> packed_char4!)
kernel void hydroxl_qmatvec_q8_0_splitk_nr2(
    device const uchar* W   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc  [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh0[4];
    threadgroup float sh1[4];
    uint row0 = tgid * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row0);
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
    uint nb = pc.k_cols >> 5;
    uint ix = lane >> 2;        // 0..7
    uint il = (lane & 3u) * 8u; // 0, 8, 16, 24
    uint ib0 = sg * 8u + ix;    // 4 simdgroups x 8 blocks = 32 blocks/iter
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib0; b < nb; b += 32u) {
        device const float* xp = x + b * 32u + il;
        float4 x0 = *(device const float4*)(xp);
        float4 x1 = *(device const float4*)(xp + 4u);
        ulong off = ulong(b) * 34ul;
        {
            device const uchar* b0 = r0 + off;
            float d0 = float(as_type<half>(read_u16_a(b0)));
            packed_char4 q0 = *(device const packed_char4*)(b0 + 2u + il);
            packed_char4 q1 = *(device const packed_char4*)(b0 + 6u + il);
            a0 += d0 * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
        if (has1) {
            device const uchar* b1 = r1 + off;
            float d1 = float(as_type<half>(read_u16_a(b1)));
            packed_char4 q0 = *(device const packed_char4*)(b1 + 2u + il);
            packed_char4 q1 = *(device const packed_char4*)(b1 + 6u + il);
            a1 += d1 * (dot(float4(q0), x0) + dot(float4(q1), x1));
        }
    }
    float s0 = simd_sum(a0);
    float s1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        sh0[sg] = s0;
        sh1[sg] = s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        out[row0] = sh0[0] + sh0[1] + sh0[2] + sh0[3];
        if (has1) out[row0 + 1u] = sh1[0] + sh1[1] + sh1[2] + sh1[3];
    }
}

// NSG=2 (64 threads/TG), NR0=1 Q5_K 4-block-parallel matching ggml-metal (1024 TGs for M=2048!)
kernel void hydroxl_qmatvec_q5k_4blk_nr1_sg2(
    device const uchar* W   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc  [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 2u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* r0 = compute_matvec_row_ptr(W, pc, top_experts, row);
    uint nb = pc.k_cols >> 8;

    uint tid = lane >> 2;  // 0..7
    uint ix  = lane & 3u;  // 0..3
    uint iq  = tid >> 2;   // 0 or 1
    uint ir  = tid & 3u;   // 0..3
    uint l0  = 8u * ir;
    uint q_off = 32u * iq + l0;
    uint y_off = 64u * iq + l0;
    uchar hm1 = uchar(1u << (2u * iq));
    uchar hm2 = uchar(hm1 << 1);
    uchar hm3 = uchar(hm1 << 4);
    uchar hm4 = uchar(hm2 << 4);
    constexpr ushort kmask1 = 0x3f3f;
    constexpr ushort kmask2 = 0x0f0f;
    constexpr ushort kmask3 = 0xc0c0;

    float sumf = 0.0f;
    device const float* y1 = x + ix * 256u + y_off;
    for (uint i = ix; i < nb; i += 4u) {
        device const float* y2 = y1 + 128u;
        float yl[16], yh[16];
        float4 sumy = float4(0.0f);
        #pragma unroll
        for (uint l = 0; l < 8u; ++l) {
            yl[l + 0u] = y1[l + 0u];  sumy.x += yl[l + 0u];
            yl[l + 8u] = y1[l + 32u]; sumy.y += yl[l + 8u];
            yh[l + 0u] = y2[l + 0u];  sumy.z += yh[l + 0u];
            yh[l + 8u] = y2[l + 32u]; sumy.w += yh[l + 8u];
        }
        device const uchar* blk = r0 + ulong(i) * 176ul;
        float d    = float(as_type<half>(read_u16_a(blk)));
        float dmin = float(as_type<half>(read_u16_a(blk + 2u)));
        device const ushort* a = reinterpret_cast<device const ushort*>(blk + 4u) + iq;
        ushort sc16[4];
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
        thread const uchar* sc8 = reinterpret_cast<thread const uchar*>(sc16);
        device const uchar* qh = blk + 16u + l0;
        device const uchar* q1 = blk + 48u + q_off;
        device const uchar* q2 = q1 + 64u;
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        #pragma unroll
        for (uint l = 0; l < 8u; ++l) {
            uchar h = qh[l];
            uchar v1 = q1[l];
            uchar v2 = q2[l];
            acc1.x += yl[l + 0u] * float(v1 & 0x0Fu);
            acc1.y += yl[l + 8u] * float(v1 & 0xF0u);
            acc1.z += yh[l + 0u] * float(v2 & 0x0Fu);
            acc1.w += yh[l + 8u] * float(v2 & 0xF0u);
            acc2.x += (h & hm1) ? yl[l + 0u] : 0.0f;
            acc2.y += (h & hm2) ? yl[l + 8u] : 0.0f;
            acc2.z += (h & hm3) ? yh[l + 0u] : 0.0f;
            acc2.w += (h & hm4) ? yh[l + 8u] : 0.0f;
        }
        sumf += d * (float(sc8[0]) * (acc1.x + 16.0f * acc2.x)
                   + float(sc8[1]) * (acc1.y * 0.0625f + 16.0f * acc2.y)
                   + float(sc8[4]) * (acc1.z + 16.0f * acc2.z)
                   + float(sc8[5]) * (acc1.w * 0.0625f + 16.0f * acc2.w))
              - dmin * (sumy.x * float(sc8[2]) + sumy.y * float(sc8[3])
                      + sumy.z * float(sc8[6]) + sumy.w * float(sc8[7]));
        y1 += 1024u;
    }
    float tot = simd_sum(sumf);
    if (lane == 0) out[row] = tot;
}

// NSG=2 (64 threads/TG), NR0=2 Q6_K 2-block-parallel matching ggml-metal
kernel void hydroxl_qmatvec_q6k_2blk_nr2_sg2(
    device const uchar* W   [[buffer(0)]],
    device const float* x   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant QMatvecPC& pc  [[buffer(3)]],
    device const uint*  top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    qmatvec_q6k_2blk_nr2_impl<2u>(W, x, out, pc, top_experts, tgid, sg, lane);
}

// NSG=2 (64 threads/TG) IQ4_XS 2-block-parallel (NR0=2 or NR0=4) matching ggml-metal
template <int NR0>
inline void qmatvec_iq4xs_2blk_sg2_impl(
    device const uchar* W,
    device const float* x,
    device float*       out,
    constant QMatvecPC& pc,
    device const uint*  top_experts,
    threadgroup float*  shmem_lut,
    uint tgid, uint tid, uint sg, uint lane)
{
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 2u + sg) * uint(NR0);
    if (row0 >= pc.m_rows) return;
    device const uchar* rp[NR0];
    bool has_r[NR0];
    float acc[NR0];
    rp[0] = compute_matvec_row_ptr(W, pc, top_experts, row0);
    has_r[0] = true;
    acc[0] = 0.0f;
    for (int r = 1; r < NR0; ++r) {
        has_r[r] = (row0 + uint(r) < pc.m_rows);
        rp[r] = has_r[r] ? (rp[0] + ulong(r) * pc.row_bytes) : rp[0];
        acc[r] = 0.0f;
    }

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4;
    uint it = lane & 15u;
    uint ib = it >> 1;
    uint il = it & 1u;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        for (int r = 0; r < NR0; ++r) {
            if (!has_r[r]) continue;
            device const uchar* blk = rp[r] + off;
            uint q0 = read_u32_a(rp[r] + qoff);
            uint q1 = read_u32_a(rp[r] + qoff + 4ul);
            float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                    + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            acc[r] += (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
        }
        yb += 512u;
    }
    for (int r = 0; r < NR0; ++r) {
        if (has_r[r]) {
            float t = simd_sum(acc[r]);
            if (lane == 0) out[row0 + uint(r)] = t;
        }
    }
}

// Q4_K, one row per SIMD group. A lane covers 32 weights of every fourth block: 8 of each of four sub-blocks.
kernel void hydroxl_qmatvec_q4k_4blk_sg2(
    device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]], device const uint* top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid * 2u + sg;
    if (row >= pc.m_rows) return;
    device const uchar* p = compute_matvec_row_ptr(W, pc, top_experts, row);
    const uint nb = pc.k_cols >> 8;
    const uint first = lane >> 3, half64 = (lane >> 2) & 1u, part = lane & 3u;
    device const float4* y = reinterpret_cast<device const float4*>(x + first * 256u + 64u * half64 + 8u * part);
    p += first * 144u;
    float sum = 0.0f;
    for (uint b = first; b < nb; b += 4u) {
        float4 a0 = y[0], a1 = y[1], b0 = y[8], b1 = y[9], c0 = y[32], c1 = y[33], d0 = y[40], d1 = y[41];
        float4 sums = float4(dot(a0 + a1, float4(1.0f)), dot(b0 + b1, float4(1.0f)),
                             dot(c0 + c1, float4(1.0f)), dot(d0 + d1, float4(1.0f)));
        // header: d, dmin (half each), then twelve bytes with eight 6-bit scales and eight 6-bit minimums
        device const ushort* h = reinterpret_cast<device const ushort*>(p + 4) + half64;
        ushort h0 = h[0], h2 = h[2], h4 = h[4];
        uchar4 scales = as_type<uchar4>(ushort2(h0 & 0x3f3f, (h4 & 0x0f0f) | ((h0 & 0xc0c0) >> 2)));
        uchar4 mins   = as_type<uchar4>(ushort2(h2 & 0x3f3f, ((h4 >> 4) & 0x0f0f) | ((h2 & 0xc0c0) >> 2)));
        device const uint* q = reinterpret_cast<device const uint*>(p + 16) + 8u * half64 + 2u * part;
        uint q0 = q[0], q1 = q[1], q2 = q[16], q3 = q[17];
        #define LOW(v)  float4(as_type<uchar4>((v) & 0x0f0f0f0fu))
        #define HIGH(v) float4(as_type<uchar4>(((v) >> 4) & 0x0f0f0f0fu))
        float4 dots = float4(dot(a0, LOW(q0)) + dot(a1, LOW(q1)), dot(b0, HIGH(q0)) + dot(b1, HIGH(q1)),
                             dot(c0, LOW(q2)) + dot(c1, LOW(q3)), dot(d0, HIGH(q2)) + dot(d1, HIGH(q3)));
        #undef LOW
        #undef HIGH
        half2 d = *reinterpret_cast<device const half2*>(p);
        sum += float(d.x) * dot(dots, float4(scales)) - float(d.y) * dot(sums, float4(mins));
        y += 256;
        p += 576u;
    }
    float total = simd_sum(sum);
    if (lane == 0) out[row] = total;
}

kernel void hydroxl_qmatvec_iq4xs_2blk_nr2_sg2(
    device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]], device const uint* top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    qmatvec_iq4xs_2blk_sg2_impl<2>(W, x, out, pc, top_experts, shmem_lut, tgid, tid, sg, lane);
}

kernel void hydroxl_qmatvec_iq4xs_2blk_nr4_sg2(
    device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]], device float* out [[buffer(2)]],
    constant QMatvecPC& pc [[buffer(3)]], device const uint* top_experts [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    qmatvec_iq4xs_2blk_sg2_impl<4>(W, x, out, pc, top_experts, shmem_lut, tgid, tid, sg, lane);
}

// NSG=2 (64 threads/TG) MoE IQ4_XS 2-block gate+up+SwiGLU (matches ggml-metal N_SG_IQ4_XS=2)
kernel void hydroxl_moe_decode_gate_up_swiglu_iq4xs_2blk_sg2(
    device const uchar*     W_gate      [[buffer(0)]],
    device const float*     x           [[buffer(1)]],
    device float*           moe_act     [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeDecodeFusedPC& pc       [[buffer(4)]],
    device const uchar*     W_up        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid2.x < 16u) shmem_lut[tid2.x] = float(kValuesIQ4NL[tid2.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 2u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.n_ff) return;
    bool has1 = (row0 + 1u < pc.n_ff);
    uint eid = top_experts[slot];
    ulong es = ulong(eid) * pc.slice_bytes;
    device const uchar* g0 = W_gate + pc.gate_offset + es + ulong(row0) * pc.gate_row_bytes;
    device const uchar* g1 = has1 ? (g0 + pc.gate_row_bytes) : g0;
    device const uchar* u0 = W_up   + pc.up_offset   + es + ulong(row0) * pc.up_row_bytes;
    device const uchar* u1 = has1 ? (u0 + pc.up_row_bytes) : u0;

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4, it = lane & 15u, ib = it >> 1, il = it & 1u;
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        auto acc = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + off;
            uint q0 = read_u32_a(rp + qoff), q1 = read_u32_a(rp + qoff + 4ul);
            float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                    + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
        };
        ga0 += acc(g0); ua0 += acc(u0);
        if (has1) { ga1 += acc(g1); ua1 += acc(u1); }
        yb += 512u;
    }
    float gt0 = simd_sum(ga0), ut0 = simd_sum(ua0);
    float gt1 = has1 ? simd_sum(ga1) : 0.0f;
    float ut1 = has1 ? simd_sum(ua1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.n_ff);
        moe_act[base + row0] = (gt0 / (1.0f + exp(-gt0))) * ut0;
        if (has1) moe_act[base + row0 + 1u] = (gt1 / (1.0f + exp(-gt1))) * ut1;
    }
}

// NSG=2 (64 threads/TG) MoE IQ4_XS 2-block down
kernel void hydroxl_moe_decode_down_iq4xs_2blk_sg2(
    device const uchar*     W           [[buffer(0)]],
    device const float*     moe_act     [[buffer(1)]],
    device float*           moe_out     [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid2.x < 16u) shmem_lut[tid2.x] = float(kValuesIQ4NL[tid2.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 2u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint eid = top_experts[slot];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
    device const float* x = moe_act + ulong(slot) * ulong(pc.k_cols);

    uint nb = pc.k_cols >> 8;
    uint ix = lane >> 4, it = lane & 15u, ib = it >> 1, il = it & 1u;
    float a0 = 0.0f, a1 = 0.0f;
    device const float* yb = x + ix * 256u + ib * 32u + il * 8u;
    for (uint ibl = ix; ibl < nb; ibl += 2u) {
        device const float4* y4 = reinterpret_cast<device const float4*>(yb);
        float4 yl0 = y4[0], yl1 = y4[4], yl2 = y4[1], yl3 = y4[5];
        ulong off = ulong(ibl) * 136ul;
        ulong qoff = off + 8ul + 16ul * ib + 8ul * il;
        auto acc = [&](device const uchar* rp) -> float {
            device const uchar* blk = rp + off;
            uint q0 = read_u32_a(rp + qoff), q1 = read_u32_a(rp + qoff + 4ul);
            float s = lut_dot4_lo(q0, yl0, shmem_lut) + lut_dot4_hi(q0, yl1, shmem_lut)
                    + lut_dot4_lo(q1, yl2, shmem_lut) + lut_dot4_hi(q1, yl3, shmem_lut);
            ushort sh = read_u16_a(blk + 2u);
            uchar  sl = blk[4u + (ib >> 1)];
            int ls = (int((sl >> (4u * (ib & 1u))) & 0xFu) | (int((sh >> (2u * ib)) & 3u) << 4)) - 32;
            return (float(as_type<half>(read_u16_a(blk))) * float(ls)) * s;
        };
        a0 += acc(r0);
        if (has1) a1 += acc(r1);
        yb += 512u;
    }
    float t0 = simd_sum(a0), t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.m_rows);
        moe_out[base + row0] = t0;
        if (has1) moe_out[base + row0 + 1u] = t1;
    }
}

// NSG=2 (64 threads/TG) MoE IQ4_XS 1-block exact-utilization down (ZERO idle lanes for nb=3!)
kernel void hydroxl_moe_decode_down_iq4xs_1blk_sg2(
    device const uchar*     W           [[buffer(0)]],
    device const float*     moe_act     [[buffer(1)]],
    device float*           moe_out     [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    constant MoeGroupedDownPC& pc       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid2.x < 16u) shmem_lut[tid2.x] = float(kValuesIQ4NL[tid2.x]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid.x * 2u + sg) * 2u;
    uint slot = tgid.y;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint eid = top_experts[slot];
    device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
    device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
    device const float* x = moe_act + ulong(slot) * ulong(pc.k_cols);

    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint ibl = 0u; ibl < nb; ++ibl) {
        device const float* xp = x + ibl * 256u + sub * 32u + r * 4u;
        float4 xlo = *(device const float4*)(xp);
        float4 xhi = *(device const float4*)(xp + 16u);
        ulong off = ulong(ibl) * 136ul;
        a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
        if (has1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
    }
    float t0 = simd_sum(a0), t1 = has1 ? simd_sum(a1) : 0.0f;
    if (lane == 0) {
        ulong base = ulong(slot) * ulong(pc.m_rows);
        moe_out[base + row0] = t0;
        if (has1) moe_out[base + row0 + 1u] = t1;
    }
}

// Deterministic fused MoE IQ4_XS down + weighted reduce into hidden (no stateMoeOut round-trip!)
kernel void hydroxl_moe_decode_down_reduce_iq4xs_sg2(
    device const uchar*     W           [[buffer(0)]],
    device const float*     moe_act     [[buffer(1)]],
    device float*           hidden      [[buffer(2)]],
    device const uint*      top_experts [[buffer(3)]],
    device const float*     top_weights [[buffer(4)]],
    constant MoeGroupedDownPC& pc       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float shmem_lut[16];
    if (tid < 16u) shmem_lut[tid] = float(kValuesIQ4NL[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tgid * 2u + sg) * 2u;
    if (row0 >= pc.m_rows) return;
    bool has1 = (row0 + 1u < pc.m_rows);
    uint nb = pc.k_cols >> 8;
    uint sub = lane >> 2, r = lane & 3u;
    uint k_used = pc.qtype; // repurposed field: k_used passed via pc.qtype
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = 0u; s < k_used; ++s) {
        uint eid = top_experts[s];
        float w = top_weights[s];
        device const uchar* r0 = W + pc.byte_offset + ulong(eid) * pc.slice_bytes + ulong(row0) * pc.row_bytes;
        device const uchar* r1 = has1 ? (r0 + pc.row_bytes) : r0;
        device const float* x = moe_act + ulong(s) * ulong(pc.k_cols);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint ibl = 0u; ibl < nb; ++ibl) {
            device const float* xp = x + ibl * 256u + sub * 32u + r * 4u;
            float4 xlo = *(device const float4*)(xp);
            float4 xhi = *(device const float4*)(xp + 16u);
            ulong off = ulong(ibl) * 136ul;
            a0 += dot_iq4xs_lane_tg(r0 + off, xlo, xhi, sub, r, shmem_lut);
            if (has1) a1 += dot_iq4xs_lane_tg(r1 + off, xlo, xhi, sub, r, shmem_lut);
        }
        tot0 += w * simd_sum(a0);
        if (has1) tot1 += w * simd_sum(a1);
    }
    if (lane == 0) {
        hidden[row0] += tot0;
        if (has1) hidden[row0 + 1u] += tot1;
    }
}

// =========================================================================
// M2.5+ Kernels: GQA-Grouped Split-KV FlashDecoding + GPU Sample Pre-Filter
// =========================================================================
// Cooperative GQA-grouped FlashDecoding Stage 1:
//   - Grid: (n_kv_heads, n_splits, 1), Threads/TG: (gqa_ratio * 32, 1, 1)
//   - Supports gqa_ratio in [2..8], head_dim <= 128, (head_dim % 4) == 0.
//   - Loads K and V ONCE into 4 KB threadgroup SRAM for all gqa_ratio Q heads
//     (8x KV bandwidth reduction on Qwen3-30B-A3B where n_heads=32, n_kv=4!).
//   - Block-wise online softmax with fast::exp2 (1 rescale per tile of gqa_ratio).
kernel void hydroxl_gqa_attention_f16kv_flash_s1(
    device const float*       q       [[buffer(0)]],
    device const half*        k_cache [[buffer(1)]],
    device const half*        v_cache [[buffer(2)]],
    device float*             out     [[buffer(3)]],
    device float*             part_m  [[buffer(4)]],
    device float*             part_l  [[buffer(5)]],
    device float*             part_o  [[buffer(6)]],
    constant AttnF16FlashPC&  pc      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2E = 1.44269504f;
    uint gqa = pc.n_heads / pc.n_kv_heads;
    uint kv_h = tgid.x;
    uint split_idx = tgid.y;
    if (kv_h >= pc.n_kv_heads || sg >= gqa) return;

    uint h = kv_h * gqa + sg;
    uint hd = pc.head_dim;
    uint d4 = lane * 4u;
    bool has0 = (d4 < hd);

    uint active_len = (pc.seq_len > pc.start_t) ? (pc.seq_len - pc.start_t) : 0u;
    uint chunk_t = (active_len + pc.n_splits - 1u) / pc.n_splits;
    uint t_begin = pc.start_t + split_idx * chunk_t;
    uint t_end   = min(pc.seq_len, t_begin + chunk_t);

    if (t_begin >= t_end) {
        if (pc.n_splits == 1u) {
            if (has0) *(device float4*)(out + ulong(h) * ulong(hd) + d4) = float4(0.0f);
        } else {
            ulong slot = ulong(h) * ulong(pc.n_splits) + ulong(split_idx);
            if (lane == 0) {
                part_m[slot] = -INFINITY;
                part_l[slot] = 0.0f;
            }
            if (has0) *(device float4*)(part_o + slot * ulong(hd) + d4) = float4(0.0f);
        }
        return;
    }

    ulong layer_stride = ulong(pc.n_kv_heads) * ulong(pc.max_seq_len) * ulong(hd);
    ulong kv_base = ulong(pc.layer_idx) * layer_stride + ulong(kv_h) * ulong(pc.max_seq_len) * ulong(hd);

    float4 q0 = has0 ? *(device const float4*)(q + ulong(h) * ulong(hd) + d4) : float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    float4 acc0 = float4(0.0f);

    threadgroup half4 k_tile[8][32];
    threadgroup half4 v_tile[8][32];

    for (uint t0 = t_begin; t0 < t_end; t0 += gqa) {
        uint n_valid = min(gqa, t_end - t0);
        uint t_load = t0 + sg;
        if (t_load < t_end && has0) {
            ulong row_off = kv_base + ulong(t_load) * ulong(hd) + d4;
            k_tile[sg][lane] = *(device const half4*)(k_cache + row_off);
            v_tile[sg][lane] = *(device const half4*)(v_cache + row_off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores_u[8];
        float tile_max = -INFINITY;
        for (uint u = 0u; u < n_valid; ++u) {
            float p_dot = has0 ? dot(q0, float4(k_tile[u][lane])) : 0.0f;
            float s = simd_sum(p_dot) * pc.scale;
            if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
            scores_u[u] = s;
            tile_max = max(tile_max, s);
        }

        float nm = max(m, tile_max);
        float alpha = (m == -INFINITY) ? 0.0f : fast::exp2((m - nm) * kLog2E);
        l *= alpha;
        acc0 *= alpha;
        for (uint u = 0u; u < n_valid; ++u) {
            float p = fast::exp2((scores_u[u] - nm) * kLog2E);
            l += p;
            if (has0) acc0 += p * float4(v_tile[u][lane]);
        }
        m = nm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (pc.n_splits == 1u) {
        float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (has0) *(device float4*)(out + ulong(h) * ulong(hd) + d4) = acc0 * inv;
    } else {
        ulong slot = ulong(h) * ulong(pc.n_splits) + ulong(split_idx);
        if (lane == 0) {
            part_m[slot] = m;
            part_l[slot] = l;
        }
        if (has0) *(device float4*)(part_o + slot * ulong(hd) + d4) = acc0;
    }
}

kernel void hydroxl_gqa_attention_f16kv_flash_s2(
    device const float*       part_m [[buffer(0)]],
    device const float*       part_l [[buffer(1)]],
    device const float*       part_o [[buffer(2)]],
    device float*             out    [[buffer(3)]],
    constant AttnF16FlashPC&  pc     [[buffer(4)]],
    uint h    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2E = 1.44269504f;
    if (h >= pc.n_heads) return;
    uint hd = pc.head_dim;
    uint d4 = lane * 4u;
    bool has0 = (d4 < hd);

    ulong base = ulong(h) * ulong(pc.n_splits);
    float gm = -INFINITY;
    for (uint s = 0u; s < pc.n_splits; ++s) {
        gm = max(gm, part_m[base + s]);
    }
    if (gm == -INFINITY) {
        if (has0) *(device float4*)(out + ulong(h) * ulong(hd) + d4) = float4(0.0f);
        return;
    }

    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < pc.n_splits; ++s) {
        float ls = part_l[base + s];
        if (ls > 0.0f) {
            float w = fast::exp2((part_m[base + s] - gm) * kLog2E);
            gl += ls * w;
            if (has0) {
                float4 os = *(device const float4*)(part_o + (base + s) * ulong(hd) + d4);
                acc += os * w;
            }
        }
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    if (has0) *(device float4*)(out + ulong(h) * ulong(hd) + d4) = acc * inv;
}

struct AttnDecodePC {
    uint  seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, layer_idx;
    uint  heads;      // query heads per threadgroup; they share a key/value head
    uint  parts;      // SIMD groups per query head
    uint  n_splits;   // threadgroups per query head; above 1, hydroxl_gqa_attention_f16kv_flash_s2 adds them up
    uint  neox, has_q_norm, has_k_norm, has_q_bias, has_k_bias, has_v_bias;
    float eps, scale, softcap;
};

// Four elements per lane of a head's query or key: bias, normalisation, rotation.
inline float4 head_rotated(device const float* vec, device const float* bias, bool has_bias, device const float* norm,
                           bool has_norm, device const float* frequency, constant AttnDecodePC& pc, uint d, bool has) {
    const uint hd = pc.head_dim, half_rot = hd >> 1;
    const uint other = d < half_rot ? d + half_rot : d - half_rot;  // NeoX: element i turns with i + hd/2
    float4 a = *reinterpret_cast<device const float4*>(vec + d), b = *reinterpret_cast<device const float4*>(vec + other);
    if (has_bias) {
        a += *reinterpret_cast<device const float4*>(bias + d);
        b += *reinterpret_cast<device const float4*>(bias + other);
    }
    if (has_norm) {
        const float inv = rsqrt(simd_sum(has ? dot(a, a) : 0.0f) / float(hd) + pc.eps);
        a *= inv * *reinterpret_cast<device const float4*>(norm + d);
        b *= inv * *reinterpret_cast<device const float4*>(norm + other);
    }
    const float pos = float(pc.seq_len - 1u);
    if (pc.neox != 0u) {
        const bool low = d < half_rot;
        const float4 angle = pos * *reinterpret_cast<device const float4*>(frequency + (low ? d : other));
        const float4 c = cos(angle), s = sin(angle);
        return low ? a * c - b * s : b * s + a * c;
    }
    const float2 angle = pos * *reinterpret_cast<device const float2*>(frequency + (d >> 1));
    const float2 c = cos(angle), s = sin(angle);
    return float4(a.x * c.x - a.y * s.x, a.x * s.x + a.y * c.x, a.z * c.y - a.w * s.y, a.z * s.y + a.w * c.y);
}

// Decoding one token: rotate queries and key, store key and value, attend. A SIMD group takes one query head and a
// part of the context. Needs head_dim <= 128, a multiple of 8, and a rotation over the whole head.
kernel void hydroxl_attention_decode(
    device const float* q       [[buffer(0)]],
    device const float* k       [[buffer(1)]],
    device const float* v       [[buffer(2)]],
    device const float* q_norm  [[buffer(3)]],
    device const float* k_norm  [[buffer(4)]],
    device const float* q_bias  [[buffer(5)]],
    device const float* k_bias  [[buffer(6)]],
    device const float* v_bias  [[buffer(7)]],
    device half*        k_cache [[buffer(8)]],
    device half*        v_cache [[buffer(9)]],
    constant AttnDecodePC& pc   [[buffer(10)]],
    device const float* frequency [[buffer(11)]],
    device float*       out     [[buffer(12)]],
    device float*       part_m  [[buffer(13)]],
    device float*       part_l  [[buffer(14)]],
    device float*       part_o  [[buffer(15)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kLog2E = 1.44269504f, kNone = -1e30f;
    threadgroup float  tm[32], tl[32];
    threadgroup float4 to[32][32];
    const uint hd = pc.head_dim, mine = sg % pc.heads, part = sg / pc.heads;
    const uint h = tg.x * pc.heads + mine, kv = h / (pc.n_heads / pc.n_kv_heads), pos = pc.seq_len - 1u;
    const bool has = lane * 4u < hd;
    const uint d = has ? lane * 4u : 0u;

    float4 qr = head_rotated(q + h * hd, q_bias + h * hd, pc.has_q_bias != 0u, q_norm, pc.has_q_norm != 0u,
                             frequency, pc, d, has);
    if (!has) qr = 0.0f;

    const uint slices = pc.parts * pc.n_splits, length = pc.seq_len - pc.start_t;
    const uint chunk = (length + slices - 1u) / slices;
    uint t = min(pc.seq_len, pc.start_t + (tg.y * pc.parts + part) * chunk);
    const uint end = min(pc.seq_len, t + chunk);
    const bool newest = t < end && end == pc.seq_len;
    const uint stop = newest ? pos : end;
    const ulong base = ulong(hd) * ulong(pc.max_seq_len) * (ulong(pc.layer_idx) * ulong(pc.n_kv_heads) + kv);
    const uint stride = hd >> 2;

    float m = kNone, l = 0.0f;
    float4 acc = 0.0f;
    device const half4* K = reinterpret_cast<device const half4*>(k_cache + base + ulong(t) * hd + d);
    device const half4* V = reinterpret_cast<device const half4*>(v_cache + base + ulong(t) * hd + d);
    for (; t + 4u <= stop; t += 4u, K += 4u * stride, V += 4u * stride) {
        float4 s = simd_sum(float4(dot(qr, float4(K[0])), dot(qr, float4(K[stride])), dot(qr, float4(K[2u * stride])),
                                   dot(qr, float4(K[3u * stride])))) * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
        const float top = max(m, max(max(s.x, s.y), max(s.z, s.w)));
        const float keep = exp2((m - top) * kLog2E);
        const float4 p = exp2((s - top) * kLog2E);
        l = l * keep + p.x + p.y + p.z + p.w;
        acc = acc * keep + p.x * float4(V[0]) + p.y * float4(V[stride]) + p.z * float4(V[2u * stride]) + p.w * float4(V[3u * stride]);
        m = top;
    }
    auto attend = [&](float4 key, float4 value) {
        float s = simd_sum(dot(qr, key)) * pc.scale;
        if (pc.softcap > 0.0f) s = safe_tanh(s / pc.softcap) * pc.softcap;
        const float top = max(m, s), keep = exp2((m - top) * kLog2E), p = exp2((s - top) * kLog2E);
        l = l * keep + p;
        acc = acc * keep + p * value;
        m = top;
    };
    for (; t < stop; ++t, K += stride, V += stride) attend(float4(K[0]), float4(V[0]));
    if (newest) {
        const half4 key = half4(head_rotated(k + kv * hd, k_bias + kv * hd, pc.has_k_bias != 0u, k_norm, pc.has_k_norm != 0u,
                                             frequency, pc, d, has));
        float4 value = *reinterpret_cast<device const float4*>(v + kv * hd + d);
        if (pc.has_v_bias != 0u) value += *reinterpret_cast<device const float4*>(v_bias + kv * hd + d);
        if (has && h % (pc.n_heads / pc.n_kv_heads) == 0u) {
            const ulong at = base + ulong(pos) * hd + d;
            *reinterpret_cast<device half4*>(k_cache + at) = key;
            *reinterpret_cast<device half4*>(v_cache + at) = half4(value);
        }
        attend(float4(key), float4(half4(value)));
    }

    if (pc.parts > 1u) {
        if (lane == 0) { tm[sg] = m; tl[sg] = l; }
        to[sg][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part != 0u) return;
        for (uint i = 1u; i < pc.parts; ++i) m = max(m, tm[i * pc.heads + mine]);
        l = 0.0f;
        acc = 0.0f;
        for (uint i = 0u; i < pc.parts; ++i) {
            const uint o = i * pc.heads + mine;
            const float w = tl[o] > 0.0f ? exp2((tm[o] - m) * kLog2E) : 0.0f;
            l += tl[o] * w;
            acc += to[o][lane] * w;
        }
    }
    if (pc.n_splits == 1u) {
        if (has) *reinterpret_cast<device float4*>(out + h * hd + d) = acc / l;
    } else {
        const uint slot = h * pc.n_splits + tg.y;
        if (lane == 0) { part_m[slot] = m; part_l[slot] = l; }
        if (has) *reinterpret_cast<device float4*>(part_o + slot * hd + d) = acc;
    }
}

kernel void hydroxl_apply_repeat_penalty_f32(
    device float*              logits        [[buffer(0)]],
    device const uint*         recent_tokens [[buffer(1)]],
    constant RepeatPenaltyPC&  pc            [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid >= pc.n_recent || pc.repeat_penalty == 1.0f) return;
    uint idx = recent_tokens[tid];
    if (idx < pc.vocab_size) {
        float v = logits[idx];
        if (isfinite(v)) {
            logits[idx] = (v > 0.0f) ? (v / pc.repeat_penalty) : (v * pc.repeat_penalty);
        }
    }
}

kernel void hydroxl_argmax_val_stage2(
    device const float* partial_val [[buffer(0)]],
    device const uint*  partial_idx [[buffer(1)]],
    device uint*        best_token  [[buffer(2)]],
    device float*       best_val    [[buffer(3)]],
    device uint*        cand_count  [[buffer(4)]],
    constant ArgmaxPC&  pc          [[buffer(5)]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float tv[128];
    threadgroup uint  ti[128];
    float bv = (tid < pc.n) ? partial_val[tid] : -INFINITY;
    uint  bi = (tid < pc.n) ? partial_idx[tid] : 0u;
    tv[tid] = bv;
    ti[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float rv = tv[tid + s];
            uint  ri = ti[tid + s];
            if (rv > tv[tid] || (rv == tv[tid] && ri < ti[tid])) {
                tv[tid] = rv;
                ti[tid] = ri;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        best_token[0] = ti[0];
        best_val[0]   = tv[0];
        cand_count[0] = 0u;
    }
}

kernel void hydroxl_filter_logits_f32(
    device const float*      logits     [[buffer(0)]],
    device const float*      best_val   [[buffer(1)]],
    device atomic_uint*      cand_count [[buffer(2)]],
    device float*            cand_vals  [[buffer(3)]],
    device uint*             cand_idxs  [[buffer(4)]],
    constant FilterLogitsPC& pc         [[buffer(5)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint n_tg    [[threadgroups_per_grid]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    float bmax = best_val[0];
    if (!isfinite(bmax)) return;
    float thresh = bmax - pc.margin;
    uint stride = n_tg * tg_size;
    for (uint i = tgid * tg_size + tid; i < pc.vocab_size; i += stride) {
        float v = logits[i];
        if (isfinite(v) && v >= thresh) {
            uint slot = atomic_fetch_add_explicit(cand_count, 1u, memory_order_relaxed);
            if (slot < pc.max_candidates) {
                cand_vals[slot] = v;
                cand_idxs[slot] = i;
            }
        }
    }
}
)";


// =========================================================================
// Host-Side Constant Parameter Structs (byte-for-byte MSL layout match)
// =========================================================================
struct MatvecPC          { uint32_t m_rows, k_cols; };
struct RmsPC             { uint32_t n; float eps; };
struct ElemPC            { uint32_t n, op_type; float scale; };
struct SoftmaxPC         { uint32_t n; };
struct QMatvecPC         {
    uint64_t byte_offset, row_bytes, slice_bytes;
    uint32_t m_rows, k_cols, qtype, expert_slot;
};
struct QMatmulPC         {
    uint64_t byte_offset, row_bytes;
    uint32_t m_rows, k_cols, qtype, batch_n;
};
struct EmbedPC           {
    uint64_t byte_offset, row_bytes;
    uint32_t token_id, n_embd, qtype;
    float    embd_scale;
};
struct EmbedBatchPC      {
    uint64_t byte_offset, row_bytes;
    uint32_t n_tokens, n_embd, qtype;
    float    embd_scale;
};
struct RmsBatchPC        { uint32_t n, batch_n; float eps; };
struct QkNormRopeKVPC    {
    uint32_t n_heads, n_kv_heads, head_dim, rope_dim, max_seq_len, pos, neox;
    uint32_t has_q_norm, has_k_norm, has_q_bias, has_k_bias, has_v_bias;
    float    eps, rope_base, rope_scale;
    uint32_t layer_idx;
};
struct AttnDecodePC      {
    uint32_t seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, layer_idx, heads, parts, n_splits;
    uint32_t neox, has_q_norm, has_k_norm, has_q_bias, has_k_bias, has_v_bias;
    float    eps, scale, softcap;
};
struct AttnF16PC         {
    uint32_t seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, layer_idx;
    float    scale, softcap;
};
struct AttnF16BatchPC    {
    uint32_t start_pos, batch_n, sliding_window, n_heads, n_kv_heads;
    uint32_t head_dim, max_seq_len, layer_idx;
    float    scale, softcap;
};
struct AttnF16FlashPC    {
    uint32_t seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, layer_idx, n_splits;
    float    scale, softcap;
};
struct RepeatPenaltyPC   { uint32_t vocab_size, n_recent; float repeat_penalty; };
struct FilterLogitsPC    { uint32_t vocab_size; float margin; uint32_t max_candidates; };
struct RouteTopKPC       { uint32_t n_experts, k_used, norm_weights; float weight_scale; };
struct MoeAccumPC        { uint32_t n, slot, zero_init; };
struct MoeDecodeFusedPC  {
    uint64_t gate_offset, up_offset, slice_bytes, gate_row_bytes, up_row_bytes;
    uint32_t n_ff, k_cols, gate_qtype, up_qtype;
};
struct MoeDecodeReducePC { uint32_t n_embd, k_used; };
struct MoeGroupBuildPC   { uint32_t batch_n, k_used, n_experts; };
struct MoeGroupedFusedPC {
    uint64_t gate_offset, up_offset, slice_bytes, gate_row_bytes, up_row_bytes;
    uint32_t n_ff, k_cols, gate_qtype, up_qtype, act_op;
};
struct MoeGroupedDownPC  {
    uint64_t byte_offset, slice_bytes, row_bytes;
    uint32_t m_rows, k_cols, qtype;
};
struct MoeReduceRmsPC  { uint32_t n_embd, k_used; float eps; };
struct ArgmaxPC          { uint32_t n; };
struct FusedQkvPC        {
    uint64_t q_off, q_row_bytes;
    uint64_t k_off, k_row_bytes;
    uint64_t v_off, v_row_bytes;
    uint32_t m_q, m_k, m_v, k_cols;
    uint32_t tg_q, tg_k;
};

struct MappedQuantEntry {
    QuantTensorView view;
    id<MTLBuffer>   buf = nil;
    uint64_t        buf_offset = 0;
};

struct UploadedF32Entry {
    id<MTLBuffer> buf = nil;
    uint32_t      count = 0;
};

struct F32Binding {
    id<MTLBuffer> buf = nil;
    uint32_t      count = 0;
    bool          valid = false;
};

struct QuantBinding {
    id<MTLBuffer> buf = nil;
    uint64_t      byte_offset = 0;
    uint64_t      row_bytes = 0;
    uint64_t      slice_bytes = 0;
    uint32_t      rows = 0;
    uint32_t      cols = 0;
    uint32_t      n_slices = 1;
    GGMLType      type = GGMLType::UNKNOWN;
    bool          valid = false;
};

struct ResolvedMatvecPlan {
    id<MTLComputePipelineState> pso = nil;
    uint32_t    rows_per_tg = 4;
    uint32_t    tg_threads  = 128;
    uint32_t    n_tg        = 1;
    uint32_t    m_rows      = 0;
    uint32_t    k_cols      = 0;
    uint32_t    qtype       = 0;
    const char* kernel_name = "";
    const char* reason      = "";
};

struct LayerBindings {
    F32Binding   attn_norm, ffn_norm, post_attn_norm, post_ffn_norm;
    F32Binding   attn_q_norm, attn_k_norm, attn_q_bias, attn_k_bias, attn_v_bias;
    F32Binding   ffn_gate_inp;
    QuantBinding attn_q, attn_k, attn_v, attn_output;
    QuantBinding ffn_gate, ffn_up, ffn_down;
    QuantBinding ffn_gate_exps, ffn_up_exps, ffn_down_exps;

    // M1.1: Pre-resolved matvec dispatch plans (zero KernelSelector calls on hot path)
    ResolvedMatvecPlan plan_q, plan_k, plan_v, plan_out;
    ResolvedMatvecPlan plan_ffn_gate, plan_ffn_up, plan_ffn_down;
    ResolvedMatvecPlan plan_router;
    bool combined = false;  ///< one token: the products take norms and sums along (MetalProjections)
};

inline const char* ggmlTypeShortName(GGMLType t) {
    return toString(t);
}

} // namespace

struct MetalTensorOps::Impl {
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      library = nil;
    id                  residencySet = nil;

    // Basic Phase 36 pipelines
    id<MTLComputePipelineState> psoMatvec   = nil;
    id<MTLComputePipelineState> psoRmsnorm  = nil;
    id<MTLComputePipelineState> psoElemwise = nil;
    id<MTLComputePipelineState> psoSoftmax  = nil;

    // Quantized matvec (decode / B=1) pipelines
    id<MTLComputePipelineState> psoQMatvecScalar  = nil;
    id<MTLComputePipelineState> psoQMatvecIQ4XS   = nil;
    id<MTLComputePipelineState> psoQMatvecQ4K     = nil;
    id<MTLComputePipelineState> psoQMatvecQ5K     = nil;
    id<MTLComputePipelineState> psoQMatvecQ6K     = nil; // Note: 8 rows/TG, 256 threads!
    id<MTLComputePipelineState> psoQMatvecQ8_0    = nil;
    id<MTLComputePipelineState> psoQMatvecQ4NL    = nil;
    id<MTLComputePipelineState> psoQMatvecGeneric = nil;

    // Batched quantized matmul (prefill, TILE_T=8) pipelines
    id<MTLComputePipelineState> psoQMatmulIQ4XS   = nil;
    id<MTLComputePipelineState> psoQMatmulQ5K     = nil;
    id<MTLComputePipelineState> psoQMatmulQ4K     = nil;
    id<MTLComputePipelineState> psoQMatmulGeneric = nil;

    // Transformer single-token & batched kernels
    id<MTLComputePipelineState> psoEmbed            = nil;
    id<MTLComputePipelineState> psoEmbedBatch       = nil;
    id<MTLComputePipelineState> psoRmsSimd          = nil;
    id<MTLComputePipelineState> psoRmsSimdBatch     = nil;
    id<MTLComputePipelineState> psoQkNormRopeKV     = nil;
    id<MTLComputePipelineState> psoQkNormRopeKVB    = nil;
    id<MTLComputePipelineState> psoAttnDecode       = nil;
    id<MTLComputePipelineState> psoAttnF16          = nil;
    id<MTLComputePipelineState> psoAttnF16Batch     = nil;
    id<MTLComputePipelineState> psoMoeRoute         = nil;
    id<MTLComputePipelineState> psoMoeRouteBatch    = nil;
    id<MTLComputePipelineState> psoMoeAccum         = nil;
    id<MTLComputePipelineState> psoMoeDecodeGateUp  = nil;
    id<MTLComputePipelineState> psoMoeDecodeDown    = nil;
    id<MTLComputePipelineState> psoMoeDecodeReduce  = nil;
    id<MTLComputePipelineState> psoMoeBuildGroups   = nil;
    id<MTLComputePipelineState> psoMoeGroupedGateUp = nil;
    id<MTLComputePipelineState> psoMoeGroupedDown   = nil;
    id<MTLComputePipelineState> psoMoeBatchReduce   = nil;
    id<MTLComputePipelineState> psoArgmaxF32        = nil;

    // Phase 39 optimized pipelines
    id<MTLComputePipelineState> psoQMatvecIQ4XSNr2    = nil;
    id<MTLComputePipelineState> psoQMatvecIQ4XSNr4    = nil;
    id<MTLComputePipelineState> psoQMatvecQ8_0Nr2     = nil;
    id<MTLComputePipelineState> psoQMatvecQ4KNr2      = nil;
    id<MTLComputePipelineState> psoQMatvecQ5KNr2      = nil;
    id<MTLComputePipelineState> psoQMatvecQ6KNr2      = nil;
    id<MTLComputePipelineState> psoMatvecF32Nr4       = nil;
    id<MTLComputePipelineState> psoMoeRouteWarp32     = nil;
    id<MTLComputePipelineState> psoMoeRouteWarp32B    = nil;
    id<MTLComputePipelineState> psoMoeDecodeGateUpNr2 = nil;
    id<MTLComputePipelineState> psoMoeDecodeDownNr2   = nil;
    id<MTLComputePipelineState> psoMoeBuildGroupsPar  = nil;
    id<MTLComputePipelineState> psoMoeGroupedGateUp8  = nil;
    id<MTLComputePipelineState> psoMoeGroupedDown8    = nil;
    id<MTLComputePipelineState> psoAttnF16Online      = nil;
    id<MTLComputePipelineState> psoAttnF16OnlineB     = nil;
    id<MTLComputePipelineState> psoResRmsSimd         = nil;
    id<MTLComputePipelineState> psoResRmsSimdB        = nil;
    id<MTLComputePipelineState> psoResRmsWide         = nil;
    id<MTLComputePipelineState> psoMoeReduceRmsWide   = nil;
    id<MTLComputePipelineState> psoMoeGateUpRow       = nil;
    id<MTLComputePipelineState> psoMoeDownRow4        = nil;
    id<MTLComputePipelineState> psoQMatvecQ8_0Nr4     = nil;
    id<MTLComputePipelineState> psoQMatvecQ4KNr4      = nil;
    id<MTLComputePipelineState> psoQMatvecQ5KNr4      = nil;
    id<MTLComputePipelineState> psoMoeDecodeGateUpNr4 = nil;
    id<MTLComputePipelineState> psoMoeDecodeDownNr4   = nil;
    id<MTLComputePipelineState> psoMoeGroupedGateUpMma = nil;
    id<MTLComputePipelineState> psoMoeGroupedDownMma   = nil;
    id<MTLComputePipelineState> psoMoeReduceRmsSimd    = nil;
    id<MTLComputePipelineState> psoMoeBatchReduceRms   = nil;
    id<MTLComputePipelineState> psoQMatmulQ8_0        = nil;
    id<MTLComputePipelineState> psoQMatmulMma64x32    = nil;

    // M2 Multi-block ILP PSOs + A/B toggles
    id<MTLComputePipelineState> psoQMatvecIQ4XS2BlkNr2 = nil;
    id<MTLComputePipelineState> psoQMatvecIQ4XS2BlkNr4 = nil;
    id<MTLComputePipelineState> psoMoeGateUpIQ4XS2Blk  = nil;
    id<MTLComputePipelineState> psoMoeDownIQ4XS2Blk    = nil;
    id<MTLComputePipelineState> psoQMatvecQ5K4BlkNr1   = nil;
    id<MTLComputePipelineState> psoQMatvecQ5K4BlkNr2   = nil;
    id<MTLComputePipelineState> psoQMatvecQ6K2BlkSg4   = nil;
    id<MTLComputePipelineState> psoQMatvecQ6K2BlkSg8   = nil;
    id<MTLComputePipelineState> psoQMatvecQ8_0VecNr1   = nil;
    id<MTLComputePipelineState> psoRouterHiOcc         = nil;
    id<MTLComputePipelineState> psoQkvFused            = nil;

    bool m2Iq4xs  = false;
    bool m2MoeIq4 = false;
    bool m2Q5k    = false;
    int  m2Q5kNr  = 1;
    bool m2Q6k    = false;
    int  m2Q6kSg  = 8;
    bool m2Q8     = false;
    bool m2Router = false;
    bool m2Fqkv   = false;

    // M2.5 PSOs + A/B toggles
    id<MTLComputePipelineState> psoArgmaxStage1            = nil;
    id<MTLComputePipelineState> psoArgmaxStage2            = nil;
    id<MTLComputePipelineState> psoRouterSplitKNr2         = nil;
    id<MTLComputePipelineState> psoQMatvecQ8_0SplitKNr2    = nil;
    id<MTLComputePipelineState> psoQMatvecQ5K4BlkNr1Sg2    = nil;
    id<MTLComputePipelineState> psoQMatvecQ6K2BlkNr2Sg2    = nil;
    id<MTLComputePipelineState> psoQMatvecQ4K4BlkSg2       = nil;
    id<MTLComputePipelineState> psoQMatvecIQ4XS2BlkNr2Sg2  = nil;
    id<MTLComputePipelineState> psoQMatvecIQ4XS2BlkNr4Sg2  = nil;
    id<MTLComputePipelineState> psoMoeGateUpIQ4XS2BlkSg2   = nil;
    id<MTLComputePipelineState> psoMoeDownIQ4XS2BlkSg2     = nil;
    id<MTLComputePipelineState> psoMoeDownIQ4XS1BlkSg2     = nil;
    id<MTLComputePipelineState> psoMoeDownReduceIQ4XSSg2   = nil;
    // M2.5+ FlashDecoding GQA + GPU sample pre-filter PSOs
    id<MTLComputePipelineState> psoAttnF16FlashS1          = nil;
    id<MTLComputePipelineState> psoAttnF16FlashS2          = nil;
    id<MTLComputePipelineState> psoApplyRepeatPenalty      = nil;
    id<MTLComputePipelineState> psoArgmaxValStage2         = nil;
    id<MTLComputePipelineState> psoFilterLogits            = nil;

    bool useUnretainedCb    = true;
    bool useSplitCb         = false;
    uint32_t splitCbLayer   = 6;
    bool useFuseMoeRms      = false;
    bool useOnePassAttention = false;
    bool useCombined = false;
    bool useRunAhead = false;
    /// The pass for the token after the current one, queued while the current one was still running.
    struct Ahead {
        id<MTLCommandBuffer> cb = nil;
        uint32_t pos = 0;
        CFTimeInterval previous_end = 0.0;
    } ahead;
    /// Waits for a queued pass and forgets it. What it wrote lies past the context and is written again when needed.
    void dropAhead() {
        if (ahead.cb != nil) [ahead.cb waitUntilCompleted];
        ahead.cb = nil;
    }
    uint32_t attnHeadsPerGroup = 4;  ///< query heads per threadgroup
    uint32_t attnPartTokens = 64;    ///< tokens per SIMD group up to which a threadgroup takes the whole context
    bool m25MoeRow          = false;
    /// Whether the kernels that read whole words can take these experts.
    static bool tunedIq4Experts(const QuantBinding& qb) {
        return qb.type == GGMLType::IQ4_XS && qb.cols % 256u == 0u && qb.byte_offset % 4u == 0u && qb.slice_bytes % 4u == 0u;
    }
    bool useParArgmax       = false;
    bool useFlashGqa        = true;
    bool useGpuSampleFilter = true;
    bool m25Router          = false;
    bool m25Q8             = false;
    bool m25Q5k            = false;
    bool m25Q6k            = false;
    bool m25Q4k            = false;
    bool m25Iq4xs          = false;
    int  m25Iq4xsNr        = 2;
    bool m25MoeSg2         = false;
    bool m25MoeDownNb3     = false;
    bool m25MoeDownReduce  = false;

    bool        hasSimdgroupMatrix = false;
    std::string lastSelectedKernel;
    std::string lastKernelReason;

    bool        ready = false;
    bool        unifiedMemory = true;
    bool        residencyPinned = false;
    bool        opTraceEnabled = false;
    std::string deviceNameStr;
    std::string lastErr;
    uint64_t    recommendedMaxWorkingSet = 0;

    std::unordered_map<std::string, UploadedF32Entry> tensors;
    std::unordered_map<std::string, MappedQuantEntry> quantTensors;
    std::unordered_map<uint64_t, id<MTLBuffer>>       transientBuffers;
    uint64_t      nextTransientId = 1;
    struct MappedSubBuffer {
        id<MTLBuffer> buf = nil;
        size_t        offset = 0;
        size_t        length = 0;
    };
    const void*   mappedHostPtr = nullptr;
    size_t        mappedHostSize = 0;
    std::vector<MappedSubBuffer> mappedBuffers;

    size_t uploadedF32Bytes = 0;
    size_t kvCacheBytes = 0;
    size_t stateAllocBytes = 0;

    // Persistent Transformer state
    bool         statePrepared = false;
    Qwen2HParams stateHp;
    uint32_t     stateMaxSeq = 0;
    uint32_t     stateBatchCap = 1;
    MetalMatrixUnits units;                  ///< Prompt batches, where the GPU has matrix units
    MetalProjections projections;            ///< Single tokens: products that take norms and sums along
    bool             combinedHead = false;   ///< ... also the one that gives the logits
    id<MTLBuffer> stateMoeGathered = nil;    ///< Inputs of the experts, sorted by expert (units only)

    F32Binding              bindOutputNorm;
    QuantBinding            bindTokenEmbd;
    QuantBinding            bindLmHead;
    ResolvedMatvecPlan      planLmHead;
    std::vector<LayerBindings> layerBindings;
    id<MTLBuffer>           dummyF32 = nil;

    // M1.1: Lightweight fast-path decode summary counters (no heap allocs per token)
    uint64_t fastDecodeTokens = 0;
    uint64_t fastDecodeLayers = 0;
    const char* fastLmHeadKernel = "";
    const char* fastLmHeadReason = "";

    // Single-token (B=1) workspace buffers
    id<MTLBuffer> stateHidden       = nil;
    id<MTLBuffer> stateNormed       = nil;
    id<MTLBuffer> stateQ            = nil;
    id<MTLBuffer> stateK            = nil;
    id<MTLBuffer> stateV            = nil;
    id<MTLBuffer> stateAttnOut      = nil;
    id<MTLBuffer> stateAttnProj     = nil;
    id<MTLBuffer> stateScores       = nil;
    id<MTLBuffer> stateFfnGate      = nil;
    id<MTLBuffer> stateFfnUp        = nil;
    id<MTLBuffer> stateFfnDown      = nil;
    id<MTLBuffer> stateRouterLogits = nil;
    id<MTLBuffer> stateTopExperts   = nil;
    id<MTLBuffer> stateTopWeights   = nil;
    id<MTLBuffer> stateLogits       = nil;
    id<MTLBuffer> stateBestToken    = nil;
    id<MTLBuffer> stateArgmaxVals   = nil;
    id<MTLBuffer> stateArgmaxIdxs   = nil;
    id<MTLBuffer> stateKCache       = nil;
    id<MTLBuffer> stateVCache       = nil;
    // M2.5+ FlashDecoding GQA + GPU sample pre-filter scratch buffers
    id<MTLBuffer> stateRopeFreq     = nil;  ///< turn per position of every pair of a head; two tables if windowed layers have their own
    NSUInteger ropeTableBytes       = 0;
    NSUInteger ropeTable(uint32_t l) const { return stateHp.swa_own_rope && stateHp.isWindowedLayer(l) ? ropeTableBytes : 0u; }
    id<MTLBuffer> stateFlashM       = nil;
    id<MTLBuffer> stateFlashL       = nil;
    id<MTLBuffer> stateFlashO       = nil;
    id<MTLBuffer> stateBestVal      = nil;
    id<MTLBuffer> stateCandCount    = nil;
    id<MTLBuffer> stateCandVals     = nil;
    id<MTLBuffer> stateCandIdxs     = nil;
    id<MTLBuffer> stateRecentTokens = nil;

    // Batched prefill / parallel MoE workspace buffers
    id<MTLBuffer> stateBatchTokens        = nil;
    id<MTLBuffer> stateBatchHidden        = nil;
    id<MTLBuffer> stateBatchNormed        = nil;
    id<MTLBuffer> stateBatchQ             = nil;
    id<MTLBuffer> stateBatchK             = nil;
    id<MTLBuffer> stateBatchV             = nil;
    id<MTLBuffer> stateBatchAttnOut       = nil;
    id<MTLBuffer> stateBatchAttnProj      = nil;
    id<MTLBuffer> stateBatchScores        = nil;
    id<MTLBuffer> stateBatchFfnGate       = nil;
    id<MTLBuffer> stateBatchFfnUp         = nil;
    id<MTLBuffer> stateBatchFfnDown       = nil;
    id<MTLBuffer> stateBatchRouterLogits  = nil;
    id<MTLBuffer> stateBatchTopExperts    = nil;
    id<MTLBuffer> stateBatchTopWeights    = nil;
    id<MTLBuffer> stateBatchExpertCounts  = nil;
    id<MTLBuffer> stateBatchExpertOffsets = nil;
    id<MTLBuffer> stateBatchActiveExperts = nil;
    id<MTLBuffer> stateBatchGroupedTok    = nil;
    id<MTLBuffer> stateBatchTokPairOff    = nil;
    id<MTLBuffer> stateMoeAct             = nil;
    id<MTLBuffer> stateMoeOut             = nil;

    // Telemetry accumulators (reset per generation via resetTelemetry())
    struct OpAccum {
        OpExecutionRecord rec;
    };
    std::vector<OpAccum> opAccums;
    std::unordered_map<std::string, size_t> opAccumIndex;
    uint64_t telemetryCmdBuffers = 0;
    uint64_t telemetryDispatches = 0;
    uint64_t telemetryGpuOpCalls = 0;
    double   telemetryGpuHwMs = 0.0;
    double   telemetryPrefillGpuHwMs = 0.0;
    double   telemetryDecodeGpuHwMs = 0.0;
    double   telemetryHostSyncMs = 0.0;
    bool     telemetryPrefillBatched = false;
    uint32_t telemetryPrefillBatchUsed = 1;
    std::vector<std::string> telemetryActiveQuants;

    id<MTLComputePipelineState> makePso(const char* name, std::string& err) {
        NSString* ns = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:ns];
        if (!fn) {
            err = std::string("Missing MSL kernel function: ") + name;
            return nil;
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) {
            err = std::string("Failed PSO compilation for ") + name + ": " +
                  (error ? std::string([[error localizedDescription] UTF8String]) : "unknown");
            return nil;
        }
        kernelNames[(__bridge const void*)pso] = name;
        return pso;
    }

    /// The kernel that decoding used for a step, for the report.
    enum DecodeStep { kAttention, kChooseExperts, kResidualNorm, kExpertsUp, kExpertsDown, kDecodeSteps };
    std::map<const void*, const char*> kernelNames;
    const char* decodeKernel[kDecodeSteps] = {};
    void use(id<MTLComputeCommandEncoder> enc, DecodeStep step, id<MTLComputePipelineState> pso) {
        [enc setComputePipelineState:pso];
        const auto it = kernelNames.find((__bridge const void*)pso);
        decodeKernel[step] = it != kernelNames.end() ? it->second : "";
    }

    id<MTLBuffer> allocStateBuf(size_t bytes) {
        size_t sz = std::max<size_t>(16, (bytes + 15) & ~size_t(15));
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) stateAllocBytes += sz;
        return b;
    }

    // M1.2: GPU-only private buffers (zero host coherency overhead on Apple Silicon).
    // Respects HETEROACCEL_METAL_PRIVATE=0 for clean A/B benchmarking.
    bool usePrivateState = true;
    bool useConcurrentEnc = true;

    id<MTLBuffer> allocPrivateStateBuf(size_t bytes) {
        size_t sz = std::max<size_t>(16, (bytes + 15) & ~size_t(15));
        MTLResourceOptions opts = usePrivateState ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> b = [device newBufferWithLength:sz options:opts];
        if (b) stateAllocBytes += sz;
        return b;
    }

    void releaseResidencySet() {
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            if (residencySet) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residencySet;
                if (queue) [queue removeResidencySet:rset];
                [rset endResidency];
                [rset removeAllAllocations];
            }
        }
#endif
        residencySet = nil;
        residencyPinned = false;
    }

    void clearTransformerBuffers() {
        dropAhead();
        releaseResidencySet();
        statePrepared = false;
        layerBindings.clear();
        bindOutputNorm = {};
        bindTokenEmbd  = {};
        bindLmHead     = {};
        dummyF32 = nil;

        stateHidden = stateNormed = stateQ = stateK = stateV = nil;
        stateAttnOut = stateAttnProj = stateScores = nil;
        stateFfnGate = stateFfnUp = stateFfnDown = nil;
        stateRouterLogits = stateTopExperts = stateTopWeights = nil;
        stateLogits = stateBestToken = stateArgmaxVals = stateArgmaxIdxs = stateKCache = stateVCache = nil;
        stateFlashM = stateFlashL = stateFlashO = stateRopeFreq = nil;
        stateBestVal = stateCandCount = stateCandVals = stateCandIdxs = stateRecentTokens = nil;

        stateBatchTokens = stateBatchHidden = stateBatchNormed = nil;
        stateBatchQ = stateBatchK = stateBatchV = nil;
        stateBatchAttnOut = stateBatchAttnProj = stateBatchScores = nil;
        stateBatchFfnGate = stateBatchFfnUp = stateBatchFfnDown = nil;
        stateBatchRouterLogits = stateBatchTopExperts = stateBatchTopWeights = nil;
        stateBatchExpertCounts = stateBatchExpertOffsets = stateBatchActiveExperts = nil;
        stateBatchGroupedTok = stateBatchTokPairOff = nil;
        stateMoeAct = stateMoeOut = stateMoeGathered = nil;

        kvCacheBytes = 0;
        stateAllocBytes = 0;
    }

    void recordOp(const std::string& op_name, const std::string& stage,
                  const std::string& in_shape, const std::string& out_shape,
                  const std::string& dtype, uint64_t dispatches,
                  double exec_ms, double host_ms,
                  const std::string& sel_kernel = "",
                  const std::string& sel_reason = "") {
        const std::string key = stage + "|" + op_name + "|" + dtype + "|" + in_shape + "->" + out_shape;
        auto it = opAccumIndex.find(key);
        if (it == opAccumIndex.end()) {
            OpExecutionRecord r;
            r.op_name = op_name;
            r.stage = stage;
            r.selected_backend = "hydroxl_metal";
            r.actual_backend = "metal_gpu";
            r.input_shape = in_shape;
            r.output_shape = out_shape;
            r.dtype = dtype;
            r.executed_on_gpu = true;
            r.fallback_occurred = false;
            r.selected_kernel = sel_kernel;
            r.kernel_reason = sel_reason;
            opAccumIndex[key] = opAccums.size();
            opAccums.push_back(OpAccum{r});
            it = opAccumIndex.find(key);
        } else if (!sel_kernel.empty() && opAccums[it->second].rec.selected_kernel.empty()) {
            opAccums[it->second].rec.selected_kernel = sel_kernel;
            opAccums[it->second].rec.kernel_reason = sel_reason;
        }
        auto& rec = opAccums[it->second].rec;
        rec.call_count += 1;
        rec.dispatch_count += dispatches;
        rec.execution_ms += exec_ms;
        rec.sync_or_transfer_ms += host_ms;
        telemetryGpuOpCalls += 1;
    }

    void noteQuantFormat(const std::string& qname) {
        if (qname.empty()) return;
        for (const auto& s : telemetryActiveQuants) {
            if (s == qname) return;
        }
        telemetryActiveQuants.push_back(qname);
    }

    bool outOfMemory = false;  ///< Why the last failed pass failed
    bool commitAndWait(id<MTLCommandBuffer> cmd, bool is_prefill, double host_encode_ms,
                       double* out_gpu_ms = nullptr, double* out_wait_ms = nullptr) {
        outOfMemory = false;
        auto t_wait0 = std::chrono::steady_clock::now();
        [cmd commit];
        [cmd waitUntilCompleted];
        auto t_wait1 = std::chrono::steady_clock::now();

        telemetryCmdBuffers += 1;
        double gpu_ms = 0.0;
        CFTimeInterval gs = [cmd GPUStartTime];
        CFTimeInterval ge = [cmd GPUEndTime];
        if (ge > gs && ge > 0.0) {
            gpu_ms = (ge - gs) * 1000.0;
        }
        double wait_wall_ms = std::chrono::duration<double, std::milli>(t_wait1 - t_wait0).count();
        double overhead_ms = host_encode_ms + std::max(0.0, wait_wall_ms - gpu_ms);

        telemetryGpuHwMs += gpu_ms;
        if (is_prefill) telemetryPrefillGpuHwMs += gpu_ms;
        else            telemetryDecodeGpuHwMs  += gpu_ms;
        telemetryHostSyncMs += overhead_ms;

        if (out_gpu_ms)  *out_gpu_ms = gpu_ms;
        if (out_wait_ms) *out_wait_ms = overhead_ms;

        return commandBufferSucceeded(cmd, lastErr, outOfMemory);
    }

    F32Binding resolveF32(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) return {};
        return F32Binding{it->second.buf, it->second.count, it->second.buf != nil};
    }

    QuantBinding resolveQuant(const std::string& name) const {
        auto it = quantTensors.find(name);
        if (it == quantTensors.end()) return {};
        const auto& e = it->second;
        return QuantBinding{e.buf, e.buf_offset, e.view.row_bytes, e.view.slice_bytes,
                            e.view.rows, e.view.cols, e.view.n_slices, e.view.type,
                            e.buf != nil && e.view.isValid()};
    }

    id<MTLComputePipelineState> psoForQMatvec(GGMLType t, uint32_t& rows_per_tg, uint32_t& threads_per_tg) const {
        switch (t) {
            case GGMLType::IQ4_XS: rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecIQ4XS;
            case GGMLType::Q4_K:   rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecQ4K;
            case GGMLType::Q5_K:   rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecQ5K;
            case GGMLType::Q6_K:   rows_per_tg = 8; threads_per_tg = 256; return psoQMatvecQ6K;
            case GGMLType::Q8_0:   rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecQ8_0;
            case GGMLType::Q4_0:
            case GGMLType::IQ4_NL: rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecQ4NL;
            default:               rows_per_tg = 4; threads_per_tg = 128; return psoQMatvecGeneric;
        }
    }

    id<MTLComputePipelineState> psoForQMatmul(GGMLType t) const {
        switch (t) {
            case GGMLType::IQ4_XS: return psoQMatmulIQ4XS;
            case GGMLType::Q5_K:   return psoQMatmulQ5K;
            case GGMLType::Q4_K:   return psoQMatmulQ4K;
            default:               return psoQMatmulGeneric;
        }
    }

    ResolvedMatvecPlan resolveMatvecPlan(const QuantBinding& qb, uint32_t m_override = 0) const {
        ResolvedMatvecPlan plan;
        const uint32_t m_rows = (m_override > 0) ? m_override : qb.rows;

        // M2.5 multi-block / NSG=2 / Split-K overrides (A/B gated)
        if (m25Iq4xs && qb.type == GGMLType::IQ4_XS && (qb.cols % 256u) == 0u) {
            if (m25Iq4xsNr == 4 && m_rows >= 2048u && (m_rows % 4u) == 0u && psoQMatvecIQ4XS2BlkNr4Sg2) {
                plan.pso = psoQMatvecIQ4XS2BlkNr4Sg2; plan.rows_per_tg = 8; plan.tg_threads = 64;
                plan.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr4_sg2";
                plan.reason = "M2.5 IQ4_XS 2-blk NR0=4 NSG=2";
            } else if (psoQMatvecIQ4XS2BlkNr2Sg2) {
                plan.pso = psoQMatvecIQ4XS2BlkNr2Sg2; plan.rows_per_tg = 4; plan.tg_threads = 64;
                plan.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr2_sg2";
                plan.reason = "M2.5 IQ4_XS 2-blk NR0=2 NSG=2";
            }
        } else if (m25Q5k && qb.type == GGMLType::Q5_K && (qb.cols % 256u) == 0u && psoQMatvecQ5K4BlkNr1Sg2) {
            plan.pso = psoQMatvecQ5K4BlkNr1Sg2; plan.rows_per_tg = 2; plan.tg_threads = 64;
            plan.kernel_name = "hydroxl_qmatvec_q5k_4blk_nr1_sg2";
            plan.reason = "M2.5 Q5_K 4-blk NR0=1 NSG=2";
        } else if (m25Q4k && qb.type == GGMLType::Q4_K && (qb.cols % 256u) == 0u && (qb.byte_offset % 4u) == 0u &&
                   psoQMatvecQ4K4BlkSg2) {
            plan.pso = psoQMatvecQ4K4BlkSg2; plan.rows_per_tg = 2; plan.tg_threads = 64;
            plan.kernel_name = "hydroxl_qmatvec_q4k_4blk_sg2";
            plan.reason = "Q4_K 4-blk NR0=1 NSG=2";
        } else if (m25Q6k && qb.type == GGMLType::Q6_K && (qb.cols % 256u) == 0u && psoQMatvecQ6K2BlkNr2Sg2) {
            plan.pso = psoQMatvecQ6K2BlkNr2Sg2; plan.rows_per_tg = 4; plan.tg_threads = 64;
            plan.kernel_name = "hydroxl_qmatvec_q6k_2blk_nr2_sg2";
            plan.reason = "M2.5 Q6_K 2-blk NR0=2 NSG=2";
        } else if (m25Q8 && qb.type == GGMLType::Q8_0 && (qb.cols % 32u) == 0u && psoQMatvecQ8_0SplitKNr2) {
            plan.pso = psoQMatvecQ8_0SplitKNr2; plan.rows_per_tg = 2; plan.tg_threads = 128;
            plan.kernel_name = "hydroxl_qmatvec_q8_0_splitk_nr2";
            plan.reason = "M2.5 Q8_0 split-K NSG=4 NR0=2 (packed_char4)";
        } else if (m2Iq4xs && qb.type == GGMLType::IQ4_XS && (qb.cols % 256u) == 0u) {
            if (m_rows >= 2048u && (m_rows % 4u) == 0u && psoQMatvecIQ4XS2BlkNr4) {
                plan.pso = psoQMatvecIQ4XS2BlkNr4; plan.rows_per_tg = 16; plan.tg_threads = 128;
                plan.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr4_simd";
                plan.reason = "M2 IQ4_XS 2-block-parallel NR0=4";
            } else if (psoQMatvecIQ4XS2BlkNr2) {
                plan.pso = psoQMatvecIQ4XS2BlkNr2; plan.rows_per_tg = 8; plan.tg_threads = 128;
                plan.kernel_name = "hydroxl_qmatvec_iq4xs_2blk_nr2_simd";
                plan.reason = "M2 IQ4_XS 2-block-parallel NR0=2";
            }
        } else if (m2Q5k && qb.type == GGMLType::Q5_K && (qb.cols % 256u) == 0u) {
            if (m2Q5kNr == 2 && psoQMatvecQ5K4BlkNr2) {
                plan.pso = psoQMatvecQ5K4BlkNr2; plan.rows_per_tg = 8; plan.tg_threads = 128;
                plan.kernel_name = "hydroxl_qmatvec_q5k_4blk_nr2_simd";
                plan.reason = "M2 Q5_K 4-block-parallel NR0=2";
            } else if (psoQMatvecQ5K4BlkNr1) {
                plan.pso = psoQMatvecQ5K4BlkNr1; plan.rows_per_tg = 4; plan.tg_threads = 128;
                plan.kernel_name = "hydroxl_qmatvec_q5k_4blk_nr1_simd";
                plan.reason = "M2 Q5_K 4-block-parallel NR0=1";
            }
        } else if (m2Q6k && qb.type == GGMLType::Q6_K && (qb.cols % 256u) == 0u) {
            if (m2Q6kSg == 4 && psoQMatvecQ6K2BlkSg4) {
                plan.pso = psoQMatvecQ6K2BlkSg4; plan.rows_per_tg = 8; plan.tg_threads = 128;
                plan.kernel_name = "hydroxl_qmatvec_q6k_2blk_nr2_sg4";
                plan.reason = "M2 Q6_K 2-block-parallel NR0=2 SG=4";
            } else if (psoQMatvecQ6K2BlkSg8) {
                plan.pso = psoQMatvecQ6K2BlkSg8; plan.rows_per_tg = 16; plan.tg_threads = 256;
                plan.kernel_name = "hydroxl_qmatvec_q6k_2blk_nr2_sg8";
                plan.reason = "M2 Q6_K 2-block-parallel NR0=2 SG=8";
            }
        } else if (m2Q8 && qb.type == GGMLType::Q8_0 && (qb.cols % 32u) == 0u && psoQMatvecQ8_0VecNr1) {
            plan.pso = psoQMatvecQ8_0VecNr1; plan.rows_per_tg = 4; plan.tg_threads = 128;
            plan.kernel_name = "hydroxl_qmatvec_q8_0_vec_nr1_simd";
            plan.reason = "M2 Q8_0 8-block vectorized NR0=1 (packed_char4)";
        }
        if (plan.pso) {
            plan.n_tg = std::max(1u, (m_rows + plan.rows_per_tg - 1u) / plan.rows_per_tg);
            plan.m_rows = m_rows;
            plan.k_cols = qb.cols;
            plan.qtype = static_cast<uint32_t>(qb.type);
            return plan;
        }

        KernelContext kctx;
        kctx.backend = KernelBackend::METAL;
        kctx.op = KernelOpKind::MATVEC_QUANT;
        kctx.m_rows = m_rows;
        kctx.k_cols = qb.cols;
        kctx.batch = 1;
        kctx.quant_type = static_cast<uint32_t>(qb.type);
        kctx.has_metal_simdgroup_matrix = hasSimdgroupMatrix;
        KernelDecision kd = KernelSelector::select(kctx);

        uint32_t rows_per_tg = 4, tg_threads = 128;
        id<MTLComputePipelineState> pso = psoForQMatvec(qb.type, rows_per_tg, tg_threads);
        if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd" && psoQMatvecIQ4XSNr4) {
            pso = psoQMatvecIQ4XSNr4; rows_per_tg = 16; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_iq4xs_nr4_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr2_simd" && psoQMatvecIQ4XSNr2) {
            pso = psoQMatvecIQ4XSNr2; rows_per_tg = 8; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_iq4xs_nr2_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr4_simd" && psoQMatvecQ8_0Nr4) {
            pso = psoQMatvecQ8_0Nr4; rows_per_tg = 16; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q8_0_nr4_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr2_simd" && psoQMatvecQ8_0Nr2) {
            pso = psoQMatvecQ8_0Nr2; rows_per_tg = 8; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q8_0_nr2_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr4_simd" && psoQMatvecQ5KNr4) {
            pso = psoQMatvecQ5KNr4; rows_per_tg = 16; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q5k_nr4_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr2_simd" && psoQMatvecQ5KNr2) {
            pso = psoQMatvecQ5KNr2; rows_per_tg = 8; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q5k_nr2_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr4_simd" && psoQMatvecQ4KNr4) {
            pso = psoQMatvecQ4KNr4; rows_per_tg = 16; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q4k_nr4_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr2_simd" && psoQMatvecQ4KNr2) {
            pso = psoQMatvecQ4KNr2; rows_per_tg = 8; tg_threads = 128; plan.kernel_name = "hydroxl_qmatvec_q4k_nr2_simd";
        } else if (kd.kernel_name == "hydroxl_qmatvec_q6k_nr2_simd" && psoQMatvecQ6KNr2) {
            pso = psoQMatvecQ6KNr2; rows_per_tg = 16; tg_threads = 256; plan.kernel_name = "hydroxl_qmatvec_q6k_nr2_simd";
        } else {
            plan.kernel_name = "hydroxl_qmatvec_generic_simd";
        }
        plan.pso = pso;
        plan.rows_per_tg = rows_per_tg;
        plan.tg_threads = tg_threads;
        plan.n_tg = std::max(1u, (m_rows + rows_per_tg - 1u) / rows_per_tg);
        plan.m_rows = m_rows;
        plan.k_cols = qb.cols;
        plan.qtype = static_cast<uint32_t>(qb.type);
        plan.reason = "Pre-resolved M1.1 dispatch plan";
        return plan;
    }

    ResolvedMatvecPlan resolveF32MatvecPlan(uint32_t m_rows, uint32_t k_cols) const {
        ResolvedMatvecPlan plan;
        plan.m_rows = m_rows;
        plan.k_cols = k_cols;
        plan.qtype = static_cast<uint32_t>(GGMLType::F32);
        if (m25Router && psoRouterSplitKNr2 && m_rows <= 512u && (k_cols % 4u) == 0u) {
            plan.pso = psoRouterSplitKNr2;
            plan.rows_per_tg = 2;
            plan.tg_threads = 128;
            plan.n_tg = std::max(1u, (m_rows + 1u) / 2u);
            plan.kernel_name = "hydroxl_matvec_f32_splitk_nr2";
            plan.reason = "M2.5 F32 split-K router (NSG=4, NR0=2)";
        } else if (m2Router && psoRouterHiOcc && m_rows <= 256u && (k_cols % 4u) == 0u) {
            plan.pso = psoRouterHiOcc;
            plan.rows_per_tg = 1;
            plan.tg_threads = 32;
            plan.n_tg = std::max(1u, m_rows);
            plan.kernel_name = "hydroxl_matvec_f32_router_hiocc";
            plan.reason = "M2 high-occupancy F32 router (1 row/TG)";
        } else if (psoMatvecF32Nr4 && (k_cols % 4u) == 0u) {
            plan.pso = psoMatvecF32Nr4;
            plan.rows_per_tg = 16;
            plan.tg_threads = 128;
            plan.n_tg = std::max(1u, (m_rows + 15u) / 16u);
            plan.kernel_name = "hydroxl_matvec_f32_nr4_simd";
            plan.reason = "Pre-resolved F32 router/dense NR0=4 plan";
        } else {
            plan.pso = psoQMatvecGeneric;
            plan.rows_per_tg = 4;
            plan.tg_threads = 128;
            plan.n_tg = std::max(1u, (m_rows + 3u) / 4u);
            plan.kernel_name = "hydroxl_qmatvec_dense_or_generic_simd";
            plan.reason = "Pre-resolved generic F32 matvec fallback";
        }
        return plan;
    }

    inline void encodeQMatvecFast(id<MTLComputeCommandEncoder> enc,
                                  const ResolvedMatvecPlan& plan,
                                  const QuantBinding& qb,
                                  id<MTLBuffer> x_buf,
                                  id<MTLBuffer> out_buf) {
        QMatvecPC pc{qb.byte_offset, qb.row_bytes, qb.slice_bytes, plan.m_rows,
                     plan.k_cols, plan.qtype, 0xFFFFFFFFu};
        [enc setComputePipelineState:plan.pso];
        [enc setBuffer:qb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc setBuffer:dummyF32 offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(plan.n_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(plan.tg_threads, 1, 1)];
        telemetryDispatches += 1;
    }

    inline void encodeF32MatvecFast(id<MTLComputeCommandEncoder> enc,
                                    const ResolvedMatvecPlan& plan,
                                    const F32Binding& fb,
                                    id<MTLBuffer> x_buf,
                                    id<MTLBuffer> out_buf) {
        QMatvecPC pc{0ULL, static_cast<uint64_t>(plan.k_cols) * sizeof(float), 0ULL,
                     plan.m_rows, plan.k_cols, plan.qtype, 0xFFFFFFFFu};
        [enc setComputePipelineState:plan.pso];
        [enc setBuffer:fb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        if (plan.pso != psoMatvecF32Nr4) {
            [enc setBuffer:dummyF32 offset:0 atIndex:4];
        }
        [enc dispatchThreadgroups:MTLSizeMake(plan.n_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(plan.tg_threads, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeQMatvec(id<MTLComputeCommandEncoder> enc,
                       const QuantBinding& qb,
                       id<MTLBuffer> x_buf,
                       id<MTLBuffer> out_buf,
                       id<MTLBuffer> top_experts_buf,
                       uint32_t expert_slot,
                       uint32_t m_override = 0) {
        const uint32_t m_rows = (m_override > 0) ? m_override : qb.rows;
        KernelContext kctx;
        kctx.backend = KernelBackend::METAL;
        kctx.op = KernelOpKind::MATVEC_QUANT;
        kctx.m_rows = m_rows;
        kctx.k_cols = qb.cols;
        kctx.batch = 1;
        kctx.quant_type = static_cast<uint32_t>(qb.type);
        kctx.has_metal_simdgroup_matrix = hasSimdgroupMatrix;
        KernelDecision kd = KernelSelector::select(kctx);

        uint32_t rows_per_tg = 4, tg_threads = 128;
        id<MTLComputePipelineState> pso = psoForQMatvec(qb.type, rows_per_tg, tg_threads);
        if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd" && psoQMatvecIQ4XSNr4) {
            pso = psoQMatvecIQ4XSNr4; rows_per_tg = 16; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr2_simd" && psoQMatvecIQ4XSNr2) {
            pso = psoQMatvecIQ4XSNr2; rows_per_tg = 8; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr4_simd" && psoQMatvecQ8_0Nr4) {
            pso = psoQMatvecQ8_0Nr4; rows_per_tg = 16; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr2_simd" && psoQMatvecQ8_0Nr2) {
            pso = psoQMatvecQ8_0Nr2; rows_per_tg = 8; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr4_simd" && psoQMatvecQ5KNr4) {
            pso = psoQMatvecQ5KNr4; rows_per_tg = 16; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr2_simd" && psoQMatvecQ5KNr2) {
            pso = psoQMatvecQ5KNr2; rows_per_tg = 8; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr4_simd" && psoQMatvecQ4KNr4) {
            pso = psoQMatvecQ4KNr4; rows_per_tg = 16; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr2_simd" && psoQMatvecQ4KNr2) {
            pso = psoQMatvecQ4KNr2; rows_per_tg = 8; tg_threads = 128;
        } else if (kd.kernel_name == "hydroxl_qmatvec_q6k_nr2_simd" && psoQMatvecQ6KNr2) {
            pso = psoQMatvecQ6KNr2; rows_per_tg = 16; tg_threads = 256;
        }
        lastSelectedKernel = kd.kernel_name;
        lastKernelReason   = kd.reason;

        QMatvecPC pc{qb.byte_offset, qb.row_bytes, qb.slice_bytes, m_rows,
                     qb.cols, static_cast<uint32_t>(qb.type), expert_slot};
        [enc setComputePipelineState:pso];
        [enc setBuffer:qb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc setBuffer:(top_experts_buf ? top_experts_buf : dummyF32) offset:0 atIndex:4];
        const uint32_t n_tg = (m_rows + rows_per_tg - 1u) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, n_tg), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeQMatvecF32(id<MTLComputeCommandEncoder> enc,
                          const F32Binding& fb, uint32_t m_rows, uint32_t k_cols,
                          id<MTLBuffer> x_buf, id<MTLBuffer> out_buf) {
        QMatvecPC pc{0ULL, static_cast<uint64_t>(k_cols) * sizeof(float), 0ULL,
                     m_rows, k_cols, static_cast<uint32_t>(GGMLType::F32), 0xFFFFFFFFu};
        if (psoMatvecF32Nr4 && (k_cols % 4u) == 0u) {
            lastSelectedKernel = "hydroxl_matvec_f32_nr4_simd";
            lastKernelReason   = "F32 router/dense decode: 4 rows/simdgroup with float4 loads";
            [enc setComputePipelineState:psoMatvecF32Nr4];
            [enc setBuffer:fb.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&pc length:sizeof(pc) atIndex:3];
            const uint32_t n_tg = (m_rows + 15u) / 16u;
            [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, n_tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            lastSelectedKernel = "hydroxl_qmatvec_dense_or_generic_simd";
            lastKernelReason   = "Generic F32 matvec fallback";
            [enc setComputePipelineState:psoQMatvecGeneric];
            [enc setBuffer:fb.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&pc length:sizeof(pc) atIndex:3];
            [enc setBuffer:dummyF32 offset:0 atIndex:4];
            const uint32_t n_tg = (m_rows + 3u) / 4u;
            [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, n_tg), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        telemetryDispatches += 1;
    }

    static MetalMatrixUnits::Weights unitWeights(const QuantBinding& q) {
        return {q.buf, q.byte_offset, q.row_bytes, q.slice_bytes, q.rows, q.cols, static_cast<uint32_t>(q.type)};
    }

    /// Whether the products of this layer shall take its norms and sums along when there is one token.
    bool prepareCombined(const LayerBindings& lb, const Qwen2HParams& hp) {
        // Measured on an M5 Pro: 3 to 5% faster with 1024 dimensions, no difference with 2048, 2% slower with 3072 or experts.
        constexpr uint32_t kMostDimensions = 1024u;
        if (!useCombined || hp.is_moe || hp.n_embd > kMostDimensions || lb.post_attn_norm.valid || lb.post_ffn_norm.valid ||
            hp.ffn_activation != FFNActivation::SWIGLU) return false;
        id<MTLBuffer> norm = lb.attn_norm.buf;
        bool ok = projections.prepare({.a = unitWeights(lb.ffn_gate), .b = unitWeights(lb.ffn_up), .norm = norm});
        for (const QuantBinding* q : {&lb.attn_q, &lb.attn_k, &lb.attn_v}) ok = ok && projections.prepare({.a = unitWeights(*q), .norm = norm});
        for (const QuantBinding* q : {&lb.attn_output, &lb.ffn_down}) ok = ok && projections.prepare({.a = unitWeights(*q), .add = true});
        return ok;
    }

    void encodeProjection(id<MTLComputeCommandEncoder> enc, const MetalProjections::Job& job) {
        projections.encode(enc, job);
        telemetryDispatches += 1;
    }

    /// Multiplies on the matrix units if they can take these weights and there are enough tokens to gain from it.
    bool encodeOnUnits(id<MTLComputeCommandEncoder> enc, const MetalMatrixUnits::Weights& w, id<MTLBuffer> x_buf,
                       id<MTLBuffer> out_buf, uint32_t batch_n, const MetalMatrixUnits::Product& how = {}) {
        if (batch_n < MetalMatrixUnits::kMinBatch || !units.supports(w)) return false;
        lastSelectedKernel = units.multiply(enc, w, x_buf, out_buf, batch_n, how);
        lastKernelReason   = "batch on the GPU's matrix units";
        telemetryDispatches += 1;
        return true;
    }

    void encodeQMatmul(id<MTLComputeCommandEncoder> enc,
                       const QuantBinding& qb,
                       id<MTLBuffer> x_buf,
                       id<MTLBuffer> out_buf,
                       uint32_t batch_n, const MetalMatrixUnits::Product& how = {}) {
        if (encodeOnUnits(enc, unitWeights(qb), x_buf, out_buf, batch_n, how)) return;
        KernelContext kctx;
        kctx.backend = KernelBackend::METAL;
        kctx.op = KernelOpKind::MATMUL_QUANT;
        kctx.m_rows = qb.rows;
        kctx.k_cols = qb.cols;
        kctx.batch = batch_n;
        kctx.quant_type = static_cast<uint32_t>(qb.type);
        kctx.has_metal_simdgroup_matrix = hasSimdgroupMatrix;
        KernelDecision kd = KernelSelector::select(kctx);

        QMatmulPC pc{qb.byte_offset, qb.row_bytes, qb.rows, qb.cols,
                     static_cast<uint32_t>(qb.type), batch_n};
        lastSelectedKernel = kd.kernel_name;
        lastKernelReason   = kd.reason;

        if (kd.uses_simdgroup_mma && psoQMatmulMma64x32 && (qb.cols % 32u) == 0u) {
            [enc setComputePipelineState:psoQMatmulMma64x32];
            [enc setBuffer:qb.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&pc length:sizeof(pc) atIndex:3];
            const uint32_t gx = (qb.rows + 63u) / 64u;
            const uint32_t gy = (batch_n + 31u) / 32u;
            [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), std::max(1u, gy), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            telemetryDispatches += 1;
            return;
        }
        id<MTLComputePipelineState> pso = psoForQMatmul(qb.type);
        if (qb.type == GGMLType::Q8_0 && psoQMatmulQ8_0) {
            pso = psoQMatmulQ8_0;
            lastSelectedKernel = "hydroxl_qmatmul_q8_0_simd";
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:qb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        const uint32_t gx = (qb.rows + 3u) / 4u;
        const uint32_t gy = (batch_n + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), std::max(1u, gy), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeQMatmulF32(id<MTLComputeCommandEncoder> enc,
                          const F32Binding& fb, uint32_t m_rows, uint32_t k_cols,
                          id<MTLBuffer> x_buf, id<MTLBuffer> out_buf, uint32_t batch_n) {
        QMatmulPC pc{0ULL, static_cast<uint64_t>(k_cols) * sizeof(float),
                     m_rows, k_cols, static_cast<uint32_t>(GGMLType::F32), batch_n};
        if (encodeOnUnits(enc, {fb.buf, 0, pc.row_bytes, 0, m_rows, k_cols, pc.qtype}, x_buf, out_buf, batch_n)) return;
        if (hasSimdgroupMatrix && psoQMatmulMma64x32 && batch_n >= 16u && m_rows >= 32u && (k_cols % 32u) == 0u) {
            lastSelectedKernel = "hydroxl_qmatmul_mma_64x32";
            lastKernelReason   = "batch>=16 F32 with simdgroup_matrix MMA";
            [enc setComputePipelineState:psoQMatmulMma64x32];
            [enc setBuffer:fb.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:0 atIndex:1];
            [enc setBuffer:out_buf offset:0 atIndex:2];
            [enc setBytes:&pc length:sizeof(pc) atIndex:3];
            const uint32_t gx = (m_rows + 63u) / 64u;
            const uint32_t gy = (batch_n + 31u) / 32u;
            [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), std::max(1u, gy), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            telemetryDispatches += 1;
            return;
        }
        lastSelectedKernel = "hydroxl_qmatmul_generic_simd";
        lastKernelReason   = "F32 generic SIMD matmul";
        [enc setComputePipelineState:psoQMatmulGeneric];
        [enc setBuffer:fb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        const uint32_t gx = (m_rows + 3u) / 4u;
        const uint32_t gy = (batch_n + 7u) / 8u;
        [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), std::max(1u, gy), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeRmsSingle(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_buf, id<MTLBuffer> w_buf, id<MTLBuffer> out_buf,
                         uint32_t n, float eps) {
        RmsPC pc{n, eps};
        [enc setComputePipelineState:psoRmsSimd];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:w_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeRmsBatch(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x_buf, id<MTLBuffer> w_buf, id<MTLBuffer> out_buf,
                        uint32_t n, uint32_t batch_n, float eps) {
        RmsBatchPC pc{n, batch_n, eps};
        [enc setComputePipelineState:psoRmsSimdBatch];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:w_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        telemetryDispatches += 1;
    }

    /// hidden += delta, then out = norm(hidden), in one step.
    void encodeResidualRms(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> hidden, id<MTLBuffer> delta,
                           id<MTLBuffer> w_buf, id<MTLBuffer> out_buf, uint32_t n, float eps) {
        RmsPC pc{n, eps};
        const bool wide = psoResRmsWide != nil && (n % 4u) == 0u;
        use(enc, kResidualNorm, wide ? psoResRmsWide : psoResRmsSimd);
        [enc setBuffer:hidden offset:0 atIndex:0];
        [enc setBuffer:delta offset:0 atIndex:1];
        [enc setBuffer:w_buf offset:0 atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&pc length:sizeof(pc) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(wide ? wideThreads(psoResRmsWide, n) : 128, 1, 1)];
        telemetryDispatches += 1;
    }
    /// A thread for every four values, in whole SIMD groups, as far as the kernel permits.
    static NSUInteger wideThreads(id<MTLComputePipelineState> pso, uint32_t n) {
        return std::min<NSUInteger>({(n / 4u + 31u) & ~31u, 1024u, pso.maxTotalThreadsPerThreadgroup & ~NSUInteger{31}});
    }
    void encodeElemwise(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> a_buf, id<MTLBuffer> b_buf, id<MTLBuffer> out_buf,
                        uint32_t n, uint32_t op_type, float scale = 1.0f) {
        ElemPC pc{n, op_type, scale};
        [enc setComputePipelineState:psoElemwise];
        [enc setBuffer:a_buf offset:0 atIndex:0];
        [enc setBuffer:(b_buf ? b_buf : a_buf) offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        telemetryDispatches += 1;
    }
};

MetalTensorOps::MetalTensorOps(int deviceIndex)
    : impl_(std::make_unique<Impl>()), deviceIndex_(deviceIndex) {}

MetalTensorOps::~MetalTensorOps() {
    shutdown();
}

bool MetalTensorOps::initialize(std::string& error_out) {
    @autoreleasepool {
        if (impl_->ready) return true;

        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        id<MTLDevice> chosen = nil;
        if (devs && [devs count] > 0) {
            if (deviceIndex_ < 0 || static_cast<NSUInteger>(deviceIndex_) >= [devs count]) {
                error_out = "Metal device index out of range (" + std::to_string(deviceIndex_) + ")";
                impl_->lastErr = error_out;
                return false;
            }
            chosen = devs[static_cast<NSUInteger>(deviceIndex_)];
        } else if (deviceIndex_ == 0) {
            chosen = MTLCreateSystemDefaultDevice();
        } else {
            error_out = "No Metal device at requested index (" + std::to_string(deviceIndex_) + ")";
            impl_->lastErr = error_out;
            return false;
        }
        if (!chosen) {
            error_out = "No Metal GPU device available on this host";
            impl_->lastErr = error_out;
            return false;
        }

        id<MTLCommandQueue> q = [chosen newCommandQueue];
        if (!q) {
            error_out = "Failed to create Metal command queue";
            impl_->lastErr = error_out;
            return false;
        }

        NSError* err = nil;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [chosen newLibraryWithSource:kHydroXLMsl options:opts error:&err];
        if (!lib) {
            error_out = std::string("Failed to compile HydroXL Metal shaders: ") +
                        (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
            impl_->lastErr = error_out;
            return false;
        }

        impl_->device  = chosen;
        impl_->queue   = q;
        impl_->library = lib;
        impl_->unifiedMemory = [chosen hasUnifiedMemory];
        impl_->units.init(chosen);
        impl_->projections.init(chosen);
        impl_->deviceNameStr = [[chosen name] UTF8String] ? [[chosen name] UTF8String] : "Apple GPU";
        impl_->recommendedMaxWorkingSet = static_cast<uint64_t>([chosen recommendedMaxWorkingSetSize]);

        std::string pso_err;
        impl_->psoMatvec           = impl_->makePso("hydroxl_matvec", pso_err);
        impl_->psoRmsnorm          = impl_->makePso("hydroxl_rmsnorm", pso_err);
        impl_->psoElemwise         = impl_->makePso("hydroxl_elemwise", pso_err);
        impl_->psoSoftmax          = impl_->makePso("hydroxl_softmax", pso_err);
        impl_->psoQMatvecScalar    = impl_->makePso("hydroxl_qmatvec_scalar", pso_err);
        impl_->psoQMatvecIQ4XS     = impl_->makePso("hydroxl_qmatvec_iq4xs_simd", pso_err);
        impl_->psoQMatvecQ4K       = impl_->makePso("hydroxl_qmatvec_q4k_simd", pso_err);
        impl_->psoQMatvecQ5K       = impl_->makePso("hydroxl_qmatvec_q5k_simd", pso_err);
        impl_->psoQMatvecQ6K       = impl_->makePso("hydroxl_qmatvec_q6k_simd", pso_err);
        impl_->psoQMatvecQ8_0      = impl_->makePso("hydroxl_qmatvec_q8_0_simd", pso_err);
        impl_->psoQMatvecQ4NL      = impl_->makePso("hydroxl_qmatvec_q4_0_iq4nl_simd", pso_err);
        impl_->psoQMatvecGeneric   = impl_->makePso("hydroxl_qmatvec_dense_or_generic_simd", pso_err);
        impl_->psoQMatmulIQ4XS     = impl_->makePso("hydroxl_qmatmul_iq4xs_simd", pso_err);
        impl_->psoQMatmulQ5K       = impl_->makePso("hydroxl_qmatmul_q5k_simd", pso_err);
        impl_->psoQMatmulQ4K       = impl_->makePso("hydroxl_qmatmul_q4k_simd", pso_err);
        impl_->psoQMatmulGeneric   = impl_->makePso("hydroxl_qmatmul_generic_simd", pso_err);
        impl_->psoEmbed            = impl_->makePso("hydroxl_embed_lookup_quant", pso_err);
        impl_->psoEmbedBatch       = impl_->makePso("hydroxl_embed_lookup_quant_batch", pso_err);
        impl_->psoRmsSimd          = impl_->makePso("hydroxl_rmsnorm_simd", pso_err);
        impl_->psoRmsSimdBatch     = impl_->makePso("hydroxl_rmsnorm_simd_batch", pso_err);
        impl_->psoQkNormRopeKV     = impl_->makePso("hydroxl_qk_norm_rope_kvwrite", pso_err);
        impl_->psoQkNormRopeKVB    = impl_->makePso("hydroxl_qk_norm_rope_kvwrite_batch", pso_err);
        impl_->psoAttnDecode       = impl_->makePso("hydroxl_attention_decode", pso_err);
        impl_->psoAttnF16          = impl_->makePso("hydroxl_gqa_attention_f16kv", pso_err);
        impl_->psoAttnF16Batch     = impl_->makePso("hydroxl_gqa_attention_f16kv_batch", pso_err);
        impl_->psoMoeRoute         = impl_->makePso("hydroxl_moe_route_topk", pso_err);
        impl_->psoMoeRouteBatch    = impl_->makePso("hydroxl_moe_route_topk_batch", pso_err);
        impl_->psoMoeAccum         = impl_->makePso("hydroxl_moe_accum", pso_err);
        impl_->psoMoeDecodeGateUp  = impl_->makePso("hydroxl_moe_decode_gate_up_swiglu", pso_err);
        impl_->psoMoeDecodeDown    = impl_->makePso("hydroxl_moe_decode_down", pso_err);
        impl_->psoMoeDecodeReduce  = impl_->makePso("hydroxl_moe_decode_reduce_residual", pso_err);
        impl_->psoMoeBuildGroups   = impl_->makePso("hydroxl_moe_build_expert_groups", pso_err);
        impl_->psoMoeGroupedGateUp = impl_->makePso("hydroxl_moe_grouped_gate_up_swiglu", pso_err);
        impl_->psoMoeGroupedDown   = impl_->makePso("hydroxl_moe_grouped_down", pso_err);
        impl_->psoMoeBatchReduce   = impl_->makePso("hydroxl_moe_batch_reduce_residual", pso_err);
        impl_->psoArgmaxF32        = impl_->makePso("hydroxl_argmax_f32", pso_err);

        // Phase 39 PSOs
        impl_->hasSimdgroupMatrix = false;
#if defined(MAC_OS_VERSION_11_0)
        if (@available(macOS 11.0, *)) {
            impl_->hasSimdgroupMatrix = [chosen supportsFamily:MTLGPUFamilyApple7];
        }
#endif
        impl_->psoQMatvecIQ4XSNr2    = impl_->makePso("hydroxl_qmatvec_iq4xs_nr2_simd", pso_err);
        impl_->psoQMatvecIQ4XSNr4    = impl_->makePso("hydroxl_qmatvec_iq4xs_nr4_simd", pso_err);
        impl_->psoQMatvecQ8_0Nr2     = impl_->makePso("hydroxl_qmatvec_q8_0_nr2_simd", pso_err);
        impl_->psoQMatvecQ4KNr2      = impl_->makePso("hydroxl_qmatvec_q4k_nr2_simd", pso_err);
        impl_->psoQMatvecQ5KNr2      = impl_->makePso("hydroxl_qmatvec_q5k_nr2_simd", pso_err);
        impl_->psoQMatvecQ6KNr2      = impl_->makePso("hydroxl_qmatvec_q6k_nr2_simd", pso_err);
        impl_->psoMatvecF32Nr4       = impl_->makePso("hydroxl_matvec_f32_nr4_simd", pso_err);
        impl_->psoMoeRouteWarp32     = impl_->makePso("hydroxl_moe_route_topk_warp32", pso_err);
        impl_->psoMoeRouteWarp32B    = impl_->makePso("hydroxl_moe_route_topk_warp32_batch", pso_err);
        impl_->psoMoeDecodeGateUpNr2 = impl_->makePso("hydroxl_moe_decode_gate_up_swiglu_nr2", pso_err);
        impl_->psoMoeDecodeDownNr2   = impl_->makePso("hydroxl_moe_decode_down_nr2", pso_err);
        impl_->psoMoeBuildGroupsPar  = impl_->makePso("hydroxl_moe_build_expert_groups_par", pso_err);
        impl_->psoMoeGroupedGateUp8  = impl_->makePso("hydroxl_moe_grouped_gate_up_swiglu_tc8", pso_err);
        impl_->psoMoeGroupedDown8    = impl_->makePso("hydroxl_moe_grouped_down_tc8", pso_err);
        impl_->psoAttnF16Online      = impl_->makePso("hydroxl_gqa_attention_f16kv_online", pso_err);
        impl_->psoAttnF16OnlineB     = impl_->makePso("hydroxl_gqa_attention_f16kv_online_batch", pso_err);
        impl_->psoResRmsSimd         = impl_->makePso("hydroxl_residual_rmsnorm_simd", pso_err);
        impl_->psoResRmsSimdB        = impl_->makePso("hydroxl_residual_rmsnorm_simd_batch", pso_err);
        impl_->psoResRmsWide         = impl_->makePso("hydroxl_residual_rmsnorm_wide", pso_err);
        impl_->psoMoeReduceRmsWide   = impl_->makePso("hydroxl_moe_reduce_residual_rmsnorm_wide", pso_err);
        impl_->psoMoeGateUpRow       = impl_->makePso("hydroxl_moe_decode_gate_up_iq4xs_row", pso_err);
        impl_->psoMoeDownRow4        = impl_->makePso("hydroxl_moe_decode_down_iq4xs_row4", pso_err);
        impl_->psoQMatvecQ8_0Nr4     = impl_->makePso("hydroxl_qmatvec_q8_0_nr4_simd", pso_err);
        impl_->psoQMatvecQ4KNr4      = impl_->makePso("hydroxl_qmatvec_q4k_nr4_simd", pso_err);
        impl_->psoQMatvecQ5KNr4      = impl_->makePso("hydroxl_qmatvec_q5k_nr4_simd", pso_err);
        impl_->psoMoeDecodeGateUpNr4 = impl_->makePso("hydroxl_moe_decode_gate_up_swiglu_nr4", pso_err);
        impl_->psoMoeDecodeDownNr4   = impl_->makePso("hydroxl_moe_decode_down_nr4", pso_err);
        impl_->psoMoeGroupedGateUpMma = impl_->makePso("hydroxl_moe_grouped_gate_up_swiglu_mma", pso_err);
        impl_->psoMoeGroupedDownMma   = impl_->makePso("hydroxl_moe_grouped_down_mma", pso_err);
        impl_->psoMoeReduceRmsSimd    = impl_->makePso("hydroxl_moe_reduce_residual_rmsnorm_simd", pso_err);
        impl_->psoMoeBatchReduceRms   = impl_->makePso("hydroxl_moe_batch_reduce_residual_rmsnorm_simd", pso_err);
        impl_->psoQMatmulQ8_0        = impl_->makePso("hydroxl_qmatmul_q8_0_simd", pso_err);
        impl_->psoQMatmulMma64x32    = impl_->makePso("hydroxl_qmatmul_mma_64x32", pso_err);

        // M2 Multi-block ILP PSOs
        impl_->psoQMatvecIQ4XS2BlkNr2 = impl_->makePso("hydroxl_qmatvec_iq4xs_2blk_nr2_simd", pso_err);
        impl_->psoQMatvecIQ4XS2BlkNr4 = impl_->makePso("hydroxl_qmatvec_iq4xs_2blk_nr4_simd", pso_err);
        impl_->psoMoeGateUpIQ4XS2Blk  = impl_->makePso("hydroxl_moe_decode_gate_up_swiglu_iq4xs_2blk", pso_err);
        impl_->psoMoeDownIQ4XS2Blk    = impl_->makePso("hydroxl_moe_decode_down_iq4xs_2blk", pso_err);
        impl_->psoQMatvecQ5K4BlkNr1   = impl_->makePso("hydroxl_qmatvec_q5k_4blk_nr1_simd", pso_err);
        impl_->psoQMatvecQ5K4BlkNr2   = impl_->makePso("hydroxl_qmatvec_q5k_4blk_nr2_simd", pso_err);
        impl_->psoQMatvecQ6K2BlkSg4   = impl_->makePso("hydroxl_qmatvec_q6k_2blk_nr2_sg4", pso_err);
        impl_->psoQMatvecQ6K2BlkSg8   = impl_->makePso("hydroxl_qmatvec_q6k_2blk_nr2_sg8", pso_err);
        impl_->psoQMatvecQ8_0VecNr1   = impl_->makePso("hydroxl_qmatvec_q8_0_vec_nr1_simd", pso_err);
        impl_->psoRouterHiOcc         = impl_->makePso("hydroxl_matvec_f32_router_hiocc", pso_err);
        impl_->psoQkvFused            = impl_->makePso("hydroxl_qkv_fused_iq4xs_q8_q5k", pso_err);

        // M2.5 PSOs
        impl_->psoArgmaxStage1           = impl_->makePso("hydroxl_argmax_f32_stage1", pso_err);
        impl_->psoArgmaxStage2           = impl_->makePso("hydroxl_argmax_f32_stage2", pso_err);
        // M2.5+ FlashDecoding GQA + GPU sample pre-filter PSOs
        impl_->psoAttnF16FlashS1         = impl_->makePso("hydroxl_gqa_attention_f16kv_flash_s1", pso_err);
        impl_->psoAttnF16FlashS2         = impl_->makePso("hydroxl_gqa_attention_f16kv_flash_s2", pso_err);
        impl_->psoApplyRepeatPenalty     = impl_->makePso("hydroxl_apply_repeat_penalty_f32", pso_err);
        impl_->psoArgmaxValStage2        = impl_->makePso("hydroxl_argmax_val_stage2", pso_err);
        impl_->psoFilterLogits           = impl_->makePso("hydroxl_filter_logits_f32", pso_err);
        impl_->psoRouterSplitKNr2        = impl_->makePso("hydroxl_matvec_f32_splitk_nr2", pso_err);
        impl_->psoQMatvecQ8_0SplitKNr2   = impl_->makePso("hydroxl_qmatvec_q8_0_splitk_nr2", pso_err);
        impl_->psoQMatvecQ5K4BlkNr1Sg2   = impl_->makePso("hydroxl_qmatvec_q5k_4blk_nr1_sg2", pso_err);
        impl_->psoQMatvecQ6K2BlkNr2Sg2   = impl_->makePso("hydroxl_qmatvec_q6k_2blk_nr2_sg2", pso_err);
        impl_->psoQMatvecQ4K4BlkSg2      = impl_->makePso("hydroxl_qmatvec_q4k_4blk_sg2", pso_err);
        impl_->psoQMatvecIQ4XS2BlkNr2Sg2 = impl_->makePso("hydroxl_qmatvec_iq4xs_2blk_nr2_sg2", pso_err);
        impl_->psoQMatvecIQ4XS2BlkNr4Sg2 = impl_->makePso("hydroxl_qmatvec_iq4xs_2blk_nr4_sg2", pso_err);
        impl_->psoMoeGateUpIQ4XS2BlkSg2  = impl_->makePso("hydroxl_moe_decode_gate_up_swiglu_iq4xs_2blk_sg2", pso_err);
        impl_->psoMoeDownIQ4XS2BlkSg2    = impl_->makePso("hydroxl_moe_decode_down_iq4xs_2blk_sg2", pso_err);
        impl_->psoMoeDownIQ4XS1BlkSg2    = impl_->makePso("hydroxl_moe_decode_down_iq4xs_1blk_sg2", pso_err);
        impl_->psoMoeDownReduceIQ4XSSg2  = impl_->makePso("hydroxl_moe_decode_down_reduce_iq4xs_sg2", pso_err);

        if (!pso_err.empty()) {
            error_out = pso_err;
            impl_->lastErr = error_out;
            shutdown();
            return false;
        }

        impl_->ready = true;
        impl_->lastErr.clear();
        return true;
    }
}

bool MetalTensorOps::isReady() const { return impl_->ready; }
std::string MetalTensorOps::lastError() const { return impl_->lastErr; }
bool MetalTensorOps::ranOutOfMemory() const { return impl_->outOfMemory; }
const std::string& MetalTensorOps::deviceName() const { return impl_->deviceNameStr; }
bool MetalTensorOps::isUnifiedMemory() const { return impl_->unifiedMemory; }

size_t MetalTensorOps::memoryUsedBytes() const {
    return impl_->uploadedF32Bytes + impl_->stateAllocBytes + impl_->mappedHostSize;
}

bool MetalTensorOps::uploadTensor(const std::string& name, const float* data, uint32_t n_elements) {
    @autoreleasepool {
        if (!impl_->ready || !data || n_elements == 0) return false;
        const size_t bytes = static_cast<size_t>(n_elements) * sizeof(float);
        id<MTLBuffer> buf = [impl_->device newBufferWithBytes:data
                                                      length:bytes
                                                     options:MTLResourceStorageModeShared];
        if (!buf) {
            impl_->lastErr = "Metal allocation failed uploading tensor " + name;
            return false;
        }
        auto it = impl_->tensors.find(name);
        if (it != impl_->tensors.end()) {
            impl_->uploadedF32Bytes -= static_cast<size_t>(it->second.count) * sizeof(float);
            it->second = UploadedF32Entry{buf, n_elements};
        } else {
            impl_->tensors.emplace(name, UploadedF32Entry{buf, n_elements});
        }
        impl_->uploadedF32Bytes += bytes;
        return true;
    }
}

bool MetalTensorOps::downloadTensor(const std::string& name, float* dst, uint32_t n_elements) {
    if (!impl_->ready || !dst || n_elements == 0) return false;
    auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end() || it->second.count < n_elements) return false;
    std::memcpy(dst, [it->second.buf contents], static_cast<size_t>(n_elements) * sizeof(float));
    return true;
}

GPUBackend::Buffer MetalTensorOps::allocTransient(uint32_t n_elements) {
    GPUBackend::Buffer out{};
    @autoreleasepool {
        if (!impl_->ready || n_elements == 0) return out;
        const size_t bytes = static_cast<size_t>(n_elements) * sizeof(float);
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes
                                                       options:MTLResourceStorageModeShared];
        if (!buf) return out;
        const uint64_t tid = impl_->nextTransientId++;
        impl_->transientBuffers.emplace(tid, buf);
        out.id = tid;
        out.size_bytes = bytes;
    }
    return out;
}

void MetalTensorOps::freeTransient(GPUBackend::Buffer& buf) {
    @autoreleasepool {
        if (buf.id != 0) {
            impl_->transientBuffers.erase(buf.id);
            buf.id = 0;
        }
        buf.size_bytes = 0;
    }
}

bool MetalTensorOps::matvec(const std::string& A_name, const GPUBackend::Buffer& x_buf,
                            GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols) {
    @autoreleasepool {
        if (!impl_->ready || x_buf.id == 0 || out_buf.id == 0) return false;
        auto it = impl_->tensors.find(A_name);
        auto it_x = impl_->transientBuffers.find(x_buf.id);
        auto it_o = impl_->transientBuffers.find(out_buf.id);
        if (it == impl_->tensors.end() || it->second.count < m_rows * k_cols ||
            it_x == impl_->transientBuffers.end() || it_o == impl_->transientBuffers.end()) {
            return false;
        }
        id<MTLBuffer> mx = it_x->second;
        id<MTLBuffer> mo = it_o->second;
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        MatvecPC pc{m_rows, k_cols};
        [enc setComputePipelineState:impl_->psoMatvec];
        [enc setBuffer:it->second.buf offset:0 atIndex:0];
        [enc setBuffer:mx offset:0 atIndex:1];
        [enc setBuffer:mo offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        impl_->telemetryDispatches += 1;
        double gpu_ms = 0.0, sync_ms = 0.0;
        if (!impl_->commitAndWait(cmd, false, 0.0, &gpu_ms, &sync_ms)) return false;
        impl_->recordOp("matvec_f32", "decode", "[" + std::to_string(k_cols) + "]",
                        "[" + std::to_string(m_rows) + "]", "F32", 1, gpu_ms, sync_ms);
        return true;
    }
}

bool MetalTensorOps::matvecHost(const std::string& A_name,
                                const float* x_host, float* out_host,
                                uint32_t m_rows, uint32_t k_cols) {
    @autoreleasepool {
        if (!impl_->ready || !x_host || !out_host || m_rows == 0 || k_cols == 0) return false;
        auto it = impl_->tensors.find(A_name);
        if (it == impl_->tensors.end() || it->second.count < m_rows * k_cols) return false;
        auto t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bx = [impl_->device newBufferWithBytes:x_host
                                                     length:static_cast<size_t>(k_cols) * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [impl_->device newBufferWithLength:static_cast<size_t>(m_rows) * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        MatvecPC pc{m_rows, k_cols};
        [enc setComputePipelineState:impl_->psoMatvec];
        [enc setBuffer:it->second.buf offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        impl_->telemetryDispatches += 1;
        double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double gpu_ms = 0.0, sync_ms = 0.0;
        if (!impl_->commitAndWait(cmd, false, enc_ms, &gpu_ms, &sync_ms)) return false;
        std::memcpy(out_host, [bo contents], static_cast<size_t>(m_rows) * sizeof(float));
        impl_->recordOp("matvec_host_f32", "hybrid", "[" + std::to_string(k_cols) + "]",
                        "[" + std::to_string(m_rows) + "]", "F32", 1, gpu_ms, sync_ms);
        return true;
    }
}

bool MetalTensorOps::rmsnorm(const float* x_host, const std::string& weight_name,
                             float* out_host, uint32_t n, float eps) {
    @autoreleasepool {
        if (!impl_->ready || !x_host || !out_host || n == 0) return false;
        auto it = impl_->tensors.find(weight_name);
        if (it == impl_->tensors.end() || it->second.count < n) return false;
        auto t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bx = [impl_->device newBufferWithBytes:x_host
                                                     length:static_cast<size_t>(n) * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [impl_->device newBufferWithLength:static_cast<size_t>(n) * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        RmsPC pc{n, eps};
        [enc setComputePipelineState:impl_->psoRmsnorm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:it->second.buf offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        impl_->telemetryDispatches += 1;
        double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double gpu_ms = 0.0, sync_ms = 0.0;
        if (!impl_->commitAndWait(cmd, false, enc_ms, &gpu_ms, &sync_ms)) return false;
        std::memcpy(out_host, [bo contents], static_cast<size_t>(n) * sizeof(float));
        impl_->recordOp("rmsnorm_host_f32", "hybrid", "[" + std::to_string(n) + "]",
                        "[" + std::to_string(n) + "]", "F32", 1, gpu_ms, sync_ms);
        return true;
    }
}

bool MetalTensorOps::elemwise(const float* a_host, const float* b_host,
                              float* out_host, uint32_t n, uint32_t op_type) {
    @autoreleasepool {
        if (!impl_->ready || !a_host || !out_host || n == 0) return false;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        auto t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> ba = [impl_->device newBufferWithBytes:a_host length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = b_host ? [impl_->device newBufferWithBytes:b_host length:bytes options:MTLResourceStorageModeShared] : ba;
        id<MTLBuffer> bo = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        impl_->encodeElemwise(enc, ba, bb, bo, n, op_type, 1.0f);
        [enc endEncoding];
        double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double gpu_ms = 0.0, sync_ms = 0.0;
        if (!impl_->commitAndWait(cmd, false, enc_ms, &gpu_ms, &sync_ms)) return false;
        std::memcpy(out_host, [bo contents], bytes);
        impl_->recordOp("elemwise_host_f32", "hybrid", "[" + std::to_string(n) + "]",
                        "[" + std::to_string(n) + "]", "F32", 1, gpu_ms, sync_ms);
        return true;
    }
}

bool MetalTensorOps::softmax(float* x_host, uint32_t n) {
    @autoreleasepool {
        if (!impl_->ready || !x_host || n == 0) return false;
        const size_t bytes = static_cast<size_t>(n) * sizeof(float);
        auto t0 = std::chrono::steady_clock::now();
        id<MTLBuffer> bx = [impl_->device newBufferWithBytes:x_host length:bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        SoftmaxPC pc{n};
        [enc setComputePipelineState:impl_->psoSoftmax];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBytes:&pc length:sizeof(pc) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        impl_->telemetryDispatches += 1;
        double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double gpu_ms = 0.0, sync_ms = 0.0;
        if (!impl_->commitAndWait(cmd, false, enc_ms, &gpu_ms, &sync_ms)) return false;
        std::memcpy(x_host, [bx contents], bytes);
        impl_->recordOp("softmax_host_f32", "hybrid", "[" + std::to_string(n) + "]",
                        "[" + std::to_string(n) + "]", "F32", 1, gpu_ms, sync_ms);
        return true;
    }
}

bool MetalTensorOps::registerMappedRegion(const void* data, size_t size_bytes) {
    @autoreleasepool {
        if (!impl_->ready || !data || size_bytes == 0) {
            impl_->lastErr = "Invalid mapped region arguments";
            return false;
        }
        const long pg_raw = sysconf(_SC_PAGESIZE);
        const size_t pg = (pg_raw > 0) ? static_cast<size_t>(pg_raw) : 16384u;
        const size_t size_aligned = ((size_bytes + pg - 1u) / pg) * pg;

        size_t max_buf = static_cast<size_t>([impl_->device maxBufferLength]);
        max_buf = (max_buf / pg) * pg;
        if (max_buf < pg) max_buf = size_aligned;

        std::vector<Impl::MappedSubBuffer> sub_bufs;
        if (size_aligned <= max_buf) {
            id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(data)
                                                               length:size_aligned
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
            if (!buf && size_aligned != size_bytes) {
                buf = [impl_->device newBufferWithBytesNoCopy:const_cast<void*>(data)
                                                       length:size_bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            }
            if (!buf) {
                impl_->lastErr = "MTLDevice newBufferWithBytesNoCopy failed on mapped GGUF region (size=" +
                                 std::to_string(size_bytes) + ", maxBufferLength=" + std::to_string(max_buf) + ")";
                return false;
            }
            sub_bufs.push_back(Impl::MappedSubBuffer{buf, 0u, static_cast<size_t>([buf length])});
        } else {
            // Overlapping sliding window views (384 MiB overlap >= largest single weight tensor,
            // saving ~1.7 GiB of duplicate Metal VM address space vs 2 GiB overlap).
            const size_t overlap_cap = ((size_t(384ULL) << 20) / pg) * pg;
            const size_t overlap = std::min<size_t>(((max_buf / 8u) / pg) * pg, overlap_cap);
            const size_t step = (max_buf > overlap) ? (max_buf - overlap) : max_buf;
            for (size_t off = 0; off < size_bytes; off += step) {
                const size_t rem_aligned = size_aligned - off;
                const size_t view_len = std::min<size_t>(max_buf, rem_aligned);
                const uint8_t* ptr = static_cast<const uint8_t*>(data) + off;
                id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(ptr)
                                                                   length:view_len
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                if (!buf && off + view_len >= size_bytes) {
                    const size_t exact_rem = size_bytes - off;
                    buf = [impl_->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(ptr)
                                                           length:exact_rem
                                                          options:MTLResourceStorageModeShared
                                                      deallocator:nil];
                }
                if (!buf) {
                    impl_->lastErr = "MTLDevice sliding newBufferWithBytesNoCopy failed at off=" +
                                     std::to_string(off) + " len=" + std::to_string(view_len) +
                                     " maxBufferLength=" + std::to_string(max_buf);
                    return false;
                }
                sub_bufs.push_back(Impl::MappedSubBuffer{buf, off, static_cast<size_t>([buf length])});
                if (off + view_len >= size_aligned) break;
            }
        }

        impl_->mappedHostPtr = data;
        impl_->mappedHostSize = size_bytes;
        impl_->mappedBuffers = std::move(sub_bufs);
        return true;
    }
}

bool MetalTensorOps::uploadQuantTensor(const std::string& name, const QuantTensorView& view) {
    @autoreleasepool {
        if (!impl_->ready || !view.isValid()) {
            impl_->lastErr = "Invalid quantized tensor view: " + name;
            return false;
        }
        impl_->noteQuantFormat(ggmlTypeShortName(view.type));
        MappedQuantEntry entry;
        entry.view = view;
        if (!impl_->mappedBuffers.empty() && impl_->mappedHostPtr &&
            reinterpret_cast<uintptr_t>(view.data) >= reinterpret_cast<uintptr_t>(impl_->mappedHostPtr)) {
            const size_t delta = static_cast<size_t>(
                reinterpret_cast<const uint8_t*>(view.data) -
                reinterpret_cast<const uint8_t*>(impl_->mappedHostPtr));
            for (const auto& sb : impl_->mappedBuffers) {
                if (delta >= sb.offset && (delta + view.n_bytes) <= (sb.offset + sb.length)) {
                    entry.buf = sb.buf;
                    entry.buf_offset = static_cast<uint64_t>(delta - sb.offset);
                    break;
                }
            }
        }
        if (!entry.buf) {
            entry.buf = [impl_->device newBufferWithBytes:view.data
                                                   length:view.n_bytes
                                                  options:MTLResourceStorageModeShared];
            entry.buf_offset = 0;
        }
        if (!entry.buf) {
            impl_->lastErr = "Failed to bind quantized tensor buffer: " + name;
            return false;
        }
        impl_->quantTensors[name] = std::move(entry);
        return true;
    }
}

bool MetalTensorOps::matvecQuantHost(const std::string& name, uint32_t slice_idx,
                                     const float* x_host, float* out_host,
                                     uint32_t m_rows, uint32_t k_cols) {
    @autoreleasepool {
        if (!impl_->ready || !x_host || !out_host) return false;
        QuantBinding qb = impl_->resolveQuant(name);
        if (!qb.valid || slice_idx >= qb.n_slices || qb.rows < m_rows || qb.cols != k_cols) return false;

        id<MTLBuffer> bx = [impl_->device newBufferWithBytes:x_host
                                                     length:static_cast<size_t>(k_cols) * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [impl_->device newBufferWithLength:static_cast<size_t>(m_rows) * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
        if (!impl_->dummyF32) {
            impl_->dummyF32 = [impl_->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        }
        QuantBinding singleSlice = qb;
        singleSlice.byte_offset += static_cast<uint64_t>(slice_idx) * qb.slice_bytes;
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        impl_->encodeQMatvec(enc, singleSlice, bx, bo, nil, 0xFFFFFFFFu, m_rows);
        [enc endEncoding];
        if (!impl_->commitAndWait(cmd, false, 0.0)) return false;
        std::memcpy(out_host, [bo contents], static_cast<size_t>(m_rows) * sizeof(float));
        return true;
    }
}

bool MetalTensorOps::prepareTransformerState(const Qwen2HParams& hp, uint32_t max_seq_len,
                                             uint32_t max_batch_len, bool pin_residency) {
    @autoreleasepool {
        if (!impl_->ready || !hp.isValid() || max_seq_len == 0) {
            impl_->lastErr = "Invalid hyperparameters or Metal not initialized";
            return false;
        }
        impl_->clearTransformerBuffers();
        impl_->stateHp = hp;
        impl_->stateMaxSeq = max_seq_len;

        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / hp.n_heads);
        const uint32_t q_dim  = hp.n_heads * hd;
        const uint32_t kv_dim = hp.n_kv_heads * hd;
        const uint32_t ff_dim = hp.is_moe ? hp.n_ff_exp : hp.n_ff;

        const bool online_gqa_active =
            (impl_->psoAttnF16Online != nil && impl_->psoAttnF16OnlineB != nil &&
             hd <= 256u && (hd % 4u) == 0u);

        uint32_t batch_cap = std::max<uint32_t>(1u, std::min(preferredBatch(hp), max_batch_len));
        const size_t per_tok_scores_bytes = online_gqa_active
                                                ? 64u
                                                : (static_cast<size_t>(hp.n_heads) * max_seq_len * sizeof(float));
        if (!online_gqa_active) {
            while (batch_cap > 1u && static_cast<size_t>(batch_cap) * per_tok_scores_bytes > 64ULL * 1024ULL * 1024ULL) {
                batch_cap /= 2u;
            }
        }
        impl_->stateBatchCap = batch_cap;
        const size_t rows = (static_cast<size_t>(batch_cap) + 63u) / 64u * 64u;  // the matrix units read whole tiles

        // M1.2 / M1.3 / M2 / M2.5 runtime toggles (MUST be loaded BEFORE resolving matvec plans!)
        impl_->usePrivateState = true;
        if (const char* p = std::getenv("HETEROACCEL_METAL_PRIVATE")) {
            if (p[0] == '0') impl_->usePrivateState = false;
        }
        impl_->useConcurrentEnc = true;
        if (const char* c = std::getenv("HETEROACCEL_METAL_CONCURRENT")) {
            if (c[0] == '0') impl_->useConcurrentEnc = false;
        }
        auto envFlag = [](const char* name, bool def) {
            const char* v = std::getenv(name);
            if (!v || !v[0]) return def;
            return v[0] != '0';
        };
        impl_->m2Iq4xs  = envFlag("HETEROACCEL_METAL_M2_IQ4XS",  false);
        impl_->m2MoeIq4 = envFlag("HETEROACCEL_METAL_M2_MOE",    true);
        impl_->m2Q5k    = envFlag("HETEROACCEL_METAL_M2_Q5K",    false);
        impl_->m2Q5kNr  = 1;
        if (const char* v = std::getenv("HETEROACCEL_METAL_M2_Q5K_NR")) {
            if (v[0] == '2') impl_->m2Q5kNr = 2;
        }
        impl_->m2Q6k    = envFlag("HETEROACCEL_METAL_M2_Q6K",    false);
        impl_->m2Q6kSg  = 8;
        if (const char* v = std::getenv("HETEROACCEL_METAL_M2_Q6K_SG")) {
            if (v[0] == '4') impl_->m2Q6kSg = 4;
        }
        impl_->m2Q8     = envFlag("HETEROACCEL_METAL_M2_Q8",     false);
        impl_->m2Router = envFlag("HETEROACCEL_METAL_M2_ROUTER", false);
        impl_->m2Fqkv   = envFlag("HETEROACCEL_METAL_M2_FQKV",   false);

        impl_->useUnretainedCb  = envFlag("HETEROACCEL_METAL_UNRETAINED",      true);
        impl_->useSplitCb       = envFlag("HETEROACCEL_METAL_SPLIT_CB",        true);
        impl_->splitCbLayer     = 6u;
        if (const char* v = std::getenv("HETEROACCEL_METAL_SPLIT_LAYER")) {
            int lv = std::atoi(v);
            if (lv > 0 && static_cast<uint32_t>(lv) < hp.n_layers) impl_->splitCbLayer = static_cast<uint32_t>(lv);
        }
        impl_->useFuseMoeRms    = envFlag("HETEROACCEL_METAL_FUSE_MOE_RMS",    impl_->psoMoeReduceRmsWide != nil);
        impl_->m25MoeRow        = envFlag("HETEROACCEL_METAL_M25_MOE_ROW",     true);
        impl_->useParArgmax     = envFlag("HETEROACCEL_METAL_PAR_ARGMAX",      true);
        impl_->useFlashGqa      = envFlag("HETEROACCEL_METAL_FLASH_GQA",       true);
        impl_->useCombined = envFlag("HETEROACCEL_METAL_COMBINED_STEPS", true);
        impl_->useOnePassAttention = envFlag("HETEROACCEL_METAL_ONE_PASS_ATTENTION", true);
        impl_->useRunAhead         = envFlag("HETEROACCEL_METAL_RUN_AHEAD",          true);
        if (const char* v = std::getenv("HETEROACCEL_METAL_ATTENTION_PART")) {  // tests use it to divide short contexts
            impl_->attnPartTokens = static_cast<uint32_t>(std::clamp(std::atoi(v), 1, 1024));
        }
        impl_->useGpuSampleFilter = envFlag("HETEROACCEL_METAL_GPU_SAMPLE_FILTER", true);
        impl_->m25Router        = envFlag("HETEROACCEL_METAL_M25_ROUTER",      true);
        impl_->m25Q8            = envFlag("HETEROACCEL_METAL_M25_Q8",          true);
        impl_->m25Q5k           = envFlag("HETEROACCEL_METAL_M25_Q5K",         true);
        impl_->m25Q6k           = envFlag("HETEROACCEL_METAL_M25_Q6K",         true);
        impl_->m25Q4k           = envFlag("HETEROACCEL_METAL_M25_Q4K",         true);
        impl_->m25Iq4xs         = envFlag("HETEROACCEL_METAL_M25_IQ4XS",       true);
        impl_->m25Iq4xsNr       = 2;
        if (const char* v = std::getenv("HETEROACCEL_METAL_M25_IQ4XS_NR")) {
            if (v[0] == '4') impl_->m25Iq4xsNr = 4;
        }
        impl_->m25MoeSg2        = envFlag("HETEROACCEL_METAL_M25_MOE_SG2",     false);
        impl_->m25MoeDownNb3    = envFlag("HETEROACCEL_METAL_M25_MOE_DOWN_NB3", false);
        impl_->m25MoeDownReduce = envFlag("HETEROACCEL_METAL_M25_MOE_DOWN_RED", false);

        // Pre-resolve all model tensor bindings once (zero map lookups on hot path)
        impl_->bindOutputNorm = impl_->resolveF32("output_norm");
        impl_->bindTokenEmbd  = impl_->resolveQuant("token_embd");
        impl_->bindLmHead     = impl_->resolveQuant("output.weight");
        if (!impl_->bindOutputNorm.valid || !impl_->bindTokenEmbd.valid || !impl_->bindLmHead.valid) {
            impl_->lastErr = "Missing global Metal bindings (output_norm / token_embd / output.weight)";
            return false;
        }
        impl_->planLmHead = impl_->resolveMatvecPlan(impl_->bindLmHead);
        impl_->fastLmHeadKernel = impl_->planLmHead.kernel_name;
        impl_->fastLmHeadReason = impl_->planLmHead.reason;
        impl_->layerBindings.resize(hp.n_layers);
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            auto& lb = impl_->layerBindings[l];
            const std::string pfx = "blk." + std::to_string(l) + ".";
            lb.attn_norm      = impl_->resolveF32(pfx + "attn_norm");
            lb.ffn_norm       = impl_->resolveF32(pfx + "ffn_norm");
            lb.post_attn_norm = impl_->resolveF32(pfx + "post_attn_norm");
            lb.post_ffn_norm  = impl_->resolveF32(pfx + "post_ffn_norm");
            lb.attn_q_norm    = impl_->resolveF32(pfx + "attn_q_norm");
            lb.attn_k_norm    = impl_->resolveF32(pfx + "attn_k_norm");
            lb.attn_q_bias    = impl_->resolveF32(pfx + "attn_q_bias");
            lb.attn_k_bias    = impl_->resolveF32(pfx + "attn_k_bias");
            lb.attn_v_bias    = impl_->resolveF32(pfx + "attn_v_bias");
            lb.attn_q         = impl_->resolveQuant(pfx + "attn_q");
            lb.attn_k         = impl_->resolveQuant(pfx + "attn_k");
            lb.attn_v         = impl_->resolveQuant(pfx + "attn_v");
            lb.attn_output    = impl_->resolveQuant(pfx + "attn_output");
            if (!lb.attn_norm.valid || !lb.ffn_norm.valid || !lb.attn_q.valid ||
                !lb.attn_k.valid || !lb.attn_v.valid || !lb.attn_output.valid) {
                impl_->lastErr = "Missing attention bindings on layer " + std::to_string(l);
                return false;
            }
            if (hp.is_moe) {
                lb.ffn_gate_inp  = impl_->resolveF32(pfx + "ffn_gate_inp");
                lb.ffn_gate_exps = impl_->resolveQuant(pfx + "ffn_gate_exps");
                lb.ffn_up_exps   = impl_->resolveQuant(pfx + "ffn_up_exps");
                lb.ffn_down_exps = impl_->resolveQuant(pfx + "ffn_down_exps");
                if (!lb.ffn_gate_inp.valid || !lb.ffn_gate_exps.valid ||
                    !lb.ffn_up_exps.valid || !lb.ffn_down_exps.valid) {
                    impl_->lastErr = "Missing MoE bindings on layer " + std::to_string(l);
                    return false;
                }
                lb.plan_router = impl_->resolveF32MatvecPlan(hp.n_experts, hp.n_embd);
            } else {
                lb.ffn_gate = impl_->resolveQuant(pfx + "ffn_gate");
                lb.ffn_up   = impl_->resolveQuant(pfx + "ffn_up");
                lb.ffn_down = impl_->resolveQuant(pfx + "ffn_down");
                if (!lb.ffn_gate.valid || !lb.ffn_up.valid || !lb.ffn_down.valid) {
                    impl_->lastErr = "Missing FFN bindings on layer " + std::to_string(l);
                    return false;
                }
                lb.plan_ffn_gate = impl_->resolveMatvecPlan(lb.ffn_gate);
                lb.plan_ffn_up   = impl_->resolveMatvecPlan(lb.ffn_up);
                lb.plan_ffn_down = impl_->resolveMatvecPlan(lb.ffn_down);
            }
            lb.plan_q   = impl_->resolveMatvecPlan(lb.attn_q);
            lb.plan_k   = impl_->resolveMatvecPlan(lb.attn_k);
            lb.plan_v   = impl_->resolveMatvecPlan(lb.attn_v);
            lb.plan_out = impl_->resolveMatvecPlan(lb.attn_output);
            lb.combined = impl_->prepareCombined(lb, hp);
        }
        impl_->combinedHead = impl_->useCombined && hp.n_layers > 0u && impl_->layerBindings.back().combined &&
            impl_->projections.prepare({.a = Impl::unitWeights(impl_->bindLmHead), .norm = impl_->bindOutputNorm.buf});

        if (impl_->units.available() && batch_cap >= MetalMatrixUnits::kMinBatch) {
            std::vector<MetalMatrixUnits::Weights> dense, down;
            std::vector<std::pair<MetalMatrixUnits::Weights, MetalMatrixUnits::Weights>> gate_up;
            for (const auto& lb : impl_->layerBindings) {
                for (const QuantBinding* q : {&lb.attn_q, &lb.attn_k, &lb.attn_v, &lb.attn_output, &lb.ffn_gate, &lb.ffn_up, &lb.ffn_down}) {
                    if (q->valid) dense.push_back(Impl::unitWeights(*q));
                }
                if (lb.ffn_gate_exps.valid && lb.ffn_up_exps.valid && lb.ffn_down_exps.valid) {
                    gate_up.emplace_back(Impl::unitWeights(lb.ffn_gate_exps), Impl::unitWeights(lb.ffn_up_exps));
                    down.push_back(Impl::unitWeights(lb.ffn_down_exps));
                }
            }
            (void)impl_->units.prepare(dense, gate_up, down, batch_cap);
        }

        // Allocate workspace + KV cache buffers (M1.2: GPU-only intermediates use Private storage)
        impl_->dummyF32 = impl_->allocStateBuf(64);
        impl_->stateHidden       = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateNormed       = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateQ            = impl_->allocPrivateStateBuf(static_cast<size_t>(q_dim) * sizeof(float));
        impl_->stateK            = impl_->allocPrivateStateBuf(static_cast<size_t>(kv_dim) * sizeof(float));
        impl_->stateV            = impl_->allocPrivateStateBuf(static_cast<size_t>(kv_dim) * sizeof(float));
        impl_->stateAttnOut      = impl_->allocPrivateStateBuf(static_cast<size_t>(q_dim) * sizeof(float));
        impl_->stateAttnProj     = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateScores       = impl_->allocPrivateStateBuf(per_tok_scores_bytes);
        impl_->stateLogits       = impl_->allocStateBuf(static_cast<size_t>(hp.vocab_size) * sizeof(float));
        impl_->stateBestToken    = impl_->allocStateBuf(16);
        impl_->stateArgmaxVals   = impl_->allocPrivateStateBuf(128u * sizeof(float));
        impl_->stateArgmaxIdxs   = impl_->allocPrivateStateBuf(128u * sizeof(uint32_t));
        // M2.5+ FlashDecoding GQA + GPU sample pre-filter scratch
        constexpr uint32_t kMaxFlashSplits = 32u;
        {
            const uint32_t rot = hp.n_rope_dim > 0u ? hp.n_rope_dim : hd;
            const size_t table = (std::max<size_t>(rot / 2u, hd / 2u) + 63u) / 64u * 64u;
            std::vector<float> freq(table * (hp.swa_own_rope ? 2u : 1u), 0.0f);
            const auto fill = [&](float* to, float base, float scale) {
                for (uint32_t i = 0; i < rot / 2u; ++i) {
                    const float factor = i < hp.rope_factors.size() ? hp.rope_factors[i] : 1.0f;
                    to[i] = scale / (std::pow(base, static_cast<float>(2u * i) / static_cast<float>(rot)) * factor);
                }
            };
            fill(freq.data(), hp.rope_freq_base, hp.rope_freq_scale);
            if (hp.swa_own_rope) fill(freq.data() + table, hp.rope_freq_base_swa, 1.0f);
            impl_->ropeTableBytes = table * sizeof(float);
            impl_->stateRopeFreq = [impl_->device newBufferWithBytes:freq.data() length:freq.size() * sizeof(float)
                                                             options:MTLResourceStorageModeShared];
        }
        impl_->stateFlashM       = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_heads) * kMaxFlashSplits * sizeof(float));
        impl_->stateFlashL       = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_heads) * kMaxFlashSplits * sizeof(float));
        impl_->stateFlashO       = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_heads) * kMaxFlashSplits * hd * sizeof(float));
        impl_->stateBestVal      = impl_->allocStateBuf(16);
        impl_->stateCandCount    = impl_->allocStateBuf(16);
        impl_->stateCandVals     = impl_->allocStateBuf(static_cast<size_t>(GpuSampleFilter::kMaxCandidates) * sizeof(float));
        impl_->stateCandIdxs     = impl_->allocStateBuf(static_cast<size_t>(GpuSampleFilter::kMaxCandidates) * sizeof(uint32_t));
        impl_->stateRecentTokens = impl_->allocStateBuf(64u * sizeof(uint32_t));

        const size_t kv_half_bytes = static_cast<size_t>(hp.n_layers) * hp.n_kv_heads *
                                     max_seq_len * hd * sizeof(uint16_t);
        impl_->stateKCache = impl_->allocPrivateStateBuf(kv_half_bytes);
        impl_->stateVCache = impl_->allocPrivateStateBuf(kv_half_bytes);
        impl_->kvCacheBytes = kv_half_bytes * 2u;

        // Batched prefill scratch buffers
        impl_->stateBatchTokens   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * sizeof(uint32_t));
        impl_->stateBatchHidden   = impl_->allocPrivateStateBuf(rows * hp.n_embd * sizeof(float));
        impl_->stateBatchNormed   = impl_->allocPrivateStateBuf(rows * hp.n_embd * sizeof(float));
        impl_->stateBatchQ        = impl_->allocPrivateStateBuf(rows * q_dim * sizeof(float));
        impl_->stateBatchK        = impl_->allocPrivateStateBuf(rows * kv_dim * sizeof(float));
        impl_->stateBatchV        = impl_->allocPrivateStateBuf(rows * kv_dim * sizeof(float));
        impl_->stateBatchAttnOut  = impl_->allocPrivateStateBuf(rows * q_dim * sizeof(float));
        impl_->stateBatchAttnProj = impl_->allocPrivateStateBuf(rows * hp.n_embd * sizeof(float));
        impl_->stateBatchScores   = impl_->allocPrivateStateBuf(online_gqa_active ? 64u : (static_cast<size_t>(batch_cap) * per_tok_scores_bytes));

        if (hp.is_moe) {
            const uint32_t k_used = hp.n_experts_used;
            impl_->stateRouterLogits = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(float));
            impl_->stateTopExperts   = impl_->allocPrivateStateBuf(static_cast<size_t>(k_used) * sizeof(uint32_t));
            impl_->stateTopWeights   = impl_->allocPrivateStateBuf(static_cast<size_t>(k_used) * sizeof(float));
            impl_->stateFfnGate      = impl_->allocPrivateStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnUp        = impl_->allocPrivateStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnDown      = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));

            const size_t total_pairs = static_cast<size_t>(batch_cap) * k_used;
            impl_->stateBatchRouterLogits  = impl_->allocPrivateStateBuf(static_cast<size_t>(batch_cap) * hp.n_experts * sizeof(float));
            impl_->stateBatchTopExperts    = impl_->allocPrivateStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateBatchTopWeights    = impl_->allocPrivateStateBuf(total_pairs * sizeof(float));
            impl_->stateBatchExpertCounts  = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(uint32_t));
            impl_->stateBatchExpertOffsets = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(uint32_t));
            impl_->stateBatchActiveExperts = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_experts + 1u) * sizeof(uint32_t));
            impl_->stateBatchGroupedTok    = impl_->allocPrivateStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateBatchTokPairOff    = impl_->allocPrivateStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateMoeAct             = impl_->allocPrivateStateBuf((total_pairs + 64u) * ff_dim * sizeof(float));
            impl_->stateMoeOut             = impl_->allocPrivateStateBuf((total_pairs + 64u) * hp.n_embd * sizeof(float));
            if (impl_->units.available()) {
                impl_->stateMoeGathered    = impl_->allocPrivateStateBuf((total_pairs + 64u) * hp.n_embd * sizeof(float) / 2u);
            }
        } else {
            impl_->stateFfnGate      = impl_->allocPrivateStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnUp        = impl_->allocPrivateStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnDown      = impl_->allocPrivateStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
            impl_->stateBatchFfnGate = impl_->allocPrivateStateBuf(rows * ff_dim * sizeof(float));
            impl_->stateBatchFfnUp   = impl_->allocPrivateStateBuf(rows * ff_dim * sizeof(float));
            impl_->stateBatchFfnDown = impl_->allocPrivateStateBuf(rows * hp.n_embd * sizeof(float));
        }

        if (!impl_->stateKCache || !impl_->stateVCache || !impl_->stateLogits || !impl_->stateBatchScores) {
            impl_->lastErr = "Failed to allocate Metal transformer scratch/KV buffers";
            impl_->clearTransformerBuffers();
            return false;
        }

        // Phase 38: Optional MTLResidencySet (macOS 15+) when system RAM can pin working set safely
#if defined(__MAC_15_0)
        if (pin_residency) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
                rdesc.label = @"HydroXLWeightsAndKV";
                rdesc.initialCapacity = 8;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [impl_->device newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset) {
                    for (const auto& sb : impl_->mappedBuffers) {
                        if (sb.buf) [rset addAllocation:sb.buf];
                    }
                    [rset addAllocation:impl_->stateKCache];
                    [rset addAllocation:impl_->stateVCache];
                    [rset addAllocation:impl_->stateLogits];
                    [rset commit];
                    [rset requestResidency];
                    [impl_->queue addResidencySet:rset];
                    impl_->residencySet = rset;
                    impl_->residencyPinned = true;
                }
            }
        }
#else
        (void)pin_residency;
#endif

        impl_->statePrepared = true;
        impl_->lastErr.clear();
        return true;
    }
}

bool MetalTensorOps::forwardTokenGpu(const HydroXLModel& /*model*/,
                                     uint32_t token_id, uint32_t pos,
                                     float* logits_out, bool compute_logits,
                                     bool batched,
                                     uint32_t* greedy_token_out,
                                     GpuSampleFilter* sample_filter, bool greedy_continues) {
    @autoreleasepool {
        if (sample_filter) sample_filter->clearOutputs();
        impl_->outOfMemory = false;
        if (!impl_->ready || !impl_->statePrepared || pos >= impl_->stateMaxSeq) {
            impl_->lastErr = "forwardTokenGpu precondition failed (not prepared or pos out of bounds)";
            return false;
        }

        const auto& hp = impl_->stateHp;
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / hp.n_heads);
        const uint32_t q_dim  = hp.n_heads * hd;
        const uint32_t kv_dim = hp.n_kv_heads * hd;
        const uint32_t seq_len = pos + 1u;
        const float attn_scale = hp.attn_scale != 0.0f ? hp.attn_scale : 1.0f / std::sqrt(static_cast<float>(hd));
        const bool neox = (hp.rope_type == RoPEType::NEOX);
        const uint32_t act_op = (hp.ffn_activation == FFNActivation::GEGLU) ? 3u : 2u;

        // When opTraceEnabled is active and single CB mode is NOT requested, each logical op commits separately for per-op hardware GPU timing
        const bool per_op_trace = impl_->opTraceEnabled || !batched;
        const bool want_head = compute_logits && (logits_out != nullptr || greedy_token_out != nullptr ||
                                                  (sample_filter != nullptr && sample_filter->enabled));

        // =====================================================================
        // M1.1 / M1.3 / M1.4: Zero-Alloc Concurrent Fast Decode Path
        //   - Zero std::string / unordered_map / KernelSelector::select() calls
        //   - Pre-resolved LayerDispatchPlan PSOs
        //   - MTLDispatchTypeConcurrent + exact RAW/WAW MTLBarrierScopeBuffers
        //   - Concurrent Q/K/V and concurrent dense gate/up projections
        // =====================================================================
        if (!per_op_trace && (!hp.is_moe || hp.ffn_activation == FFNActivation::SWIGLU)) {
            const bool conc = impl_->useConcurrentEnc;
            const bool unret = impl_->useUnretainedCb;
            const bool do_split_cb = impl_->useSplitCb && (hp.n_layers >= 12u) &&
                                     (impl_->splitCbLayer > 0u) && (impl_->splitCbLayer < hp.n_layers);
            auto newCb = [&]() -> id<MTLCommandBuffer> {
                return unret ? [impl_->queue commandBufferWithUnretainedReferences]
                             : [impl_->queue commandBuffer];
            };
            auto newEnc = [&](id<MTLCommandBuffer> cbuf) -> id<MTLComputeCommandEncoder> {
                return conc ? [cbuf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [cbuf computeCommandEncoder];
            };
            id<MTLCommandBuffer> cb0 = nil;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> e = nil;
            auto barrier = [&]() {
                if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            };
            // A greedy token lands in the slot of its position, where the pass for the next position can pick it up.
            const bool greedy_only = want_head && greedy_token_out != nullptr && logits_out == nullptr &&
                                     (sample_filter == nullptr || !sample_filter->enabled);
            auto tokenSlot = [](uint32_t p) -> NSUInteger { return (p & 3u) * sizeof(uint32_t); };
            bool sf_ran_penalty = false, sf_ran_greedy = false, sf_ran_filter = false;

            // Encodes the pass for one position into cb (and, split, cb0). `ahead`: its token is still being computed.
            auto encodePass = [&](const uint32_t pos, const bool ahead) {
            const uint32_t seq_len = pos + 1u;
            cb0 = nil;
            cb = newCb();
            e = newEnc(cb);

            const uint32_t gqa_ratio = (hp.n_kv_heads > 0u) ? (hp.n_heads / hp.n_kv_heads) : 0u;
            const bool use_flash_gqa = impl_->useFlashGqa &&
                                       impl_->psoAttnF16FlashS1 != nil && impl_->psoAttnF16FlashS2 != nil &&
                                       impl_->stateFlashM != nil && impl_->stateFlashL != nil && impl_->stateFlashO != nil &&
                                       hp.n_kv_heads > 0u && (hp.n_heads % hp.n_kv_heads) == 0u &&
                                       gqa_ratio >= 2u && gqa_ratio <= 8u &&
                                       hd <= 128u && (hd % 4u) == 0u;
            // One pass per layer for rotation, cache and attention. Query heads that share a key/value head go into the same
            // threadgroup; the context is divided among its SIMD groups and, when long, among several threadgroups.
            const uint32_t rot_dim = hp.n_rope_dim > 0u ? hp.n_rope_dim : hd;
            uint32_t attn_heads = std::min(gqa_ratio, impl_->attnHeadsPerGroup);
            while (attn_heads > 1u && gqa_ratio % attn_heads != 0u) --attn_heads;
            const uint32_t attn_max_parts = attn_heads > 0u ? static_cast<uint32_t>(std::min<NSUInteger>(
                32u, impl_->psoAttnDecode.maxTotalThreadsPerThreadgroup / 32u)) / attn_heads : 0u;
            const bool one_pass_attention = impl_->useOnePassAttention && impl_->psoAttnDecode != nil && impl_->stateFlashM != nil &&
                                            hd <= 128u && hd % 8u == 0u && rot_dim == hd && attn_max_parts > 0u &&
                                            hp.n_heads % hp.n_kv_heads == 0u;
            // What a layer attends to: the whole context, or a window at its end.
            struct Span { uint32_t start_t, parts, splits; };
            const auto spanOf = [&](uint32_t window) {
                const uint32_t start = window > 0u && seq_len > window ? seq_len - window : 0u, len = seq_len - start;
                const uint32_t group_tokens = std::max(1u, attn_max_parts * impl_->attnPartTokens);
                return Span{start, std::max(1u, std::min(attn_max_parts, (len + 7u) / 8u)), std::min(32u, (len + group_tokens - 1u) / group_tokens)};
            };
            const Span spans[2] = {spanOf(0u), spanOf(hp.sliding_window)};
            auto encodeAttentionSum = [&](uint32_t l, uint32_t start_t, uint32_t n_splits) {
                AttnF16FlashPC spc{seq_len, start_t, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq,
                                   l, n_splits, attn_scale, hp.attn_logit_softcap};
                [e setComputePipelineState:impl_->psoAttnF16FlashS2];
                [e setBuffer:impl_->stateFlashM offset:0 atIndex:0];
                [e setBuffer:impl_->stateFlashL offset:0 atIndex:1];
                [e setBuffer:impl_->stateFlashO offset:0 atIndex:2];
                [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                [e setBytes:&spc length:sizeof(spc) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                impl_->telemetryDispatches += 1;
            };
            const bool use_online_gqa = (impl_->psoAttnF16Online != nil && hd <= 256u && (hd % 4u) == 0u);
            const bool use_warp32     = (impl_->psoMoeRouteWarp32 != nil && hp.n_experts <= 512u && hp.n_experts_used <= 16u);
            const bool use_res_rms    = (impl_->psoResRmsSimd != nil);
            const bool use_fuse_moe_rms = impl_->useFuseMoeRms && (impl_->psoMoeReduceRmsSimd != nil);
            const bool use_par_argmax   = impl_->useParArgmax && impl_->psoArgmaxStage1 && impl_->psoArgmaxStage2 &&
                                          impl_->stateArgmaxVals && impl_->stateArgmaxIdxs;
            const bool use_moe_gu_nr2 = (impl_->psoMoeDecodeGateUpNr2 != nil);
            const bool use_moe_d_nr2  = (impl_->psoMoeDecodeDownNr2 != nil);

            // 1. Token embedding lookup
            if (ahead) {
                EmbedBatchPC epc{impl_->bindTokenEmbd.byte_offset, impl_->bindTokenEmbd.row_bytes, 1u, hp.n_embd,
                                 static_cast<uint32_t>(impl_->bindTokenEmbd.type), hp.embedding_scale};
                [e setComputePipelineState:impl_->psoEmbedBatch];
                [e setBuffer:impl_->bindTokenEmbd.buf offset:0 atIndex:0];
                [e setBuffer:impl_->stateBestToken offset:tokenSlot(pos - 1u) atIndex:1];
                [e setBuffer:impl_->stateHidden offset:0 atIndex:2];
                [e setBytes:&epc length:sizeof(epc) atIndex:3];
                [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                impl_->telemetryDispatches += 1;
            } else {
                EmbedPC epc{impl_->bindTokenEmbd.byte_offset, impl_->bindTokenEmbd.row_bytes,
                            token_id, hp.n_embd, static_cast<uint32_t>(impl_->bindTokenEmbd.type),
                            hp.embedding_scale};
                [e setComputePipelineState:impl_->psoEmbed];
                [e setBuffer:impl_->bindTokenEmbd.buf offset:0 atIndex:0];
                [e setBuffer:impl_->stateHidden offset:0 atIndex:1];
                [e setBytes:&epc length:sizeof(epc) atIndex:2];
                [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                impl_->telemetryDispatches += 1;
            }
            barrier();

            const uint32_t moe_gu_gx = std::max(1u, (hp.n_ff_exp + (use_moe_gu_nr2 ? 7u : 3u)) / (use_moe_gu_nr2 ? 8u : 4u));
            const uint32_t moe_d_gx  = std::max(1u, (hp.n_embd   + (use_moe_d_nr2  ? 7u : 3u)) / (use_moe_d_nr2  ? 8u : 4u));
            const uint32_t moe_gu_gx_sg2 = std::max(1u, (hp.n_ff_exp + 3u) / 4u);
            const uint32_t moe_d_gx_sg2  = std::max(1u, (hp.n_embd   + 3u) / 4u);

            bool attn_norm_done = false;
            bool output_norm_done = false;

            // What follows attention in a layer whose products take norms and sums along
            const auto encodeCombinedRest = [&](const LayerBindings& lb) {
                impl_->encodeProjection(e, {.a = Impl::unitWeights(lb.attn_output), .x = impl_->stateAttnOut, .out = impl_->stateHidden, .add = true});
                barrier();
                impl_->encodeProjection(e, {.a = Impl::unitWeights(lb.ffn_gate), .b = Impl::unitWeights(lb.ffn_up), .x = impl_->stateHidden,
                                            .out = impl_->stateFfnGate, .norm = lb.ffn_norm.buf, .eps = hp.rms_norm_eps});
                barrier();
                impl_->encodeProjection(e, {.a = Impl::unitWeights(lb.ffn_down), .x = impl_->stateFfnGate, .out = impl_->stateHidden, .add = true});
                barrier();
            };

            // 2. Transformer layers (zero heap allocations inside loop)
            for (uint32_t l = 0; l < hp.n_layers; ++l) {
                const auto& lb = impl_->layerBindings[l];
                const bool combined = lb.combined && !attn_norm_done;
                const auto [start_t, attn_parts, attn_splits] = spans[hp.isWindowedLayer(l) ? 1 : 0];

                if (!attn_norm_done && !combined) {
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.attn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                    barrier();
                }
                attn_norm_done = false;

                // Independent Q, K, V projections read stateNormed, write disjoint buffers
                if (combined) {
                    const auto project = [&](const QuantBinding& q, id<MTLBuffer> to) {
                        impl_->encodeProjection(e, {.a = Impl::unitWeights(q), .x = impl_->stateHidden, .out = to,
                                                    .norm = lb.attn_norm.buf, .eps = hp.rms_norm_eps});
                    };
                    project(lb.attn_q, impl_->stateQ);
                    project(lb.attn_k, impl_->stateK);
                    project(lb.attn_v, impl_->stateV);
                } else if (impl_->m2Fqkv && impl_->psoQkvFused &&
                    lb.attn_q.type == GGMLType::IQ4_XS &&
                    lb.attn_k.type == GGMLType::Q8_0 &&
                    lb.attn_v.type == GGMLType::Q5_K &&
                    (hp.n_embd % 256u) == 0u) {
                    uint32_t tg_q = (q_dim + 15u) / 16u;
                    uint32_t tg_k = (kv_dim + 3u) / 4u;
                    uint32_t tg_v = (kv_dim + 3u) / 4u;
                    FusedQkvPC qkvpc{
                        lb.attn_q.byte_offset, lb.attn_q.row_bytes,
                        lb.attn_k.byte_offset, lb.attn_k.row_bytes,
                        lb.attn_v.byte_offset, lb.attn_v.row_bytes,
                        q_dim, kv_dim, kv_dim, hp.n_embd, tg_q, tg_k
                    };
                    [e setComputePipelineState:impl_->psoQkvFused];
                    [e setBuffer:lb.attn_q.buf offset:0 atIndex:0];
                    [e setBuffer:lb.attn_k.buf offset:0 atIndex:1];
                    [e setBuffer:lb.attn_v.buf offset:0 atIndex:2];
                    [e setBuffer:impl_->stateNormed offset:0 atIndex:3];
                    [e setBuffer:impl_->stateQ offset:0 atIndex:4];
                    [e setBuffer:impl_->stateK offset:0 atIndex:5];
                    [e setBuffer:impl_->stateV offset:0 atIndex:6];
                    [e setBytes:&qkvpc length:sizeof(qkvpc) atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(tg_q + tg_k + tg_v, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                } else {
                    impl_->encodeQMatvecFast(e, lb.plan_q, lb.attn_q, impl_->stateNormed, impl_->stateQ);
                    impl_->encodeQMatvecFast(e, lb.plan_k, lb.attn_k, impl_->stateNormed, impl_->stateK);
                    impl_->encodeQMatvecFast(e, lb.plan_v, lb.attn_v, impl_->stateNormed, impl_->stateV);
                }
                barrier();

                if (one_pass_attention) {
                    AttnDecodePC apc{
                        seq_len, start_t, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq, l, attn_heads, attn_parts, attn_splits,
                        neox ? 1u : 0u, lb.attn_q_norm.valid ? 1u : 0u, lb.attn_k_norm.valid ? 1u : 0u,
                        lb.attn_q_bias.valid ? 1u : 0u, lb.attn_k_bias.valid ? 1u : 0u, lb.attn_v_bias.valid ? 1u : 0u,
                        hp.rms_norm_eps, attn_scale, hp.attn_logit_softcap
                    };
                    auto orDummy = [&](const F32Binding& b) { return b.valid ? b.buf : impl_->dummyF32; };
                    id<MTLBuffer> bufs[] = {impl_->stateQ, impl_->stateK, impl_->stateV, orDummy(lb.attn_q_norm), orDummy(lb.attn_k_norm),
                                            orDummy(lb.attn_q_bias), orDummy(lb.attn_k_bias), orDummy(lb.attn_v_bias),
                                            impl_->stateKCache, impl_->stateVCache};
                    impl_->use(e, Impl::kAttention, impl_->psoAttnDecode);
                    for (NSUInteger i = 0; i < 10u; ++i) [e setBuffer:bufs[i] offset:0 atIndex:i];
                    [e setBytes:&apc length:sizeof(apc) atIndex:10];
                    [e setBuffer:impl_->stateRopeFreq offset:impl_->ropeTable(l) atIndex:11];
                    [e setBuffer:impl_->stateAttnOut offset:0 atIndex:12];
                    [e setBuffer:impl_->stateFlashM offset:0 atIndex:13];
                    [e setBuffer:impl_->stateFlashL offset:0 atIndex:14];
                    [e setBuffer:impl_->stateFlashO offset:0 atIndex:15];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads / attn_heads, attn_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(attn_heads * attn_parts * 32u, 1, 1)];
                    impl_->telemetryDispatches += 1;
                    if (attn_splits > 1u) {
                        barrier();
                        encodeAttentionSum(l, start_t, attn_splits);
                    }
                } else {
                // QK norm + RoPE + KV write
                {
                    QkNormRopeKVPC qpc{
                        hp.n_heads, hp.n_kv_heads, hd, hp.n_rope_dim, impl_->stateMaxSeq, pos,
                        neox ? 1u : 0u,
                        lb.attn_q_norm.valid ? 1u : 0u,
                        lb.attn_k_norm.valid ? 1u : 0u,
                        lb.attn_q_bias.valid ? 1u : 0u,
                        lb.attn_k_bias.valid ? 1u : 0u,
                        lb.attn_v_bias.valid ? 1u : 0u,
                        hp.rms_norm_eps, hp.layerRopeBase(l), hp.layerRopeScale(l), l
                    };
                    [e setComputePipelineState:impl_->psoQkNormRopeKV];
                    [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateK offset:0 atIndex:1];
                    [e setBuffer:impl_->stateV offset:0 atIndex:2];
                    [e setBuffer:(lb.attn_q_norm.valid ? lb.attn_q_norm.buf : impl_->dummyF32) offset:0 atIndex:3];
                    [e setBuffer:(lb.attn_k_norm.valid ? lb.attn_k_norm.buf : impl_->dummyF32) offset:0 atIndex:4];
                    [e setBuffer:(lb.attn_q_bias.valid ? lb.attn_q_bias.buf : impl_->dummyF32) offset:0 atIndex:5];
                    [e setBuffer:(lb.attn_k_bias.valid ? lb.attn_k_bias.buf : impl_->dummyF32) offset:0 atIndex:6];
                    [e setBuffer:(lb.attn_v_bias.valid ? lb.attn_v_bias.buf : impl_->dummyF32) offset:0 atIndex:7];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:8];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:9];
                    [e setBytes:&qpc length:sizeof(qpc) atIndex:10];
                    [e setBuffer:impl_->stateRopeFreq offset:impl_->ropeTable(l) atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads + hp.n_kv_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                }
                barrier();

                // GQA attention (FlashDecoding GQA-grouped split-KV fast path)
                if (use_flash_gqa) {
                    const uint32_t active_len = (seq_len > start_t) ? (seq_len - start_t) : 0u;
                    const uint32_t n_splits = (active_len <= 32u)
                                                  ? 1u
                                                  : std::min<uint32_t>(32u, (active_len + 31u) / 32u);
                    AttnF16FlashPC fpc{seq_len, start_t, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq,
                                       l, n_splits, attn_scale, hp.attn_logit_softcap};
                    impl_->use(e, Impl::kAttention, impl_->psoAttnF16FlashS1);
                    [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                    [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                    [e setBuffer:impl_->stateFlashM offset:0 atIndex:4];
                    [e setBuffer:impl_->stateFlashL offset:0 atIndex:5];
                    [e setBuffer:impl_->stateFlashO offset:0 atIndex:6];
                    [e setBytes:&fpc length:sizeof(fpc) atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_kv_heads, n_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(gqa_ratio * 32u, 1, 1)];
                    impl_->telemetryDispatches += 1;
                    if (n_splits > 1u) {
                        barrier();
                        encodeAttentionSum(l, start_t, n_splits);
                    }
                } else {
                    AttnF16PC apc{seq_len, start_t, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq,
                                  l, attn_scale, hp.attn_logit_softcap};
                    if (use_online_gqa) {
                        impl_->use(e, Impl::kAttention, impl_->psoAttnF16Online);
                        [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                        [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                        [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                        [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                        [e setBytes:&apc length:sizeof(apc) atIndex:4];
                    } else {
                        impl_->use(e, Impl::kAttention, impl_->psoAttnF16);
                        [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                        [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                        [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                        [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                        [e setBuffer:impl_->stateScores offset:0 atIndex:4];
                        [e setBytes:&apc length:sizeof(apc) atIndex:5];
                    }
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                }
                }
                barrier();

                if (combined) {
                    encodeCombinedRest(lb);
                } else {
                // Attention output projection
                impl_->encodeQMatvecFast(e, lb.plan_out, lb.attn_output, impl_->stateAttnOut, impl_->stateAttnProj);
                barrier();

                // Post-attention norm + residual + FFN RMSNorm
                if (lb.post_attn_norm.valid) {
                    impl_->encodeRmsSingle(e, impl_->stateAttnProj, lb.post_attn_norm.buf, impl_->stateAttnProj,
                                           hp.n_embd, hp.rms_norm_eps);
                    barrier();
                    impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
                    barrier();
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.ffn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                    barrier();
                } else if (use_res_rms) {
                    impl_->encodeResidualRms(e, impl_->stateHidden, impl_->stateAttnProj, lb.ffn_norm.buf, impl_->stateNormed,
                                             hp.n_embd, hp.rms_norm_eps);
                    barrier();
                } else {
                    impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
                    barrier();
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.ffn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                    barrier();
                }

                // FFN / MoE
                if (hp.is_moe) {
                    impl_->encodeF32MatvecFast(e, lb.plan_router, lb.ffn_gate_inp,
                                               impl_->stateNormed, impl_->stateRouterLogits);
                    barrier();

                    {
                        RouteTopKPC rpc{hp.n_experts, hp.n_experts_used,
                                        hp.norm_expert_weights ? 1u : 0u, hp.expert_weights_scale};
                        impl_->use(e, Impl::kChooseExperts, use_warp32 ? impl_->psoMoeRouteWarp32 : impl_->psoMoeRoute);
                        [e setBuffer:impl_->stateRouterLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:1];
                        [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(use_warp32 ? 32 : 128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    }
                    barrier();

                    {
                        MoeDecodeFusedPC mpc{
                            lb.ffn_gate_exps.byte_offset, lb.ffn_up_exps.byte_offset,
                            lb.ffn_gate_exps.slice_bytes, lb.ffn_gate_exps.row_bytes, lb.ffn_up_exps.row_bytes,
                            hp.n_ff_exp, hp.n_embd,
                            static_cast<uint32_t>(lb.ffn_gate_exps.type),
                            static_cast<uint32_t>(lb.ffn_up_exps.type)
                        };
                        const bool use_moe_gu_row = impl_->m25MoeRow && !impl_->m25MoeSg2 && impl_->psoMoeGateUpRow &&
                                                    Impl::tunedIq4Experts(lb.ffn_gate_exps) && Impl::tunedIq4Experts(lb.ffn_up_exps);
                        const bool use_moe_gu_2blk_sg2 = impl_->m25MoeSg2 && impl_->psoMoeGateUpIQ4XS2BlkSg2 &&
                                                         lb.ffn_gate_exps.type == GGMLType::IQ4_XS &&
                                                         lb.ffn_up_exps.type == GGMLType::IQ4_XS &&
                                                         (hp.n_embd % 256u) == 0u;
                        const bool use_moe_gu_2blk = !use_moe_gu_2blk_sg2 && impl_->m2MoeIq4 && impl_->psoMoeGateUpIQ4XS2Blk &&
                                                     lb.ffn_gate_exps.type == GGMLType::IQ4_XS &&
                                                     lb.ffn_up_exps.type == GGMLType::IQ4_XS &&
                                                     (hp.n_embd % 256u) == 0u;
                        impl_->use(e, Impl::kExpertsUp, (use_moe_gu_row ? impl_->psoMoeGateUpRow
                                                  : use_moe_gu_2blk_sg2 ? impl_->psoMoeGateUpIQ4XS2BlkSg2
                                                  : (use_moe_gu_2blk ? impl_->psoMoeGateUpIQ4XS2Blk
                                                  : (use_moe_gu_nr2 ? impl_->psoMoeDecodeGateUpNr2 : impl_->psoMoeDecodeGateUp))));
                        [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                        [e setBuffer:impl_->stateNormed offset:0 atIndex:1];
                        [e setBuffer:impl_->stateMoeAct offset:0 atIndex:2];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                        [e setBytes:&mpc length:sizeof(mpc) atIndex:4];
                        [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(use_moe_gu_row || use_moe_gu_2blk_sg2 ? moe_gu_gx_sg2 : moe_gu_gx, hp.n_experts_used, 1)
                            threadsPerThreadgroup:MTLSizeMake(use_moe_gu_2blk_sg2 ? 64 : 128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    }
                    barrier();

                    const bool use_moe_down_reduce = impl_->m25MoeDownReduce && impl_->psoMoeDownReduceIQ4XSSg2 &&
                                                     lb.ffn_down_exps.type == GGMLType::IQ4_XS &&
                                                     (hp.n_ff_exp % 256u) == 0u;
                    if (use_moe_down_reduce) {
                        MoeGroupedDownPC dpc{
                            lb.ffn_down_exps.byte_offset, lb.ffn_down_exps.slice_bytes, lb.ffn_down_exps.row_bytes,
                            hp.n_embd, hp.n_ff_exp, hp.n_experts_used
                        };
                        impl_->use(e, Impl::kExpertsDown, impl_->psoMoeDownReduceIQ4XSSg2);
                        [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                        [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                        [e setBuffer:impl_->stateHidden offset:0 atIndex:2];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                        [e setBuffer:impl_->stateTopWeights offset:0 atIndex:4];
                        [e setBytes:&dpc length:sizeof(dpc) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(moe_d_gx_sg2, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                    } else {
                        {
                            MoeGroupedDownPC dpc{
                                lb.ffn_down_exps.byte_offset, lb.ffn_down_exps.slice_bytes, lb.ffn_down_exps.row_bytes,
                                hp.n_embd, hp.n_ff_exp, static_cast<uint32_t>(lb.ffn_down_exps.type)
                            };
                            const bool use_moe_d_row4 = impl_->m25MoeRow && !impl_->m25MoeSg2 && !impl_->m25MoeDownNb3 &&
                                                        impl_->psoMoeDownRow4 && Impl::tunedIq4Experts(lb.ffn_down_exps) &&
                                                        hp.n_embd % 4u == 0u;
                            const bool use_moe_d_1blk_sg2 = impl_->m25MoeDownNb3 && impl_->psoMoeDownIQ4XS1BlkSg2 &&
                                                            lb.ffn_down_exps.type == GGMLType::IQ4_XS &&
                                                            (hp.n_ff_exp % 256u) == 0u;
                            const bool use_moe_d_2blk_sg2 = !use_moe_d_1blk_sg2 && impl_->m25MoeSg2 && impl_->psoMoeDownIQ4XS2BlkSg2 &&
                                                            lb.ffn_down_exps.type == GGMLType::IQ4_XS &&
                                                            (hp.n_ff_exp % 256u) == 0u;
                            const bool use_moe_d_2blk = !use_moe_d_1blk_sg2 && !use_moe_d_2blk_sg2 &&
                                                        impl_->m2MoeIq4 && impl_->psoMoeDownIQ4XS2Blk &&
                                                        lb.ffn_down_exps.type == GGMLType::IQ4_XS &&
                                                        (hp.n_ff_exp % 256u) == 0u;
                            const bool d_sg2 = use_moe_d_1blk_sg2 || use_moe_d_2blk_sg2;
                            impl_->use(e, Impl::kExpertsDown, (use_moe_d_row4 ? impl_->psoMoeDownRow4
                                                      : use_moe_d_1blk_sg2 ? impl_->psoMoeDownIQ4XS1BlkSg2
                                                      : (use_moe_d_2blk_sg2 ? impl_->psoMoeDownIQ4XS2BlkSg2
                                                      : (use_moe_d_2blk ? impl_->psoMoeDownIQ4XS2Blk
                                                      : (use_moe_d_nr2 ? impl_->psoMoeDecodeDownNr2 : impl_->psoMoeDecodeDown)))));
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:2];
                            [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(use_moe_d_row4 ? (hp.n_embd + 15u) / 16u : d_sg2 ? moe_d_gx_sg2 : moe_d_gx,
                                                                 hp.n_experts_used, 1)
                                threadsPerThreadgroup:MTLSizeMake(d_sg2 ? 64 : 128, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        }
                        barrier();

                        const bool has_next_norm = (l + 1u < hp.n_layers) || want_head;
                        if (use_fuse_moe_rms && has_next_norm) {
                            id<MTLBuffer> next_w = (l + 1u < hp.n_layers)
                                ? impl_->layerBindings[l + 1u].attn_norm.buf
                                : impl_->bindOutputNorm.buf;
                            MoeReduceRmsPC rpc{hp.n_embd, hp.n_experts_used, hp.rms_norm_eps};
                            const bool wide = impl_->psoMoeReduceRmsWide != nil && (hp.n_embd % 4u) == 0u;
                            [e setComputePipelineState:(wide ? impl_->psoMoeReduceRmsWide : impl_->psoMoeReduceRmsSimd)];
                            [e setBuffer:impl_->stateHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                            [e setBuffer:next_w offset:0 atIndex:3];
                            [e setBuffer:impl_->stateNormed offset:0 atIndex:4];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(wide ? Impl::wideThreads(impl_->psoMoeReduceRmsWide, hp.n_embd) : 256, 1, 1)];
                            impl_->telemetryDispatches += 1;
                            if (l + 1u < hp.n_layers) attn_norm_done = true;
                            else output_norm_done = true;
                        } else {
                            MoeDecodeReducePC rpc{hp.n_embd, hp.n_experts_used};
                            [e setComputePipelineState:impl_->psoMoeDecodeReduce];
                            [e setBuffer:impl_->stateHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                            [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        }
                        barrier();
                    }
                } else {
                    // Dense FFN: gate and up read stateNormed and write disjoint buffers -> concurrent!
                    impl_->encodeQMatvecFast(e, lb.plan_ffn_gate, lb.ffn_gate, impl_->stateNormed, impl_->stateFfnGate);
                    impl_->encodeQMatvecFast(e, lb.plan_ffn_up,   lb.ffn_up,   impl_->stateNormed, impl_->stateFfnUp);
                    barrier();
                    impl_->encodeElemwise(e, impl_->stateFfnGate, impl_->stateFfnUp, impl_->stateFfnGate, hp.n_ff, act_op);
                    barrier();
                    impl_->encodeQMatvecFast(e, lb.plan_ffn_down, lb.ffn_down, impl_->stateFfnGate, impl_->stateFfnDown);
                    barrier();
                    if (lb.post_ffn_norm.valid) {
                        impl_->encodeRmsSingle(e, impl_->stateFfnDown, lb.post_ffn_norm.buf, impl_->stateFfnDown,
                                               hp.n_embd, hp.rms_norm_eps);
                        barrier();
                    }
                    const bool last = l + 1u == hp.n_layers;
                    if (use_res_rms && (!last || want_head)) {
                        impl_->encodeResidualRms(e, impl_->stateHidden, impl_->stateFfnDown,
                                                 last ? impl_->bindOutputNorm.buf : impl_->layerBindings[l + 1u].attn_norm.buf,
                                                 impl_->stateNormed, hp.n_embd, hp.rms_norm_eps);
                        (last ? output_norm_done : attn_norm_done) = true;
                    } else {
                        impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateFfnDown, impl_->stateHidden, hp.n_embd, 0u);
                    }
                    barrier();
                }
                }

                // S1.2: 2-CB early-commit overlap so GPU starts cb0 while CPU encodes cb1
                if (do_split_cb && !ahead && cb0 == nil && (l + 1u == impl_->splitCbLayer)) {
                    [e endEncoding];
                    [cb commit];
                    impl_->telemetryCmdBuffers += 1;
                    cb0 = cb;
                    cb = newCb();
                    e = newEnc(cb);
                }
            }

            // 3. Final output RMSNorm + optional LM head + optional greedy argmax / GPU sample filter
            if (want_head) {
                if (!output_norm_done && impl_->combinedHead) {
                    impl_->encodeProjection(e, {.a = Impl::unitWeights(impl_->bindLmHead), .x = impl_->stateHidden, .out = impl_->stateLogits,
                                                .norm = impl_->bindOutputNorm.buf, .eps = hp.rms_norm_eps});
                } else {
                    if (!output_norm_done) {
                        impl_->encodeRmsSingle(e, impl_->stateHidden, impl_->bindOutputNorm.buf, impl_->stateNormed,
                                               hp.n_embd, hp.rms_norm_eps);
                        barrier();
                    }
                    impl_->encodeQMatvecFast(e, impl_->planLmHead, impl_->bindLmHead, impl_->stateNormed, impl_->stateLogits);
                }

                const bool sf_active = impl_->useGpuSampleFilter && sample_filter != nullptr &&
                                       sample_filter->enabled && use_par_argmax &&
                                       impl_->psoApplyRepeatPenalty && impl_->psoArgmaxValStage2 &&
                                       impl_->psoFilterLogits && impl_->stateBestVal &&
                                       impl_->stateCandCount && impl_->stateCandVals &&
                                       impl_->stateCandIdxs && impl_->stateRecentTokens;
                if (sf_active) {
                    barrier();
                    if (sample_filter->repeat_penalty > 1.0f && sample_filter->n_recent > 0u &&
                        sample_filter->recent_tokens != nullptr) {
                        const uint32_t nr = std::min<uint32_t>(sample_filter->n_recent, 64u);
                        std::memcpy([impl_->stateRecentTokens contents], sample_filter->recent_tokens,
                                    static_cast<size_t>(nr) * sizeof(uint32_t));
                        RepeatPenaltyPC rpc{hp.vocab_size, nr, sample_filter->repeat_penalty};
                        [e setComputePipelineState:impl_->psoApplyRepeatPenalty];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateRecentTokens offset:0 atIndex:1];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                        sf_ran_penalty = true;
                    }
                    constexpr uint32_t kArgmaxTg = 128u;
                    if (sample_filter->temperature <= 0.0f) {
                        ArgmaxPC apc1{hp.vocab_size};
                        [e setComputePipelineState:impl_->psoArgmaxStage1];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:1];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:2];
                        [e setBytes:&apc1 length:sizeof(apc1) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(kArgmaxTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                        ArgmaxPC apc2{kArgmaxTg};
                        [e setComputePipelineState:impl_->psoArgmaxStage2];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBestToken offset:0 atIndex:2];
                        [e setBytes:&apc2 length:sizeof(apc2) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxTg, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        sf_ran_greedy = true;
                    } else if (sample_filter->top_k > 0u && sample_filter->top_k <= 256u) {
                        ArgmaxPC apc1{hp.vocab_size};
                        [e setComputePipelineState:impl_->psoArgmaxStage1];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:1];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:2];
                        [e setBytes:&apc1 length:sizeof(apc1) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(kArgmaxTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                        ArgmaxPC apc2{kArgmaxTg};
                        [e setComputePipelineState:impl_->psoArgmaxValStage2];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBestToken offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBestVal offset:0 atIndex:3];
                        [e setBuffer:impl_->stateCandCount offset:0 atIndex:4];
                        [e setBytes:&apc2 length:sizeof(apc2) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxTg, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                        const float margin = std::max(18.0f * sample_filter->temperature, 12.0f);
                        FilterLogitsPC fpc{hp.vocab_size, margin, GpuSampleFilter::kMaxCandidates};
                        [e setComputePipelineState:impl_->psoFilterLogits];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBestVal offset:0 atIndex:1];
                        [e setBuffer:impl_->stateCandCount offset:0 atIndex:2];
                        [e setBuffer:impl_->stateCandVals offset:0 atIndex:3];
                        [e setBuffer:impl_->stateCandIdxs offset:0 atIndex:4];
                        [e setBytes:&fpc length:sizeof(fpc) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        sf_ran_filter = true;
                    }
                } else if (greedy_token_out != nullptr) {
                    barrier();
                    if (use_par_argmax) {
                        constexpr uint32_t kArgmaxTg = 128u;
                        ArgmaxPC apc1{hp.vocab_size};
                        [e setComputePipelineState:impl_->psoArgmaxStage1];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:1];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:2];
                        [e setBytes:&apc1 length:sizeof(apc1) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(kArgmaxTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                        barrier();
                        ArgmaxPC apc2{kArgmaxTg};
                        [e setComputePipelineState:impl_->psoArgmaxStage2];
                        [e setBuffer:impl_->stateArgmaxVals offset:0 atIndex:0];
                        [e setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBestToken offset:tokenSlot(pos) atIndex:2];
                        [e setBytes:&apc2 length:sizeof(apc2) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxTg, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    } else {
                        ArgmaxPC apc{hp.vocab_size};
                        [e setComputePipelineState:impl_->psoArgmaxF32];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBestToken offset:tokenSlot(pos) atIndex:1];
                        [e setBytes:&apc length:sizeof(apc) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    }
                }
            }

            [e endEncoding];
            };

            auto& next = impl_->ahead;
            const bool adopted = next.cb != nil && next.pos == pos && greedy_only &&
                                 static_cast<const uint32_t*>([impl_->stateBestToken contents])[(pos - 1u) & 3u] == token_id;
            if (next.cb != nil && !adopted) impl_->dropAhead();

            double enc_ms = 0.0;
            id<MTLCommandBuffer> first = nil, last = nil;
            if (adopted) {
                last = next.cb;
                next.cb = nil;
            } else {
                const auto t_enc0 = std::chrono::steady_clock::now();
                encodePass(pos, false);
                enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
                first = cb0;
                last = cb;
                [last commit];
            }
            const auto t_wait0 = std::chrono::steady_clock::now();
            if (greedy_only && greedy_continues && impl_->useRunAhead && impl_->psoEmbedBatch != nil && pos + 1u < impl_->stateMaxSeq) {
                encodePass(pos + 1u, true);
                [cb commit];
                next.cb = cb;
                next.pos = pos + 1u;
            }
            cb = cb0 = nil;
            e = nil;
            [last waitUntilCompleted];
            const double wait_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wait0).count();
            for (id<MTLCommandBuffer> done : {first, last}) {
                if (done != nil && !commandBufferSucceeded(done, impl_->lastErr, impl_->outOfMemory)) {
                    impl_->dropAhead();
                    return false;
                }
            }
            impl_->telemetryCmdBuffers += 1;
            const CFTimeInterval gpu_end = [last GPUEndTime];
            const CFTimeInterval gpu_start = std::max(first != nil && [first GPUStartTime] > 0.0 ? [first GPUStartTime] : [last GPUStartTime],
                                                      adopted ? next.previous_end : 0.0);
            const double gpu_ms = gpu_end > gpu_start && gpu_start > 0.0 ? (gpu_end - gpu_start) * 1000.0 : 0.0;
            impl_->telemetryGpuHwMs += gpu_ms;
            impl_->telemetryDecodeGpuHwMs += gpu_ms;
            impl_->telemetryHostSyncMs += adopted ? std::max(0.0, (gpu_start - next.previous_end) * 1000.0)
                                                  : enc_ms + std::max(0.0, wait_ms - gpu_ms);
            next.previous_end = gpu_end;

            impl_->fastDecodeTokens += 1;
            impl_->fastDecodeLayers += hp.n_layers;
            impl_->telemetryGpuOpCalls += (1u + static_cast<uint64_t>(hp.n_layers) * 12u + (want_head ? 3u : 0u));

            if (want_head) {
                if (sample_filter != nullptr && (sf_ran_greedy || sf_ran_filter || sf_ran_penalty)) {
                    sample_filter->repeat_penalty_applied_on_gpu = sf_ran_penalty;
                    if (sf_ran_greedy) {
                        sample_filter->used_gpu_greedy = true;
                        sample_filter->greedy_token = *static_cast<const uint32_t*>([impl_->stateBestToken contents]);
                    } else if (sf_ran_filter) {
                        const uint32_t cnt = *static_cast<const uint32_t*>([impl_->stateCandCount contents]);
                        if (cnt >= sample_filter->top_k && cnt <= GpuSampleFilter::kMaxCandidates) {
                            sample_filter->used_gpu_candidates = true;
                            sample_filter->cand_count = cnt;
                            std::memcpy(sample_filter->cand_vals, [impl_->stateCandVals contents],
                                        static_cast<size_t>(cnt) * sizeof(float));
                            std::memcpy(sample_filter->cand_idxs, [impl_->stateCandIdxs contents],
                                        static_cast<size_t>(cnt) * sizeof(uint32_t));
                        } else if (logits_out != nullptr) {
                            std::memcpy(logits_out, [impl_->stateLogits contents],
                                        static_cast<size_t>(hp.vocab_size) * sizeof(float));
                        }
                    } else if (logits_out != nullptr) {
                        std::memcpy(logits_out, [impl_->stateLogits contents],
                                    static_cast<size_t>(hp.vocab_size) * sizeof(float));
                    }
                } else {
                    if (greedy_token_out != nullptr) {
                        *greedy_token_out = static_cast<const uint32_t*>([impl_->stateBestToken contents])[pos & 3u];
                    }
                    if (logits_out != nullptr) {
                        std::memcpy(logits_out, [impl_->stateLogits contents],
                                    static_cast<size_t>(hp.vocab_size) * sizeof(float));
                    }
                }
            }
            return true;
        }

        impl_->dropAhead();
        id<MTLCommandBuffer> cb = per_op_trace ? nil : [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = per_op_trace ? nil : [cb computeCommandEncoder];
        auto t_enc0 = std::chrono::steady_clock::now();

        auto runStep = [&](const std::string& op_name, const std::string& dtype,
                           const std::string& in_sh, const std::string& out_sh,
                           auto&& encode_fn) -> bool {
            const uint64_t d0 = impl_->telemetryDispatches;
            impl_->lastSelectedKernel.clear();
            impl_->lastKernelReason.clear();
            if (!per_op_trace) {
                encode_fn(enc);
                impl_->recordOp(op_name, "decode", in_sh, out_sh, dtype, impl_->telemetryDispatches - d0, 0.0, 0.0,
                                impl_->lastSelectedKernel, impl_->lastKernelReason);
                return true;
            }
            id<MTLCommandBuffer> stepCb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> stepEnc = [stepCb computeCommandEncoder];
            auto ts0 = std::chrono::steady_clock::now();
            encode_fn(stepEnc);
            [stepEnc endEncoding];
            auto ts1 = std::chrono::steady_clock::now();
            double enc_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            double gpu_ms = 0.0, host_ms = 0.0;
            if (!impl_->commitAndWait(stepCb, false, enc_ms, &gpu_ms, &host_ms)) return false;
            impl_->recordOp(op_name, "decode", in_sh, out_sh, dtype, impl_->telemetryDispatches - d0, gpu_ms, host_ms,
                            impl_->lastSelectedKernel, impl_->lastKernelReason);
            return true;
        };

        // 1. Token embedding lookup
        if (!runStep("embed_lookup_quant", ggmlTypeShortName(impl_->bindTokenEmbd.type),
                     "[1]", "[" + std::to_string(hp.n_embd) + "]",
                     [&](id<MTLComputeCommandEncoder> e) {
            EmbedPC epc{impl_->bindTokenEmbd.byte_offset, impl_->bindTokenEmbd.row_bytes,
                        token_id, hp.n_embd, static_cast<uint32_t>(impl_->bindTokenEmbd.type),
                        hp.embedding_scale};
            [e setComputePipelineState:impl_->psoEmbed];
            [e setBuffer:impl_->bindTokenEmbd.buf offset:0 atIndex:0];
            [e setBuffer:impl_->stateHidden offset:0 atIndex:1];
            [e setBytes:&epc length:sizeof(epc) atIndex:2];
            [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            impl_->telemetryDispatches += 1;
        })) return false;

        // 2. Transformer layers
        bool next_attn_norm_done = false;
        bool output_norm_done = false;
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& lb = impl_->layerBindings[l];
            const std::string hsh = "[" + std::to_string(hp.n_embd) + "]";

            if (!next_attn_norm_done) {
                if (!runStep("attn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.attn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                })) return false;
            }
            next_attn_norm_done = false;

            if (!runStep("attn_q_proj", ggmlTypeShortName(lb.attn_q.type), hsh, "[" + std::to_string(q_dim) + "]",
                         [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeQMatvec(e, lb.attn_q, impl_->stateNormed, impl_->stateQ, nil, 0xFFFFFFFFu);
            })) return false;
            if (!runStep("attn_k_proj", ggmlTypeShortName(lb.attn_k.type), hsh, "[" + std::to_string(kv_dim) + "]",
                         [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeQMatvec(e, lb.attn_k, impl_->stateNormed, impl_->stateK, nil, 0xFFFFFFFFu);
            })) return false;
            if (!runStep("attn_v_proj", ggmlTypeShortName(lb.attn_v.type), hsh, "[" + std::to_string(kv_dim) + "]",
                         [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeQMatvec(e, lb.attn_v, impl_->stateNormed, impl_->stateV, nil, 0xFFFFFFFFu);
            })) return false;

            if (!runStep("qk_norm_rope_kv_write", "F16", "[Q:" + std::to_string(q_dim) + ",KV:" + std::to_string(kv_dim) + "]",
                         "kv_cache", [&](id<MTLComputeCommandEncoder> e) {
                QkNormRopeKVPC qpc{
                    hp.n_heads, hp.n_kv_heads, hd, hp.n_rope_dim, impl_->stateMaxSeq, pos,
                    neox ? 1u : 0u,
                    lb.attn_q_norm.valid ? 1u : 0u,
                    lb.attn_k_norm.valid ? 1u : 0u,
                    lb.attn_q_bias.valid ? 1u : 0u,
                    lb.attn_k_bias.valid ? 1u : 0u,
                    lb.attn_v_bias.valid ? 1u : 0u,
                    hp.rms_norm_eps, hp.layerRopeBase(l), hp.layerRopeScale(l), l
                };
                [e setComputePipelineState:impl_->psoQkNormRopeKV];
                [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                [e setBuffer:impl_->stateK offset:0 atIndex:1];
                [e setBuffer:impl_->stateV offset:0 atIndex:2];
                [e setBuffer:(lb.attn_q_norm.valid ? lb.attn_q_norm.buf : impl_->dummyF32) offset:0 atIndex:3];
                [e setBuffer:(lb.attn_k_norm.valid ? lb.attn_k_norm.buf : impl_->dummyF32) offset:0 atIndex:4];
                [e setBuffer:(lb.attn_q_bias.valid ? lb.attn_q_bias.buf : impl_->dummyF32) offset:0 atIndex:5];
                [e setBuffer:(lb.attn_k_bias.valid ? lb.attn_k_bias.buf : impl_->dummyF32) offset:0 atIndex:6];
                [e setBuffer:(lb.attn_v_bias.valid ? lb.attn_v_bias.buf : impl_->dummyF32) offset:0 atIndex:7];
                [e setBuffer:impl_->stateKCache offset:0 atIndex:8];
                [e setBuffer:impl_->stateVCache offset:0 atIndex:9];
                [e setBytes:&qpc length:sizeof(qpc) atIndex:10];
                [e setBuffer:impl_->stateRopeFreq offset:impl_->ropeTable(l) atIndex:11];
                [e dispatchThreadgroups:MTLSizeMake(hp.n_heads + hp.n_kv_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                impl_->telemetryDispatches += 1;
            })) return false;

            if (!runStep("gqa_attention_f16kv", "F16", "[Q:" + std::to_string(q_dim) + ",seq:" + std::to_string(seq_len) + "]",
                         "[" + std::to_string(q_dim) + "]", [&](id<MTLComputeCommandEncoder> e) {
                const uint32_t window = hp.layerWindow(l);
                AttnF16PC apc{seq_len, window > 0u && seq_len > window ? seq_len - window : 0u, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq,
                              l, attn_scale, hp.attn_logit_softcap};
                if (impl_->psoAttnF16Online && hd <= 256u && (hd % 4u) == 0u) {
                    impl_->lastSelectedKernel = "hydroxl_gqa_attention_f16kv_online";
                    impl_->lastKernelReason   = "Coalesced half4 online-softmax GQA without global scores buffer";
                    [e setComputePipelineState:impl_->psoAttnF16Online];
                    [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                    [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                    [e setBytes:&apc length:sizeof(apc) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    impl_->lastSelectedKernel = "hydroxl_gqa_attention_f16kv";
                    impl_->lastKernelReason   = "Legacy scores-buffer GQA fallback";
                    [e setComputePipelineState:impl_->psoAttnF16];
                    [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                    [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                    [e setBuffer:impl_->stateScores offset:0 atIndex:4];
                    [e setBytes:&apc length:sizeof(apc) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                impl_->telemetryDispatches += 1;
            })) return false;

            if (!runStep("attn_out_proj", ggmlTypeShortName(lb.attn_output.type),
                         "[" + std::to_string(q_dim) + "]", hsh,
                         [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeQMatvec(e, lb.attn_output, impl_->stateAttnOut, impl_->stateAttnProj, nil, 0xFFFFFFFFu);
            })) return false;

            if (lb.post_attn_norm.valid) {
                if (!runStep("post_attn_norm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsSingle(e, impl_->stateAttnProj, lb.post_attn_norm.buf, impl_->stateAttnProj,
                                           hp.n_embd, hp.rms_norm_eps);
                })) return false;
                if (!runStep("residual_add_attn", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
                })) return false;
                if (!runStep("ffn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.ffn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                })) return false;
            } else if (impl_->psoResRmsSimd) {
                if (!runStep("residual_add_ffn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->lastSelectedKernel = "hydroxl_residual_rmsnorm_simd";
                    impl_->lastKernelReason   = "Fused attn residual add + FFN RMSNorm";
                    RmsPC rpc{hp.n_embd, hp.rms_norm_eps};
                    [e setComputePipelineState:impl_->psoResRmsSimd];
                    [e setBuffer:impl_->stateHidden offset:0 atIndex:0];
                    [e setBuffer:impl_->stateAttnProj offset:0 atIndex:1];
                    [e setBuffer:lb.ffn_norm.buf offset:0 atIndex:2];
                    [e setBuffer:impl_->stateNormed offset:0 atIndex:3];
                    [e setBytes:&rpc length:sizeof(rpc) atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;
            } else {
                if (!runStep("residual_add_attn", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
                })) return false;
                if (!runStep("ffn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsSingle(e, impl_->stateHidden, lb.ffn_norm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                })) return false;
            }

            if (hp.is_moe) {
                if (!runStep("moe_router_proj", "F32", hsh, "[" + std::to_string(hp.n_experts) + "]",
                             [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatvecF32(e, lb.ffn_gate_inp, hp.n_experts, hp.n_embd,
                                            impl_->stateNormed, impl_->stateRouterLogits);
                })) return false;

                if (!runStep("moe_topk_route", "F32", "[" + std::to_string(hp.n_experts) + "]",
                             "[k=" + std::to_string(hp.n_experts_used) + "]",
                             [&](id<MTLComputeCommandEncoder> e) {
                    RouteTopKPC rpc{hp.n_experts, hp.n_experts_used,
                                    hp.norm_expert_weights ? 1u : 0u, hp.expert_weights_scale};
                    if (impl_->psoMoeRouteWarp32 && hp.n_experts <= 512u && hp.n_experts_used <= 16u) {
                        impl_->lastSelectedKernel = "hydroxl_moe_route_topk_warp32";
                        impl_->lastKernelReason   = "Barrier-free 32-lane SIMD top-k selection";
                        [e setComputePipelineState:impl_->psoMoeRouteWarp32];
                        [e setBuffer:impl_->stateRouterLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:1];
                        [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        impl_->lastSelectedKernel = "hydroxl_moe_route_topk";
                        impl_->lastKernelReason   = "Legacy multi-barrier router fallback";
                        [e setComputePipelineState:impl_->psoMoeRoute];
                        [e setBuffer:impl_->stateRouterLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:1];
                        [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    impl_->telemetryDispatches += 1;
                })) return false;

                if (hp.ffn_activation == FFNActivation::SWIGLU) {
                    // Phase 39 NR0=2 parallel fused MoE decode (with specialized IQ4_XS/K-quant down path!)
                    if (!runStep("moe_decode_gate_up_swiglu", ggmlTypeShortName(lb.ffn_gate_exps.type),
                                 "[k=" + std::to_string(hp.n_experts_used) + "," + std::to_string(hp.n_embd) + "]",
                                 "[k=" + std::to_string(hp.n_experts_used) + "," + std::to_string(hp.n_ff_exp) + "]",
                                 [&](id<MTLComputeCommandEncoder> e) {
                        MoeDecodeFusedPC mpc{
                            lb.ffn_gate_exps.byte_offset, lb.ffn_up_exps.byte_offset,
                            lb.ffn_gate_exps.slice_bytes, lb.ffn_gate_exps.row_bytes, lb.ffn_up_exps.row_bytes,
                            hp.n_ff_exp, hp.n_embd,
                            static_cast<uint32_t>(lb.ffn_gate_exps.type),
                            static_cast<uint32_t>(lb.ffn_up_exps.type)
                        };
                        if (impl_->psoMoeDecodeGateUpNr2) {
                            impl_->lastSelectedKernel = "hydroxl_moe_decode_gate_up_swiglu_nr2";
                            impl_->lastKernelReason   = "NR0=2 fused MoE gate+up+SwiGLU with threadgroup LUT (optimal occupancy)";
                            [e setComputePipelineState:impl_->psoMoeDecodeGateUpNr2];
                            [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateNormed offset:0 atIndex:1];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:2];
                            [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                            [e setBytes:&mpc length:sizeof(mpc) atIndex:4];
                            [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:5];
                            const uint32_t gx = (hp.n_ff_exp + 7u) / 8u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts_used, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeDecodeGateUp];
                            [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateNormed offset:0 atIndex:1];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:2];
                            [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                            [e setBytes:&mpc length:sizeof(mpc) atIndex:4];
                            [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:5];
                            const uint32_t gx = (hp.n_ff_exp + 3u) / 4u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts_used, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runStep("moe_decode_down", ggmlTypeShortName(lb.ffn_down_exps.type),
                                 "[k=" + std::to_string(hp.n_experts_used) + "," + std::to_string(hp.n_ff_exp) + "]",
                                 "[k=" + std::to_string(hp.n_experts_used) + "," + std::to_string(hp.n_embd) + "]",
                                 [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupedDownPC dpc{
                            lb.ffn_down_exps.byte_offset, lb.ffn_down_exps.slice_bytes, lb.ffn_down_exps.row_bytes,
                            hp.n_embd, hp.n_ff_exp, static_cast<uint32_t>(lb.ffn_down_exps.type)
                        };
                        if (impl_->psoMoeDecodeDownNr2) {
                            impl_->lastSelectedKernel = "hydroxl_moe_decode_down_nr2";
                            impl_->lastKernelReason   = "NR0=2 specialized MoE down (IQ4_XS/Q4_K/Q5_K/Q8_0) replacing dot_any_row";
                            [e setComputePipelineState:impl_->psoMoeDecodeDownNr2];
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:2];
                            [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:4];
                            const uint32_t gx = (hp.n_embd + 7u) / 8u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts_used, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeDecodeDown];
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:2];
                            [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:4];
                            const uint32_t gx = (hp.n_embd + 3u) / 4u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts_used, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    // Keep multi-TG parallel MoE reduce separate from next RMSNorm:
                    // single-TG cross-layer fusion serialized 8x2048 reductions onto 1 GPU core.
                    const bool can_fuse_next_rms = false;
                    if (can_fuse_next_rms) {
                        id<MTLBuffer> next_w = (l + 1u < hp.n_layers)
                                                   ? impl_->layerBindings[l + 1u].attn_norm.buf
                                                   : impl_->bindOutputNorm.buf;
                        if (!runStep("moe_reduce_residual_next_rmsnorm", "F32", hsh, hsh,
                                     [&](id<MTLComputeCommandEncoder> e) {
                            impl_->lastSelectedKernel = "hydroxl_moe_reduce_residual_rmsnorm_simd";
                            impl_->lastKernelReason   = "Cross-layer fused MoE reduce + residual + next RMSNorm";
                            MoeReduceRmsPC rpc{hp.n_embd, hp.n_experts_used, hp.rms_norm_eps};
                            [e setComputePipelineState:impl_->psoMoeReduceRmsSimd];
                            [e setBuffer:impl_->stateHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                            [e setBuffer:next_w offset:0 atIndex:3];
                            [e setBuffer:impl_->stateNormed offset:0 atIndex:4];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        })) return false;
                        if (l + 1u < hp.n_layers) next_attn_norm_done = true;
                        else output_norm_done = true;
                    } else {
                        if (!runStep("moe_decode_reduce_residual", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                            MoeDecodeReducePC rpc{hp.n_embd, hp.n_experts_used};
                            [e setComputePipelineState:impl_->psoMoeDecodeReduce];
                            [e setBuffer:impl_->stateHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                            [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        })) return false;
                    }
                } else {
                    // Sequential GEGLU fallback on GPU if non-SwiGLU MoE architecture
                    for (uint32_t slot = 0; slot < hp.n_experts_used; ++slot) {
                        if (!runStep("moe_slot_gate_up_geglu_down", ggmlTypeShortName(lb.ffn_gate_exps.type),
                                     hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                            impl_->encodeQMatvec(e, lb.ffn_gate_exps, impl_->stateNormed, impl_->stateFfnGate,
                                                 impl_->stateTopExperts, slot);
                            impl_->encodeQMatvec(e, lb.ffn_up_exps, impl_->stateNormed, impl_->stateFfnUp,
                                                 impl_->stateTopExperts, slot);
                            impl_->encodeElemwise(e, impl_->stateFfnGate, impl_->stateFfnUp, impl_->stateFfnGate,
                                                  hp.n_ff_exp, act_op);
                            impl_->encodeQMatvec(e, lb.ffn_down_exps, impl_->stateFfnGate, impl_->stateFfnDown,
                                                 impl_->stateTopExperts, slot);
                            MoeAccumPC apc{hp.n_embd, slot, (slot == 0u) ? 1u : 0u};
                            [e setComputePipelineState:impl_->psoMoeAccum];
                            [e setBuffer:impl_->stateAttnProj offset:0 atIndex:0];
                            [e setBuffer:impl_->stateFfnDown offset:0 atIndex:1];
                            [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                            [e setBytes:&apc length:sizeof(apc) atIndex:3];
                            [e dispatchThreads:MTLSizeMake(hp.n_embd, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        })) return false;
                    }
                    if (!runStep("residual_add_ffn", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
                    })) return false;
                }
            } else {
                const std::string ffsh = "[" + std::to_string(hp.n_ff) + "]";
                if (!runStep("ffn_gate", ggmlTypeShortName(lb.ffn_gate.type), hsh, ffsh,
                             [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatvec(e, lb.ffn_gate, impl_->stateNormed, impl_->stateFfnGate, nil, 0xFFFFFFFFu);
                })) return false;
                if (!runStep("ffn_up", ggmlTypeShortName(lb.ffn_up.type), hsh, ffsh,
                             [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatvec(e, lb.ffn_up, impl_->stateNormed, impl_->stateFfnUp, nil, 0xFFFFFFFFu);
                })) return false;
                if (!runStep("ffn_act", "F32", ffsh, ffsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeElemwise(e, impl_->stateFfnGate, impl_->stateFfnUp, impl_->stateFfnGate,
                                          hp.n_ff, act_op);
                })) return false;
                if (!runStep("ffn_down", ggmlTypeShortName(lb.ffn_down.type), ffsh, hsh,
                             [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatvec(e, lb.ffn_down, impl_->stateFfnGate, impl_->stateFfnDown, nil, 0xFFFFFFFFu);
                })) return false;
                if (lb.post_ffn_norm.valid) {
                    if (!runStep("post_ffn_norm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsSingle(e, impl_->stateFfnDown, lb.post_ffn_norm.buf, impl_->stateFfnDown,
                                               hp.n_embd, hp.rms_norm_eps);
                    })) return false;
                }
                if (!runStep("residual_add_ffn", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateFfnDown, impl_->stateHidden, hp.n_embd, 0u);
                })) return false;
            }
        }

        // 3. Final output RMSNorm + optional LM head + optional deterministic greedy argmax
        if (want_head) {
            const std::string hsh = "[" + std::to_string(hp.n_embd) + "]";
            if (!output_norm_done) {
                if (!runStep("output_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsSingle(e, impl_->stateHidden, impl_->bindOutputNorm.buf, impl_->stateNormed,
                                           hp.n_embd, hp.rms_norm_eps);
                })) return false;
            }
            if (!runStep("lm_head", ggmlTypeShortName(impl_->bindLmHead.type),
                         hsh, "[" + std::to_string(hp.vocab_size) + "]",
                         [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeQMatvec(e, impl_->bindLmHead, impl_->stateNormed, impl_->stateLogits, nil, 0xFFFFFFFFu);
            })) return false;

            if (greedy_token_out != nullptr) {
                if (!runStep("argmax_f32", "F32", "[" + std::to_string(hp.vocab_size) + "]", "[1]",
                             [&](id<MTLComputeCommandEncoder> e) {
                    ArgmaxPC apc{hp.vocab_size};
                    [e setComputePipelineState:impl_->psoArgmaxF32];
                    [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                    [e setBuffer:impl_->stateBestToken offset:0 atIndex:1];
                    [e setBytes:&apc length:sizeof(apc) atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;
            }
        }

        if (!per_op_trace) {
            [enc endEncoding];
            auto t_enc1 = std::chrono::steady_clock::now();
            double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
            if (!impl_->commitAndWait(cb, false, enc_ms)) return false;
        }

        if (want_head) {
            if (greedy_token_out != nullptr) {
                *greedy_token_out = *static_cast<const uint32_t*>([impl_->stateBestToken contents]);
            }
            if (logits_out != nullptr) {
                std::memcpy(logits_out, [impl_->stateLogits contents],
                            static_cast<size_t>(hp.vocab_size) * sizeof(float));
            }
        }
        return true;
    }
}

uint32_t MetalTensorOps::preferredBatch(const Qwen2HParams& hp) const {
    constexpr uint32_t kSmall = 64u, kLarge = 1024u;
    if (!impl_->units.available()) return kSmall;  // the ordinary kernels gain nothing beyond that
    // Products per second of an M5 Pro, measured: on the matrix units, and with ordinary kernels for other formats.
    constexpr double kUnits = 7.5e12, kOrdinary = 1.0e12, kSecondsPerPass = 0.5;
    double seconds = 0.0;  // for one token
    for (const auto& [name, entry] : impl_->quantTensors) {
        if (name.rfind("blk.", 0) != 0) continue;
        const auto& v = entry.view;
        const bool expert = name.find("_exps") != std::string::npos;
        const double used = expert ? hp.n_experts_used : 1.0;
        const MetalMatrixUnits::Weights w{entry.buf, entry.buf_offset, v.row_bytes, v.slice_bytes, v.rows, v.cols, static_cast<uint32_t>(v.type)};
        seconds += used * v.rows * v.cols / (impl_->units.supports(w) ? kUnits : kOrdinary);
    }
    if (seconds <= 0.0) return kSmall;
    const double tokens = std::min<double>(kLarge, kSecondsPerPass / seconds);
    return std::max(kSmall, static_cast<uint32_t>(tokens) / kSmall * kSmall);
}

uint64_t MetalTensorOps::batchScratchBytes(const Qwen2HParams& hp, uint32_t batch) {
    const uint64_t hd = hp.n_head_dim > 0 ? hp.n_head_dim : hp.n_embd / std::max(1u, hp.n_heads);
    const uint64_t per_token = 4ULL * hp.n_embd + 2ULL * hp.n_heads * hd + 2ULL * hp.n_kv_heads * hd +
                               (hp.is_moe ? 3ULL * hp.n_experts + static_cast<uint64_t>(hp.n_experts_used) * (hp.n_ff_exp + 2ULL * hp.n_embd)
                                          : 2ULL * hp.n_ff + hp.n_embd);
    uint64_t bytes = per_token * (batch + 64ULL) * sizeof(float);
    if (batch >= MetalMatrixUnits::unpackFrom(static_cast<uint32_t>(GGMLType::Q4_K))) {  // room for two unpacked matrices
        const uint64_t wide = std::max<uint64_t>(hp.is_moe ? 0u : hp.n_ff, hp.n_heads * hd);
        bytes += 4ULL * wide * hp.n_embd + 2ULL * std::max<uint64_t>(wide, hp.n_embd) * (batch + 64ULL);
    }
    return bytes;
}

const std::string& MetalTensorOps::matrixUnits() const { return impl_->units.reason(); }

bool MetalTensorOps::forwardBatchGpu(const HydroXLModel& /*model*/,
                                     const uint32_t* token_ids, uint32_t n_tokens, uint32_t start_pos,
                                     float* last_logits_out, bool compute_last_logits,
                                     uint32_t* greedy_token_out,
                                     GpuSampleFilter* sample_filter) {
    @autoreleasepool {
        if (sample_filter) sample_filter->clearOutputs();
        impl_->outOfMemory = false;
        if (!impl_->ready || !impl_->statePrepared || !token_ids || n_tokens == 0) {
            impl_->lastErr = "forwardBatchGpu precondition failed";
            return false;
        }
        if (start_pos + n_tokens > impl_->stateMaxSeq) {
            impl_->lastErr = "forwardBatchGpu sequence length exceeds max_seq_len";
            return false;
        }
        if (n_tokens == 1u) {
            return forwardTokenGpu(/*model=*/{}, token_ids[0], start_pos,
                                   last_logits_out, compute_last_logits, true,
                                   greedy_token_out, sample_filter);
        }

        impl_->dropAhead();
        const auto& hp = impl_->stateHp;
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / hp.n_heads);
        const uint32_t q_dim  = hp.n_heads * hd;
        const uint32_t kv_dim = hp.n_kv_heads * hd;
        const float attn_scale = hp.attn_scale != 0.0f ? hp.attn_scale : 1.0f / std::sqrt(static_cast<float>(hd));
        const bool neox = (hp.rope_type == RoPEType::NEOX);
        const uint32_t act_op = (hp.ffn_activation == FFNActivation::GEGLU) ? 3u : 2u;

        impl_->telemetryPrefillBatched = true;
        impl_->telemetryPrefillBatchUsed = std::max(impl_->telemetryPrefillBatchUsed,
                                                    std::min(n_tokens, impl_->stateBatchCap));

        // Process in chunks of up to stateBatchCap tokens
        for (uint32_t offset = 0; offset < n_tokens; ) {
            const uint32_t chunk = std::min(impl_->stateBatchCap, n_tokens - offset);
            uint32_t B = chunk;                       // only the last token from some point of the last layer on
            uint32_t chunk_pos = start_pos + offset;
            const bool is_last_chunk = (offset + B == n_tokens);
            std::string batch_tag = std::to_string(B);

            if (B == 1u) {
                if (!forwardTokenGpu(/*model=*/{}, token_ids[offset], chunk_pos,
                                     is_last_chunk ? last_logits_out : nullptr,
                                     compute_last_logits && is_last_chunk, true,
                                     is_last_chunk ? greedy_token_out : nullptr,
                                     is_last_chunk ? sample_filter : nullptr)) {
                    return false;
                }
                offset += 1u;
                continue;
            }

            // Note: GEGLU MoE uses single-token fallback if encountered in MoE batch
            if (hp.is_moe && hp.ffn_activation != FFNActivation::SWIGLU) {
                for (uint32_t i = 0; i < B; ++i) {
                    const bool last_tok = is_last_chunk && (i + 1u == B);
                    if (!forwardTokenGpu({}, token_ids[offset + i], chunk_pos + i,
                                         last_tok ? last_logits_out : nullptr,
                                         compute_last_logits && last_tok, true,
                                         last_tok ? greedy_token_out : nullptr,
                                         last_tok ? sample_filter : nullptr)) {
                        return false;
                    }
                }
                offset += B;
                continue;
            }

            std::memcpy([impl_->stateBatchTokens contents], token_ids + offset,
                        static_cast<size_t>(B) * sizeof(uint32_t));

            const bool per_op_trace = impl_->opTraceEnabled;
            id<MTLCommandBuffer> cb = per_op_trace ? nil : [impl_->queue commandBuffer];
            // Operations wait for each other through a barrier, except those marked as running alongside the previous one.
            const auto newEncoder = [](id<MTLCommandBuffer> b) { return [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; };
            id<MTLComputeCommandEncoder> enc = per_op_trace ? nil : newEncoder(cb);
            bool alongside = false;
            auto t_enc0 = std::chrono::steady_clock::now();

            auto runPrefillOp = [&](const std::string& op_name, const std::string& dtype,
                                    const std::string& in_sh, const std::string& out_sh,
                                    auto&& encode_fn) -> bool {
                const uint64_t d0 = impl_->telemetryDispatches;
                impl_->lastSelectedKernel.clear();
                impl_->lastKernelReason.clear();
                if (!per_op_trace) {
                    if (!alongside && enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    alongside = false;
                    encode_fn(enc);
                    impl_->recordOp(op_name, "prefill", in_sh, out_sh, dtype,
                                    impl_->telemetryDispatches - d0, 0.0, 0.0,
                                    impl_->lastSelectedKernel, impl_->lastKernelReason);
                    return true;
                }
                id<MTLCommandBuffer> stepCb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> stepEnc = [stepCb computeCommandEncoder];
                auto ts0 = std::chrono::steady_clock::now();
                encode_fn(stepEnc);
                [stepEnc endEncoding];
                auto ts1 = std::chrono::steady_clock::now();
                double enc_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                double gpu_ms = 0.0, host_ms = 0.0;
                if (!impl_->commitAndWait(stepCb, true, enc_ms, &gpu_ms, &host_ms)) return false;
                impl_->recordOp(op_name, "prefill", in_sh, out_sh, dtype,
                                impl_->telemetryDispatches - d0, gpu_ms, host_ms,
                                impl_->lastSelectedKernel, impl_->lastKernelReason);
                return true;
            };

            // 1. Batched Embedding Lookup
            if (!runPrefillOp("embed_lookup_quant_batch", ggmlTypeShortName(impl_->bindTokenEmbd.type),
                              "[" + batch_tag + "]", "[" + batch_tag + "," + std::to_string(hp.n_embd) + "]",
                              [&](id<MTLComputeCommandEncoder> e) {
                EmbedBatchPC epc{impl_->bindTokenEmbd.byte_offset, impl_->bindTokenEmbd.row_bytes,
                                 B, hp.n_embd, static_cast<uint32_t>(impl_->bindTokenEmbd.type),
                                 hp.embedding_scale};
                [e setComputePipelineState:impl_->psoEmbedBatch];
                [e setBuffer:impl_->bindTokenEmbd.buf offset:0 atIndex:0];
                [e setBuffer:impl_->stateBatchTokens offset:0 atIndex:1];
                [e setBuffer:impl_->stateBatchHidden offset:0 atIndex:2];
                [e setBytes:&epc length:sizeof(epc) atIndex:3];
                [e dispatchThreads:MTLSizeMake(hp.n_embd, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                impl_->telemetryDispatches += 1;
            })) return false;

            // 2. Layers
            const bool want_head = compute_last_logits && is_last_chunk &&
                                   (last_logits_out != nullptr || greedy_token_out != nullptr ||
                                    (sample_filter != nullptr && sample_filter->enabled));
            bool next_attn_norm_done = false;
            bool output_norm_done = false;
            impl_->units.restart();
            const auto after = [&](const QuantBinding& q) { return Impl::unitWeights(q); };
            for (uint32_t l = 0; l < hp.n_layers; ++l) {
                const auto& lb = impl_->layerBindings[l];
                const auto next_layer = l + 1u < hp.n_layers ? after(impl_->layerBindings[l + 1u].attn_q) : MetalMatrixUnits::Weights{};
                const std::string bh = "[" + batch_tag + "," + std::to_string(hp.n_embd) + "]";

                if (!next_attn_norm_done) {
                    if (!runPrefillOp("attn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsBatch(e, impl_->stateBatchHidden, lb.attn_norm.buf,
                                              impl_->stateBatchNormed, hp.n_embd, B, hp.rms_norm_eps);
                    })) return false;
                }
                next_attn_norm_done = false;

                if (!runPrefillOp("attn_q_matmul_batch", ggmlTypeShortName(lb.attn_q.type),
                                  bh, "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_q, impl_->stateBatchNormed, impl_->stateBatchQ, B, {.next = after(lb.attn_k)});
                })) return false;
                alongside = true;
                if (!runPrefillOp("attn_k_matmul_batch", ggmlTypeShortName(lb.attn_k.type),
                                  bh, "[" + batch_tag + "," + std::to_string(kv_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_k, impl_->stateBatchNormed, impl_->stateBatchK, B, {.same_x = true, .next = after(lb.attn_v)});
                })) return false;
                alongside = true;
                if (!runPrefillOp("attn_v_matmul_batch", ggmlTypeShortName(lb.attn_v.type),
                                  bh, "[" + batch_tag + "," + std::to_string(kv_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_v, impl_->stateBatchNormed, impl_->stateBatchV, B, {.same_x = true, .next = after(lb.attn_output)});
                })) return false;

                if (!runPrefillOp("qk_norm_rope_kv_write_batch", "F16",
                                  "[" + batch_tag + ",Q:" + std::to_string(q_dim) + "]", "kv_cache",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    QkNormRopeKVPC qpc{
                        hp.n_heads, hp.n_kv_heads, hd, hp.n_rope_dim, impl_->stateMaxSeq, chunk_pos,
                        neox ? 1u : 0u,
                        lb.attn_q_norm.valid ? 1u : 0u,
                        lb.attn_k_norm.valid ? 1u : 0u,
                        lb.attn_q_bias.valid ? 1u : 0u,
                        lb.attn_k_bias.valid ? 1u : 0u,
                        lb.attn_v_bias.valid ? 1u : 0u,
                        hp.rms_norm_eps, hp.layerRopeBase(l), hp.layerRopeScale(l), l
                    };
                    [e setComputePipelineState:impl_->psoQkNormRopeKVB];
                    [e setBuffer:impl_->stateBatchQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateBatchK offset:0 atIndex:1];
                    [e setBuffer:impl_->stateBatchV offset:0 atIndex:2];
                    [e setBuffer:(lb.attn_q_norm.valid ? lb.attn_q_norm.buf : impl_->dummyF32) offset:0 atIndex:3];
                    [e setBuffer:(lb.attn_k_norm.valid ? lb.attn_k_norm.buf : impl_->dummyF32) offset:0 atIndex:4];
                    [e setBuffer:(lb.attn_q_bias.valid ? lb.attn_q_bias.buf : impl_->dummyF32) offset:0 atIndex:5];
                    [e setBuffer:(lb.attn_k_bias.valid ? lb.attn_k_bias.buf : impl_->dummyF32) offset:0 atIndex:6];
                    [e setBuffer:(lb.attn_v_bias.valid ? lb.attn_v_bias.buf : impl_->dummyF32) offset:0 atIndex:7];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:8];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:9];
                    [e setBytes:&qpc length:sizeof(qpc) atIndex:10];
                    [e setBuffer:impl_->stateRopeFreq offset:impl_->ropeTable(l) atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads + hp.n_kv_heads, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;

                // What follows in the last layer matters for the scores of the last token only.
                if (l + 1u == hp.n_layers && impl_->units.available()) {
                    if (!want_head) break;
                    const uint32_t last = B - 1u;
                    if (!runPrefillOp("keep_last_token", "F32", bh, "[1," + std::to_string(hp.n_embd) + "]", [&](id<MTLComputeCommandEncoder> e) {
                        impl_->units.moveRow(e, impl_->stateBatchQ, last, q_dim);
                        impl_->units.moveRow(e, impl_->stateBatchHidden, last, hp.n_embd);
                        impl_->telemetryDispatches += 2;
                    })) return false;
                    B = 1u;
                    chunk_pos += last;
                    batch_tag = "1";
                }

                if (!runPrefillOp("gqa_attention_f16kv_batch", "F16",
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    AttnF16BatchPC apc{chunk_pos, B, hp.layerWindow(l), hp.n_heads, hp.n_kv_heads,
                                       hd, impl_->stateMaxSeq, l, attn_scale, hp.attn_logit_softcap};
                    const uint64_t key_head = uint64_t(impl_->stateMaxSeq) * hd;
                    const MetalMatrixUnits::Attention ua{chunk_pos, B, hp.layerWindow(l), hp.n_heads, hp.n_kv_heads, hd,
                                                         uint64_t(l) * hp.n_kv_heads * key_head, key_head, hd, attn_scale};
                    if (B >= MetalMatrixUnits::kMinBatch && hp.attn_logit_softcap <= 0.0f && impl_->units.supports(ua)) {
                        impl_->lastSelectedKernel = "matrix_units_attend";
                        impl_->lastKernelReason   = "batch on the GPU's matrix units";
                        impl_->units.attend(e, ua, impl_->stateBatchQ, impl_->stateKCache, impl_->stateVCache, impl_->stateBatchAttnOut);
                    } else if (impl_->psoAttnF16OnlineB && hd <= 256u && (hd % 4u) == 0u) {
                        impl_->lastSelectedKernel = "hydroxl_gqa_attention_f16kv_online_batch";
                        impl_->lastKernelReason   = "Coalesced half4 online-softmax GQA batch without global scores";
                        [e setComputePipelineState:impl_->psoAttnF16OnlineB];
                        [e setBuffer:impl_->stateBatchQ offset:0 atIndex:0];
                        [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                        [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBatchAttnOut offset:0 atIndex:3];
                        [e setBytes:&apc length:sizeof(apc) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [e setComputePipelineState:impl_->psoAttnF16Batch];
                        [e setBuffer:impl_->stateBatchQ offset:0 atIndex:0];
                        [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                        [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBatchAttnOut offset:0 atIndex:3];
                        [e setBuffer:impl_->stateBatchScores offset:0 atIndex:4];
                        [e setBytes:&apc length:sizeof(apc) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, B, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    impl_->telemetryDispatches += 1;
                })) return false;

                if (!runPrefillOp("attn_out_matmul_batch", ggmlTypeShortName(lb.attn_output.type),
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]", bh,
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_output, impl_->stateBatchAttnOut, impl_->stateBatchAttnProj, B,
                                         {.next = hp.is_moe ? next_layer : after(lb.ffn_gate)});
                })) return false;

                if (lb.post_attn_norm.valid) {
                    if (!runPrefillOp("post_attn_norm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsBatch(e, impl_->stateBatchAttnProj, lb.post_attn_norm.buf,
                                              impl_->stateBatchAttnProj, hp.n_embd, B, hp.rms_norm_eps);
                    })) return false;
                    if (!runPrefillOp("residual_add_attn_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateBatchHidden, impl_->stateBatchAttnProj,
                                              impl_->stateBatchHidden, B * hp.n_embd, 0u);
                    })) return false;
                    if (!runPrefillOp("ffn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsBatch(e, impl_->stateBatchHidden, lb.ffn_norm.buf,
                                              impl_->stateBatchNormed, hp.n_embd, B, hp.rms_norm_eps);
                    })) return false;
                } else if (impl_->psoResRmsSimdB) {
                    if (!runPrefillOp("residual_add_ffn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->lastSelectedKernel = "hydroxl_residual_rmsnorm_simd_batch";
                        impl_->lastKernelReason   = "Fused batched attn residual add + FFN RMSNorm";
                        RmsBatchPC rpc{hp.n_embd, B, hp.rms_norm_eps};
                        [e setComputePipelineState:impl_->psoResRmsSimdB];
                        [e setBuffer:impl_->stateBatchHidden offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBatchAttnProj offset:0 atIndex:1];
                        [e setBuffer:lb.ffn_norm.buf offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBatchNormed offset:0 atIndex:3];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;
                } else {
                    if (!runPrefillOp("residual_add_attn_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateBatchHidden, impl_->stateBatchAttnProj,
                                              impl_->stateBatchHidden, B * hp.n_embd, 0u);
                    })) return false;
                    if (!runPrefillOp("ffn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsBatch(e, impl_->stateBatchHidden, lb.ffn_norm.buf,
                                              impl_->stateBatchNormed, hp.n_embd, B, hp.rms_norm_eps);
                    })) return false;
                }

                if (hp.is_moe) {
                    if (!runPrefillOp("moe_router_matmul_batch", "F32", bh,
                                      "[" + batch_tag + "," + std::to_string(hp.n_experts) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmulF32(e, lb.ffn_gate_inp, hp.n_experts, hp.n_embd,
                                                impl_->stateBatchNormed, impl_->stateBatchRouterLogits, B);
                    })) return false;

                    if (!runPrefillOp("moe_topk_route_batch", "F32",
                                      "[" + batch_tag + "," + std::to_string(hp.n_experts) + "]",
                                      "[" + batch_tag + ",k=" + std::to_string(hp.n_experts_used) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        RouteTopKPC rpc{hp.n_experts, hp.n_experts_used,
                                        hp.norm_expert_weights ? 1u : 0u, hp.expert_weights_scale};
                        if (impl_->psoMoeRouteWarp32B && hp.n_experts <= 512u && hp.n_experts_used <= 16u) {
                            impl_->lastSelectedKernel = "hydroxl_moe_route_topk_warp32_batch";
                            impl_->lastKernelReason   = "Barrier-free 32-lane SIMD batched top-k selection";
                            [e setComputePipelineState:impl_->psoMoeRouteWarp32B];
                            [e setBuffer:impl_->stateBatchRouterLogits offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeRouteBatch];
                            [e setBuffer:impl_->stateBatchRouterLogits offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("moe_build_expert_groups", "U32",
                                      "[" + batch_tag + ",k=" + std::to_string(hp.n_experts_used) + "]",
                                      "[groups:" + std::to_string(hp.n_experts) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupBuildPC gpc{B, hp.n_experts_used, hp.n_experts};
                        if (impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u) {
                            impl_->lastSelectedKernel = "hydroxl_moe_build_expert_groups_par";
                            impl_->lastKernelReason   = "Parallel 128-thread atomic histogram + scatter";
                            [e setComputePipelineState:impl_->psoMoeBuildGroupsPar];
                            [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:3];
                            [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:4];
                            [e setBytes:&gpc length:sizeof(gpc) atIndex:5];
                            [e setBuffer:impl_->stateBatchActiveExperts offset:0 atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeBuildGroups];
                            [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:3];
                            [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:4];
                            [e setBytes:&gpc length:sizeof(gpc) atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    const auto u_gate = Impl::unitWeights(lb.ffn_gate_exps), u_up = Impl::unitWeights(lb.ffn_up_exps),
                               u_down = Impl::unitWeights(lb.ffn_down_exps);
                    const MetalMatrixUnits::Groups groups{impl_->stateBatchExpertCounts, impl_->stateBatchExpertOffsets,
                                                          impl_->stateBatchGroupedTok, impl_->stateBatchActiveExperts,
                                                          hp.n_experts, B * hp.n_experts_used, B};
                    const auto isPacked = [](GGMLType t) { return t != GGMLType::F32; };
                    const bool experts_on_units = B >= MetalMatrixUnits::kMinBatch && act_op == 2u && impl_->stateMoeGathered &&
                                                  impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u &&
                                                  impl_->units.supports(u_gate) && impl_->units.supports(u_up) &&
                                                  impl_->units.supports(u_down) && isPacked(lb.ffn_gate_exps.type) &&
                                                  isPacked(lb.ffn_up_exps.type) && isPacked(lb.ffn_down_exps.type);
                    if (experts_on_units) {
                        const std::string pairs = "[pairs:" + std::to_string(groups.n_pairs) + ",";
                        const auto picked = [&](const char* kernel) {
                            impl_->lastSelectedKernel = kernel;
                            impl_->lastKernelReason   = "batch on the GPU's matrix units";
                            impl_->telemetryDispatches += 1;
                        };
                        if (!runPrefillOp("moe_gather", "F16", bh, pairs + std::to_string(hp.n_embd) + "]", [&](id<MTLComputeCommandEncoder> e) {
                            picked("matrix_units_gather");
                            impl_->units.gather(e, groups, impl_->stateBatchNormed, impl_->stateMoeGathered, hp.n_embd);
                        })) return false;
                        if (!runPrefillOp("moe_grouped_gate_up_swiglu", ggmlTypeShortName(lb.ffn_gate_exps.type), bh,
                                          pairs + std::to_string(hp.n_ff_exp) + "]", [&](id<MTLComputeCommandEncoder> e) {
                            picked("matrix_units_gate_up");
                            impl_->units.gateUp(e, u_gate, u_up, groups, impl_->stateMoeGathered, impl_->stateMoeAct);
                        })) return false;
                        if (!runPrefillOp("moe_grouped_down", ggmlTypeShortName(lb.ffn_down_exps.type),
                                          pairs + std::to_string(hp.n_ff_exp) + "]", bh, [&](id<MTLComputeCommandEncoder> e) {
                            picked("matrix_units_down");
                            impl_->units.down(e, u_down, groups, impl_->stateMoeAct, impl_->stateMoeOut);
                        })) return false;
                    }

                    if (!experts_on_units && !runPrefillOp("moe_grouped_gate_up_swiglu", ggmlTypeShortName(lb.ffn_gate_exps.type),
                                      bh, "[pairs:" + std::to_string(B * hp.n_experts_used) + "," + std::to_string(hp.n_ff_exp) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupedFusedPC mpc{
                            lb.ffn_gate_exps.byte_offset, lb.ffn_up_exps.byte_offset,
                            lb.ffn_gate_exps.slice_bytes, lb.ffn_gate_exps.row_bytes, lb.ffn_up_exps.row_bytes,
                            hp.n_ff_exp, hp.n_embd,
                            static_cast<uint32_t>(lb.ffn_gate_exps.type),
                            static_cast<uint32_t>(lb.ffn_up_exps.type),
                            act_op
                        };
                        auto isMmaQt = [](GGMLType t) {
                            const uint32_t qt = static_cast<uint32_t>(t);
                            return qt == 0u || qt == 1u || qt == 8u || qt == 12u || qt == 13u || qt == 14u || qt == 23u;
                        };
                        const bool use_moe_mma = impl_->hasSimdgroupMatrix && impl_->psoMoeGroupedGateUpMma &&
                                                 impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u &&
                                                 B >= 256u && (hp.n_embd % 32u) == 0u &&
                                                 isMmaQt(lb.ffn_gate_exps.type) && isMmaQt(lb.ffn_up_exps.type);
                        if (use_moe_mma) {
                            impl_->lastSelectedKernel = "hydroxl_moe_grouped_gate_up_swiglu_mma";
                            impl_->lastKernelReason   = "Grouped MoE prefill batch>=256: single-buffered simdgroup_matrix MMA with active-expert compaction";
                            [e setComputePipelineState:impl_->psoMoeGroupedGateUpMma];
                            [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchNormed offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:4];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:5];
                            [e setBytes:&mpc length:sizeof(mpc) atIndex:6];
                            [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:7];
                            [e setBuffer:impl_->stateBatchActiveExperts offset:0 atIndex:8];
                            const uint32_t gx = (hp.n_ff_exp + 31u) / 32u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (impl_->psoMoeGroupedGateUp8 && impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u) {
                            impl_->lastSelectedKernel = "hydroxl_moe_grouped_gate_up_swiglu_tc8";
                            impl_->lastKernelReason   = "TILE_C=8 NR0=2 grouped MoE gate+up+SwiGLU with active-expert compaction";
                            [e setComputePipelineState:impl_->psoMoeGroupedGateUp8];
                            [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchNormed offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:4];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:5];
                            [e setBytes:&mpc length:sizeof(mpc) atIndex:6];
                            [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:7];
                            [e setBuffer:impl_->stateBatchActiveExperts offset:0 atIndex:8];
                            const uint32_t gx = (hp.n_ff_exp + 7u) / 8u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeGroupedGateUp];
                            [e setBuffer:lb.ffn_gate_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateBatchNormed offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:4];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:5];
                            [e setBytes:&mpc length:sizeof(mpc) atIndex:6];
                            [e setBuffer:lb.ffn_up_exps.buf offset:0 atIndex:7];
                            const uint32_t gx = (hp.n_ff_exp + 3u) / 4u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!experts_on_units && !runPrefillOp("moe_grouped_down", ggmlTypeShortName(lb.ffn_down_exps.type),
                                      "[pairs," + std::to_string(hp.n_ff_exp) + "]", bh,
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupedDownPC dpc{
                            lb.ffn_down_exps.byte_offset, lb.ffn_down_exps.slice_bytes, lb.ffn_down_exps.row_bytes,
                            hp.n_embd, hp.n_ff_exp, static_cast<uint32_t>(lb.ffn_down_exps.type)
                        };
                        auto isMmaQtD = [](GGMLType t) {
                            const uint32_t qt = static_cast<uint32_t>(t);
                            return qt == 0u || qt == 1u || qt == 8u || qt == 12u || qt == 13u || qt == 14u || qt == 23u;
                        };
                        const bool use_moe_down_mma = impl_->hasSimdgroupMatrix && impl_->psoMoeGroupedDownMma &&
                                                      impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u &&
                                                      B >= 256u && (hp.n_ff_exp % 32u) == 0u &&
                                                      isMmaQtD(lb.ffn_down_exps.type);
                        if (use_moe_down_mma) {
                            impl_->lastSelectedKernel = "hydroxl_moe_grouped_down_mma";
                            impl_->lastKernelReason   = "Grouped MoE down prefill batch>=256: single-buffered simdgroup_matrix MMA with active-expert compaction";
                            [e setComputePipelineState:impl_->psoMoeGroupedDownMma];
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:4];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [e setBuffer:impl_->stateBatchActiveExperts offset:0 atIndex:6];
                            const uint32_t gx = (hp.n_embd + 31u) / 32u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (impl_->psoMoeGroupedDown8 && impl_->psoMoeBuildGroupsPar && hp.n_experts <= 512u) {
                            impl_->lastSelectedKernel = "hydroxl_moe_grouped_down_tc8";
                            impl_->lastKernelReason   = "TILE_C=8 NR0=2 grouped MoE down with active-expert compaction";
                            [e setComputePipelineState:impl_->psoMoeGroupedDown8];
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:4];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            [e setBuffer:impl_->stateBatchActiveExperts offset:0 atIndex:6];
                            const uint32_t gx = (hp.n_embd + 7u) / 8u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:impl_->psoMoeGroupedDown];
                            [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:3];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:4];
                            [e setBytes:&dpc length:sizeof(dpc) atIndex:5];
                            const uint32_t gx = (hp.n_embd + 3u) / 4u;
                            [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    // Keep parallel batched MoE reduce separate from next RMSNorm for multi-core occupancy.
                    const bool can_fuse_next_rms_b = false;
                    if (can_fuse_next_rms_b) {
                        id<MTLBuffer> next_w = (l + 1u < hp.n_layers)
                                                   ? impl_->layerBindings[l + 1u].attn_norm.buf
                                                   : impl_->bindOutputNorm.buf;
                        if (!runPrefillOp("moe_batch_reduce_residual_next_rmsnorm", "F32", bh, bh,
                                          [&](id<MTLComputeCommandEncoder> e) {
                            impl_->lastSelectedKernel = "hydroxl_moe_batch_reduce_residual_rmsnorm_simd";
                            impl_->lastKernelReason   = "Cross-layer fused batched MoE reduce + residual + next RMSNorm";
                            MoeReduceRmsPC rpc{hp.n_embd, hp.n_experts_used, hp.rms_norm_eps};
                            [e setComputePipelineState:impl_->psoMoeBatchReduceRms];
                            [e setBuffer:impl_->stateBatchHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:3];
                            [e setBuffer:next_w offset:0 atIndex:4];
                            [e setBuffer:impl_->stateBatchNormed offset:0 atIndex:5];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            impl_->telemetryDispatches += 1;
                        })) return false;
                        if (l + 1u < hp.n_layers) next_attn_norm_done = true;
                        else output_norm_done = true;
                    } else {
                        if (!runPrefillOp("moe_batch_reduce_residual", "F32", bh, bh,
                                          [&](id<MTLComputeCommandEncoder> e) {
                            impl_->telemetryDispatches += 1;
                            if (experts_on_units) {  // their outputs are in half precision
                                impl_->lastSelectedKernel = "matrix_units_reduce";
                                impl_->lastKernelReason   = "expert outputs in half precision";
                                impl_->units.reduce(e, impl_->stateMoeOut, impl_->stateBatchTopWeights, impl_->stateBatchTokPairOff,
                                                    impl_->stateBatchHidden, B, hp.n_experts_used, hp.n_embd);
                                return;
                            }
                            MoeDecodeReducePC rpc{hp.n_embd, hp.n_experts_used};
                            [e setComputePipelineState:impl_->psoMoeBatchReduce];
                            [e setBuffer:impl_->stateBatchHidden offset:0 atIndex:0];
                            [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                            [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                            [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:3];
                            [e setBytes:&rpc length:sizeof(rpc) atIndex:4];
                            [e dispatchThreads:MTLSizeMake(hp.n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        })) return false;
                    }
                } else {
                    const std::string bff = "[" + batch_tag + "," + std::to_string(hp.n_ff) + "]";
                    // On the matrix units the activation is part of the second product and stays in half precision. That
                    // product then waits for the first, which costs more than it saves when there are few tokens.
                    constexpr uint32_t kMergeActivationFrom = 256u;
                    const auto packedOnUnits = [&](const QuantBinding& q) {
                        return q.type != GGMLType::F32 && impl_->units.supports(Impl::unitWeights(q));
                    };
                    const bool merged = B >= kMergeActivationFrom && hp.ffn_activation == FFNActivation::SWIGLU &&
                                        packedOnUnits(lb.ffn_gate) && packedOnUnits(lb.ffn_up) && packedOnUnits(lb.ffn_down);
                    if (!runPrefillOp("ffn_gate_matmul_batch", ggmlTypeShortName(lb.ffn_gate.type),
                                      bh, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_gate, impl_->stateBatchNormed, impl_->stateBatchFfnGate, B,
                                             {.half_out = merged, .next = after(lb.ffn_up)});
                    })) return false;
                    alongside = true;
                    if (!runPrefillOp("ffn_up_matmul_batch", ggmlTypeShortName(lb.ffn_up.type),
                                      bh, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_up, impl_->stateBatchNormed, impl_->stateBatchFfnUp, B,
                                             {.same_x = true, .gate = merged ? impl_->stateBatchFfnGate : nil, .next = after(lb.ffn_down)});
                    })) return false;
                    if (!merged && !runPrefillOp("ffn_act_batch", "F32", bff, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateBatchFfnGate, impl_->stateBatchFfnUp,
                                              impl_->stateBatchFfnGate, B * hp.n_ff, act_op);
                    })) return false;
                    if (!runPrefillOp("ffn_down_matmul_batch", ggmlTypeShortName(lb.ffn_down.type),
                                      bff, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_down, merged ? impl_->stateBatchFfnUp : impl_->stateBatchFfnGate,
                                             impl_->stateBatchFfnDown, B, {.half_x = merged, .next = next_layer});
                    })) return false;
                    if (lb.post_ffn_norm.valid) {
                        if (!runPrefillOp("post_ffn_norm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                            impl_->encodeRmsBatch(e, impl_->stateBatchFfnDown, lb.post_ffn_norm.buf,
                                                  impl_->stateBatchFfnDown, hp.n_embd, B, hp.rms_norm_eps);
                        })) return false;
                    }
                    if (!runPrefillOp("residual_add_ffn_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateBatchHidden, impl_->stateBatchFfnDown,
                                              impl_->stateBatchHidden, B * hp.n_embd, 0u);
                    })) return false;
                }

                // Chunk long command buffers every 16 layers for watchdog / latency hygiene
                if (!per_op_trace && ((l + 1u) % 16u == 0u) && (l + 1u < hp.n_layers)) {
                    [enc endEncoding];
                    auto t_enc1 = std::chrono::steady_clock::now();
                    double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
                    if (!impl_->commitAndWait(cb, true, enc_ms)) return false;
                    cb = [impl_->queue commandBuffer];
                    enc = newEncoder(cb);
                    t_enc0 = std::chrono::steady_clock::now();
                }
            }

            bool b_sf_filter = false;
            bool b_sf_greedy = false;
            if (want_head) {
                if (!per_op_trace) {  // what follows relies on operations running one after another
                    [enc endEncoding];
                    enc = [cb computeCommandEncoder];
                }
                const uint64_t last_tok_byte_off = static_cast<uint64_t>(B - 1u) * hp.n_embd * sizeof(float);
                if (output_norm_done) {
                    if (!runPrefillOp("lm_head", ggmlTypeShortName(impl_->bindLmHead.type),
                                      "[" + std::to_string(hp.n_embd) + "]", "[" + std::to_string(hp.vocab_size) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        QuantBinding& lm = impl_->bindLmHead;
                        id<MTLBuffer> x_last = impl_->stateBatchNormed;
                        // Encode lm_head reading last token row directly via offset.
                        KernelContext kctx;
                        kctx.backend = KernelBackend::METAL;
                        kctx.op = KernelOpKind::MATVEC_QUANT;
                        kctx.m_rows = lm.rows;
                        kctx.k_cols = lm.cols;
                        kctx.batch = 1;
                        kctx.quant_type = static_cast<uint32_t>(lm.type);
                        kctx.has_metal_simdgroup_matrix = impl_->hasSimdgroupMatrix;
                        KernelDecision kd = KernelSelector::select(kctx);
                        uint32_t rows_per_tg = 4, tg_threads = 128;
                        id<MTLComputePipelineState> pso = impl_->psoForQMatvec(lm.type, rows_per_tg, tg_threads);
                        if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd" && impl_->psoQMatvecIQ4XSNr4) { pso = impl_->psoQMatvecIQ4XSNr4; rows_per_tg = 16; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_iq4xs_nr2_simd" && impl_->psoQMatvecIQ4XSNr2) { pso = impl_->psoQMatvecIQ4XSNr2; rows_per_tg = 8; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr4_simd" && impl_->psoQMatvecQ8_0Nr4) { pso = impl_->psoQMatvecQ8_0Nr4; rows_per_tg = 16; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q8_0_nr2_simd" && impl_->psoQMatvecQ8_0Nr2) { pso = impl_->psoQMatvecQ8_0Nr2; rows_per_tg = 8; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr4_simd" && impl_->psoQMatvecQ5KNr4) { pso = impl_->psoQMatvecQ5KNr4; rows_per_tg = 16; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q5k_nr2_simd" && impl_->psoQMatvecQ5KNr2) { pso = impl_->psoQMatvecQ5KNr2; rows_per_tg = 8; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr4_simd" && impl_->psoQMatvecQ4KNr4) { pso = impl_->psoQMatvecQ4KNr4; rows_per_tg = 16; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q4k_nr2_simd" && impl_->psoQMatvecQ4KNr2) { pso = impl_->psoQMatvecQ4KNr2; rows_per_tg = 8; tg_threads = 128; }
                        else if (kd.kernel_name == "hydroxl_qmatvec_q6k_nr2_simd" && impl_->psoQMatvecQ6KNr2) { pso = impl_->psoQMatvecQ6KNr2; rows_per_tg = 16; tg_threads = 256; }
                        impl_->lastSelectedKernel = kd.kernel_name;
                        impl_->lastKernelReason   = kd.reason;
                        QMatvecPC pc{lm.byte_offset, lm.row_bytes, lm.slice_bytes, lm.rows,
                                     lm.cols, static_cast<uint32_t>(lm.type), 0xFFFFFFFFu};
                        [e setComputePipelineState:pso];
                        [e setBuffer:lm.buf offset:0 atIndex:0];
                        [e setBuffer:x_last offset:last_tok_byte_off atIndex:1];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:2];
                        [e setBytes:&pc length:sizeof(pc) atIndex:3];
                        [e setBuffer:impl_->dummyF32 offset:0 atIndex:4];
                        const uint32_t n_tg = (lm.rows + rows_per_tg - 1u) / rows_per_tg;
                        [e dispatchThreadgroups:MTLSizeMake(std::max(1u, n_tg), 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;
                } else {
                    if (!runPrefillOp("output_rmsnorm", "F32", "[" + std::to_string(hp.n_embd) + "]",
                                      "[" + std::to_string(hp.n_embd) + "]", [&](id<MTLComputeCommandEncoder> e) {
                        RmsPC pc{hp.n_embd, hp.rms_norm_eps};
                        [e setComputePipelineState:impl_->psoRmsSimd];
                        [e setBuffer:impl_->stateBatchHidden offset:last_tok_byte_off atIndex:0];
                        [e setBuffer:impl_->bindOutputNorm.buf offset:0 atIndex:1];
                        [e setBuffer:impl_->stateNormed offset:0 atIndex:2];
                        [e setBytes:&pc length:sizeof(pc) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("lm_head", ggmlTypeShortName(impl_->bindLmHead.type),
                                      "[" + std::to_string(hp.n_embd) + "]", "[" + std::to_string(hp.vocab_size) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatvec(e, impl_->bindLmHead, impl_->stateNormed, impl_->stateLogits, nil, 0xFFFFFFFFu);
                    })) return false;
                }

                const bool b_sf_active = !per_op_trace && impl_->useGpuSampleFilter &&
                                         sample_filter != nullptr && sample_filter->enabled &&
                                         impl_->useParArgmax && impl_->psoArgmaxStage1 &&
                                         impl_->psoArgmaxStage2 && impl_->psoArgmaxValStage2 &&
                                         impl_->psoFilterLogits && impl_->stateArgmaxVals &&
                                         impl_->stateArgmaxIdxs && impl_->stateBestVal &&
                                         impl_->stateCandCount && impl_->stateCandVals &&
                                         impl_->stateCandIdxs;
                if (b_sf_active && sample_filter->temperature <= 0.0f) {
                    constexpr uint32_t kArgmaxTg = 128u;
                    ArgmaxPC apc1{hp.vocab_size};
                    [enc setComputePipelineState:impl_->psoArgmaxStage1];
                    [enc setBuffer:impl_->stateLogits offset:0 atIndex:0];
                    [enc setBuffer:impl_->stateArgmaxVals offset:0 atIndex:1];
                    [enc setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:2];
                    [enc setBytes:&apc1 length:sizeof(apc1) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kArgmaxTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ArgmaxPC apc2{kArgmaxTg};
                    [enc setComputePipelineState:impl_->psoArgmaxStage2];
                    [enc setBuffer:impl_->stateArgmaxVals offset:0 atIndex:0];
                    [enc setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:1];
                    [enc setBuffer:impl_->stateBestToken offset:0 atIndex:2];
                    [enc setBytes:&apc2 length:sizeof(apc2) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxTg, 1, 1)];
                    impl_->telemetryDispatches += 2;
                    b_sf_greedy = true;
                } else if (b_sf_active && sample_filter->temperature > 0.0f &&
                           sample_filter->top_k > 0u && sample_filter->top_k <= 256u) {
                    constexpr uint32_t kArgmaxTg = 128u;
                    ArgmaxPC apc1{hp.vocab_size};
                    [enc setComputePipelineState:impl_->psoArgmaxStage1];
                    [enc setBuffer:impl_->stateLogits offset:0 atIndex:0];
                    [enc setBuffer:impl_->stateArgmaxVals offset:0 atIndex:1];
                    [enc setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:2];
                    [enc setBytes:&apc1 length:sizeof(apc1) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(kArgmaxTg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ArgmaxPC apc2{kArgmaxTg};
                    [enc setComputePipelineState:impl_->psoArgmaxValStage2];
                    [enc setBuffer:impl_->stateArgmaxVals offset:0 atIndex:0];
                    [enc setBuffer:impl_->stateArgmaxIdxs offset:0 atIndex:1];
                    [enc setBuffer:impl_->stateBestToken offset:0 atIndex:2];
                    [enc setBuffer:impl_->stateBestVal offset:0 atIndex:3];
                    [enc setBuffer:impl_->stateCandCount offset:0 atIndex:4];
                    [enc setBytes:&apc2 length:sizeof(apc2) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kArgmaxTg, 1, 1)];
                    const float margin = std::max(18.0f * sample_filter->temperature, 12.0f);
                    FilterLogitsPC fpc{hp.vocab_size, margin, GpuSampleFilter::kMaxCandidates};
                    [enc setComputePipelineState:impl_->psoFilterLogits];
                    [enc setBuffer:impl_->stateLogits offset:0 atIndex:0];
                    [enc setBuffer:impl_->stateBestVal offset:0 atIndex:1];
                    [enc setBuffer:impl_->stateCandCount offset:0 atIndex:2];
                    [enc setBuffer:impl_->stateCandVals offset:0 atIndex:3];
                    [enc setBuffer:impl_->stateCandIdxs offset:0 atIndex:4];
                    [enc setBytes:&fpc length:sizeof(fpc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(128u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    impl_->telemetryDispatches += 3;
                    b_sf_filter = true;
                } else if (greedy_token_out != nullptr) {
                    if (!runPrefillOp("argmax_f32", "F32", "[" + std::to_string(hp.vocab_size) + "]", "[1]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        ArgmaxPC apc{hp.vocab_size};
                        [e setComputePipelineState:impl_->psoArgmaxF32];
                        [e setBuffer:impl_->stateLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBestToken offset:0 atIndex:1];
                        [e setBytes:&apc length:sizeof(apc) atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;
                }
            }

            if (!per_op_trace) {
                [enc endEncoding];
                auto t_enc1 = std::chrono::steady_clock::now();
                double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();
                if (!impl_->commitAndWait(cb, true, enc_ms)) return false;
            }

            if (want_head) {
                if (sample_filter != nullptr && (b_sf_greedy || b_sf_filter)) {
                    if (b_sf_greedy) {
                        sample_filter->used_gpu_greedy = true;
                        sample_filter->greedy_token = *static_cast<const uint32_t*>([impl_->stateBestToken contents]);
                    } else {
                        const uint32_t cnt = *static_cast<const uint32_t*>([impl_->stateCandCount contents]);
                        if (cnt >= sample_filter->top_k && cnt <= GpuSampleFilter::kMaxCandidates) {
                            sample_filter->used_gpu_candidates = true;
                            sample_filter->cand_count = cnt;
                            std::memcpy(sample_filter->cand_vals, [impl_->stateCandVals contents],
                                        static_cast<size_t>(cnt) * sizeof(float));
                            std::memcpy(sample_filter->cand_idxs, [impl_->stateCandIdxs contents],
                                        static_cast<size_t>(cnt) * sizeof(uint32_t));
                        } else if (last_logits_out != nullptr) {
                            std::memcpy(last_logits_out, [impl_->stateLogits contents],
                                        static_cast<size_t>(hp.vocab_size) * sizeof(float));
                        }
                    }
                } else {
                    if (greedy_token_out != nullptr) {
                        *greedy_token_out = *static_cast<const uint32_t*>([impl_->stateBestToken contents]);
                    }
                    if (last_logits_out != nullptr) {
                        std::memcpy(last_logits_out, [impl_->stateLogits contents],
                                    static_cast<size_t>(hp.vocab_size) * sizeof(float));
                    }
                }
            }

            offset += chunk;
        }
        return true;
    }
}

size_t MetalTensorOps::kvCacheMemoryBytes() const {
    return impl_->kvCacheBytes;
}

uint32_t MetalTensorOps::maxBatchLen() const {
    return impl_->stateBatchCap;
}

void MetalTensorOps::setOpTraceEnabled(bool enabled) {
    impl_->opTraceEnabled = enabled;
}

void MetalTensorOps::finishAhead() {
    @autoreleasepool { impl_->dropAhead(); }
}

void MetalTensorOps::resetTelemetry() {
    impl_->opAccums.clear();
    impl_->opAccumIndex.clear();
    impl_->telemetryCmdBuffers = 0;
    std::fill(std::begin(impl_->decodeKernel), std::end(impl_->decodeKernel), nullptr);
    impl_->telemetryDispatches = 0;
    impl_->telemetryGpuOpCalls = 0;
    impl_->telemetryGpuHwMs = 0.0;
    impl_->telemetryPrefillGpuHwMs = 0.0;
    impl_->telemetryDecodeGpuHwMs = 0.0;
    impl_->telemetryHostSyncMs = 0.0;
    impl_->telemetryPrefillBatched = false;
    impl_->telemetryPrefillBatchUsed = 1;
    impl_->fastDecodeTokens = 0;
    impl_->fastDecodeLayers = 0;
}

void MetalTensorOps::consumeTelemetry(ExecutionTransparencyReport& report_out) {
    // M1.1: Materialize lightweight fast-path decode summary records once per generation
    if (!impl_->opTraceEnabled && impl_->fastDecodeTokens > 0) {
        static constexpr struct { const char *op, *in, *out, *dtype, *what; } kSteps[Impl::kDecodeSteps] = {
            {"gqa_attention_f16kv", "[Q]", "[Q]", "F16", "Attention over the half-precision cache"},
            {"moe_topk_route", "[E]", "[k]", "F32", "Choosing the experts"},
            {"residual_add_ffn_rmsnorm", "[H]", "[H]", "F32", "Residual add with the norm after it"},
            {"moe_decode_gate_up_swiglu", "[k,H]", "[k,FF]", "QUANT", "Gate and up of the chosen experts"},
            {"moe_decode_down", "[k,FF]", "[k,H]", "QUANT", "Down of the chosen experts"},
        };
        for (int s = 0; s < Impl::kDecodeSteps; ++s) {
            const char* kernel = impl_->decodeKernel[s];
            if (kernel && *kernel) {
                impl_->recordOp(kSteps[s].op, "decode", kSteps[s].in, kSteps[s].out, kSteps[s].dtype, impl_->fastDecodeLayers, 0.0, 0.0,
                                kernel, kSteps[s].what);
            }
        }
        if (impl_->fastLmHeadKernel && impl_->fastLmHeadKernel[0] != '\0') {
            impl_->recordOp("lm_head", "decode", "[H]", "[vocab]", "QUANT",
                            impl_->fastDecodeTokens, 0.0, 0.0,
                            impl_->fastLmHeadKernel, impl_->fastLmHeadReason);
        }
    }
    report_out.command_buffers_submitted += impl_->telemetryCmdBuffers;
    report_out.gpu_kernel_dispatches += impl_->telemetryDispatches;
    report_out.gpu_op_calls += impl_->telemetryGpuOpCalls;
    report_out.gpu_hardware_ms += impl_->telemetryGpuHwMs;
    report_out.prefill_gpu_hardware_ms += impl_->telemetryPrefillGpuHwMs;
    report_out.decode_gpu_hardware_ms += impl_->telemetryDecodeGpuHwMs;
    report_out.host_encode_and_sync_overhead_ms += impl_->telemetryHostSyncMs;
    report_out.prefill_batched = report_out.prefill_batched || impl_->telemetryPrefillBatched;
    report_out.prefill_batch_size_used = std::max(report_out.prefill_batch_size_used,
                                                  impl_->telemetryPrefillBatchUsed);
    report_out.op_timing_mode = impl_->opTraceEnabled
                                    ? "per_op_command_buffer_hw_timestamps"
                                    : "batched_command_buffer_hw_timestamps";
    report_out.pipeline_mode = impl_->telemetryPrefillBatched
                                   ? "batched_prefill+single_cb_decode"
                                   : "single_cb_prefill+decode";
    report_out.active_quant_formats = impl_->telemetryActiveQuants;
    report_out.metal_memory = memoryBreakdown();
    for (const auto& oa : impl_->opAccums) {
        report_out.op_records.push_back(oa.rec);
    }
    resetTelemetry();
}

MetalMemoryBreakdown MetalTensorOps::memoryBreakdown() const {
    MetalMemoryBreakdown mb;
    mb.mapped_model_virtual_bytes = static_cast<uint64_t>(impl_->mappedHostSize);
    if (impl_->mappedHostPtr && impl_->mappedHostSize > 0) {
        mb.mapped_model_resident_bytes =
            MemoryTelemetry::inspectMappedRegion(impl_->mappedHostPtr, impl_->mappedHostSize).resident_incore_bytes;
    }
    mb.uploaded_f32_weights_bytes = static_cast<uint64_t>(impl_->uploadedF32Bytes);
    mb.kv_cache_allocated_bytes = static_cast<uint64_t>(impl_->kvCacheBytes);
    mb.scratch_allocated_bytes = (impl_->stateAllocBytes >= impl_->kvCacheBytes)
                                     ? static_cast<uint64_t>(impl_->stateAllocBytes - impl_->kvCacheBytes)
                                     : 0ULL;
    mb.metal_driver_allocated_bytes = impl_->device ? static_cast<uint64_t>([impl_->device currentAllocatedSize]) : 0ULL;
    mb.metal_recommended_max_working_set_bytes = impl_->recommendedMaxWorkingSet;
    mb.zero_copy_mmap = !impl_->mappedBuffers.empty();
    mb.residency_set_pinned = impl_->residencyPinned;
    return mb;
}

uint64_t MetalTensorOps::recommendedMaxWorkingSetBytes() const {
    return impl_->recommendedMaxWorkingSet;
}

size_t MetalTensorOps::totalWorkingSetEstimateBytes() const {
    return impl_->mappedHostSize + impl_->uploadedF32Bytes + impl_->stateAllocBytes;
}

bool MetalTensorOps::healthCheck(std::string& detail_out) {
    @autoreleasepool {
        if (!impl_->ready) {
            detail_out = "MetalTensorOps not initialized: " + impl_->lastErr;
            return false;
        }
        const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (!elemwise(a, b, c, 4, 0u)) {
            detail_out = "Metal healthCheck compute dispatch failed: " + impl_->lastErr;
            return false;
        }
        if (std::fabs(c[0] - 11.0f) > 1e-4f || std::fabs(c[3] - 44.0f) > 1e-4f) {
            detail_out = "Metal healthCheck verification mismatch";
            return false;
        }
        detail_out = "Metal healthy (" + impl_->deviceNameStr +
                     (impl_->unifiedMemory ? ", unified_memory" : ", discrete") + ")";
        return true;
    }
}

void MetalTensorOps::shutdown() {
    @autoreleasepool {
        impl_->clearTransformerBuffers();
        impl_->tensors.clear();
        impl_->quantTensors.clear();
        impl_->transientBuffers.clear();
        impl_->uploadedF32Bytes = 0;
        impl_->mappedHostPtr = nullptr;
        impl_->mappedHostSize = 0;
        impl_->mappedBuffers.clear();

        impl_->psoMatvec = impl_->psoRmsnorm = impl_->psoElemwise = impl_->psoSoftmax = nil;
        impl_->psoQMatvecScalar = impl_->psoQMatvecIQ4XS = impl_->psoQMatvecQ4K = nil;
        impl_->psoQMatvecQ5K = impl_->psoQMatvecQ6K = impl_->psoQMatvecQ8_0 = nil;
        impl_->psoQMatvecQ4NL = impl_->psoQMatvecGeneric = nil;
        impl_->psoQMatmulIQ4XS = impl_->psoQMatmulQ5K = impl_->psoQMatmulQ4K = impl_->psoQMatmulGeneric = nil;
        impl_->psoEmbed = impl_->psoEmbedBatch = impl_->psoRmsSimd = impl_->psoRmsSimdBatch = nil;
        impl_->psoAttnDecode = nil;
        impl_->psoQkNormRopeKV = impl_->psoQkNormRopeKVB = impl_->psoAttnF16 = impl_->psoAttnF16Batch = nil;
        impl_->psoMoeRoute = impl_->psoMoeRouteBatch = impl_->psoMoeAccum = nil;
        impl_->psoMoeDecodeGateUp = impl_->psoMoeDecodeDown = impl_->psoMoeDecodeReduce = nil;
        impl_->psoMoeBuildGroups = impl_->psoMoeGroupedGateUp = impl_->psoMoeGroupedDown = impl_->psoMoeBatchReduce = nil;
        impl_->psoArgmaxF32 = nil;
        impl_->psoQMatvecIQ4XSNr2 = impl_->psoQMatvecIQ4XSNr4 = nil;
        impl_->psoQMatvecQ8_0Nr2 = impl_->psoQMatvecQ4KNr2 = impl_->psoQMatvecQ5KNr2 = impl_->psoQMatvecQ6KNr2 = nil;
        impl_->psoQMatvecQ8_0Nr4 = impl_->psoQMatvecQ4KNr4 = impl_->psoQMatvecQ5KNr4 = nil;
        impl_->psoMatvecF32Nr4 = impl_->psoMoeRouteWarp32 = impl_->psoMoeRouteWarp32B = nil;
        impl_->psoMoeDecodeGateUpNr2 = impl_->psoMoeDecodeDownNr2 = nil;
        impl_->psoMoeDecodeGateUpNr4 = impl_->psoMoeDecodeDownNr4 = nil;
        impl_->psoMoeBuildGroupsPar = impl_->psoMoeGroupedGateUp8 = impl_->psoMoeGroupedDown8 = nil;
        impl_->psoMoeGroupedGateUpMma = impl_->psoMoeGroupedDownMma = nil;
        impl_->psoMoeReduceRmsSimd = impl_->psoMoeBatchReduceRms = nil;
        impl_->psoAttnF16Online = impl_->psoAttnF16OnlineB = impl_->psoResRmsSimd = impl_->psoResRmsSimdB = impl_->psoResRmsWide = impl_->psoMoeReduceRmsWide = nil;
        impl_->psoMoeGateUpRow = impl_->psoMoeDownRow4 = nil;
        impl_->psoQMatmulQ8_0 = impl_->psoQMatmulMma64x32 = nil;
        impl_->psoQMatvecIQ4XS2BlkNr2 = impl_->psoQMatvecIQ4XS2BlkNr4 = nil;
        impl_->psoMoeGateUpIQ4XS2Blk = impl_->psoMoeDownIQ4XS2Blk = nil;
        impl_->psoQMatvecQ5K4BlkNr1 = impl_->psoQMatvecQ5K4BlkNr2 = nil;
        impl_->psoQMatvecQ6K2BlkSg4 = impl_->psoQMatvecQ6K2BlkSg8 = nil;
        impl_->psoQMatvecQ8_0VecNr1 = impl_->psoRouterHiOcc = impl_->psoQkvFused = nil;
        impl_->psoArgmaxStage1 = impl_->psoArgmaxStage2 = nil;
        impl_->psoRouterSplitKNr2 = impl_->psoQMatvecQ8_0SplitKNr2 = nil;
        impl_->psoQMatvecQ5K4BlkNr1Sg2 = impl_->psoQMatvecQ6K2BlkNr2Sg2 = impl_->psoQMatvecQ4K4BlkSg2 = nil;
        impl_->psoQMatvecIQ4XS2BlkNr2Sg2 = impl_->psoQMatvecIQ4XS2BlkNr4Sg2 = nil;
        impl_->psoMoeGateUpIQ4XS2BlkSg2 = impl_->psoMoeDownIQ4XS2BlkSg2 = nil;
        impl_->psoMoeDownIQ4XS1BlkSg2 = impl_->psoMoeDownReduceIQ4XSSg2 = nil;
        impl_->psoAttnF16FlashS1 = impl_->psoAttnF16FlashS2 = nil;
        impl_->psoApplyRepeatPenalty = impl_->psoArgmaxValStage2 = impl_->psoFilterLogits = nil;

        impl_->library = nil;
        impl_->queue   = nil;
        impl_->device  = nil;
        impl_->ready   = false;
    }
}

} // namespace hydroxl
} // namespace agr
