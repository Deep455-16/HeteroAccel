// src/hydroxl/MetalTensorOps.mm
// Phase 36-38: Native Apple Metal compute operations, zero-copy MAP_SHARED mmap
// residency binding, batched prefill, parallel fused MoE decode, GPU argmax,
// and trustworthy operation-level execution telemetry.
#include "hydroxl/MetalTensorOps.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLOps.h"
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
using namespace metal;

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
        float gelu_val = 0.5f * va * (1.0f + tanh(inner));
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
        float theta = pc.rope_scale / pow(pc.rope_base, float(2u * i) / float(pc.rope_dim));
        float angle = float(pc.pos) * theta;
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
        float theta = pc.rope_scale / pow(pc.rope_base, float(2u * i) / float(pc.rope_dim));
        float angle = float(pos) * theta;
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
        if (pc.softcap > 0.0f) s = tanh(s / pc.softcap) * pc.softcap;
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
        if (pc.softcap > 0.0f) s = tanh(s / pc.softcap) * pc.softcap;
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
struct AttnF16PC         {
    uint32_t seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, layer_idx;
    float    scale, softcap;
};
struct AttnF16BatchPC    {
    uint32_t start_pos, batch_n, sliding_window, n_heads, n_kv_heads;
    uint32_t head_dim, max_seq_len, layer_idx;
    float    scale, softcap;
};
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
struct ArgmaxPC          { uint32_t n; };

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

struct LayerBindings {
    F32Binding   attn_norm, ffn_norm, post_attn_norm, post_ffn_norm;
    F32Binding   attn_q_norm, attn_k_norm, attn_q_bias, attn_k_bias, attn_v_bias;
    F32Binding   ffn_gate_inp;
    QuantBinding attn_q, attn_k, attn_v, attn_output;
    QuantBinding ffn_gate, ffn_up, ffn_down;
    QuantBinding ffn_gate_exps, ffn_up_exps, ffn_down_exps;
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

    F32Binding              bindOutputNorm;
    QuantBinding            bindTokenEmbd;
    QuantBinding            bindLmHead;
    std::vector<LayerBindings> layerBindings;
    id<MTLBuffer>           dummyF32 = nil;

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
    id<MTLBuffer> stateKCache       = nil;
    id<MTLBuffer> stateVCache       = nil;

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
        return pso;
    }

    id<MTLBuffer> allocStateBuf(size_t bytes) {
        size_t sz = std::max<size_t>(16, (bytes + 15) & ~size_t(15));
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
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
        stateLogits = stateBestToken = stateKCache = stateVCache = nil;

        stateBatchTokens = stateBatchHidden = stateBatchNormed = nil;
        stateBatchQ = stateBatchK = stateBatchV = nil;
        stateBatchAttnOut = stateBatchAttnProj = stateBatchScores = nil;
        stateBatchFfnGate = stateBatchFfnUp = stateBatchFfnDown = nil;
        stateBatchRouterLogits = stateBatchTopExperts = stateBatchTopWeights = nil;
        stateBatchExpertCounts = stateBatchExpertOffsets = nil;
        stateBatchGroupedTok = stateBatchTokPairOff = nil;
        stateMoeAct = stateMoeOut = nil;

        kvCacheBytes = 0;
        stateAllocBytes = 0;
    }

    void recordOp(const std::string& op_name, const std::string& stage,
                  const std::string& in_shape, const std::string& out_shape,
                  const std::string& dtype, uint64_t dispatches,
                  double exec_ms, double host_ms) {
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
            opAccumIndex[key] = opAccums.size();
            opAccums.push_back(OpAccum{r});
            it = opAccumIndex.find(key);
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

    bool commitAndWait(id<MTLCommandBuffer> cmd, bool is_prefill, double host_encode_ms,
                       double* out_gpu_ms = nullptr, double* out_wait_ms = nullptr) {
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

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            NSError* err = [cmd error];
            lastErr = std::string("Metal command buffer error: ") +
                      (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
            return false;
        }
        return true;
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

    void encodeQMatvec(id<MTLComputeCommandEncoder> enc,
                       const QuantBinding& qb,
                       id<MTLBuffer> x_buf,
                       id<MTLBuffer> out_buf,
                       id<MTLBuffer> top_experts_buf,
                       uint32_t expert_slot,
                       uint32_t m_override = 0) {
        uint32_t rows_per_tg = 4, tg_threads = 128;
        id<MTLComputePipelineState> pso = psoForQMatvec(qb.type, rows_per_tg, tg_threads);
        const uint32_t m_rows = (m_override > 0) ? m_override : qb.rows;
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
        [enc setComputePipelineState:psoQMatvecGeneric];
        [enc setBuffer:fb.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc setBuffer:dummyF32 offset:0 atIndex:4];
        const uint32_t n_tg = (m_rows + 3u) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake(std::max(1u, n_tg), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        telemetryDispatches += 1;
    }

    void encodeQMatmul(id<MTLComputeCommandEncoder> enc,
                       const QuantBinding& qb,
                       id<MTLBuffer> x_buf,
                       id<MTLBuffer> out_buf,
                       uint32_t batch_n) {
        id<MTLComputePipelineState> pso = psoForQMatmul(qb.type);
        QMatmulPC pc{qb.byte_offset, qb.row_bytes, qb.rows, qb.cols,
                     static_cast<uint32_t>(qb.type), batch_n};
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

        // Cap batch size so score scratch stays bounded even at large n_ctx
        uint32_t batch_cap = std::max<uint32_t>(1u, std::min<uint32_t>(64u, max_batch_len));
        const size_t per_tok_scores_bytes = static_cast<size_t>(hp.n_heads) * max_seq_len * sizeof(float);
        while (batch_cap > 1u && static_cast<size_t>(batch_cap) * per_tok_scores_bytes > 64ULL * 1024ULL * 1024ULL) {
            batch_cap /= 2u;
        }
        impl_->stateBatchCap = batch_cap;

        // Pre-resolve all model tensor bindings once (zero map lookups on hot path)
        impl_->bindOutputNorm = impl_->resolveF32("output_norm");
        impl_->bindTokenEmbd  = impl_->resolveQuant("token_embd");
        impl_->bindLmHead     = impl_->resolveQuant("output.weight");
        if (!impl_->bindOutputNorm.valid || !impl_->bindTokenEmbd.valid || !impl_->bindLmHead.valid) {
            impl_->lastErr = "Missing global Metal bindings (output_norm / token_embd / output.weight)";
            return false;
        }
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
            } else {
                lb.ffn_gate = impl_->resolveQuant(pfx + "ffn_gate");
                lb.ffn_up   = impl_->resolveQuant(pfx + "ffn_up");
                lb.ffn_down = impl_->resolveQuant(pfx + "ffn_down");
                if (!lb.ffn_gate.valid || !lb.ffn_up.valid || !lb.ffn_down.valid) {
                    impl_->lastErr = "Missing FFN bindings on layer " + std::to_string(l);
                    return false;
                }
            }
        }

        // Allocate workspace + KV cache buffers
        impl_->dummyF32 = impl_->allocStateBuf(64);
        impl_->stateHidden       = impl_->allocStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateNormed       = impl_->allocStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateQ            = impl_->allocStateBuf(static_cast<size_t>(q_dim) * sizeof(float));
        impl_->stateK            = impl_->allocStateBuf(static_cast<size_t>(kv_dim) * sizeof(float));
        impl_->stateV            = impl_->allocStateBuf(static_cast<size_t>(kv_dim) * sizeof(float));
        impl_->stateAttnOut      = impl_->allocStateBuf(static_cast<size_t>(q_dim) * sizeof(float));
        impl_->stateAttnProj     = impl_->allocStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
        impl_->stateScores       = impl_->allocStateBuf(per_tok_scores_bytes);
        impl_->stateLogits       = impl_->allocStateBuf(static_cast<size_t>(hp.vocab_size) * sizeof(float));
        impl_->stateBestToken    = impl_->allocStateBuf(16);

        const size_t kv_half_bytes = static_cast<size_t>(hp.n_layers) * hp.n_kv_heads *
                                     max_seq_len * hd * sizeof(uint16_t);
        impl_->stateKCache = impl_->allocStateBuf(kv_half_bytes);
        impl_->stateVCache = impl_->allocStateBuf(kv_half_bytes);
        impl_->kvCacheBytes = kv_half_bytes * 2u;

        // Batched prefill scratch buffers
        impl_->stateBatchTokens   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * sizeof(uint32_t));
        impl_->stateBatchHidden   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * hp.n_embd * sizeof(float));
        impl_->stateBatchNormed   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * hp.n_embd * sizeof(float));
        impl_->stateBatchQ        = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * q_dim * sizeof(float));
        impl_->stateBatchK        = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * kv_dim * sizeof(float));
        impl_->stateBatchV        = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * kv_dim * sizeof(float));
        impl_->stateBatchAttnOut  = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * q_dim * sizeof(float));
        impl_->stateBatchAttnProj = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * hp.n_embd * sizeof(float));
        impl_->stateBatchScores   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * per_tok_scores_bytes);

        if (hp.is_moe) {
            const uint32_t k_used = hp.n_experts_used;
            impl_->stateRouterLogits = impl_->allocStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(float));
            impl_->stateTopExperts   = impl_->allocStateBuf(static_cast<size_t>(k_used) * sizeof(uint32_t));
            impl_->stateTopWeights   = impl_->allocStateBuf(static_cast<size_t>(k_used) * sizeof(float));
            impl_->stateFfnGate      = impl_->allocStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnUp        = impl_->allocStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnDown      = impl_->allocStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));

            const size_t total_pairs = static_cast<size_t>(batch_cap) * k_used;
            impl_->stateBatchRouterLogits  = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * hp.n_experts * sizeof(float));
            impl_->stateBatchTopExperts    = impl_->allocStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateBatchTopWeights    = impl_->allocStateBuf(total_pairs * sizeof(float));
            impl_->stateBatchExpertCounts  = impl_->allocStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(uint32_t));
            impl_->stateBatchExpertOffsets = impl_->allocStateBuf(static_cast<size_t>(hp.n_experts) * sizeof(uint32_t));
            impl_->stateBatchGroupedTok    = impl_->allocStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateBatchTokPairOff    = impl_->allocStateBuf(total_pairs * sizeof(uint32_t));
            impl_->stateMoeAct             = impl_->allocStateBuf(total_pairs * ff_dim * sizeof(float));
            impl_->stateMoeOut             = impl_->allocStateBuf(total_pairs * hp.n_embd * sizeof(float));
        } else {
            impl_->stateFfnGate      = impl_->allocStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnUp        = impl_->allocStateBuf(static_cast<size_t>(ff_dim) * sizeof(float));
            impl_->stateFfnDown      = impl_->allocStateBuf(static_cast<size_t>(hp.n_embd) * sizeof(float));
            impl_->stateBatchFfnGate = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * ff_dim * sizeof(float));
            impl_->stateBatchFfnUp   = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * ff_dim * sizeof(float));
            impl_->stateBatchFfnDown = impl_->allocStateBuf(static_cast<size_t>(batch_cap) * hp.n_embd * sizeof(float));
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
                                     uint32_t* greedy_token_out) {
    @autoreleasepool {
        if (!impl_->ready || !impl_->statePrepared || pos >= impl_->stateMaxSeq) {
            impl_->lastErr = "forwardTokenGpu precondition failed (not prepared or pos out of bounds)";
            return false;
        }

        const auto& hp = impl_->stateHp;
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / hp.n_heads);
        const uint32_t q_dim  = hp.n_heads * hd;
        const uint32_t kv_dim = hp.n_kv_heads * hd;
        const uint32_t seq_len = pos + 1u;
        const uint32_t start_t = (hp.sliding_window > 0u && seq_len > hp.sliding_window)
                                     ? (seq_len - hp.sliding_window) : 0u;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const bool neox = (hp.rope_type == RoPEType::NEOX);
        const uint32_t act_op = (hp.ffn_activation == FFNActivation::GEGLU) ? 3u : 2u;

        // When opTraceEnabled is active and single CB mode is NOT requested, each logical op commits separately for per-op hardware GPU timing
        const bool per_op_trace = impl_->opTraceEnabled || !batched;
        id<MTLCommandBuffer> cb = per_op_trace ? nil : [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = per_op_trace ? nil : [cb computeCommandEncoder];
        auto t_enc0 = std::chrono::steady_clock::now();

        auto runStep = [&](const std::string& op_name, const std::string& dtype,
                           const std::string& in_sh, const std::string& out_sh,
                           auto&& encode_fn) -> bool {
            const uint64_t d0 = impl_->telemetryDispatches;
            if (!per_op_trace) {
                encode_fn(enc);
                impl_->recordOp(op_name, "decode", in_sh, out_sh, dtype, impl_->telemetryDispatches - d0, 0.0, 0.0);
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
            impl_->recordOp(op_name, "decode", in_sh, out_sh, dtype, impl_->telemetryDispatches - d0, gpu_ms, host_ms);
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
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& lb = impl_->layerBindings[l];
            const std::string hsh = "[" + std::to_string(hp.n_embd) + "]";

            if (!runStep("attn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeRmsSingle(e, impl_->stateHidden, lb.attn_norm.buf, impl_->stateNormed,
                                       hp.n_embd, hp.rms_norm_eps);
            })) return false;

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
                    hp.rms_norm_eps, hp.rope_freq_base, hp.rope_freq_scale, l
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
                [e dispatchThreadgroups:MTLSizeMake(hp.n_heads + hp.n_kv_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                impl_->telemetryDispatches += 1;
            })) return false;

            if (!runStep("gqa_attention_f16kv", "F16", "[Q:" + std::to_string(q_dim) + ",seq:" + std::to_string(seq_len) + "]",
                         "[" + std::to_string(q_dim) + "]", [&](id<MTLComputeCommandEncoder> e) {
                AttnF16PC apc{seq_len, start_t, hp.n_heads, hp.n_kv_heads, hd, impl_->stateMaxSeq,
                              l, attn_scale, hp.attn_logit_softcap};
                [e setComputePipelineState:impl_->psoAttnF16];
                [e setBuffer:impl_->stateQ offset:0 atIndex:0];
                [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                [e setBuffer:impl_->stateAttnOut offset:0 atIndex:3];
                [e setBuffer:impl_->stateScores offset:0 atIndex:4];
                [e setBytes:&apc length:sizeof(apc) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
            }

            if (!runStep("residual_add_attn", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeElemwise(e, impl_->stateHidden, impl_->stateAttnProj, impl_->stateHidden, hp.n_embd, 0u);
            })) return false;

            if (!runStep("ffn_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeRmsSingle(e, impl_->stateHidden, lb.ffn_norm.buf, impl_->stateNormed,
                                       hp.n_embd, hp.rms_norm_eps);
            })) return false;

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
                    [e setComputePipelineState:impl_->psoMoeRoute];
                    [e setBuffer:impl_->stateRouterLogits offset:0 atIndex:0];
                    [e setBuffer:impl_->stateTopExperts offset:0 atIndex:1];
                    [e setBuffer:impl_->stateTopWeights offset:0 atIndex:2];
                    [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;

                if (hp.ffn_activation == FFNActivation::SWIGLU) {
                    // Phase 38 parallel fused MoE decode: 3 dispatches total across all active experts!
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
                        [e setComputePipelineState:impl_->psoMoeDecodeDown];
                        [e setBuffer:lb.ffn_down_exps.buf offset:0 atIndex:0];
                        [e setBuffer:impl_->stateMoeAct offset:0 atIndex:1];
                        [e setBuffer:impl_->stateMoeOut offset:0 atIndex:2];
                        [e setBuffer:impl_->stateTopExperts offset:0 atIndex:3];
                        [e setBytes:&dpc length:sizeof(dpc) atIndex:4];
                        const uint32_t gx = (hp.n_embd + 3u) / 4u;
                        [e dispatchThreadgroups:MTLSizeMake(std::max(1u, gx), hp.n_experts_used, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;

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
        const bool want_head = compute_logits && (logits_out != nullptr || greedy_token_out != nullptr);
        if (want_head) {
            const std::string hsh = "[" + std::to_string(hp.n_embd) + "]";
            if (!runStep("output_rmsnorm", "F32", hsh, hsh, [&](id<MTLComputeCommandEncoder> e) {
                impl_->encodeRmsSingle(e, impl_->stateHidden, impl_->bindOutputNorm.buf, impl_->stateNormed,
                                       hp.n_embd, hp.rms_norm_eps);
            })) return false;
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

bool MetalTensorOps::forwardBatchGpu(const HydroXLModel& /*model*/,
                                     const uint32_t* token_ids, uint32_t n_tokens, uint32_t start_pos,
                                     float* last_logits_out, bool compute_last_logits,
                                     uint32_t* greedy_token_out) {
    @autoreleasepool {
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
                                   last_logits_out, compute_last_logits, true, greedy_token_out);
        }

        const auto& hp = impl_->stateHp;
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / hp.n_heads);
        const uint32_t q_dim  = hp.n_heads * hd;
        const uint32_t kv_dim = hp.n_kv_heads * hd;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const bool neox = (hp.rope_type == RoPEType::NEOX);
        const uint32_t act_op = (hp.ffn_activation == FFNActivation::GEGLU) ? 3u : 2u;

        impl_->telemetryPrefillBatched = true;
        impl_->telemetryPrefillBatchUsed = std::max(impl_->telemetryPrefillBatchUsed,
                                                    std::min(n_tokens, impl_->stateBatchCap));

        // Process in chunks of up to stateBatchCap tokens
        for (uint32_t offset = 0; offset < n_tokens; ) {
            const uint32_t B = std::min(impl_->stateBatchCap, n_tokens - offset);
            const uint32_t chunk_pos = start_pos + offset;
            const bool is_last_chunk = (offset + B == n_tokens);
            const std::string batch_tag = std::to_string(B);

            if (B == 1u) {
                if (!forwardTokenGpu(/*model=*/{}, token_ids[offset], chunk_pos,
                                     is_last_chunk ? last_logits_out : nullptr,
                                     compute_last_logits && is_last_chunk, true,
                                     is_last_chunk ? greedy_token_out : nullptr)) {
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
                                         last_tok ? greedy_token_out : nullptr)) {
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
            id<MTLComputeCommandEncoder> enc = per_op_trace ? nil : [cb computeCommandEncoder];
            auto t_enc0 = std::chrono::steady_clock::now();

            auto runPrefillOp = [&](const std::string& op_name, const std::string& dtype,
                                    const std::string& in_sh, const std::string& out_sh,
                                    auto&& encode_fn) -> bool {
                const uint64_t d0 = impl_->telemetryDispatches;
                if (!per_op_trace) {
                    encode_fn(enc);
                    impl_->recordOp(op_name, "prefill", in_sh, out_sh, dtype,
                                    impl_->telemetryDispatches - d0, 0.0, 0.0);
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
                                impl_->telemetryDispatches - d0, gpu_ms, host_ms);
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
            for (uint32_t l = 0; l < hp.n_layers; ++l) {
                const auto& lb = impl_->layerBindings[l];
                const std::string bh = "[" + batch_tag + "," + std::to_string(hp.n_embd) + "]";

                if (!runPrefillOp("attn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsBatch(e, impl_->stateBatchHidden, lb.attn_norm.buf,
                                          impl_->stateBatchNormed, hp.n_embd, B, hp.rms_norm_eps);
                })) return false;

                if (!runPrefillOp("attn_q_matmul_batch", ggmlTypeShortName(lb.attn_q.type),
                                  bh, "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_q, impl_->stateBatchNormed, impl_->stateBatchQ, B);
                })) return false;
                if (!runPrefillOp("attn_k_matmul_batch", ggmlTypeShortName(lb.attn_k.type),
                                  bh, "[" + batch_tag + "," + std::to_string(kv_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_k, impl_->stateBatchNormed, impl_->stateBatchK, B);
                })) return false;
                if (!runPrefillOp("attn_v_matmul_batch", ggmlTypeShortName(lb.attn_v.type),
                                  bh, "[" + batch_tag + "," + std::to_string(kv_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_v, impl_->stateBatchNormed, impl_->stateBatchV, B);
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
                        hp.rms_norm_eps, hp.rope_freq_base, hp.rope_freq_scale, l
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
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads + hp.n_kv_heads, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;

                if (!runPrefillOp("gqa_attention_f16kv_batch", "F16",
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]",
                                  [&](id<MTLComputeCommandEncoder> e) {
                    AttnF16BatchPC apc{chunk_pos, B, hp.sliding_window, hp.n_heads, hp.n_kv_heads,
                                       hd, impl_->stateMaxSeq, l, attn_scale, hp.attn_logit_softcap};
                    [e setComputePipelineState:impl_->psoAttnF16Batch];
                    [e setBuffer:impl_->stateBatchQ offset:0 atIndex:0];
                    [e setBuffer:impl_->stateKCache offset:0 atIndex:1];
                    [e setBuffer:impl_->stateVCache offset:0 atIndex:2];
                    [e setBuffer:impl_->stateBatchAttnOut offset:0 atIndex:3];
                    [e setBuffer:impl_->stateBatchScores offset:0 atIndex:4];
                    [e setBytes:&apc length:sizeof(apc) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(hp.n_heads, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    impl_->telemetryDispatches += 1;
                })) return false;

                if (!runPrefillOp("attn_out_matmul_batch", ggmlTypeShortName(lb.attn_output.type),
                                  "[" + batch_tag + "," + std::to_string(q_dim) + "]", bh,
                                  [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeQMatmul(e, lb.attn_output, impl_->stateBatchAttnOut, impl_->stateBatchAttnProj, B);
                })) return false;

                if (lb.post_attn_norm.valid) {
                    if (!runPrefillOp("post_attn_norm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeRmsBatch(e, impl_->stateBatchAttnProj, lb.post_attn_norm.buf,
                                              impl_->stateBatchAttnProj, hp.n_embd, B, hp.rms_norm_eps);
                    })) return false;
                }

                if (!runPrefillOp("residual_add_attn_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeElemwise(e, impl_->stateBatchHidden, impl_->stateBatchAttnProj,
                                          impl_->stateBatchHidden, B * hp.n_embd, 0u);
                })) return false;

                if (!runPrefillOp("ffn_rmsnorm_batch", "F32", bh, bh, [&](id<MTLComputeCommandEncoder> e) {
                    impl_->encodeRmsBatch(e, impl_->stateBatchHidden, lb.ffn_norm.buf,
                                          impl_->stateBatchNormed, hp.n_embd, B, hp.rms_norm_eps);
                })) return false;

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
                        [e setComputePipelineState:impl_->psoMoeRouteBatch];
                        [e setBuffer:impl_->stateBatchRouterLogits offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("moe_build_expert_groups", "U32",
                                      "[" + batch_tag + ",k=" + std::to_string(hp.n_experts_used) + "]",
                                      "[groups:" + std::to_string(hp.n_experts) + "]",
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupBuildPC gpc{B, hp.n_experts_used, hp.n_experts};
                        [e setComputePipelineState:impl_->psoMoeBuildGroups];
                        [e setBuffer:impl_->stateBatchTopExperts offset:0 atIndex:0];
                        [e setBuffer:impl_->stateBatchExpertCounts offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBatchExpertOffsets offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBatchGroupedTok offset:0 atIndex:3];
                        [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:4];
                        [e setBytes:&gpc length:sizeof(gpc) atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("moe_grouped_gate_up_swiglu", ggmlTypeShortName(lb.ffn_gate_exps.type),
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
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("moe_grouped_down", ggmlTypeShortName(lb.ffn_down_exps.type),
                                      "[pairs," + std::to_string(hp.n_ff_exp) + "]", bh,
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeGroupedDownPC dpc{
                            lb.ffn_down_exps.byte_offset, lb.ffn_down_exps.slice_bytes, lb.ffn_down_exps.row_bytes,
                            hp.n_embd, hp.n_ff_exp, static_cast<uint32_t>(lb.ffn_down_exps.type)
                        };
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
                        impl_->telemetryDispatches += 1;
                    })) return false;

                    if (!runPrefillOp("moe_batch_reduce_residual", "F32", bh, bh,
                                      [&](id<MTLComputeCommandEncoder> e) {
                        MoeDecodeReducePC rpc{hp.n_embd, hp.n_experts_used};
                        [e setComputePipelineState:impl_->psoMoeBatchReduce];
                        [e setBuffer:impl_->stateBatchHidden offset:0 atIndex:0];
                        [e setBuffer:impl_->stateMoeOut offset:0 atIndex:1];
                        [e setBuffer:impl_->stateBatchTopWeights offset:0 atIndex:2];
                        [e setBuffer:impl_->stateBatchTokPairOff offset:0 atIndex:3];
                        [e setBytes:&rpc length:sizeof(rpc) atIndex:4];
                        [e dispatchThreads:MTLSizeMake(hp.n_embd, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        impl_->telemetryDispatches += 1;
                    })) return false;
                } else {
                    const std::string bff = "[" + batch_tag + "," + std::to_string(hp.n_ff) + "]";
                    if (!runPrefillOp("ffn_gate_matmul_batch", ggmlTypeShortName(lb.ffn_gate.type),
                                      bh, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_gate, impl_->stateBatchNormed, impl_->stateBatchFfnGate, B);
                    })) return false;
                    if (!runPrefillOp("ffn_up_matmul_batch", ggmlTypeShortName(lb.ffn_up.type),
                                      bh, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_up, impl_->stateBatchNormed, impl_->stateBatchFfnUp, B);
                    })) return false;
                    if (!runPrefillOp("ffn_act_batch", "F32", bff, bff, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeElemwise(e, impl_->stateBatchFfnGate, impl_->stateBatchFfnUp,
                                              impl_->stateBatchFfnGate, B * hp.n_ff, act_op);
                    })) return false;
                    if (!runPrefillOp("ffn_down_matmul_batch", ggmlTypeShortName(lb.ffn_down.type),
                                      bff, bh, [&](id<MTLComputeCommandEncoder> e) {
                        impl_->encodeQMatmul(e, lb.ffn_down, impl_->stateBatchFfnGate, impl_->stateBatchFfnDown, B);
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
                    enc = [cb computeCommandEncoder];
                    t_enc0 = std::chrono::steady_clock::now();
                }
            }

            const bool want_head = compute_last_logits && is_last_chunk &&
                                   (last_logits_out != nullptr || greedy_token_out != nullptr);
            if (want_head) {
                const uint64_t last_tok_byte_off = static_cast<uint64_t>(B - 1u) * hp.n_embd * sizeof(float);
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

                if (greedy_token_out != nullptr) {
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
                if (greedy_token_out != nullptr) {
                    *greedy_token_out = *static_cast<const uint32_t*>([impl_->stateBestToken contents]);
                }
                if (last_logits_out != nullptr) {
                    std::memcpy(last_logits_out, [impl_->stateLogits contents],
                                static_cast<size_t>(hp.vocab_size) * sizeof(float));
                }
            }

            offset += B;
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

void MetalTensorOps::resetTelemetry() {
    impl_->opAccums.clear();
    impl_->opAccumIndex.clear();
    impl_->telemetryCmdBuffers = 0;
    impl_->telemetryDispatches = 0;
    impl_->telemetryGpuOpCalls = 0;
    impl_->telemetryGpuHwMs = 0.0;
    impl_->telemetryPrefillGpuHwMs = 0.0;
    impl_->telemetryDecodeGpuHwMs = 0.0;
    impl_->telemetryHostSyncMs = 0.0;
    impl_->telemetryPrefillBatched = false;
    impl_->telemetryPrefillBatchUsed = 1;
}

void MetalTensorOps::consumeTelemetry(ExecutionTransparencyReport& report_out) {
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
        impl_->psoQkNormRopeKV = impl_->psoQkNormRopeKVB = impl_->psoAttnF16 = impl_->psoAttnF16Batch = nil;
        impl_->psoMoeRoute = impl_->psoMoeRouteBatch = impl_->psoMoeAccum = nil;
        impl_->psoMoeDecodeGateUp = impl_->psoMoeDecodeDown = impl_->psoMoeDecodeReduce = nil;
        impl_->psoMoeBuildGroups = impl_->psoMoeGroupedGateUp = impl_->psoMoeGroupedDown = impl_->psoMoeBatchReduce = nil;
        impl_->psoArgmaxF32 = nil;

        impl_->library = nil;
        impl_->queue   = nil;
        impl_->device  = nil;
        impl_->ready   = false;
    }
}

} // namespace hydroxl
} // namespace agr
