// src/hydroxl/GatedDeltaMetal.mm
#include "hydroxl/GatedDeltaMetal.h"

#include "hydroxl/MetalError.h"
#include "hydroxl/MetalMatrixUnits.h"

#include "hydroxl/ArchRegistry.h"
#include "hydroxl/ExpertCache.h"
#include "hydroxl/HydroXLOps.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <map>
#include <numeric>
#include <thread>

namespace agr {
namespace hydroxl {

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/// Parameters of every kernel; each uses the fields it names. Layout shared with the shader.
struct Args {
    uint32_t rows = 0, cols = 0, batch = 1, add = 0;
    uint64_t row_bytes = 0, row_bytes2 = 0;
    uint32_t dim = 0, heads = 0, kheads = 0, width = 0;
    uint32_t pos = 0, used = 0, in_stride = 0, out_stride = 0;
    float    eps = 0, scale = 1;
    uint32_t flag = 0, gated = 0;
};

/// One expert applied to one token. Layout shared with the shader.
struct Pair {
    uint64_t gate = 0, up = 0, down = 0;  ///< GPU addresses
    float    weight = 0;
    uint32_t token = 0;
};

const char* const kSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Args {
    uint rows, cols, batch, add;
    ulong row_bytes, row_bytes2;
    uint dim, heads, kheads, width;
    uint pos, used, in_stride, out_stride;
    float eps, scale;
    uint flag, gated;
};
struct Pair { ulong gate, up, down; float weight; uint token; };

// GGML type ids of the weights a pipeline is built for.
constant short TY  [[function_constant(0)]];
constant short TY2 [[function_constant(1)]];
enum { F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q6_K = 14 };

inline float silu(float x)    { return x / (1.0f + exp(-x)); }
inline float sigmoid_(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus(float x) {
    if (x > 20.0f) return x;
    const float e = exp(x);
    return e < 0.01f ? e * (1.0f - e * (0.5f - e * 0.33333333f)) : log(1.0f + e);
}

// Adds this lane's share of (row i of w) . x to s[i]. Every lane of one simdgroup takes part.

template <short NR>
inline void acc_block32(short ty, device const uchar* w, thread const ulong* off, device const float* x, uint cols,
                        ushort lane, thread float* s) {
    const bool five = ty == Q5_0 || ty == Q5_1, offset = ty == Q4_1 || ty == Q5_1;
    const ushort bytes = ty == Q4_0 ? 18 : ty == Q4_1 ? 20 : ty == Q5_0 ? 22 : 24;
    const uint blocks = cols / 32;
    const ushort half_ = (lane & 1) * 8;
    float y[16];
    for (uint b = lane / 2; b < blocks; b += 16) {
        device const float* yb = x + b * 32 + half_;
        float sum = 0.0f;
        for (ushort i = 0; i < 8; i += 2) {
            sum += yb[i] + yb[i + 1] + yb[i + 16] + yb[i + 17];
            y[i]     = yb[i];
            y[i + 1] = yb[i + 1] * (1.0f / 256.0f);
            y[i + 8] = yb[i + 16] * (1.0f / 16.0f);
            y[i + 9] = yb[i + 17] * (1.0f / 4096.0f);
        }
        for (short r = 0; r < NR; ++r) {
            device const uchar* p = w + off[r] + b * bytes;
            device const half* head = (device const half*)p;
            device const ushort* q = (device const ushort*)(p + bytes - 16 + half_);
            float4 a = 0.0f;
            if (five) {
                device const ushort* h = (device const ushort*)(p + (offset ? 4 : 2));
                const uint high = uint(h[0]) | (uint(h[1]) << 16);
                for (ushort i = 0; i < 8; i += 2) {
                    const uint v = q[i / 2];
                    a[0] += y[i]     * float((v & 0x000F) | (((high >> (i + half_)) & 1) << 4));
                    a[1] += y[i + 1] * float((v & 0x0F00) | (((high >> (i + half_ + 1)) & 1) << 12));
                    a[2] += y[i + 8] * float((v & 0x00F0) | (((high >> (i + half_ + 16)) & 1) << 8));
                    a[3] += y[i + 9] * float((v & 0xF000) | (((high >> (i + half_ + 17)) & 1) << 16));
                }
            } else {
                for (ushort i = 0; i < 8; i += 2) {
                    const ushort v = q[i / 2];
                    a[0] += y[i]     * (v & 0x000F);
                    a[1] += y[i + 1] * (v & 0x0F00);
                    a[2] += y[i + 8] * (v & 0x00F0);
                    a[3] += y[i + 9] * (v & 0xF000);
                }
            }
            const float total = a[0] + a[1] + a[2] + a[3];
            s[r] += offset ? float(head[0]) * total + float(head[1]) * sum
                           : float(head[0]) * (total - sum * (five ? 16.0f : 8.0f));
        }
    }
}

template <short NR>
inline void acc_q8_0(device const uchar* w, thread const ulong* off, device const float* x, uint cols, ushort lane,
                     thread float* s) {
    const ushort at = (lane & 3) * 8;
    for (uint b = lane / 4; b < cols / 32; b += 8) {
        device const float* y = x + b * 32 + at;
        const float4 y0 = float4(y[0], y[1], y[2], y[3]), y1 = float4(y[4], y[5], y[6], y[7]);
        for (short r = 0; r < NR; ++r) {
            device const uchar* p = w + off[r] + b * 34;
            device const char* q = (device const char*)(p + 2 + at);
            s[r] += float(*(device const half*)p) *
                    (dot(y0, float4(q[0], q[1], q[2], q[3])) + dot(y1, float4(q[4], q[5], q[6], q[7])));
        }
    }
}

template <short NR>
inline void acc_q6_K(device const uchar* w, thread const ulong* off, device const float* x, uint cols, ushort lane,
                     thread float* s) {
    const ushort tid = lane / 2, part = tid / 8, l0 = 4 * (tid % 8);
    const ushort scale_at = 8 * part + l0 / 16;
    for (uint b = lane & 1; b < cols / 256; b += 2) {
        device const float* y = x + b * 256 + 128 * part + l0;
        for (short r = 0; r < NR; ++r) {
            device const uchar* p = w + off[r] + b * 210;
            device const uchar* q1 = p + 64 * part + l0;
            device const uchar* q2 = q1 + 32;
            device const uchar* qh = p + 128 + 32 * part + l0;
            device const char* sc = (device const char*)(p + 192) + scale_at;
            float4 a = 0.0f;
            for (ushort l = 0; l < 4; ++l) {
                a[0] += y[l]      * (float((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32.0f);
                a[1] += y[l + 32] * (float((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32.0f);
                a[2] += y[l + 64] * (float((q1[l] >> 4) | (qh[l] & 0x30)) - 32.0f);
                a[3] += y[l + 96] * (float((q2[l] >> 4) | ((qh[l] & 0xC0) >> 2)) - 32.0f);
            }
            s[r] += float(*(device const half*)(p + 208)) * dot(a, float4(sc[0], sc[2], sc[4], sc[6]));
        }
    }
}

template <short NR>
inline void acc(short ty, device const uchar* w, thread const ulong* off, device const float* x, uint cols, ushort lane,
                thread float* s) {
    if (ty == F32) {
        for (uint i = lane; i < cols / 4; i += 32) {
            const float4 y = float4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
            for (short r = 0; r < NR; ++r) s[r] += dot(y, ((device const float4*)(w + off[r]))[i]);
        }
    } else if (ty == F16) {
        for (uint i = lane; i < cols / 4; i += 32) {
            const float4 y = float4(x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]);
            for (short r = 0; r < NR; ++r) s[r] += dot(y, float4(((device const half4*)(w + off[r]))[i]));
        }
    } else if (ty == Q8_0) {
        acc_q8_0<NR>(w, off, x, cols, lane, s);
    } else if (ty == Q6_K) {
        acc_q6_K<NR>(w, off, x, cols, lane, s);
    } else {
        acc_block32<NR>(ty, w, off, x, cols, lane, s);
    }
}

#define ROWS 4
inline void row_offsets(uint r0, uint rows, ulong row_bytes, thread ulong* off) {
    for (short i = 0; i < ROWS; ++i) off[i] = min(r0 + uint(i), rows - 1) * row_bytes;
}

// y[t] = W x[t], or y[t] += W x[t]
kernel void matvec(constant Args& a [[buffer(0)]], device const uchar* w [[buffer(1)]], device const float* x [[buffer(2)]],
                   device float* y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * nsg + sg) * ROWS;
    if (r0 >= a.rows) return;
    ulong off[ROWS];
    float s[ROWS] = {0};
    row_offsets(r0, a.rows, a.row_bytes, off);
    acc<ROWS>(TY, w, off, x + tg.y * a.cols, a.cols, lane, s);
    device float* out = y + tg.y * a.rows;
    for (short i = 0; i < ROWS; ++i) {
        const float v = simd_sum(s[i]);
        if (lane == 0 && r0 + i < a.rows) out[r0 + i] = a.add ? out[r0 + i] + v : v;
    }
}

// Sum over a threadgroup of one value per lane.
#define GROUP_SIMDS 8
inline float group_sum(float v, threadgroup float* parts, ushort lane, ushort sg, ushort nsg) {
    v = simd_sum(v);
    if (lane == 0) parts[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    for (ushort i = 0; i < nsg; ++i) s += parts[i];
    return s;
}

// y = rmsnorm(x) * w0, and for the layers whose experts are guessed (`used` of them) next[d] = rmsnorm(x) * w(1+d)
kernel void rmsnorm(constant Args& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float4* w0 [[buffer(2)]],
                    device float* y [[buffer(3)]], device const float4* w1 [[buffer(4)]], device const float4* w2 [[buffer(5)]],
                    device float* next [[buffer(6)]], threadgroup float* parts [[threadgroup(0)]],
                    uint t [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint n = a.cols / 4, step = nsg * 32, at = t * n;
    device const float4* in = (device const float4*)x + at;
    float s = 0.0f;
    for (uint i = id; i < n; i += step) s += dot(in[i], in[i]);
    const float k = 1.0f / sqrt(group_sum(s, parts, lane, sg, nsg) / float(a.cols) + a.eps);
    for (uint i = id; i < n; i += step) {
        const float4 v = in[i] * k;
        ((device float4*)y)[at + i] = v * w0[i];
        if (a.used > 0) ((device float4*)next)[at + i] = v * w1[i];
        if (a.used > 1) ((device float4*)next)[a.batch * n + at + i] = v * w2[i];
    }
}

// ---------------------------------------------------------------- Gated DeltaNet

// Depthwise causal convolution over [state | new tokens], then SiLU. One thread per channel.
kernel void gdn_conv(constant Args& a [[buffer(0)]], device const float* qkv [[buffer(1)]], device float* state [[buffer(2)]],
                     device const float* k [[buffer(3)]], device float* out [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    float win[8];
    const uint n = a.width, ch = a.cols;
    for (uint j = 0; j + 1 < n; ++j) win[j] = state[j * ch + c];
    for (uint t = 0; t < a.batch; ++t) {
        win[n - 1] = qkv[t * ch + c];
        float s = 0.0f;
        for (uint j = 0; j < n; ++j) s += win[j] * k[c * n + j];
        out[t * ch + c] = silu(s);
        for (uint j = 0; j + 1 < n; ++j) win[j] = win[j + 1];
    }
    for (uint j = 0; j + 1 < n; ++j) state[j * ch + c] = win[j];
}

// L2-normalises every query and key head in place; the attention scale lands on the query.
kernel void gdn_qk(constant Args& a [[buffer(0)]], device float* x [[buffer(1)]], uint2 tg [[threadgroup_position_in_grid]],
                   ushort lane [[thread_index_in_simdgroup]]) {
    device float* h = x + tg.y * a.cols + tg.x * a.dim;
    float s = 0.0f;
    for (uint i = lane; i < a.dim; i += 32) s += h[i] * h[i];
    const float k = (tg.x < a.kheads ? a.scale : 1.0f) / max(sqrt(simd_sum(s)), a.eps);
    for (uint i = lane; i < a.dim; i += 32) h[i] *= k;
}

// S <- S * decay;  S <- S + beta * (v - S k) k^T;  out <- S q. Rows of S are independent: one per simdgroup.
kernel void gdn_delta(constant Args& a [[buffer(0)]], device const float* qkv [[buffer(1)]], device const float* ba [[buffer(2)]],
                      device const float* rate [[buffer(3)]], device const float* bias [[buffer(4)]], device float* S [[buffer(5)]],
                      device float* out [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint id = tg * nsg + sg, d = a.dim, h = id / d, r = id % d;
    if (h >= a.heads) return;
    const uint rep = a.heads / a.kheads, kh = h / rep, kd = a.kheads * d;
    device float4* row = (device float4*)(S + id * d);
    for (uint t = 0; t < a.batch; ++t) {
        device const float* in = qkv + t * a.cols;
        device const float4* q = (device const float4*)(in + kh * d);
        device const float4* k = (device const float4*)(in + kd + kh * d);
        device const float* b = ba + t * 2 * a.heads + kh * 2 * rep;
        const float beta = sigmoid_(b[h % rep]);
        const float decay = exp(softplus(b[rep + h % rep] + bias[h]) * rate[h]);
        float s = 0.0f;
        for (uint i = lane; i < d / 4; i += 32) s += dot(row[i], k[i]);
        const float delta = beta * (in[2 * kd + id] - decay * simd_sum(s));
        float o = 0.0f;
        for (uint i = lane; i < d / 4; i += 32) {
            const float4 v = row[i] * decay + delta * k[i];
            row[i] = v;
            o += dot(v, q[i]);
        }
        o = simd_sum(o);
        if (lane == 0) out[t * a.heads * d + id] = o;
    }
}

// Normalises every value head and multiplies it with SiLU(gate), in place.
kernel void gdn_gate(constant Args& a [[buffer(0)]], device float* x [[buffer(1)]], device const float* w [[buffer(2)]],
                     device const float* z [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint at = (tg.y * a.heads + tg.x) * a.dim;
    float s = 0.0f;
    for (uint i = lane; i < a.dim; i += 32) s += x[at + i] * x[at + i];
    const float k = 1.0f / sqrt(simd_sum(s) / float(a.dim) + a.eps);
    for (uint i = lane; i < a.dim; i += 32) x[at + i] = x[at + i] * k * w[i] * silu(z[at + i]);
}

// ---------------------------------------------------------------- Gated attention

// Normalises and rotates one head. in_stride is the distance between heads in the input.
// Queries stay floats; keys go to the cache at position pos + t.
kernel void attn_qk(constant Args& a [[buffer(0)]], device const float* x [[buffer(1)]], device const float* w [[buffer(2)]],
                    device const float2* rot [[buffer(3)]], device float* q [[buffer(4)]], device half* cache [[buffer(5)]],
                    threadgroup float* v [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    device const float* in = x + (tg.y * a.heads + tg.x) * a.in_stride;
    float s = 0.0f;
    for (uint i = lane; i < a.dim; i += 32) s += in[i] * in[i];
    const float k = 1.0f / sqrt(simd_sum(s) / float(a.dim) + a.eps);
    for (uint i = lane; i < a.dim; i += 32) v[i] = in[i] * k * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = a.width / 2;  // rotated pairs
    device const float2* cs = rot + tg.y * half_;
    for (uint i = lane; i < a.dim; i += 32) {
        float o = v[i];
        if (i < a.width) {
            const bool paired = a.gated != 0;  // neighbours instead of halves
            const uint p = paired ? i / 2 : i % half_;
            const bool second = paired ? (i & 1) : i >= half_;
            const uint other = paired ? (i ^ 1) : (second ? i - half_ : i + half_);
            o = second ? v[other] * cs[p].y + v[i] * cs[p].x : v[i] * cs[p].x - v[other] * cs[p].y;
        }
        if (a.flag) cache[((a.pos + tg.y) * a.heads + tg.x) * a.dim + i] = half(o);
        else q[(tg.y * a.heads + tg.x) * a.dim + i] = o;
    }
}

kernel void attn_v(constant Args& a [[buffer(0)]], device const float* x [[buffer(1)]], device half* cache [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    cache[a.pos * a.cols + i] = half(x[i]);
}

// score[t][head][p] = scale * q . k[p]. One simdgroup per position.
kernel void attn_score(constant Args& a [[buffer(0)]], device const float* q [[buffer(1)]], device const half* k [[buffer(2)]],
                       device float* score [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint p = tg.x * nsg + sg, h = tg.y, t = tg.z;
    if (p > a.pos + t) return;
    device const float4* qh = (device const float4*)(q + (t * a.heads + h) * a.dim);
    device const half4* kh = (device const half4*)(k + (p * a.kheads + h / (a.heads / a.kheads)) * a.dim);
    float s = 0.0f;
    for (uint i = lane; i < a.dim / 4; i += 32) s += dot(qh[i], float4(kh[i]));
    s = simd_sum(s) * a.scale;
    if (lane == 0) score[(t * a.heads + h) * a.out_stride + p] = s;
}

kernel void attn_softmax(constant Args& a [[buffer(0)]], device float* score [[buffer(1)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device float* s = score + (tg.y * a.heads + tg.x) * a.out_stride;
    const uint n = a.pos + tg.y + 1;
    float top = -INFINITY, sum = 0.0f;
    for (uint i = lane; i < n; i += 32) top = max(top, s[i]);
    top = simd_max(top);
    for (uint i = lane; i < n; i += 32) { s[i] = exp(s[i] - top); sum += s[i]; }
    const float k = 1.0f / simd_sum(sum);
    for (uint i = lane; i < n; i += 32) s[i] *= k;
}

// out = sigmoid(gate) * sum_p score[p] v[p]. One thread per four outputs.
kernel void attn_mix(constant Args& a [[buffer(0)]], device const float* score [[buffer(1)]], device const half* v [[buffer(2)]],
                     device const float* qg [[buffer(3)]], device float* out [[buffer(4)]], uint3 id [[thread_position_in_grid]]) {
    const uint i = id.x, h = id.y, t = id.z, n = a.pos + t + 1, kh = h / (a.heads / a.kheads);
    device const float* s = score + (t * a.heads + h) * a.out_stride;
    float4 o = 0.0f;
    for (uint p = 0; p < n; ++p) o += s[p] * float4(((device const half4*)(v + (p * a.kheads + kh) * a.dim))[i]);
    device const float4* g = (device const float4*)(qg + ((t * a.heads + h) * 2 + 1) * a.dim);
    ((device float4*)(out + (t * a.heads + h) * a.dim))[i] = o / (1.0f + exp(-g[i]));
}

// x = sigmoid(gate) * x, with the gates next to the queries they came with
kernel void attn_gate(constant Args& a [[buffer(0)]], device float4* x [[buffer(1)]], device const float4* qg [[buffer(2)]],
                      uint3 id [[thread_position_in_grid]]) {
    const uint n = a.dim / 4, at = id.z * a.heads + id.y;
    x[at * n + id.x] /= 1.0f + exp(-qg[(at * 2 + 1) * n + id.x]);
}

kernel void accumulate(device const float4* x [[buffer(0)]], device float4* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] += x[i]; }

// ---------------------------------------------------------------- Experts

// hidden[pair] = SiLU(gate x) * (up x)
kernel void expert_in(constant Args& a [[buffer(0)]], device const Pair* pairs [[buffer(1)]], device const float* x [[buffer(2)]],
                      device float* y [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * nsg + sg) * ROWS;
    if (r0 >= a.rows) return;
    device const Pair& p = pairs[tg.y];
    device const float* in = x + p.token * a.cols;
    ulong off[ROWS];
    float g[ROWS] = {0}, u[ROWS] = {0};
    row_offsets(r0, a.rows, a.row_bytes, off);
    acc<ROWS>(TY, reinterpret_cast<device const uchar*>(p.gate), off, in, a.cols, lane, g);
    row_offsets(r0, a.rows, a.row_bytes2, off);
    acc<ROWS>(TY2, reinterpret_cast<device const uchar*>(p.up), off, in, a.cols, lane, u);
    for (short i = 0; i < ROWS; ++i) {
        const float gs = simd_sum(g[i]), us = simd_sum(u[i]);
        if (lane == 0 && r0 + i < a.rows) y[tg.y * a.rows + r0 + i] = silu(gs) * us;
    }
}

// y[t] = sum over t's experts of weight * (down hidden[pair]). Pairs are ordered by token.
kernel void expert_out(constant Args& a [[buffer(0)]], device const Pair* pairs [[buffer(1)]], device const float* x [[buffer(2)]],
                       device float* y [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * nsg + sg) * ROWS;
    if (r0 >= a.rows) return;
    ulong off[ROWS];
    float total[ROWS] = {0};
    row_offsets(r0, a.rows, a.row_bytes, off);
    for (uint e = tg.y * a.used; e < (tg.y + 1) * a.used; ++e) {
        float s[ROWS] = {0};
        acc<ROWS>(TY, reinterpret_cast<device const uchar*>(pairs[e].down), off, x + e * a.cols, a.cols, lane, s);
        for (short i = 0; i < ROWS; ++i) total[i] += pairs[e].weight * s[i];
    }
    for (short i = 0; i < ROWS; ++i) {
        const float v = simd_sum(total[i]);
        if (lane == 0 && r0 + i < a.rows) y[tg.y * a.rows + r0 + i] = v;
    }
}

// h += experts + sigmoid(gate . x) * shared;  y = rmsnorm(h) * w, the next layer's input. flag: h has the experts already.
kernel void ffn_add(constant Args& a [[buffer(0)]], device float* h_ [[buffer(1)]], device const float4* experts [[buffer(2)]],
                    device const float4* shared [[buffer(3)]], device const float4* gate [[buffer(4)]], device const float4* x [[buffer(5)]],
                    device const float4* w [[buffer(6)]], device float4* y [[buffer(7)]], threadgroup float* parts [[threadgroup(0)]],
                    uint t [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort nsg [[simdgroups_per_threadgroup]]) {
    const uint n = a.cols / 4, step = nsg * 32, at = t * n;
    device float4* h = (device float4*)h_ + at;
    float k = a.gated ? 1.0f : 0.0f;
    if (a.gated == 2) {
        float s = 0.0f;
        for (uint i = id; i < n; i += step) s += dot(gate[i], x[at + i]);
        k = sigmoid_(group_sum(s, parts, lane, sg, nsg));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = 0.0f;
    for (uint i = id; i < n; i += step) {
        float4 v = h[i];
        if (!a.flag) v += experts[at + i];
        if (a.gated) v += k * shared[at + i];
        h[i] = v;
        s += dot(v, v);
    }
    const float r = 1.0f / sqrt(group_sum(s, parts, lane, sg, nsg) / float(a.cols) + a.eps);
    for (uint i = id; i < n; i += step) y[at + i] = h[i] * r * w[i];
}

// ---------------------------------------------------------------- Signalling with the CPU

kernel void copy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i] = x[i]; }
)METAL";

// Needs Metal 3.2. System-wide coherence has no public documentation; MLX relies on the same mechanism. Every wait
// is bounded, and a wait that gives up is reported, so a system without it fails visibly.
const char* const kSignalSource = R"METAL(
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
namespace metal { constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__); }
#endif
#include <metal_atomic>
#include <metal_stdlib>
using namespace metal;
#define FENCE atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system)

// Makes x visible to the CPU.
kernel void share(device const float* x [[buffer(0)]], volatile coherent(system) device float* y [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    y[i] = x[i];
    FENCE;
}
// mail[0]: GPU -> CPU, mail[32]: CPU -> GPU, mail[64]: waits that gave up
kernel void signal(volatile coherent(system) device uint* mail [[buffer(0)]], constant uint& v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    FENCE;
    mail[0] = v;
    FENCE;
}
kernel void wait(volatile coherent(system) device uint* mail [[buffer(0)]], constant uint2& v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    for (uint n = 0; n < v.y; ++n) {
        FENCE;
        if (mail[32] >= v.x) return;
    }
    mail[64] = v.x;
    FENCE;
}
)METAL";

constexpr uint32_t kTile = 32;
constexpr uint32_t kWide = 1024;           ///< Tokens per pass on the matrix units
constexpr uint32_t kWideFrom = 16;         ///< ... from this many on
constexpr uint32_t kAhead = 2;             ///< Layers ahead whose experts are guessed
constexpr uint32_t kRowsPerGroup = 4;
constexpr uint32_t kGiveUp = UINT32_MAX;
constexpr uint32_t kWaitLoops = 1u << 24;  ///< The GPU gives up waiting for the CPU after this many polls
constexpr double   kCpuWaitMs = 5000.0;
constexpr uint32_t kMemoryRetries = 4;     ///< After the GPU ran out of memory, each with half the experts
constexpr uint32_t kMemoryPauseMs = 100;   ///< Before the first of them; doubles

inline void spinPause() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

struct Ref {
    id<MTLBuffer> buf = nil;
    NSUInteger    off = 0;
};
struct Weight {
    Ref      at;
    uint32_t rows = 0, cols = 0;
    uint64_t row_bytes = 0;
    GGMLType type = GGMLType::F32;
};

} // namespace

struct GatedDeltaMetal::Impl {
    struct Layer {
        Ref attn_norm, ffn_norm, q_norm, k_norm, conv, rate, bias, head_norm, shexp_gate_inp;
        Weight q, k, v, out;              ///< Attention
        Weight qkv, gate, ba;             ///< Gated DeltaNet (with `out`)
        Weight router, router_q8;
        Weight sh_gate, sh_up, sh_down;
        Ref conv_state, memory, keys, values;
        GGMLType e_gate = GGMLType::F32, e_up = GGMLType::F32, e_down = GGMLType::F32;
        uint64_t e_gate_row = 0, e_up_row = 0, e_down_row = 0;
    };
    struct ArenaChunk {
        uint32_t number;
        const uint8_t* base;
        size_t bytes;
        uint64_t address;
        id<MTLBuffer> buf;
    };
    /// An encoder plus what is needed to fill it.
    struct Pass {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        uint64_t dispatches = 0;
    };

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil, signal_lib = nil;
    id<NSObject> residency = nil;         ///< MTLResidencySet, macOS 15+
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLBuffer> weights = nil, state = nil, work = nil, shared = nil, mail = nil;
    NSUInteger weights_used = 0;

    HydroXLModel* model = nullptr;
    ExpertCache* cache = nullptr;
    ModelHParams hp;
    std::vector<Layer> layers;
    Ref output_norm;
    Weight head;
    std::vector<ArenaChunk> arena;        ///< Sorted by base
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> held;  ///< Pinned experts by layer

    /// Where the values of a pass lie while it runs. In `work` only the GPU uses them, in `shared` also the CPU.
    struct Room {
        Ref in, rot;                      ///< Embeddings and rotations, from the CPU
        Ref h, x, x2, xn;                 ///< Hidden state; normalised for a layer, for its experts, for the guesses
        Ref a, b, c, d, e;                ///< Recurrence or attention
        Ref router, next;                 ///< Scores of this layer and guesses for the next ones
        Ref hidden, moe, sh, shh;         ///< Experts
        // For many tokens, on the matrix units:
        bool wide = false;
        Ref gathered, out, experts, tokens, pairs, shares;
        Ref shpairs;                      ///< The shared expert, for its ordinary kernels
    };
    Room small, large;
    NSUInteger w_score = 0, w_logits = 0, s_logits = 0, s_scores = 0, s_pairs = 0, s_shpair = 0;
    id<MTLBuffer> wide_work = nil, wide_shared = nil;
    MetalMatrixUnits units;
    std::string units_reason;             ///< Why `large` is not used
    /// The experts of a layer in a wide pass.
    struct Served {
        uint32_t first = 0, rows = 0;     ///< For which tokens
        uint32_t experts = 0, most = 0;   ///< How many, and how many tokens the busiest has
        std::vector<uint32_t> by_use;     ///< Most used first
    };
    NSUInteger scores_stride = 0, pairs_stride = 0;
    uint32_t max_seq = 0, next_pos = 0, serial = 0, predict_width = 0;
    bool signalling = false, can_signal = false;
    bool signal_failed = false;           ///< The last failure was the signalling itself
    bool out_of_memory = false;           ///< The last failure was the GPU running out of memory
    bool copy_failed = false;             ///< A copy of the recurrent state did not complete
    uint32_t wait_loops = kWaitLoops;
    std::string fallback;                 ///< Why signalling was given up, if it was
    std::vector<uint32_t> fed;            ///< Every token since position 0, to rebuild the state from
    Stats st;
    std::vector<float> probs;
    std::vector<uint32_t> order, ids, order2;
    std::vector<ExpertWeights> got;

    ~Impl() {
        if (ahead.valid()) ahead.wait();
        settle();
        if (cache) cache->setChunkHooks(nullptr, nullptr);
    }

    // ------------------------------------------------------------ set-up

    id<MTLComputePipelineState> pipe(const char* name, GGMLType a = GGMLType::F32, GGMLType b = GGMLType::F32) {
        const std::string key = std::string(name) + ":" + std::to_string(static_cast<uint32_t>(a)) + ":" + std::to_string(static_cast<uint32_t>(b));
        const auto it = pipes.find(key);
        if (it != pipes.end()) return it->second;
        MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
        const short ta = static_cast<short>(a), tb = static_cast<short>(b);
        [c setConstantValue:&ta type:MTLDataTypeShort atIndex:0];
        [c setConstantValue:&tb type:MTLDataTypeShort atIndex:1];
        NSError* e = nil;
        NSString* n = [NSString stringWithUTF8String:name];
        id<MTLFunction> f = [lib newFunctionWithName:n constantValues:c error:&e];
        if (!f && signal_lib) f = [signal_lib newFunctionWithName:n];
        id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
        pipes[key] = p;
        return p;
    }

    Ref place(const void* data, size_t bytes) {
        Ref r{weights, weights_used};
        if (data) std::memcpy(static_cast<uint8_t*>(weights.contents) + weights_used, data, bytes);
        weights_used += (bytes + 255) / 256 * 256;
        return r;
    }
    /// The values as 16-bit floats if none of them changes, as is the case for weights trained in BF16.
    static std::vector<__fp16> exactHalf(const std::vector<float>& v) {
        std::vector<__fp16> h(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            h[i] = static_cast<__fp16>(v[i]);
            if (static_cast<float>(h[i]) != v[i]) return {};
        }
        return h;
    }
    Ref place(const std::vector<float>& v) { return place(v.data(), v.size() * sizeof(float)); }

    static size_t sizeOf(const std::vector<float>& f32, const QuantTensorView& v) {
        return (v.isValid() ? v.n_bytes : f32.size() * sizeof(float)) + 256;
    }
    Weight placeWeight(const std::vector<float>& f32, const QuantTensorView& v, uint32_t rows, uint32_t cols) {
        Weight w;
        w.rows = rows;
        w.cols = cols;
        if (v.isValid()) {
            w.type = v.type;
            w.row_bytes = v.row_bytes;
            w.at = place(v.sliceData(0), static_cast<size_t>(v.row_bytes) * rows);
        } else if (!f32.empty()) {
            w.row_bytes = cols * sizeof(float);
            w.at = place(f32);
        }
        return w;
    }

    bool init(HydroXLModel& m, uint32_t ctx, uint64_t budget, std::string& error);

    // ------------------------------------------------------------ encoding

    Pass begin() {
        Pass p;
        p.cb = [queue commandBuffer];
        p.enc = [p.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!residency) for (const auto& c : arena) [p.enc useResource:c.buf usage:MTLResourceUsageRead];
        return p;
    }
    static void barrier(Pass& p) { [p.enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    static void bind(Pass& p, std::initializer_list<Ref> refs, NSUInteger first = 1) {
        for (const Ref& r : refs) {
            if (r.buf) [p.enc setBuffer:r.buf offset:r.off atIndex:first];
            ++first;
        }
    }
    void start(Pass& p, const char* name, const Args& a, GGMLType ty = GGMLType::F32, GGMLType ty2 = GGMLType::F32) {
        [p.enc setComputePipelineState:pipe(name, ty, ty2)];
        [p.enc setBytes:&a length:sizeof(a) atIndex:0];
        ++p.dispatches;
    }
    static void groups(Pass& p, NSUInteger x, NSUInteger y, NSUInteger z, NSUInteger simdgroups = 1) {
        [p.enc dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(32 * simdgroups, 1, 1)];
    }
    static void threads(Pass& p, NSUInteger x, NSUInteger y, NSUInteger z, NSUInteger group) {
        [p.enc dispatchThreads:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(std::min(group, x), 1, 1)];
    }
    static NSUInteger rowGroups(uint32_t rows) { return (rows + kRowsPerGroup * 4 - 1) / (kRowsPerGroup * 4); }

    Ref W(NSUInteger off) const { return {work, off}; }
    static Ref after(const Ref& r, size_t bytes) { return {r.buf, r.off + bytes}; }
    static MetalMatrixUnits::At at(const Ref& r) { return {r.buf, r.off}; }
    static MetalMatrixUnits::Weights unit(const Weight& w) {
        return {w.at.buf, w.at.off, w.row_bytes, 0, w.rows, w.cols, static_cast<uint32_t>(w.type)};
    }
    /// y = W x for every token, on the matrix units if they can.
    void product(Pass& p, const Weight& w, Ref x, Ref y, uint32_t batch, const Room& r) {
        if (!r.wide || batch < MetalMatrixUnits::kMinBatch || !units.supports(unit(w))) return mul(p, w, x, y, batch);
        units.multiply(p.enc, unit(w), at(x), at(y), batch);
        ++p.dispatches;
    }
    Ref S(NSUInteger off) const { return {shared, off}; }

    void mul(Pass& p, const Weight& w, Ref x, Ref y, uint32_t batch, bool add = false) {
        Args a;
        a.rows = w.rows;
        a.cols = w.cols;
        a.batch = batch;
        a.add = add;
        a.row_bytes = w.row_bytes;
        start(p, "matvec", a, w.type);
        bind(p, {w.at, x, y});
        groups(p, rowGroups(w.rows), batch, 1, 4);
    }
    /// Threadgroup size for kernels that reduce over an embedding.
    NSUInteger wideGroup() const { return std::min<NSUInteger>(8, std::max<NSUInteger>(1, hp.n_embd / 128)); }
    void norm(Pass& p, Ref x, Ref w, Ref y, uint32_t batch, uint32_t guesses = 0, Ref w1 = {}, Ref w2 = {}, Ref next = {}) {
        Args a;
        a.cols = hp.n_embd;
        a.eps = hp.rms_norm_eps;
        a.batch = batch;
        a.used = guesses;
        start(p, "rmsnorm", a);
        bind(p, {x, w, y, guesses > 0 ? w1 : w, guesses > 1 ? w2 : w, guesses > 0 ? next : y});
        [p.enc setThreadgroupMemoryLength:32 atIndex:0];
        groups(p, batch, 1, 1, wideGroup());
    }

    /// How many of the following layers' experts are guessed during layer l.
    uint32_t guessed(uint32_t l) const { return layers[l].router_q8.rows ? std::min(kAhead, hp.n_layers - 1 - l) : 0; }
    void guess(uint32_t l, const float* scores, uint32_t T, uint32_t width);
    void encodeDelta(Pass& p, const Layer& L, uint32_t T, const Room& r);
    void encodeAttention(Pass& p, const Layer& L, uint32_t T, uint32_t pos, const Room& r);
    void encodeFront(Pass& p, uint32_t l, uint32_t T, uint32_t pos, const Room& r);
    void encodeBack(Pass& p, uint32_t l, uint32_t T);
    void encodeBackWide(Pass& p, uint32_t l, uint32_t T, const Served& s);
    void encodeHead(Pass& p, uint32_t T, const Room& r, uint32_t rows = 1);
    bool makeLarge(uint64_t& budget);
    void shareLogits(Pass& p, const char* kernel, uint32_t rows = 1) {
        [p.enc setComputePipelineState:pipe(kernel)];
        bind(p, {W(w_logits), S(s_logits)}, 0);
        threads(p, NSUInteger(rows) * hp.vocab_size, 1, 1, 256);
        ++p.dispatches;
    }

    // ------------------------------------------------------------ CPU side

    uint64_t address(const uint8_t* p) const {
        auto it = std::upper_bound(arena.begin(), arena.end(), p, [](const uint8_t* x, const ArenaChunk& c) { return x < c.base; });
        --it;
        return it->address + static_cast<uint64_t>(p - it->base);
    }
    /// The experts of one token and their shares, from its router scores. False if the scores are not numbers.
    bool choose(const float* scores, float* probs, uint32_t* order, float* shares) const;
    bool serve(uint32_t l, uint32_t T, std::string& error);
    bool serveWide(uint32_t l, uint32_t T, uint32_t first, Served& s, std::string& error);
    void guessWide(uint32_t l, const float* scores, uint32_t T);
    void releaseHeld() {
        for (auto& h : held) if (!h.second.empty()) cache->release(h.first, h.second.data(), static_cast<uint32_t>(h.second.size()));
        held.clear();
    }
    bool finish(Pass& p, std::string& error) {
        [p.cb waitUntilCompleted];
        ++st.command_buffers;
        st.gpu_ms += (p.cb.GPUEndTime - p.cb.GPUStartTime) * 1000.0;
        st.dispatches += p.dispatches;
        return commandBufferSucceeded(p.cb, error, out_of_memory);
    }
    /// Waits for the last copy of the recurrent state.
    void finishCopy() {
        if (!copying) return;
        [copying waitUntilCompleted];
        std::string why;
        if (!commandBufferSucceeded(copying, why, out_of_memory)) copy_failed = true;
        copying = nil;
    }
    bool runSplit(uint32_t T, uint32_t pos, uint32_t logits, std::string& error);  ///< logits: for how many of the last tokens
    bool runWide(uint32_t T, uint32_t pos, bool logits, std::string& error);       ///< Likewise, on the matrix units
    bool copyState(bool back, std::string& error);
    bool runSignalled(uint32_t pos, bool logits, std::string& error);
    /// A token's command buffer, encoded before the token is known.
    struct Token {
        Pass pass;
        uint32_t pos = 0, first = 0;
        bool logits = false;
        double encode_ms = 0;
    };
    Token encodeToken(uint32_t pos, bool logits);
    bool await(const Pass& p, uint32_t value);
    void settle();
    Token token;
    id<MTLBuffer> saved = nil;            ///< Copy of the recurrent state, made on first use
    std::vector<std::pair<NSUInteger, NSUInteger>> recurrent;  ///< Where it is in `state`: offset, size
    uint32_t saved_pos = UINT32_MAX;
    id<MTLCommandBuffer> copying = nil;
    Pass running;                         ///< Committed and answered, perhaps not yet completed
    std::future<Token> ahead;             ///< Encoding the next token while this one runs
    void restart();
    bool rebuild(const std::vector<uint32_t>& before, std::string& error);
    bool run(const uint32_t* tokens, uint32_t count, uint32_t pos, std::vector<float>& logits, bool want, std::string& error,
             bool every);
    bool runOnce(const uint32_t* tokens, uint32_t count, uint32_t pos, std::vector<float>& logits, bool want, std::string& error,
                 bool every);
    uint32_t tile() const {
        // Experts of one layer are pinned together.
        return std::max(1u, std::min(kTile, cache->capacity() / std::max(1u, 2 * hp.n_experts_used)));
    }
    uint32_t widest() const { return large.wide ? kWide : tile(); }
};

bool GatedDeltaMetal::Impl::init(HydroXLModel& m, uint32_t ctx, uint64_t budget, std::string& error) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
        error = "No Metal device";
        return false;
    }
    model = &m;
    hp = m.hparams();
    max_seq = ctx;
    const uint32_t E = hp.n_embd, T = kTile, D = hp.gdn_head_dim, N = hp.n_experts, K = std::min(hp.n_experts_used, N);
    const uint32_t vd = hp.gdn_v_heads * D, channels = 2 * hp.gdn_k_heads * D + vd;
    const uint32_t qd = hp.n_heads * hp.n_head_dim, kvd = hp.n_kv_heads * hp.n_head_dim;
    if (const std::string gap = gpuGraphGap(hp, false, ctx); hp.graph != GraphKind::GATED_DELTA_HYBRID || !gap.empty()) {
        error = "The GPU graph does not implement " + (gap.empty() ? "'" + hp.arch_name + "'" : gap);
        return false;
    }
    std::vector<const QuantTensorView*> views{&m.lmHeadView()};
    size_t bytes = sizeOf(m.lmHead(), m.lmHeadView()) + m.outputNorm().size() * 4 + 256;
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = m.layer(l);
        for (const auto* v : {&w.attn_norm, &w.ffn_norm, &w.attn_q_norm, &w.attn_k_norm, &w.gdn_conv, &w.gdn_a, &w.gdn_dt, &w.gdn_norm,
                              &w.ffn_gate_inp, &w.shexp_gate_inp}) bytes += v->size() * 4 + 256;
        bytes += static_cast<size_t>(N) * E / 32 * 34 + 256;
        const auto sized = [&](const std::vector<float>& f, const QuantTensorView& v) {
            bytes += sizeOf(f, v);
            views.push_back(&v);
        };
        if (hp.isRecurrentLayer(l)) {
            sized(w.gdn_qkv, w.gdn_qkv_view); sized(w.gdn_gate, w.gdn_gate_view); sized(w.gdn_ba, w.gdn_ba_view); sized(w.gdn_out, w.gdn_out_view);
        } else {
            sized(w.attn_q, w.attn_q_view); sized(w.attn_k, w.attn_k_view); sized(w.attn_v, w.attn_v_view); sized(w.attn_out, w.attn_out_view);
        }
        if (hp.n_ff_shexp) { sized(w.shexp_gate, w.shexp_gate_view); sized(w.shexp_up, w.shexp_up_view); sized(w.shexp_down, w.shexp_down_view); }
        views.push_back(&w.ffn_gate_exps_view); views.push_back(&w.ffn_up_exps_view); views.push_back(&w.ffn_down_exps_view);
    }
    for (const auto* v : views) {
        if (v->isValid() && !gatedDeltaGpuType(v->type)) {
            error = std::string("The GPU graph has no kernel for ") + toString(v->type) + " weights yet";
            return false;
        }
    }

    queue = [dev newCommandQueue];
    NSError* e = nil;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    if (@available(macOS 13.0, *)) opt.languageVersion = MTLLanguageVersion3_0;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSource] options:opt error:&e];
    if (!lib) {
        error = std::string("Compiling the GPU kernels failed: ") + e.localizedDescription.UTF8String;
        return false;
    }
    if (@available(macOS 15.0, *)) {
        MTLCompileOptions* o2 = [MTLCompileOptions new];
        o2.languageVersion = MTLLanguageVersion3_2;
        signal_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSignalSource] options:o2 error:&e];
        if ([dev supportsFamily:MTLGPUFamilyApple7] && signal_lib && pipe("share") && pipe("signal") && pipe("wait")) can_signal = true;
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rd error:&e];
        if (rs) {
            [queue addResidencySet:rs];
            residency = (id<NSObject>)rs;
        }
    }
    signalling = can_signal && residency;

    weights = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    NSUInteger state_bytes = 0;
    const auto take = [](NSUInteger& at, size_t n) { const NSUInteger r = at; at += (n + 255) / 256 * 256; return r; };
    layers.resize(hp.n_layers);
    std::vector<NSUInteger> s1(hp.n_layers), s2(hp.n_layers);
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const bool rec = hp.isRecurrentLayer(l);
        s1[l] = take(state_bytes, rec ? size_t(hp.gdn_conv - 1) * channels * 4 : size_t(max_seq) * kvd * 2);
        s2[l] = take(state_bytes, rec ? size_t(vd) * D * 4 : size_t(max_seq) * kvd * 2);
    }
    state = [dev newBufferWithLength:std::max<NSUInteger>(state_bytes, 256) options:MTLResourceStorageModeShared];
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (!hp.isRecurrentLayer(l)) continue;
        recurrent.push_back({s1[l], NSUInteger(hp.gdn_conv - 1) * channels * 4});
        recurrent.push_back({s2[l], NSUInteger(vd) * D * 4});
    }

    NSUInteger n = 0;
    const size_t F = sizeof(float);
    const size_t wide = std::max(channels, 2 * qd);
    Room& r = small;
    r.h.off = take(n, T * E * F);
    r.x.off = take(n, T * E * F); r.x2.off = take(n, T * E * F); r.xn.off = take(n, kAhead * T * E * F);
    r.a.off = take(n, T * wide * F); r.b.off = take(n, T * std::max(vd, std::max(qd, kvd)) * F);
    r.c.off = take(n, T * std::max(2 * hp.gdn_v_heads, kvd) * F);
    r.d.off = take(n, T * wide * F); r.e.off = take(n, T * std::max(vd, qd) * F);
    r.router.off = take(n, T * N * F); r.next.off = take(n, kAhead * T * N * F);
    r.hidden.off = take(n, size_t(T) * K * hp.n_ff_exp * F); r.moe.off = take(n, T * E * F);
    r.shh.off = take(n, T * std::max(1u, hp.n_ff_shexp) * F); r.sh.off = take(n, T * E * F);
    w_score = take(n, size_t(T) * hp.n_heads * max_seq * F);
    w_logits = take(n, size_t(kMaxEvery) * hp.vocab_size * F);
    work = [dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    for (Ref* x : {&r.h, &r.x, &r.x2, &r.xn, &r.a, &r.b, &r.c, &r.d, &r.e, &r.router, &r.next, &r.hidden, &r.moe, &r.shh, &r.sh}) x->buf = work;
    n = 0;
    r.in.off = take(n, T * E * F); r.rot.off = take(n, size_t(T) * hp.n_rope_dim * F); s_logits = take(n, size_t(kMaxEvery) * hp.vocab_size * F);
    scores_stride = size_t(T) * N * (1 + kAhead) * F;
    pairs_stride = (size_t(T) * K * sizeof(Pair) + 255) / 256 * 256;
    s_scores = take(n, scores_stride * hp.n_layers); s_pairs = take(n, pairs_stride * hp.n_layers);
    s_shpair = take(n, size_t(T) * hp.n_layers * sizeof(Pair));
    shared = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    r.in.buf = r.rot.buf = shared;
    mail = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
    if (!weights || !state || !work || !shared || !mail) {
        error = "Not enough GPU memory for the model's fixed weights and buffers";
        return false;
    }

    const bool many = makeLarge(budget);
    if (!m.enableExpertPaging(budget, error)) return false;
    cache = m.expertCache();
    large.wide = many && cache->capacity() >= 3 * N;  // one layer's experts in use and the next one's on their way
    if (many && !large.wide) units_reason = "the expert cache is too small";
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = m.layer(l);
        Layer& L = layers[l];
        L.attn_norm = place(w.attn_norm);
        L.ffn_norm = place(w.ffn_norm);
        if (hp.isRecurrentLayer(l)) {
            L.qkv = placeWeight(w.gdn_qkv, w.gdn_qkv_view, channels, E);
            L.gate = placeWeight(w.gdn_gate, w.gdn_gate_view, vd, E);
            L.ba = placeWeight(w.gdn_ba, w.gdn_ba_view, 2 * hp.gdn_v_heads, E);
            L.out = placeWeight(w.gdn_out, w.gdn_out_view, E, vd);
            L.conv = place(w.gdn_conv); L.rate = place(w.gdn_a); L.bias = place(w.gdn_dt); L.head_norm = place(w.gdn_norm);
            L.conv_state = {state, s1[l]};
            L.memory = {state, s2[l]};
        } else {
            L.q = placeWeight(w.attn_q, w.attn_q_view, 2 * qd, E);
            L.k = placeWeight(w.attn_k, w.attn_k_view, kvd, E);
            L.v = placeWeight(w.attn_v, w.attn_v_view, kvd, E);
            L.out = placeWeight(w.attn_out, w.attn_out_view, E, qd);
            L.q_norm = place(w.attn_q_norm);
            L.k_norm = place(w.attn_k_norm);
            L.keys = {state, s1[l]};
            L.values = {state, s2[l]};
        }
        if (const auto half = exactHalf(w.ffn_gate_inp); !half.empty()) {
            L.router = {place(half.data(), half.size() * 2), N, E, uint64_t(E) * 2, GGMLType::F16};
        } else {
            L.router = placeWeight(w.ffn_gate_inp, {}, N, E);
        }
        if (!w.router_q8.empty()) {
            L.router_q8 = {place(w.router_q8.data(), w.router_q8.size()), N, E, uint64_t(E) / 32 * 34, GGMLType::Q8_0};
        }
        if (hp.n_ff_shexp) {
            L.sh_gate = placeWeight(w.shexp_gate, w.shexp_gate_view, hp.n_ff_shexp, E);
            L.sh_up = placeWeight(w.shexp_up, w.shexp_up_view, hp.n_ff_shexp, E);
            L.sh_down = placeWeight(w.shexp_down, w.shexp_down_view, E, hp.n_ff_shexp);
            if (hp.shexp_gated) L.shexp_gate_inp = place(w.shexp_gate_inp);
            // The shared expert goes through the expert kernels as one more expert per token.
            auto* sp = reinterpret_cast<Pair*>(static_cast<uint8_t*>(shared.contents) + s_shpair) + size_t(l) * T;
            for (uint32_t t = 0; t < T; ++t) {
                sp[t] = {weights.gpuAddress + L.sh_gate.at.off, weights.gpuAddress + L.sh_up.at.off, weights.gpuAddress + L.sh_down.at.off, 1.0f, t};
            }
        }
        L.e_gate = w.ffn_gate_exps_view.type; L.e_up = w.ffn_up_exps_view.type; L.e_down = w.ffn_down_exps_view.type;
        L.e_gate_row = w.ffn_gate_exps_view.row_bytes; L.e_up_row = w.ffn_up_exps_view.row_bytes; L.e_down_row = w.ffn_down_exps_view.row_bytes;
    }
    output_norm = place(m.outputNorm());
    head = placeWeight(m.lmHead(), m.lmHeadView(), hp.vocab_size, E);
    if (weights_used > weights.length) {
        error = "Internal error: GPU weight buffer too small";
        return false;
    }

    if (@available(macOS 15.0, *)) {
        if (residency) {
            id<MTLResidencySet> rs = (id<MTLResidencySet>)residency;
            for (id<MTLBuffer> b : {weights, state, work, shared, mail, wide_work, wide_shared}) if (b) [rs addAllocation:b];
            [rs commit];
        }
    }
    const bool hooked = cache->setChunkHooks(
        [this](const ExpertCache::Chunk& c) {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:c.data length:c.bytes options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) return false;
            if (@available(macOS 15.0, *)) {
                if (residency) {
                    [(id<MTLResidencySet>)residency addAllocation:b];
                    [(id<MTLResidencySet>)residency commit];
                }
            }
            const ArenaChunk a{c.id, c.data, c.bytes, b.gpuAddress, b};
            arena.insert(std::upper_bound(arena.begin(), arena.end(), a, [](const ArenaChunk& x, const ArenaChunk& y) { return x.base < y.base; }), a);
            return true;
        },
        [this](const ExpertCache::Chunk& c) {
            const auto it = std::find_if(arena.begin(), arena.end(), [&](const ArenaChunk& a) { return a.number == c.id; });
            if (it == arena.end()) return;
            settle();
            if (@available(macOS 15.0, *)) {
                if (residency) {
                    [(id<MTLResidencySet>)residency removeAllocation:it->buf];
                    [(id<MTLResidencySet>)residency commit];
                }
            }
            arena.erase(it);
        });
    if (!hooked) {
        error = "The GPU cannot address the expert cache";
        return false;
    }

    // Build every pipeline now: a missing kernel must fail here, not in the middle of a token.
    for (const char* k : {"rmsnorm", "gdn_conv", "gdn_qk", "gdn_delta", "gdn_gate", "attn_qk", "attn_v", "attn_score", "attn_softmax",
                          "attn_mix", "attn_gate", "accumulate", "ffn_add", "copy"}) {
        if (!pipe(k) || pipe(k).threadExecutionWidth != 32) {
            error = std::string("GPU kernel '") + k + "' is not usable on " + dev.name.UTF8String;
            return false;
        }
    }
    for (const Layer& L : layers) {
        for (const Weight* w : std::initializer_list<const Weight*>{&L.q, &L.k, &L.v, &L.out, &L.qkv, &L.gate, &L.ba, &L.router, &L.router_q8, &head}) {
            if (w->rows && !pipe("matvec", w->type)) { error = std::string("No GPU matrix kernel for ") + toString(w->type); return false; }
        }
        bool ok = pipe("expert_in", L.e_gate, L.e_up) && pipe("expert_out", L.e_down);
        if (hp.n_ff_shexp) ok = ok && pipe("expert_in", L.sh_gate.type, L.sh_up.type) && pipe("expert_out", L.sh_down.type);
        if (!ok) { error = "No GPU expert kernel for this model's weight types"; return false; }
    }
    predict_width = std::min(N, K + std::max(1u, K / 5));
    probs.resize(N);
    order.resize(N);
    order2.resize(N);
    return true;
}

/// Room for many tokens, if this model's weights suit the matrix units. Takes it from the experts' budget.
bool GatedDeltaMetal::Impl::makeLarge(uint64_t& budget) {
    units.init(dev);
    const auto no = [&](std::string why) { units_reason = std::move(why); return false; };
    if (!units.available()) return no(units.reason());
    const uint32_t E = hp.n_embd, N = hp.n_experts, K = std::min(hp.n_experts_used, N), ff = hp.n_ff_exp, hd = hp.n_head_dim;
    bool ok = units.supports(MetalMatrixUnits::Attention{0, kWide, 0, hp.n_heads, hp.n_kv_heads, hd, 0, hd, hp.n_kv_heads * hd, 1.0f});
    for (uint32_t l = 0; l < hp.n_layers && ok; ++l) {
        const auto& w = model->layer(l);
        const auto expert = [](const QuantTensorView& v, uint32_t rows, uint32_t cols) {
            return MetalMatrixUnits::Weights{nil, 0, v.row_bytes, 0, rows, cols, static_cast<uint32_t>(v.type)};
        };
        ok = units.prepareAt(expert(w.ffn_gate_exps_view, ff, E), expert(w.ffn_up_exps_view, ff, E), expert(w.ffn_down_exps_view, E, ff));
    }
    if (!ok) return no("the model's formats or sizes do not suit them");

    const size_t T = kWide, F = sizeof(float), H = 2;
    const size_t vd = hp.gdn_v_heads * hp.gdn_head_dim, channels = 2 * hp.gdn_k_heads * hp.gdn_head_dim + vd;
    const size_t qd = size_t(hp.n_heads) * hd, kvd = size_t(hp.n_kv_heads) * hd, wide = std::max(channels, 2 * qd);
    const auto take = [](NSUInteger& at, size_t n) { const NSUInteger r = at; at += (n + 255) / 256 * 256; return r; };
    Room& r = large;
    NSUInteger n = 0;
    for (Ref* x : {&r.h, &r.x, &r.x2, &r.moe, &r.sh}) x->off = take(n, T * E * F);
    r.xn.off = take(n, kAhead * T * E * F);
    r.shh.off = take(n, T * std::max(1u, hp.n_ff_shexp) * 2 * H);
    // Recurrence and attention are done with their room before the experts need theirs.
    const NSUInteger again = n;
    r.a.off = take(n, T * wide * F); r.b.off = take(n, T * std::max(vd, std::max(qd, kvd)) * F);
    r.c.off = take(n, T * std::max<size_t>(2 * hp.gdn_v_heads, kvd) * F);
    r.d.off = take(n, T * wide * F); r.e.off = take(n, T * std::max(vd, qd) * F);
    NSUInteger m = again;
    r.gathered.off = take(m, T * K * E * H); r.hidden.off = take(m, T * K * ff * H); r.out.off = take(m, T * K * E * H);
    n = std::max(n, m);
    const NSUInteger private_bytes = n;
    n = 0;
    r.in.off = take(n, T * E * F); r.rot.off = take(n, T * hp.n_rope_dim * F);
    r.router.off = take(n, T * N * F); r.next.off = take(n, kAhead * T * N * F);
    r.experts.off = take(n, N * sizeof(MetalMatrixUnits::Expert)); r.tokens.off = take(n, T * K * 4);
    r.pairs.off = take(n, T * K * 4); r.shares.off = take(n, T * K * F);
    r.shpairs.off = take(n, T * sizeof(Pair));
    if (budget / 8 < private_bytes + n) return no("the memory is needed for experts");
    wide_work = [dev newBufferWithLength:private_bytes options:MTLResourceStorageModePrivate];
    wide_shared = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!wide_work || !wide_shared) {
        wide_work = wide_shared = nil;
        return no("no memory for long passes");
    }
    for (Ref* x : {&r.h, &r.x, &r.x2, &r.xn, &r.a, &r.b, &r.c, &r.d, &r.e, &r.moe, &r.sh, &r.shh, &r.gathered, &r.hidden, &r.out}) x->buf = wide_work;
    for (Ref* x : {&r.in, &r.rot, &r.router, &r.next, &r.experts, &r.tokens, &r.pairs, &r.shares, &r.shpairs}) x->buf = wide_shared;
    budget -= private_bytes + n;
    return true;
}

// ---------------------------------------------------------------- graph

void GatedDeltaMetal::Impl::encodeDelta(Pass& p, const Layer& L, uint32_t T, const Room& r) {
    const uint32_t D = hp.gdn_head_dim, hk = hp.gdn_k_heads, hv = hp.gdn_v_heads, channels = (2 * hk + hv) * D;
    product(p, L.qkv, r.x, r.a, T, r);
    product(p, L.gate, r.x, r.b, T, r);
    product(p, L.ba, r.x, r.c, T, r);
    barrier(p);
    Args a;
    a.cols = channels;
    a.batch = T;
    a.width = hp.gdn_conv;
    a.dim = D;
    a.heads = hv;
    a.kheads = hk;
    a.eps = hp.rms_norm_eps;
    a.scale = 1.0f / std::sqrt(static_cast<float>(D));
    start(p, "gdn_conv", a);
    bind(p, {r.a, L.conv_state, L.conv, r.d});
    threads(p, channels, 1, 1, 256);
    barrier(p);
    start(p, "gdn_qk", a);
    bind(p, {r.d});
    groups(p, 2 * hk, T, 1);
    barrier(p);
    start(p, "gdn_delta", a);
    bind(p, {r.d, r.c, L.rate, L.bias, L.memory, r.e});
    groups(p, (hv * D + 3) / 4, 1, 1, 4);
    barrier(p);
    start(p, "gdn_gate", a);
    bind(p, {r.e, L.head_norm, r.b});
    groups(p, hv, T, 1);
}

void GatedDeltaMetal::Impl::encodeAttention(Pass& p, const Layer& L, uint32_t T, uint32_t pos, const Room& r) {
    const uint32_t hd = hp.n_head_dim, nh = hp.n_heads, nkv = hp.n_kv_heads;
    product(p, L.q, r.x, r.a, T, r);
    product(p, L.k, r.x, r.b, T, r);
    product(p, L.v, r.x, r.c, T, r);
    barrier(p);
    Args a;
    a.dim = hd;
    a.width = hp.n_rope_dim;
    a.pos = pos;
    a.eps = hp.rms_norm_eps;
    a.gated = hp.rope_type != RoPEType::NEOX;
    const NSUInteger tg = (hd * sizeof(float) + 15) / 16 * 16;
    a.heads = nh;
    a.in_stride = 2 * hd;
    start(p, "attn_qk", a);
    bind(p, {r.a, L.q_norm, r.rot, r.d, L.keys});
    [p.enc setThreadgroupMemoryLength:tg atIndex:0];
    groups(p, nh, T, 1);
    a.heads = nkv;
    a.in_stride = hd;
    a.flag = 1;
    start(p, "attn_qk", a);
    bind(p, {r.b, L.k_norm, r.rot, r.d, L.keys});
    [p.enc setThreadgroupMemoryLength:tg atIndex:0];
    groups(p, nkv, T, 1);
    Args v;
    v.pos = pos;
    v.cols = nkv * hd;
    start(p, "attn_v", v);
    bind(p, {r.c, L.values});
    threads(p, NSUInteger(T) * nkv * hd, 1, 1, 256);
    barrier(p);
    if (r.wide) {
        units.attend(p.enc, {pos, T, 0, nh, nkv, hd, 0, hd, nkv * hd, 1.0f / std::sqrt(static_cast<float>(hd))}, at(r.d), at(L.keys), at(L.values), at(r.e));
        ++p.dispatches;
        barrier(p);
        Args o;
        o.dim = hd;
        o.heads = nh;
        start(p, "attn_gate", o);
        bind(p, {r.e, r.a});
        threads(p, hd / 4, nh, T, 64);
        return;
    }
    Args s;
    s.dim = hd;
    s.heads = nh;
    s.kheads = nkv;
    s.pos = pos;
    s.out_stride = max_seq;
    s.scale = 1.0f / std::sqrt(static_cast<float>(hd));
    start(p, "attn_score", s);
    bind(p, {r.d, L.keys, W(w_score)});
    groups(p, (pos + T + 3) / 4, nh, T, 4);
    barrier(p);
    start(p, "attn_softmax", s);
    bind(p, {W(w_score)});
    groups(p, nh, T, 1);
    barrier(p);
    start(p, "attn_mix", s);
    bind(p, {W(w_score), L.values, r.a, r.e});
    threads(p, hd / 4, nh, T, 64);
}

/// Up to the router's scores, and a guess at the next layer's.
void GatedDeltaMetal::Impl::encodeFront(Pass& p, uint32_t l, uint32_t T, uint32_t pos, const Room& r) {
    const Layer& L = layers[l];
    if (l == 0) {  // later layers get their input from ffn_add
        // The CPU may write the next input while this command buffer is still retiring, so the GPU only reads it.
        norm(p, r.in, L.attn_norm, r.x, T);
        [p.enc setComputePipelineState:pipe("copy")];
        bind(p, {r.in, r.h}, 0);
        threads(p, NSUInteger(T) * hp.n_embd, 1, 1, 256);
        ++p.dispatches;
        barrier(p);
    }
    if (hp.isRecurrentLayer(l)) encodeDelta(p, L, T, r);
    else encodeAttention(p, L, T, pos, r);
    barrier(p);
    if (r.wide) {
        product(p, L.out, r.e, r.moe, T, r);
        barrier(p);
        [p.enc setComputePipelineState:pipe("accumulate")];
        bind(p, {r.moe, r.h}, 0);
        threads(p, NSUInteger(T) * hp.n_embd / 4, 1, 1, 256);
        ++p.dispatches;
    } else {
        mul(p, L.out, r.e, r.h, T, true);
    }
    barrier(p);
    const uint32_t guesses = guessed(l);
    const NSUInteger x_step = NSUInteger(T) * hp.n_embd * sizeof(float), r_step = NSUInteger(T) * hp.n_experts * sizeof(float);
    norm(p, r.h, L.ffn_norm, r.x2, T, guesses, guesses > 0 ? layers[l + 1].ffn_norm : Ref{}, guesses > 1 ? layers[l + 2].ffn_norm : Ref{}, r.xn);
    barrier(p);
    product(p, L.router, r.x2, r.router, T, r);
    for (uint32_t d = 0; d < guesses; ++d) product(p, layers[l + 1 + d].router_q8, after(r.xn, d * x_step), after(r.next, d * r_step), T, r);
    if (hp.n_ff_shexp && !r.wide) {
        Args a;
        a.rows = hp.n_ff_shexp;
        a.cols = hp.n_embd;
        a.row_bytes = L.sh_gate.row_bytes;
        a.row_bytes2 = L.sh_up.row_bytes;
        start(p, "expert_in", a, L.sh_gate.type, L.sh_up.type);
        bind(p, {S(s_shpair + size_t(l) * kTile * sizeof(Pair)), r.x2, r.shh});
        groups(p, rowGroups(a.rows), T, 1, 4);
    }
    barrier(p);
}

void GatedDeltaMetal::Impl::encodeBack(Pass& p, uint32_t l, uint32_t T) {
    const Layer& L = layers[l];
    const Room& r = small;
    const uint32_t K = std::min(hp.n_experts_used, hp.n_experts);
    const Ref pairs = S(s_pairs + l * pairs_stride);
    Args a;
    a.rows = hp.n_ff_exp;
    a.cols = hp.n_embd;
    a.row_bytes = L.e_gate_row;
    a.row_bytes2 = L.e_up_row;
    start(p, "expert_in", a, L.e_gate, L.e_up);
    bind(p, {pairs, r.x2, r.hidden});
    groups(p, rowGroups(a.rows), NSUInteger(T) * K, 1, 4);
    if (hp.n_ff_shexp) {
        Args b;
        b.rows = hp.n_embd;
        b.cols = hp.n_ff_shexp;
        b.used = 1;
        b.row_bytes = L.sh_down.row_bytes;
        start(p, "expert_out", b, L.sh_down.type);
        bind(p, {S(s_shpair + size_t(l) * kTile * sizeof(Pair)), r.shh, r.sh});
        groups(p, rowGroups(b.rows), T, 1, 4);
    }
    barrier(p);
    Args o;
    o.rows = hp.n_embd;
    o.cols = hp.n_ff_exp;
    o.used = K;
    o.row_bytes = L.e_down_row;
    start(p, "expert_out", o, L.e_down);
    bind(p, {pairs, r.hidden, r.moe});
    groups(p, rowGroups(o.rows), T, 1, 4);
    barrier(p);
    Args f;
    f.cols = hp.n_embd;
    f.eps = hp.rms_norm_eps;
    f.gated = hp.n_ff_shexp ? (hp.shexp_gated ? 2 : 1) : 0;
    start(p, "ffn_add", f);
    bind(p, {r.h, r.moe, r.sh, f.gated == 2 ? L.shexp_gate_inp : r.h, r.x2,
             l + 1 < hp.n_layers ? layers[l + 1].attn_norm : output_norm, r.x});
    [p.enc setThreadgroupMemoryLength:32 atIndex:0];
    groups(p, T, 1, 1, wideGroup());
    barrier(p);
}

/// The experts of many tokens, sorted by expert, and the next layer's input.
void GatedDeltaMetal::Impl::encodeBackWide(Pass& p, uint32_t l, uint32_t T, const Served& s) {
    const Layer& L = layers[l];
    const Room& r = large;
    const uint32_t K = std::min(hp.n_experts_used, hp.n_experts), E = hp.n_embd, ff = hp.n_ff_exp;
    const MetalMatrixUnits::Weights gate{nil, 0, L.e_gate_row, 0, ff, E, static_cast<uint32_t>(L.e_gate)},
        up{nil, 0, L.e_up_row, 0, ff, E, static_cast<uint32_t>(L.e_up)}, down{nil, 0, L.e_down_row, 0, E, ff, static_cast<uint32_t>(L.e_down)};
    units.gather(p.enc, at(r.tokens), s.rows * K, at(r.x2), at(r.gathered), E);
    // The shared expert's results stay in half precision between its products, so the units have to do all three.
    const bool shared = hp.n_ff_shexp > 0;
    const bool shared_units = shared && T >= MetalMatrixUnits::kMinBatch && units.supports(unit(L.sh_gate)) &&
                              units.supports(unit(L.sh_up)) && units.supports(unit(L.sh_down));
    const Ref first_half = r.shh, both = after(r.shh, size_t(T) * hp.n_ff_shexp * 2);
    if (shared && !shared_units) {
        auto* sp = reinterpret_cast<Pair*>(static_cast<uint8_t*>(r.shpairs.buf.contents) + r.shpairs.off);
        for (uint32_t t = 0; t < T; ++t) {
            sp[t] = {weights.gpuAddress + L.sh_gate.at.off, weights.gpuAddress + L.sh_up.at.off, weights.gpuAddress + L.sh_down.at.off, 1.0f, t};
        }
        Args a;
        a.rows = hp.n_ff_shexp;
        a.cols = E;
        a.row_bytes = L.sh_gate.row_bytes;
        a.row_bytes2 = L.sh_up.row_bytes;
        start(p, "expert_in", a, L.sh_gate.type, L.sh_up.type);
        bind(p, {r.shpairs, r.x2, r.shh});
        groups(p, rowGroups(a.rows), T, 1, 4);
    }
    if (shared_units) units.multiply(p.enc, unit(L.sh_gate), at(r.x2), at(first_half), T, {.half_out = true});
    barrier(p);
    units.gateUp(p.enc, gate, up, at(r.experts), s.experts, s.most, at(r.gathered), at(r.hidden));
    if (shared_units) units.multiply(p.enc, unit(L.sh_up), at(r.x2), at(both), T, {.gate = at(first_half)});
    barrier(p);
    units.down(p.enc, down, at(r.experts), s.experts, s.most, at(r.hidden), at(r.out));
    if (shared_units) units.multiply(p.enc, unit(L.sh_down), at(both), at(r.sh), T, {.half_x = true});
    if (shared && !shared_units) {
        Args b;
        b.rows = E;
        b.cols = hp.n_ff_shexp;
        b.used = 1;
        b.row_bytes = L.sh_down.row_bytes;
        start(p, "expert_out", b, L.sh_down.type);
        bind(p, {r.shpairs, r.shh, r.sh});
        groups(p, rowGroups(b.rows), T, 1, 4);
    }
    barrier(p);
    units.reduce(p.enc, at(r.out), at(r.shares), at(r.pairs), at(after(r.h, size_t(s.first) * E * sizeof(float))), s.rows, K, E);
    barrier(p);
    p.dispatches += shared_units ? 7 : 4;
    Args f;
    f.cols = E;
    f.eps = hp.rms_norm_eps;
    f.gated = hp.n_ff_shexp ? (hp.shexp_gated ? 2 : 1) : 0;
    f.flag = 1;
    start(p, "ffn_add", f);
    bind(p, {r.h, r.h, r.sh, f.gated == 2 ? L.shexp_gate_inp : r.h, r.x2, l + 1 < hp.n_layers ? layers[l + 1].attn_norm : output_norm, r.x});
    [p.enc setThreadgroupMemoryLength:32 atIndex:0];
    groups(p, T, 1, 1, wideGroup());
    barrier(p);
}

void GatedDeltaMetal::Impl::encodeHead(Pass& p, uint32_t T, const Room& r, uint32_t rows) {
    mul(p, head, after(r.x, size_t(T - rows) * hp.n_embd * sizeof(float)), W(w_logits), rows);  // ffn_add normalised it
    barrier(p);
}

// ---------------------------------------------------------------- CPU side

/// Starts reading the experts layer l will probably select, given its router's scores for an earlier hidden state.
void GatedDeltaMetal::Impl::guess(uint32_t l, const float* scores, uint32_t T, uint32_t width) {
    const uint32_t N = hp.n_experts;
    std::vector<uint32_t>& votes = order2;
    std::fill(votes.begin(), votes.end(), 0u);
    for (uint32_t t = 0; t < T; ++t) {
        const float* r = scores + size_t(t) * N;
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + width - 1, order.end(), [&](uint32_t a, uint32_t b) { return r[a] > r[b]; });
        if (T == 1) {
            cache->prefetch(l, order.data(), width);
            return;
        }
        for (uint32_t i = 0; i < width; ++i) ++votes[order[i]];
    }
    // For a batch, the experts most tokens agree on.
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return votes[a] != votes[b] ? votes[a] > votes[b] : a < b; });
    uint32_t n = 0;
    while (n < N && n < cache->capacity() / 4 && votes[order[n]] > 0) ++n;
    cache->prefetch(l, order.data(), n);
}

bool GatedDeltaMetal::Impl::choose(const float* scores, float* p, uint32_t* best, float* shares) const {
    const uint32_t N = hp.n_experts, K = std::min(hp.n_experts_used, N);
    for (uint32_t i = 0; i < N; ++i) {
        if (!std::isfinite(scores[i])) return false;
        p[i] = scores[i];
    }
    softmax_inplace(p, N);
    std::iota(best, best + N, 0u);
    std::partial_sort(best, best + K, best + N, [&](uint32_t a, uint32_t b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
    float sum = 0.0f;
    for (uint32_t i = 0; i < K; ++i) sum += p[best[i]];
    const float div = hp.norm_expert_weights ? std::max(sum, 6.103515625e-5f) : 1.0f;
    for (uint32_t i = 0; i < K; ++i) shares[i] = p[best[i]] / div * hp.expert_weights_scale;
    return true;
}

/// Starts reading the experts many tokens will probably need in layer l, the most wanted first.
void GatedDeltaMetal::Impl::guessWide(uint32_t l, const float* scores, uint32_t T) {
    const uint32_t N = hp.n_experts, width = predict_width;
    struct Job { const float* scores; uint32_t N, width; std::vector<std::atomic<uint32_t>> votes; } job{scores, N, width, std::vector<std::atomic<uint32_t>>(N)};
    hydroxl_parallel_for(T, 32, [](uint32_t from, uint32_t to, void* ctx) {
        Job& j = *static_cast<Job*>(ctx);
        std::vector<uint32_t> o(j.N);
        for (uint32_t t = from; t < to; ++t) {
            const float* r = j.scores + size_t(t) * j.N;
            std::iota(o.begin(), o.end(), 0u);
            std::nth_element(o.begin(), o.begin() + j.width - 1, o.end(), [&](uint32_t a, uint32_t b) { return r[a] > r[b]; });
            for (uint32_t i = 0; i < j.width; ++i) j.votes[o[i]].fetch_add(1, std::memory_order_relaxed);
        }
    }, &job);
    std::vector<std::pair<uint32_t, uint32_t>> ranked;
    for (uint32_t i = 0; i < N; ++i) if (const uint32_t v = job.votes[i].load()) ranked.emplace_back(v, i);
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::vector<uint32_t> wanted;
    for (const auto& r : ranked) wanted.push_back(r.second);
    cache->prefetch(l, wanted.data(), static_cast<uint32_t>(wanted.size()), true);
}

/// What serve() does, for tokens `first` to T of a wide pass: their experts, each with the tokens that chose it.
bool GatedDeltaMetal::Impl::serveWide(uint32_t l, uint32_t T, uint32_t first, Served& s, std::string& error) {
    const auto t0 = Clock::now();
    const uint32_t N = hp.n_experts, K = std::min(hp.n_experts_used, N), rows = T - first;
    const auto cpu = [&](const Ref& r) { return static_cast<uint8_t*>(r.buf.contents) + r.off; };
    const float* scores = reinterpret_cast<const float*>(cpu(large.router)) + size_t(first) * N;
    auto* pairs = reinterpret_cast<uint32_t*>(cpu(large.pairs));
    s = Served{first, rows, 0, 0, {}};
    struct Job { const Impl* self; const float* scores; uint32_t N, K; uint32_t* ids; float* shares; std::atomic<bool> bad{false}; }
        job{this, scores, N, K, pairs, reinterpret_cast<float*>(cpu(large.shares))};
    hydroxl_parallel_for(rows, 16, [](uint32_t from, uint32_t to, void* ctx) {
        Job& j = *static_cast<Job*>(ctx);
        std::vector<float> p(j.N);
        std::vector<uint32_t> o(j.N);
        for (uint32_t t = from; t < to; ++t) {
            if (!j.self->choose(j.scores + size_t(t) * j.N, p.data(), o.data(), j.shares + size_t(t) * j.K)) j.bad = true;
            std::copy(o.begin(), o.begin() + j.K, j.ids + size_t(t) * j.K);
        }
    }, &job);
    if (job.bad) {
        error = "The GPU produced invalid router scores in layer " + std::to_string(l);
        return false;
    }
    std::vector<uint32_t> count(N, 0), place(N, 0);
    for (size_t i = 0; i < size_t(rows) * K; ++i) ++count[pairs[i]];
    ids.clear();
    uint32_t sum = 0;
    for (uint32_t e = 0; e < N; ++e) {
        if (!count[e]) continue;
        ids.push_back(e);
        place[e] = sum;
        sum += count[e];
        s.most = std::max(s.most, count[e]);
    }
    s.experts = static_cast<uint32_t>(ids.size());
    got.resize(ids.size());
    if (!cache->acquire(l, ids.data(), s.experts, got.data(), error)) return false;
    held.emplace_back(l, ids);
    // The next layers' guesses come after what this one needed.
    for (uint32_t d = 0; d < guessed(l); ++d) {
        if (l + 1 + d + 1 == hp.n_layers) break;  // few tokens need the last layer's experts
        guessWide(l + 1 + d, reinterpret_cast<const float*>(cpu(large.next)) + size_t(d) * T * N, T);
    }
    auto* list = reinterpret_cast<MetalMatrixUnits::Expert*>(cpu(large.experts));
    for (uint32_t i = 0; i < s.experts; ++i) {
        list[i] = {address(got[i].gate), address(got[i].up), address(got[i].down), place[ids[i]], count[ids[i]]};
    }
    auto* tokens = reinterpret_cast<uint32_t*>(cpu(large.tokens));
    for (size_t i = 0; i < size_t(rows) * K; ++i) {  // from expert numbers to places in the sorted list
        const uint32_t at = place[pairs[i]]++;
        tokens[at] = first + static_cast<uint32_t>(i / K);
        pairs[i] = at;
    }
    s.by_use = ids;
    std::stable_sort(s.by_use.begin(), s.by_use.end(), [&](uint32_t a, uint32_t b) { return count[a] > count[b]; });
    st.cpu_ops += rows;
    ++st.handoffs;
    st.serve_ms += msSince(t0);
    return true;
}

/// Turns a layer's router scores into experts the GPU can read. The choice is made by the code the CPU graph uses.
bool GatedDeltaMetal::Impl::serve(uint32_t l, uint32_t T, std::string& error) {
    const auto t0 = Clock::now();
    const uint32_t N = hp.n_experts, K = std::min(hp.n_experts_used, N);
    const float* scores = reinterpret_cast<const float*>(static_cast<uint8_t*>(shared.contents) + s_scores + l * scores_stride);
    auto* pairs = reinterpret_cast<Pair*>(static_cast<uint8_t*>(shared.contents) + s_pairs + l * pairs_stride);

    if (cache->prefetchWorthwhile()) {
        for (uint32_t d = 0; d < guessed(l); ++d) guess(l + 1 + d, scores + size_t(T) * N * (1 + d), T, predict_width);
    }

    ids.clear();
    std::vector<float> shares(K);
    for (uint32_t t = 0; t < T; ++t) {
        if (!choose(scores + size_t(t) * N, probs.data(), order.data(), shares.data())) {
            error = "The GPU produced invalid router scores in layer " + std::to_string(l);
            return false;
        }
        for (uint32_t i = 0; i < K; ++i) {
            Pair& q = pairs[size_t(t) * K + i];
            q.weight = shares[i];
            q.token = t;
            q.gate = order[i];  // the expert's number, until its address is known
            ids.push_back(order[i]);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    got.resize(ids.size());
    if (!cache->acquire(l, ids.data(), static_cast<uint32_t>(ids.size()), got.data(), error)) return false;
    held.emplace_back(l, ids);
    for (uint32_t i = 0; i < T * K; ++i) {
        const size_t at = static_cast<size_t>(std::lower_bound(ids.begin(), ids.end(), static_cast<uint32_t>(pairs[i].gate)) - ids.begin());
        pairs[i].gate = address(got[at].gate);
        pairs[i].up = address(got[at].up);
        pairs[i].down = address(got[at].down);
    }
    st.cpu_ops += T;
    ++st.handoffs;
    st.serve_ms += msSince(t0);
    return true;
}

/// A command buffer per layer.
bool GatedDeltaMetal::Impl::runSplit(uint32_t T, uint32_t pos, uint32_t logits, std::string& error) {
    cache->allowGrowth(true);
    const uint32_t N = hp.n_experts;
    Pass p;
    for (uint32_t l = 0; l <= hp.n_layers; ++l) {
        const auto t0 = Clock::now();
        p = begin();
        if (l > 0) encodeBack(p, l - 1, T);
        if (l < hp.n_layers) {
            encodeFront(p, l, T, pos, small);
            [p.enc setComputePipelineState:pipe("copy")];
            bind(p, {small.router, S(s_scores + l * scores_stride)}, 0);
            threads(p, NSUInteger(T) * N, 1, 1, 256);
            ++p.dispatches;
            if (const uint32_t g = guessed(l)) {
                bind(p, {small.next, S(s_scores + l * scores_stride + size_t(T) * N * sizeof(float))}, 0);
                threads(p, NSUInteger(T) * N * g, 1, 1, 256);
                ++p.dispatches;
            }
        } else if (logits) {
            encodeHead(p, T, small, logits);
            shareLogits(p, "copy", logits);
        }
        [p.enc endEncoding];
        st.encode_ms += msSince(t0);
        [p.cb commit];
        const bool ok = finish(p, error);
        releaseHeld();
        if (!ok || (l < hp.n_layers && !serve(l, T, error))) return false;
    }
    return true;
}

/// Many tokens at once, a command buffer per layer. Each expert is read once for all tokens that chose it, and the next
/// layers' experts are fetched while the GPU works.
bool GatedDeltaMetal::Impl::runWide(uint32_t T, uint32_t pos, bool logits, std::string& error) {
    cache->allowGrowth(true);
    // A pass goes through every layer, so the oldest experts are those it needs next. What it used least makes room
    // instead, and every layer keeps its favourites for the tokens that follow.
    const uint32_t keep = (cache->capacity() - 2 * hp.n_experts) / hp.n_layers;
    Served s;
    for (uint32_t l = 0; l <= hp.n_layers; ++l) {
        if (l == hp.n_layers && !logits) break;  // the state is complete
        const auto t0 = Clock::now();
        Pass p = begin();
        units.restart();
        if (l > 0) encodeBackWide(p, l - 1, T, s);
        if (l < hp.n_layers) {
            encodeFront(p, l, T, pos, large);
        } else {
            encodeHead(p, T, large);
            shareLogits(p, "copy");
        }
        [p.enc endEncoding];
        st.encode_ms += msSince(t0);
        [p.cb commit];
        const bool ok = finish(p, error);
        releaseHeld();
        if (!ok) return false;
        if (l > 0 && s.by_use.size() > keep) cache->demote(l - 1, s.by_use.data() + keep, static_cast<uint32_t>(s.by_use.size()) - keep);
        const bool last = l + 1 == hp.n_layers;
        if (l < hp.n_layers && !(last && !logits) && !serveWide(l, T, last ? T - 1 : 0, s, error)) return false;
    }
    return true;
}

/// One command buffer for a whole token; see the header. Nothing in it depends on the token itself.
GatedDeltaMetal::Impl::Token GatedDeltaMetal::Impl::encodeToken(uint32_t pos, bool logits) {
    const auto t0 = Clock::now();
    const uint32_t N = hp.n_experts;
    Token k;
    k.pos = pos;
    k.logits = logits;
    k.first = serial + 1;
    k.pass = begin();
    Pass& p = k.pass;
    const auto signal = [&](bool wait) {
        barrier(p);
        const uint32_t v[2] = {++serial, wait_loops};
        [p.enc setComputePipelineState:pipe("signal")];
        [p.enc setBuffer:mail offset:0 atIndex:0];
        [p.enc setBytes:v length:4 atIndex:1];
        threads(p, 1, 1, 1, 1);
        ++p.dispatches;
        barrier(p);
        if (!wait) return;
        [p.enc setComputePipelineState:pipe("wait")];
        [p.enc setBytes:v length:8 atIndex:1];
        threads(p, 1, 1, 1, 1);
        ++p.dispatches;
        barrier(p);
    };
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        encodeFront(p, l, 1, pos, small);
        [p.enc setComputePipelineState:pipe("share")];
        bind(p, {small.router, S(s_scores + l * scores_stride)}, 0);
        threads(p, N, 1, 1, 256);
        ++p.dispatches;
        if (const uint32_t g = guessed(l)) {
            bind(p, {small.next, S(s_scores + l * scores_stride + size_t(N) * sizeof(float))}, 0);
            threads(p, N * g, 1, 1, 256);
            ++p.dispatches;
        }
        signal(true);
        encodeBack(p, l, 1);
    }
    if (logits) {
        encodeHead(p, 1, small);
        shareLogits(p, "share");
    }
    signal(false);
    [p.enc endEncoding];
    k.encode_ms = msSince(t0);
    return k;
}

/// Waits until the GPU has reached `value`.
bool GatedDeltaMetal::Impl::await(const Pass& p, uint32_t value) {
    auto* box = reinterpret_cast<std::atomic<uint32_t>*>(mail.contents);
    Clock::time_point since;
    for (uint32_t spins = 1; box[0].load(std::memory_order_acquire) < value; ++spins) {
        spinPause();
        if (spins == 1024) since = Clock::now();
        if (spins > 1024 && spins % 1024 == 0 && (p.cb.status >= MTLCommandBufferStatusCompleted || msSince(since) > kCpuWaitMs)) {
            return box[0].load(std::memory_order_acquire) >= value;
        }
    }
    return true;
}

bool GatedDeltaMetal::Impl::runSignalled(uint32_t pos, bool logits, std::string& error) {
    cache->allowGrowth(false);  // the running command buffer would not know new chunks
    auto* box = reinterpret_cast<std::atomic<uint32_t>*>(mail.contents);
    if (ahead.valid()) token = ahead.get();
    if (token.pos != pos || token.logits != logits) token = Token{};  // also one kept from before a batch
    if (!token.pass.cb) {
        token = encodeToken(pos, logits);
        st.encode_ms += token.encode_ms;  // otherwise it happened while the GPU was busy
    }
    Token now = std::move(token);
    token = Token{};
    ++st.command_buffers;
    st.dispatches += now.pass.dispatches;
    [now.pass.cb commit];
    if (logits && pos + 1 < max_seq) {
        ahead = std::async(std::launch::async, [this, pos] {
            @autoreleasepool {
                return encodeToken(pos + 1, true);
            }
        });
    }

    bool ok = true, served = true;
    for (uint32_t l = 0; l < hp.n_layers && ok; ++l) {
        ok = await(now.pass, now.first + l) && (served = serve(l, 1, error));
        // After a failure every remaining wait has to end as well.
        box[32].store(ok ? now.first + l : kGiveUp, std::memory_order_release);
    }
    ok = ok && await(now.pass, now.first + hp.n_layers);
    if (ok && box[64].load(std::memory_order_acquire) >= now.first) {
        ok = false;
        error = "The GPU gave up waiting for expert weights";
    }
    if (ok && MemoryTelemetry::takeSimulatedGpuMemoryFailure()) {
        ok = false;
        out_of_memory = true;
    }
    signal_failed = !ok && served;
    if (ok) {
        // All results are in shared memory; the command buffer itself completes in a moment.
        if (running.cb) st.gpu_ms += (running.cb.GPUEndTime - running.cb.GPUStartTime) * 1000.0;
        running = now.pass;
        releaseHeld();
        return true;
    }
    [now.pass.cb waitUntilCompleted];
    if (ahead.valid()) ahead.get();
    releaseHeld();
    box[32].store(serial, std::memory_order_release);
    if (out_of_memory) {
        error = kGpuOutOfMemory;
    } else if (now.pass.cb.status == MTLCommandBufferStatusError) {
        (void)commandBufferSucceeded(now.pass.cb, error, out_of_memory);
    } else if (error.empty()) {
        error = "The GPU stopped answering";
    }
    signal_failed = signal_failed && !out_of_memory;
    return false;
}

/// Waits for the last signalled token to leave the GPU entirely.
void GatedDeltaMetal::Impl::settle() {
    finishCopy();
    if (!running.cb) return;
    [running.cb waitUntilCompleted];
    st.gpu_ms += (running.cb.GPUEndTime - running.cb.GPUStartTime) * 1000.0;
    running = Pass{};
}

/// Copies the recurrent layers' state to or from `saved`. The queue runs it between the passes around it.
bool GatedDeltaMetal::Impl::copyState(bool back, std::string& error) {
    if (back && saved_pos == UINT32_MAX) {
        error = "No recurrent state was saved";
        return false;
    }
    finishCopy();
    if (!saved) {
        NSUInteger bytes = 0;
        for (const auto& [at, size] : recurrent) bytes += size;
        saved = [dev newBufferWithLength:std::max<NSUInteger>(bytes, 256) options:MTLResourceStorageModePrivate];
        if (!saved) {
            error = "Not enough GPU memory to save the recurrent state";
            return false;
        }
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    NSUInteger o = 0;
    for (const auto& [at, size] : recurrent) {
        if (back) [blit copyFromBuffer:saved sourceOffset:o toBuffer:state destinationOffset:at size:size];
        else      [blit copyFromBuffer:state sourceOffset:at toBuffer:saved destinationOffset:o size:size];
        o += size;
    }
    [blit endEncoding];
    [cb commit];
    ++st.command_buffers;
    copying = cb;
    if (back) {
        next_pos = saved_pos;
        fed.resize(saved_pos);
        saved_pos = UINT32_MAX;
    } else {
        saved_pos = next_pos;
    }
    return true;
}

void GatedDeltaMetal::Impl::restart() {
    settle();
    copy_failed = false;
    std::memset(state.contents, 0, state.length);
    next_pos = 0;
    fed.clear();
}

/// Brings the state to where it was after `before`, including the saved copy.
bool GatedDeltaMetal::Impl::rebuild(const std::vector<uint32_t>& before, std::string& error) {
    const uint32_t size = static_cast<uint32_t>(before.size()), kept = saved_pos <= size ? saved_pos : 0;
    const bool copy = saved_pos <= size;
    std::vector<float> none;
    restart();
    if (kept > 0 && !runOnce(before.data(), kept, 0, none, false, error, false)) return false;
    if (copy && !copyState(false, error)) return false;
    return kept == size || runOnce(before.data() + kept, size - kept, kept, none, false, error, false);
}

bool GatedDeltaMetal::Impl::run(const uint32_t* tokens, uint32_t count, uint32_t pos, std::vector<float>& logits, bool want,
                                std::string& error, bool every) {
    std::vector<uint32_t> before;  // the tokens the state has to contain; only needed after a failure
    for (uint32_t attempt = 0;; ++attempt) {
        out_of_memory = false;
        bool ok = (attempt == 0 || pos == 0 || rebuild(before, error)) && runOnce(tokens, count, pos, logits, want, error, every);
        finishCopy();
        if (copy_failed) {
            // The state was not what it had to be, and neither are the results.
            copy_failed = false;
            if (ok) {
                fed.resize(pos);
                error = out_of_memory ? kGpuOutOfMemory : "The GPU could not copy the recurrent state";
            }
            ok = false;
            next_pos = UINT32_MAX;
        }
        if (ok) return true;
        if (!out_of_memory || attempt == kMemoryRetries) return false;
        if (attempt == 0) before = fed;
        // Whatever else needs the GPU's memory, this model can do with less of it. That only takes longer.
        if (ahead.valid()) ahead.get();
        token = Token{};
        settle();
        (void)cache->giveBack(pos + count);
        std::this_thread::sleep_for(std::chrono::milliseconds(kMemoryPauseMs << attempt));
        ++st.memory_recoveries;
        error.clear();
    }
}

bool GatedDeltaMetal::Impl::runOnce(const uint32_t* tokens, uint32_t count, uint32_t pos, std::vector<float>& logits, bool want,
                                    std::string& error, bool every) {
    if (pos == 0) restart();
    if (pos != next_pos) {
        error = "Recurrent state is at position " + std::to_string(next_pos) + " and cannot resume at " + std::to_string(pos);
        return false;
    }
    if (count == 0 || uint64_t(pos) + count > max_seq) {
        error = "Sequence exceeds the context of " + std::to_string(max_seq) + " tokens";
        return false;
    }
    next_pos = UINT32_MAX;
    const uint32_t E = hp.n_embd, half = hp.n_rope_dim / 2, K = std::min(hp.n_experts_used, hp.n_experts);
    auto* base = static_cast<uint8_t*>(shared.contents);
    for (uint32_t done = 0; done < count;) {
        const bool many = large.wide && !every && count - done >= kWideFrom;
        const uint32_t T = std::min(many ? kWide : tile(), count - done);
        const bool last = done + T == count;
        const Room& room = many ? large : small;
        auto* in = reinterpret_cast<float*>(static_cast<uint8_t*>(room.in.buf.contents) + room.in.off);
        auto* rotation = reinterpret_cast<float*>(static_cast<uint8_t*>(room.rot.buf.contents) + room.rot.off);
        for (uint32_t t = 0; t < T; ++t) {
            if (!model->embedToken(tokens[done + t], in + size_t(t) * E)) {
                error = "Invalid token_id=" + std::to_string(tokens[done + t]);
                return false;
            }
            float* rot = rotation + size_t(t) * half * 2;
            for (uint32_t i = 0; i < half; ++i) {  // as rope_apply_ext computes it
                const float theta = hp.rope_freq_scale / std::pow(hp.rope_freq_base, static_cast<float>(2 * i) / static_cast<float>(hp.n_rope_dim));
                const float angle = static_cast<float>(pos + done + t) * theta;
                rot[2 * i] = std::cos(angle);
                rot[2 * i + 1] = std::sin(angle);
            }
        }
        st.cpu_ops += T;
        @autoreleasepool {
            // Everything one token touches stays pinned until the GPU is done with it. That needs room.
            const uint32_t per_token = hp.n_layers * K;
            bool whole = signalling && T == 1;
            if (whole) {
                cache->allowGrowth(true);
                (void)cache->reserve(2 * per_token);
                whole = cache->residentCapacity() >= std::min(3 * per_token, hp.n_layers * hp.n_experts);
            }
            if (!whole) {
                if (ahead.valid()) token = ahead.get();  // kept: it may still fit the next token
                settle();
            }
            if (!(whole ? runSignalled(pos + done, want && last, error) : many ? runWide(T, pos + done, want && last, error) : runSplit(T, pos + done, !want || !last ? 0 : every ? T : 1, error))) {
                releaseHeld();
                if (!whole || !signal_failed) return false;
                // The recurrent state is half updated. Rebuild it the slower, documented way and go on like that.
                fallback = error + "; using a command buffer per layer";
                error.clear();
                signalling = false;
                const std::vector<uint32_t> before = fed;
                std::vector<uint32_t> all = before;
                all.insert(all.end(), tokens, tokens + count);
                if (runOnce(all.data(), static_cast<uint32_t>(all.size()), 0, logits, want, error, false)) return true;
                fed = before;
                return false;
            }
        }
        cache->tick(T);
        st.tokens += T;
        done += T;
    }
    next_pos = pos + count;
    fed.insert(fed.end(), tokens, tokens + count);
    if (want) {
        const float* l = reinterpret_cast<const float*>(base + s_logits);
        logits.assign(l, l + size_t(every ? count : 1) * hp.vocab_size);
    }
    return true;
}

// ---------------------------------------------------------------- interface

GatedDeltaMetal::GatedDeltaMetal() : impl_(std::make_unique<Impl>()) {}
GatedDeltaMetal::~GatedDeltaMetal() = default;

bool GatedDeltaMetal::init(HydroXLModel& model, uint32_t max_seq, uint64_t expert_budget, std::string& error) {
    @autoreleasepool {
        return impl_->init(model, max_seq, expert_budget, error);
    }
}
bool GatedDeltaMetal::run(const uint32_t* tokens, uint32_t count, uint32_t pos_start, std::vector<float>& logits,
                          bool compute_logits, std::string& error, bool every) {
    @autoreleasepool {
        if (every && count > std::min(kMaxEvery, impl_->tile())) {
            error = "Too many tokens to score each of them";
            return false;
        }
        return impl_->run(tokens, count, pos_start, logits, compute_logits, error, every);
    }
}
bool GatedDeltaMetal::save(std::string& error) { @autoreleasepool { return impl_->copyState(false, error); } }
bool GatedDeltaMetal::restore(std::string& error) { @autoreleasepool { return impl_->copyState(true, error); } }
uint32_t GatedDeltaMetal::nextPosition() const { return impl_->next_pos; }
const std::string& GatedDeltaMetal::unitsReason() const { return impl_->units_reason; }
uint32_t GatedDeltaMetal::maxBatch() const { return impl_->cache ? impl_->widest() : 1; }
std::string GatedDeltaMetal::deviceName() const { return impl_->dev ? impl_->dev.name.UTF8String : ""; }
uint64_t GatedDeltaMetal::gpuBytes() const {
    return impl_->weights.length + impl_->state.length + impl_->work.length + impl_->shared.length + impl_->mail.length +
           impl_->wide_work.length + impl_->wide_shared.length;
}
bool GatedDeltaMetal::sharedSignalling() const { return impl_->signalling; }
void GatedDeltaMetal::setSharedSignalling(bool on, uint32_t gpu_wait_polls) {
    // The next token may be being encoded with the old limit right now.
    if (impl_->ahead.valid()) impl_->ahead.get();
    impl_->token = Impl::Token{};
    impl_->signalling = on && impl_->can_signal && impl_->residency;
    impl_->wait_loops = gpu_wait_polls;
}
const std::string& GatedDeltaMetal::fallbackReason() const { return impl_->fallback; }
GatedDeltaMetal::Stats GatedDeltaMetal::stats() const { return impl_->st; }
void GatedDeltaMetal::resetStats() { impl_->st = Stats{}; }
uint64_t GatedDeltaMetal::workingSetLimit() {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d ? d.recommendedMaxWorkingSetSize : 0;
    }
}

} // namespace hydroxl
} // namespace agr
