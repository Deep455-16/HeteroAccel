// src/hydroxl/QuantTiles.cpp
#include "hydroxl/QuantTiles.h"

#include "hardware/CPUDetector.h"

#include <algorithm>
#include <cstring>

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#include <arm_neon.h>
#define AGR_TILES 1
#if defined(__clang__)
#define AGR_I8MM_FN __attribute__((target("i8mm")))
#else
#define AGR_I8MM_FN __attribute__((target("+i8mm")))
#endif
#endif

namespace agr {
namespace hydroxl {

void TileInputs::reset(bool super_blocks, uint32_t pairs, uint32_t n_cols) {
    super  = super_blocks;
    cols   = n_cols;
    blocks = n_cols / (super ? 256u : 32u);
    const size_t n = static_cast<size_t>(pairs) * blocks;
    q.resize(static_cast<size_t>(pairs) * cols * 2);
    d.resize(n * 4);
    if (super) sums.resize(n * 16);
    else sum.resize(n * 4);
}

void TileInputs::set(uint32_t pair, const void* a, const void* b) noexcept {
    const uint32_t size = super ? 256u : 32u;
    int8_t* to = q.data() + static_cast<size_t>(pair) * cols * 2;
    const size_t first = static_cast<size_t>(pair) * blocks;
    for (uint32_t v = 0; v < 2; ++v) {
        const void* from = v == 0 ? a : b;
        for (uint32_t k = 0; k < blocks; ++k) {
            const int8_t* values = nullptr;
            float scale = 0.0f;
            if (super) {
                const auto* x = from ? static_cast<const BlockQ8_K*>(from) + k : nullptr;
                int16_t* s = sums.data() + (first + k) * 16 + v * 8;
                for (uint32_t g = 0; g < 8; ++g) s[g] = x ? static_cast<int16_t>(x->bsums[2 * g] + x->bsums[2 * g + 1]) : int16_t{0};
                if (x) { values = x->qs; scale = x->d; }
            } else {
                const auto* x = from ? static_cast<const BlockQ8_0*>(from) + k : nullptr;
                const float s = x ? x->d * static_cast<float>(x->sum) : 0.0f;
                sum[(first + k) * 4 + v] = sum[(first + k) * 4 + v + 2] = s;
                if (x) { values = x->qs; scale = x->d; }
            }
            d[(first + k) * 4 + v] = d[(first + k) * 4 + v + 2] = scale;
            int8_t* p = to + static_cast<size_t>(k) * size * 2 + v * 8;
            for (uint32_t i = 0; i < size; i += 8, p += 16) {
                if (values) std::memcpy(p, values + i, 8);
                else std::memset(p, 0, 8);
            }
        }
    }
}

void PairWriter::write(TileInputs& in, uint32_t pair, const float* a, const float* b) {
    const void* rows[2] = {};
    const size_t n = in.blocks;
    if (in.super) super_.resize(std::max(super_.size(), 2 * n));
    else small_.resize(std::max(small_.size(), 2 * n));
    for (uint32_t i = 0; i < 2; ++i) {
        const float* x = i == 0 ? a : b;
        if (!x) continue;
        if (in.super) quantize_row_q8_K(x, super_.data() + i * n, in.cols);
        else quantize_row_q8_0(x, small_.data() + i * n, in.cols);
        rows[i] = in.super ? static_cast<const void*>(super_.data() + i * n) : small_.data() + i * n;
    }
    in.set(pair, rows[0], rows[1]);
}

#if defined(AGR_TILES)

namespace {

constexpr uint32_t kRows = 4;

constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

/// Four rows, unpacked to bytes and woven two by two. Kept by each thread and read once per four vectors.
struct Panel {
    std::vector<int8_t> w;       ///< [cols / 8][8 values each of rows 0, 1, 2, 3]
    std::vector<int32_t> scale;  ///< [block][group]{r0, r0, r1, r1, r2, r2, r3, r3}
    std::vector<float> d, m;     ///< [block]{r0, r0, r1, r1, r2, r2, r3, r3}
    std::vector<int16_t> mins;   ///< [block][row][8]
};

constexpr bool hasMinimum(GGMLType t) noexcept {
    return t == GGMLType::Q4_1 || t == GGMLType::Q5_1 || t == GGMLType::Q4_K || t == GGMLType::Q5_K;
}

/// A half-precision number, converted by the processor: fp16_to_float() took a fifth of the time here.
inline float half(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(v))), 0);
}

/// The eight 6-bit scales and minimums of a Q4_K or Q5_K block.
inline void scalesAndMins(const uint8_t* s, int32_t* scale, int16_t* min) noexcept {
    for (int j = 0; j < 4; ++j) {
        scale[j]     = s[j] & 63;
        min[j]       = static_cast<int16_t>(s[j + 4] & 63);
        scale[j + 4] = (s[j + 8] & 15) | ((s[j] >> 6) << 4);
        min[j + 4]   = static_cast<int16_t>((s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4));
    }
}

/// Two times 16 nibbles: the low ones first.
inline void nibbles(const uint8_t* p, int8_t* w) noexcept {
    const uint8x16_t v = vld1q_u8(p);
    vst1q_s8(w, vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(15))));
    vst1q_s8(w + 16, vreinterpretq_s8_u8(vshrq_n_u8(v, 4)));
}

/// Unpacks one block to bytes. `scale` and `min` are only used by super blocks, `m` only by formats with a minimum.
template <GGMLType type>
inline void unpackBlock(const uint8_t* b, int8_t* w, int32_t* scale, int16_t* min, float& d, float& m) noexcept {
    d = m = 0.0f;
    switch (type) {
        case GGMLType::IQ4_XS: {
            d = half(b);
            uint16_t high;
            std::memcpy(&high, b + 2, 2);
            const int8x16_t table = vld1q_s8(kIq4);
            for (int g = 0; g < 8; ++g) {
                scale[g] = (((b[4 + g / 2] >> (4 * (g % 2))) & 15) | (((high >> (2 * g)) & 3) << 4)) - 32;
                const uint8x16_t v = vld1q_u8(b + 8 + g * 16);
                vst1q_s8(w + g * 32, vqtbl1q_s8(table, vandq_u8(v, vdupq_n_u8(15))));
                vst1q_s8(w + g * 32 + 16, vqtbl1q_s8(table, vshrq_n_u8(v, 4)));
            }
            return;
        }
        case GGMLType::Q4_K:
        case GGMLType::Q5_K: {
            d = half(b);
            m = half(b + 2);
            scalesAndMins(b + 4, scale, min);
            const bool five = type == GGMLType::Q5_K;
            const uint8_t* q = b + (five ? 48 : 16);
            for (int g = 0; g < 4; ++g) {
                for (int half_ = 0; half_ < 2; ++half_) {
                    const uint8x16_t v = vld1q_u8(q + g * 32 + half_ * 16);
                    uint8x16_t lo = vandq_u8(v, vdupq_n_u8(15)), hi = vshrq_n_u8(v, 4);
                    if (five) {
                        const uint8x16_t h = vld1q_u8(b + 16 + half_ * 16);
                        const uint8x16_t sixteen = vdupq_n_u8(16);
                        lo = vorrq_u8(lo, vandq_u8(vtstq_u8(h, vdupq_n_u8(static_cast<uint8_t>(1 << (2 * g)))), sixteen));
                        hi = vorrq_u8(hi, vandq_u8(vtstq_u8(h, vdupq_n_u8(static_cast<uint8_t>(2 << (2 * g)))), sixteen));
                    }
                    vst1q_s8(w + g * 64 + half_ * 16, vreinterpretq_s8_u8(lo));
                    vst1q_s8(w + g * 64 + 32 + half_ * 16, vreinterpretq_s8_u8(hi));
                }
            }
            return;
        }
        case GGMLType::Q6_K: {
            d = half(b + 208);
            for (int g = 0; g < 16; ++g) scale[g] = static_cast<int8_t>(b[192 + g]);
            for (int n = 0; n < 2; ++n) {
                const uint8_t *ql = b + n * 64, *qh = b + 128 + n * 32;
                for (int l = 0; l < 32; ++l) {
                    int8_t* to = w + n * 128 + l;
                    to[0]  = static_cast<int8_t>(((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
                    to[32] = static_cast<int8_t>(((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    to[64] = static_cast<int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    to[96] = static_cast<int8_t>(((ql[l + 32] >> 4) | ((qh[l] >> 6) << 4)) - 32);
                }
            }
            return;
        }
        case GGMLType::Q8_0:
            d = half(b);
            std::memcpy(w, b + 2, 32);
            return;
        case GGMLType::IQ4_NL: {
            d = half(b);
            nibbles(b + 2, w);
            const int8x16_t table = vld1q_s8(kIq4);
            for (int i = 0; i < 32; i += 16) vst1q_s8(w + i, vqtbl1q_s8(table, vreinterpretq_u8_s8(vld1q_s8(w + i))));
            return;
        }
        case GGMLType::Q4_0: {
            d = half(b);
            nibbles(b + 2, w);
            for (int i = 0; i < 32; i += 16) vst1q_s8(w + i, vsubq_s8(vld1q_s8(w + i), vdupq_n_s8(8)));
            return;
        }
        case GGMLType::Q4_1:
            d = half(b);
            m = half(b + 2);
            nibbles(b + 4, w);
            return;
        case GGMLType::Q5_0:
        case GGMLType::Q5_1: {
            const bool min_ = type == GGMLType::Q5_1;
            d = half(b);
            if (min_) m = half(b + 2);
            uint32_t high;
            std::memcpy(&high, b + (min_ ? 4 : 2), 4);
            nibbles(b + (min_ ? 8 : 6), w);
            for (int i = 0; i < 32; ++i) w[i] = static_cast<int8_t>((w[i] | (((high >> i) & 1u) << 4)) - (min_ ? 0 : 16));
            return;
        }
        default: return;
    }
}

/// Unpacks up to four rows; missing ones repeat the last.
template <GGMLType type>
void unpack(const uint8_t* rows, uint64_t row_bytes, uint32_t n_rows, uint32_t cols, Panel& p) {
    constexpr bool super = type == GGMLType::IQ4_XS || type == GGMLType::Q4_K || type == GGMLType::Q5_K || type == GGMLType::Q6_K;
    constexpr uint32_t size = super ? 256u : 32u;
    const uint32_t blocks = cols / size, bytes = ggml_type_block_bytes(type);
    constexpr uint32_t groups = type == GGMLType::Q6_K ? 16u : 8u;
    p.w.resize(static_cast<size_t>(cols) * kRows);
    p.d.resize(static_cast<size_t>(blocks) * 8);
    p.m.resize(static_cast<size_t>(blocks) * 8);
    if (super) {
        p.scale.resize(static_cast<size_t>(blocks) * groups * 8);
        p.mins.resize(static_cast<size_t>(blocks) * kRows * 8);
    }
    for (uint32_t b = 0; b < blocks; ++b) {
        int8_t w[kRows][size];
        for (uint32_t r = 0; r < kRows; ++r) {
            int32_t scale[16];
            int16_t min[8] = {};
            float d, m;
            unpackBlock<type>(rows + std::min(r, n_rows - 1) * row_bytes + static_cast<size_t>(b) * bytes, w[r], scale, min, d, m);
            p.d[b * 8 + r * 2] = p.d[b * 8 + r * 2 + 1] = d;
            p.m[b * 8 + r * 2] = p.m[b * 8 + r * 2 + 1] = m;
            if constexpr (super) {
            for (uint32_t g = 0; g < groups; ++g) {
                int32_t* to = p.scale.data() + (static_cast<size_t>(b) * groups + g) * 8 + r * 2;
                to[0] = to[1] = scale[g];
            }
            std::memcpy(p.mins.data() + (static_cast<size_t>(b) * kRows + r) * 8, min, sizeof min);
            }
        }
        int8_t* to = p.w.data() + static_cast<size_t>(b) * size * kRows;
        for (uint32_t i = 0; i < size; i += 16, to += 64) {
            const int64x2_t r0 = vreinterpretq_s64_s8(vld1q_s8(w[0] + i)), r1 = vreinterpretq_s64_s8(vld1q_s8(w[1] + i));
            const int64x2_t r2 = vreinterpretq_s64_s8(vld1q_s8(w[2] + i)), r3 = vreinterpretq_s64_s8(vld1q_s8(w[3] + i));
            vst1q_s8(to, vreinterpretq_s8_s64(vzip1q_s64(r0, r1)));
            vst1q_s8(to + 16, vreinterpretq_s8_s64(vzip1q_s64(r2, r3)));
            vst1q_s8(to + 32, vreinterpretq_s8_s64(vzip2q_s64(r0, r1)));
            vst1q_s8(to + 48, vreinterpretq_s8_s64(vzip2q_s64(r2, r3)));
        }
    }
}

/// {row 0 * a, row 0 * b, row 1 * a, row 1 * b} for the minimums of two rows and the sums of two vectors.
inline int32x4_t minimums(const int16_t* mins, const int16_t* sums) noexcept {
    const int16x8_t r0 = vld1q_s16(mins), r1 = vld1q_s16(mins + 8), a = vld1q_s16(sums), b = vld1q_s16(sums + 8);
    const int32x4_t s0 = vmlal_high_s16(vmull_s16(vget_low_s16(r0), vget_low_s16(a)), r0, a);
    const int32x4_t s1 = vmlal_high_s16(vmull_s16(vget_low_s16(r0), vget_low_s16(b)), r0, b);
    const int32x4_t s2 = vmlal_high_s16(vmull_s16(vget_low_s16(r1), vget_low_s16(a)), r1, a);
    const int32x4_t s3 = vmlal_high_s16(vmull_s16(vget_low_s16(r1), vget_low_s16(b)), r1, b);
    return vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
}

/// Four rows times `Pairs` pairs of vectors. acc[pair][rows 0 and 1, rows 2 and 3] = {r0 a, r0 b, r1 a, r1 b}.
template <uint32_t Groups, bool Min, uint32_t Pairs>
AGR_I8MM_FN void multiplySuper(const Panel& p, const TileInputs& in, uint32_t pair, float32x4_t (*out)[2]) noexcept {
    float32x4_t acc[Pairs][2];
    for (uint32_t k = 0; k < Pairs; ++k) acc[k][0] = acc[k][1] = vdupq_n_f32(0.0f);
    constexpr uint32_t kSteps = 256 / 8 / Groups;
    const size_t stride = static_cast<size_t>(in.cols) * 2;
    const int8_t *w = p.w.data(), *x = in.q.data() + pair * stride;
    const int32_t* scale = p.scale.data();
    for (uint32_t b = 0; b < in.blocks; ++b) {
        int32x4_t total[Pairs][2];
        for (uint32_t k = 0; k < Pairs; ++k) total[k][0] = total[k][1] = vdupq_n_s32(0);
        for (uint32_t g = 0; g < Groups; ++g, scale += 8) {
            int32x4_t part[Pairs][2];
            for (uint32_t k = 0; k < Pairs; ++k) part[k][0] = part[k][1] = vdupq_n_s32(0);
            for (uint32_t s = 0; s < kSteps; ++s, w += 32, x += 16) {
                const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);
                for (uint32_t k = 0; k < Pairs; ++k) {
                    const int8x16_t v = vld1q_s8(x + k * stride);
                    part[k][0] = vmmlaq_s32(part[k][0], w0, v);
                    part[k][1] = vmmlaq_s32(part[k][1], w1, v);
                }
            }
            const int32x4_t s0 = vld1q_s32(scale), s1 = vld1q_s32(scale + 4);
            for (uint32_t k = 0; k < Pairs; ++k) {
                total[k][0] = vmlaq_s32(total[k][0], part[k][0], s0);
                total[k][1] = vmlaq_s32(total[k][1], part[k][1], s1);
            }
        }
        for (uint32_t k = 0; k < Pairs; ++k) {
            const size_t at = static_cast<size_t>(pair + k) * in.blocks + b;
            const float32x4_t yd = vld1q_f32(in.d.data() + at * 4);
            for (uint32_t h = 0; h < 2; ++h) {
                const float32x4_t d = vld1q_f32(p.d.data() + b * 8 + h * 4), v = vcvtq_f32_s32(total[k][h]);
                if (Min) {
                    const int32x4_t m = minimums(p.mins.data() + (static_cast<size_t>(b) * kRows + h * 2) * 8, in.sums.data() + at * 16);
                    const float32x4_t less = vmulq_f32(vld1q_f32(p.m.data() + b * 8 + h * 4), vcvtq_f32_s32(m));
                    acc[k][h] = vfmaq_f32(acc[k][h], yd, vsubq_f32(vmulq_f32(d, v), less));
                } else {
                    acc[k][h] = vfmaq_f32(acc[k][h], vmulq_f32(d, yd), v);
                }
            }
        }
    }
    for (uint32_t k = 0; k < Pairs; ++k) out[k][0] = acc[k][0], out[k][1] = acc[k][1];
}

/// Not a lambda in multiplyBlocks: after one, GCC 11 forgets that the function around it may use i8mm.
template <bool Min>
inline float32x4_t addBlock(float32x4_t to, int32x4_t part, float32x4_t dw, float32x4_t dx, float32x4_t mw, float32x4_t sx) noexcept {
    to = vfmaq_f32(to, vmulq_f32(dw, dx), vcvtq_f32_s32(part));
    return Min ? vfmaq_f32(to, mw, sx) : to;
}

template <bool Min, uint32_t Pairs>
AGR_I8MM_FN void multiplyBlocks(const Panel& p, const TileInputs& in, uint32_t pair, float32x4_t (*out)[2]) noexcept {
    const size_t stride = static_cast<size_t>(in.cols) * 2, blocks = in.blocks;
    const int8_t *w = p.w.data(), *x = in.q.data() + pair * stride;
    const float *d = p.d.data(), *m = p.m.data();
    const float *yd = in.d.data() + pair * blocks * 4, *sum = in.sum.data() + pair * blocks * 4;
    // Even and odd blocks add up separately, so that no block waits for the one before it.
    float32x4_t acc[2][Pairs][2];
    for (uint32_t k = 0; k < Pairs; ++k) acc[0][k][0] = acc[0][k][1] = acc[1][k][0] = acc[1][k][1] = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < blocks; ++b, d += 8, m += 8, yd += 4, sum += 4) {
        int32x4_t part[Pairs][2];
        for (uint32_t k = 0; k < Pairs; ++k) part[k][0] = part[k][1] = vdupq_n_s32(0);
        for (uint32_t s = 0; s < 4; ++s, w += 32, x += 16) {
            const int8x16_t w0 = vld1q_s8(w), w1 = vld1q_s8(w + 16);
            for (uint32_t k = 0; k < Pairs; ++k) {
                const int8x16_t v = vld1q_s8(x + k * stride);
                part[k][0] = vmmlaq_s32(part[k][0], w0, v);
                part[k][1] = vmmlaq_s32(part[k][1], w1, v);
            }
        }
        const float32x4_t d0 = vld1q_f32(d), d1 = vld1q_f32(d + 4), m0 = vld1q_f32(m), m1 = vld1q_f32(m + 4);
        if (b % 2 == 0) {
            for (uint32_t k = 0; k < Pairs; ++k) {
                const float32x4_t dx = vld1q_f32(yd + k * blocks * 4), sx = vld1q_f32(sum + k * blocks * 4);
                acc[0][k][0] = addBlock<Min>(acc[0][k][0], part[k][0], d0, dx, m0, sx);
                acc[0][k][1] = addBlock<Min>(acc[0][k][1], part[k][1], d1, dx, m1, sx);
            }
        } else {
            for (uint32_t k = 0; k < Pairs; ++k) {
                const float32x4_t dx = vld1q_f32(yd + k * blocks * 4), sx = vld1q_f32(sum + k * blocks * 4);
                acc[1][k][0] = addBlock<Min>(acc[1][k][0], part[k][0], d0, dx, m0, sx);
                acc[1][k][1] = addBlock<Min>(acc[1][k][1], part[k][1], d1, dx, m1, sx);
            }
        }
    }
    for (uint32_t k = 0; k < Pairs; ++k) {
        for (uint32_t h = 0; h < 2; ++h) out[k][h] = vaddq_f32(acc[0][k][h], acc[1][k][h]);
    }
}

template <GGMLType type, uint32_t Pairs>
void multiplyPanel(const Panel& p, const TileInputs& in, uint32_t pair, float32x4_t (*out)[2]) noexcept {
    constexpr bool min = hasMinimum(type);
    if constexpr (type == GGMLType::Q6_K) multiplySuper<16, false, Pairs>(p, in, pair, out);
    else if constexpr (type == GGMLType::IQ4_XS || type == GGMLType::Q4_K || type == GGMLType::Q5_K) multiplySuper<8, min, Pairs>(p, in, pair, out);
    else multiplyBlocks<min, Pairs>(p, in, pair, out);
}

template <GGMLType type>
void multiplyRows(const uint8_t* rows, uint64_t row_bytes, uint32_t n_rows, const TileInputs& in, uint32_t first_pair, uint32_t n_vec,
                  float* out, uint32_t out_stride) {
    thread_local Panel panel;
    for (uint32_t r = 0; r < n_rows; r += kRows) {
        const uint32_t nr = std::min(kRows, n_rows - r);
        unpack<type>(rows + r * row_bytes, row_bytes, nr, in.cols, panel);
        for (uint32_t t = 0; t < n_vec; t += 4) {
            float32x4_t acc[2][2];
            const uint32_t nt = std::min(4u, n_vec - t);
            if (nt > 2) multiplyPanel<type, 2>(panel, in, first_pair + t / 2, acc);
            else multiplyPanel<type, 1>(panel, in, first_pair + t / 2, acc);
            for (uint32_t k = 0; k < nt; ++k) {
                const float32x4_t v = k % 2 == 0 ? vuzp1q_f32(acc[k / 2][0], acc[k / 2][1]) : vuzp2q_f32(acc[k / 2][0], acc[k / 2][1]);
                float* to = out + static_cast<size_t>(t + k) * out_stride + r;
                if (nr == kRows) {
                    vst1q_f32(to, v);
                } else {
                    float part[kRows];
                    vst1q_f32(part, v);
                    std::memcpy(to, part, nr * sizeof(float));
                }
            }
        }
    }
}

} // namespace

bool quant_tiles_supported(GGMLType type, uint32_t cols) noexcept {
    static const bool kCpu = CPUDetector::detect().has_arm_i8mm;
    return kCpu && quant_supports_q8_dot(type) && cols > 0 && cols % (quant_uses_q8_k_dot(type) ? 256u : 32u) == 0;
}

void quant_tiles_multiply(GGMLType type, const uint8_t* rows, uint64_t row_bytes, uint32_t n_rows,
                          const TileInputs& in, uint32_t first_pair, uint32_t n_vec,
                          float* out, uint32_t out_stride) noexcept {
    switch (type) {
#define AGR_TILE_CASE(T) case GGMLType::T: return multiplyRows<GGMLType::T>(rows, row_bytes, n_rows, in, first_pair, n_vec, out, out_stride)
        AGR_TILE_CASE(Q4_0);
        AGR_TILE_CASE(Q4_1);
        AGR_TILE_CASE(Q5_0);
        AGR_TILE_CASE(Q5_1);
        AGR_TILE_CASE(Q8_0);
        AGR_TILE_CASE(IQ4_NL);
        AGR_TILE_CASE(Q4_K);
        AGR_TILE_CASE(Q5_K);
        AGR_TILE_CASE(Q6_K);
        AGR_TILE_CASE(IQ4_XS);
#undef AGR_TILE_CASE
        default: return;
    }
}

#else

bool quant_tiles_supported(GGMLType, uint32_t) noexcept { return false; }
void quant_tiles_multiply(GGMLType, const uint8_t*, uint64_t, uint32_t, const TileInputs&, uint32_t, uint32_t, float*, uint32_t) noexcept {}

#endif

} // namespace hydroxl
} // namespace agr
