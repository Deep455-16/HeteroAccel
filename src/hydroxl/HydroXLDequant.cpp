// src/hydroxl/HydroXLDequant.cpp
// Phase 19 / Phase 27: quantized tensor dequantization for HydroXL.
//
// Block decoders for Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K,
// Q6_K, and Q8_K follow the bundled GGML reference (ggml/src/ggml-quants.c)
// exactly — same field offsets, same bit unpacking, same arithmetic order —
// so that decoded values match the reference bit-for-bit. Numerical
// equivalence is enforced by tests/hydroxl/test_p19_dequant_ref.cpp and
// tests/hydroxl/test_p27_quant_decoders.cpp.

#include "hydroxl/HydroXLDequant.h"
#include "hardware/CPUDetector.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace agr {
namespace hydroxl {

// ---------------------------------------------------------------------------
// FP16 → FP32 conversion (IEEE 754). Exact: every FP16 value is exactly
// representable in FP32, so no rounding is involved.
// ---------------------------------------------------------------------------
float fp16_to_float(uint16_t h) noexcept {
    uint32_t sign     = (h >> 15) & 0x1u;
    uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa =  h        & 0x3FFu;

    uint32_t f32;
    if (exponent == 0) {
        if (mantissa == 0) {
            f32 = sign << 31;
        } else {
            exponent = 1;
            while ((mantissa & 0x400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            f32 = (sign << 31) | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        f32 = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        f32 = (sign << 31) | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    std::memcpy(&result, &f32, 4);
    return result;
}

// ---------------------------------------------------------------------------
// Threaded dequantization helper for large tensors (>128k elements)
// ---------------------------------------------------------------------------
template <typename BlockFn>
static inline bool parallel_dequant(const void* raw_data, float* dst,
                                     uint64_t n_elements, size_t block_size,
                                     size_t raw_block_bytes, BlockFn&& fn) {
    if (!raw_data || !dst || n_elements == 0) return false;
    if (n_elements % block_size != 0) return false;

    uint64_t n_blocks = n_elements / block_size;
    const uint8_t* src = static_cast<const uint8_t*>(raw_data);

    unsigned int hw = std::thread::hardware_concurrency();
    uint32_t num_threads = std::min(4u, hw == 0 ? 1u : hw);

    if (num_threads <= 1 || n_blocks < 256) {
        for (uint64_t b = 0; b < n_blocks; ++b) {
            fn(src + b * raw_block_bytes, dst + b * block_size);
        }
    } else {
        uint64_t blocks_per_thread = (n_blocks + num_threads - 1) / num_threads;
        std::vector<std::future<void>> futures;
        futures.reserve(num_threads - 1);
        for (uint32_t t = 1; t < num_threads; ++t) {
            uint64_t start_b = t * blocks_per_thread;
            uint64_t end_b   = std::min(n_blocks, start_b + blocks_per_thread);
            if (start_b < end_b) {
                futures.push_back(std::async(std::launch::async, [src, dst, start_b, end_b, raw_block_bytes, block_size, &fn]() {
                    for (uint64_t b = start_b; b < end_b; ++b) {
                        fn(src + b * raw_block_bytes, dst + b * block_size);
                    }
                }));
            }
        }
        uint64_t end_0 = std::min(n_blocks, blocks_per_thread);
        for (uint64_t b = 0; b < end_0; ++b) {
            fn(src + b * raw_block_bytes, dst + b * block_size);
        }
        for (auto& f : futures) {
            f.get();
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// F16 dequantization (element-wise)
// ---------------------------------------------------------------------------
void dequant_f16(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    if (!raw_data || !dst || n_elements == 0) return;
    const uint16_t* src = static_cast<const uint16_t*>(raw_data);
    unsigned int hw = std::thread::hardware_concurrency();
    uint32_t num_threads = std::min(4u, hw == 0 ? 1u : hw);

    if (num_threads <= 1 || n_elements < 131072) {
        for (uint64_t i = 0; i < n_elements; ++i) {
            dst[i] = fp16_to_float(src[i]);
        }
    } else {
        uint64_t chunk = (n_elements + num_threads - 1) / num_threads;
        std::vector<std::future<void>> futures;
        futures.reserve(num_threads - 1);
        for (uint32_t t = 1; t < num_threads; ++t) {
            uint64_t start = t * chunk;
            uint64_t end   = std::min(n_elements, start + chunk);
            if (start < end) {
                futures.push_back(std::async(std::launch::async, [src, dst, start, end]() {
                    for (uint64_t i = start; i < end; ++i) {
                        dst[i] = fp16_to_float(src[i]);
                    }
                }));
            }
        }
        uint64_t end_0 = std::min(n_elements, chunk);
        for (uint64_t i = 0; i < end_0; ++i) {
            dst[i] = fp16_to_float(src[i]);
        }
        for (auto& f : futures) {
            f.get();
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_0 block dequantization — reference: dequantize_row_q4_0 (ggml-quants.c)
//
// Block layout (18 bytes per 32-element block):
//   [0..1]  d   (FP16) scale
//   [2..17] qs  16 bytes: low nibble → element j, high nibble → element j+16
//
// x[j]    = ((qs[j] & 0x0F) - 8) * d
// x[j+16] = ((qs[j] >> 4)   - 8) * d
// ---------------------------------------------------------------------------
void dequant_q4_0_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw;
    std::memcpy(&d_raw, raw, 2);
    const float d = fp16_to_float(d_raw);
    const uint8_t* qs = raw + 2;

    for (int j = 0; j < Q4_0_BLOCK_SIZE / 2; ++j) {
        const int x0 = (qs[j] & 0x0F) - 8;
        const int x1 = (qs[j] >> 4)   - 8;

        dst[j + 0]                  = x0 * d;
        dst[j + Q4_0_BLOCK_SIZE / 2] = x1 * d;
    }
}

bool dequant_q4_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q4_0_BLOCK_SIZE, Q4_0_BLOCK_BYTES,
                            dequant_q4_0_block);
}

// ---------------------------------------------------------------------------
// Q4_1 block dequantization — reference: dequantize_row_q4_1 (ggml-quants.c)
//
// Block layout (20 bytes per 32-element block):
//   [0..1]  d  (FP16) scale
//   [2..3]  m  (FP16) additive minimum
//   [4..19] qs 16 bytes: low nibble → element j, high nibble → element j+16
//
// x[j]    = (qs[j] & 0x0F) * d + m
// x[j+16] = (qs[j] >> 4)   * d + m
// ---------------------------------------------------------------------------
void dequant_q4_1_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw, m_raw;
    std::memcpy(&d_raw, raw + 0, 2);
    std::memcpy(&m_raw, raw + 2, 2);
    const float d = fp16_to_float(d_raw);
    const float m = fp16_to_float(m_raw);
    const uint8_t* qs = raw + 4;

    for (int j = 0; j < Q4_1_BLOCK_SIZE / 2; ++j) {
        const int x0 = qs[j] & 0x0F;
        const int x1 = qs[j] >> 4;

        dst[j + 0]                  = x0 * d + m;
        dst[j + Q4_1_BLOCK_SIZE / 2] = x1 * d + m;
    }
}

bool dequant_q4_1(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q4_1_BLOCK_SIZE, Q4_1_BLOCK_BYTES,
                            dequant_q4_1_block);
}

// ---------------------------------------------------------------------------
// Q5_0 block dequantization — reference: dequantize_row_q5_0 (ggml-quants.c)
//
// Block layout (22 bytes per 32-element block):
//   [0..1]  d   (FP16) scale
//   [2..5]  qh  (uint32 LE) 5th bit of each quant, bit j for element j (0..15)
//           and bit j+12 for element j+16
//   [6..21] qs  16 bytes: low nibble → element j, high nibble → element j+16
// ---------------------------------------------------------------------------
void dequant_q5_0_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw;
    std::memcpy(&d_raw, raw, 2);
    const float d = fp16_to_float(d_raw);

    uint32_t qh;
    std::memcpy(&qh, raw + 2, 4);
    const uint8_t* qs = raw + 6;

    for (int j = 0; j < 16; ++j) {
        const uint8_t xh_0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);

        const int x0 = ((qs[j] & 0x0F) | xh_0) - 16;
        const int x1 = ((qs[j] >> 4)   | xh_1) - 16;

        dst[j]      = x0 * d;
        dst[j + 16] = x1 * d;
    }
}

bool dequant_q5_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q5_0_BLOCK_SIZE, Q5_0_BLOCK_BYTES,
                            dequant_q5_0_block);
}

// ---------------------------------------------------------------------------
// Q5_1 block dequantization — reference: dequantize_row_q5_1 (ggml-quants.c)
//
// Block layout (24 bytes per 32-element block):
//   [0..1]  d (FP16) scale
//   [2..3]  m (FP16) additive minimum
//   [4..7]  qh (uint32 LE) 5th bits
//   [8..23] qs 16 bytes nibbles
// ---------------------------------------------------------------------------
void dequant_q5_1_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw, m_raw;
    std::memcpy(&d_raw, raw + 0, 2);
    std::memcpy(&m_raw, raw + 2, 2);
    const float d = fp16_to_float(d_raw);
    const float m = fp16_to_float(m_raw);

    uint32_t qh;
    std::memcpy(&qh, raw + 4, 4);
    const uint8_t* qs = raw + 8;

    for (int j = 0; j < 16; ++j) {
        const uint8_t xh_0 = static_cast<uint8_t>(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10);

        const int x0 = (qs[j] & 0x0F) | xh_0;
        const int x1 = (qs[j] >> 4)   | xh_1;

        dst[j]      = x0 * d + m;
        dst[j + 16] = x1 * d + m;
    }
}

bool dequant_q5_1(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q5_1_BLOCK_SIZE, Q5_1_BLOCK_BYTES,
                            dequant_q5_1_block);
}

// ---------------------------------------------------------------------------
// Q8_0 block dequantization (32 elements, 34 bytes)
// Block: [d_fp16][q0..q31];  x[i] = d * q[i]
// ---------------------------------------------------------------------------
void dequant_q8_0_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw;
    std::memcpy(&d_raw, raw, 2);
    float d = fp16_to_float(d_raw);

    const int8_t* q = reinterpret_cast<const int8_t*>(raw + 2);
    for (int i = 0; i < Q8_0_BLOCK_SIZE; ++i) {
        dst[i] = d * static_cast<float>(q[i]);
    }
}

bool dequant_q8_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES,
                            dequant_q8_0_block);
}

namespace {
/// Normal and zero results only: callers pass scales of ordinary weight blocks.
uint16_t half_from_float(float f) noexcept {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    const uint32_t rounded = (static_cast<uint32_t>(exp) << 10 | ((b >> 13) & 0x3FFu)) + ((b >> 12) & 1u);
    return static_cast<uint16_t>(sign | std::min(rounded, 0x7BFFu));
}
} // namespace

void encode_q8_0(const float* src, uint8_t* raw, uint64_t n_elements) noexcept {
    for (uint64_t b = 0; b < n_elements / 32; ++b, src += 32, raw += Q8_0_BLOCK_BYTES) {
        float peak = 0.0f;
        for (int i = 0; i < 32; ++i) peak = std::max(peak, std::fabs(src[i]));
        const float d = peak / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h = half_from_float(d);
        std::memcpy(raw, &h, 2);
        for (int i = 0; i < 32; ++i) raw[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(src[i] * inv)));
    }
}

// ---------------------------------------------------------------------------
// Q2_K block dequantization — reference: dequantize_row_q2_K (ggml-quants.c)
//
// Block layout (84 bytes per 256-element block):
//   [0..15]  scales: 16 bytes — low 4 bits = scale, high 4 bits = min
//   [16..79] qs:     64 bytes — 2-bit quants (4 per byte)
//   [80..81] d    (FP16) super-block scale
//   [82..83] dmin (FP16) super-block min
// ---------------------------------------------------------------------------
void dequant_q2_k_block(const uint8_t* raw, float* dst) noexcept {
    const uint8_t* scales = raw + 0;
    const uint8_t* q      = raw + 16;
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw,    raw + 80, 2);
    std::memcpy(&dmin_raw, raw + 82, 2);
    const float d   = fp16_to_float(d_raw);
    const float min = fp16_to_float(dmin_raw);

    int is = 0;
    for (int n = 0; n < Q2K_BLOCK_SIZE; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            float dl = d * (sc & 0xF);
            float ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *dst++ = dl * static_cast<int8_t>((q[l] >> shift) & 3) - ml;
            }

            sc = scales[is++];
            dl = d * (sc & 0xF);
            ml = min * (sc >> 4);
            for (int l = 0; l < 16; ++l) {
                *dst++ = dl * static_cast<int8_t>((q[l + 16] >> shift) & 3) - ml;
            }

            shift += 2;
        }
        q += 32;
        (void)n;
    }
}

bool dequant_q2_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q2K_BLOCK_SIZE, Q2K_RAW_BLOCK_BYTES,
                            dequant_q2_k_block);
}

// ---------------------------------------------------------------------------
// Q3_K block dequantization — reference: dequantize_row_q3_K (ggml-quants.c)
//
// Block layout (110 bytes per 256-element block):
//   [0..31]   hmask: 1 high bit per element
//   [32..95]  qs: 2 low bits per element
//   [96..107] scales: 16 x 6-bit scales, interleaved-packed into 12 bytes
//   [108..109] d (FP16) super-scale
// ---------------------------------------------------------------------------
void dequant_q3k_block(const uint8_t* raw, float* dst) noexcept {
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;

    const uint8_t* hm = raw;          // hmask  [0..31]
    const uint8_t* q  = raw + 32;     // qs     [32..95]
    const uint8_t* sc_raw = raw + 96; // scales [96..107]
    uint16_t d_raw;
    std::memcpy(&d_raw, raw + 108, 2);
    const float d_all = fp16_to_float(d_raw);

    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, sc_raw, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    int is = 0;
    float dl;
    uint8_t m = 1;
    for (int n = 0; n < Q3K_BLOCK_SIZE; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *dst++ = dl * (static_cast<int8_t>((q[l + 0] >> shift) & 3)
                               - ((hm[l + 0] & m) ? 0 : 4));
            }

            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                *dst++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3)
                               - ((hm[l + 16] & m) ? 0 : 4));
            }

            shift += 2;
            m <<= 1;
        }
        q += 32;
        (void)n;
    }
}

bool dequant_q3k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q3K_BLOCK_SIZE, Q3K_RAW_BLOCK_BYTES,
                            dequant_q3k_block);
}

// ---------------------------------------------------------------------------
// Q4_K / Q5_K shared scale unpacking helper
// ---------------------------------------------------------------------------
static inline void get_scale_min_k4(int j, const uint8_t* q,
                                    uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j]     & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Q4_K block dequantization — reference: dequantize_row_q4_K (ggml-quants.c)
//
// Block layout (144 bytes per 256-element block):
//   [0..1]   d    (FP16): super-block scale
//   [2..3]   dmin (FP16): super-block min scale
//   [4..15]  scales: 8 x (6-bit scale, 6-bit min) pairs
//   [16..143] qs: 256 x 4-bit values
// ---------------------------------------------------------------------------
void dequant_q4k_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw,    raw + 0, 2);
    std::memcpy(&dmin_raw, raw + 2, 2);
    const float d   = fp16_to_float(d_raw);
    const float min = fp16_to_float(dmin_raw);

    const uint8_t* scales = raw + 4;
    const uint8_t* q      = raw + 16;

    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < Q4K_BLOCK_SIZE; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) *dst++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *dst++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

bool dequant_q4k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q4K_BLOCK_SIZE, Q4K_RAW_BLOCK_BYTES,
                            dequant_q4k_block);
}

// ---------------------------------------------------------------------------
// Q5_K block dequantization — reference: dequantize_row_q5_K (ggml-quants.c)
//
// Block layout (176 bytes per 256-element block):
//   [0..1]   d    (FP16): super-block scale
//   [2..3]   dmin (FP16): super-block min scale
//   [4..15]  scales: 8 x (6-bit scale, 6-bit min) pairs
//   [16..47] qh: 32 bytes — 5th bit per element
//   [48..175] qs: 128 bytes — low 4 bits per element
// ---------------------------------------------------------------------------
void dequant_q5_k_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw, dmin_raw;
    std::memcpy(&d_raw,    raw + 0, 2);
    std::memcpy(&dmin_raw, raw + 2, 2);
    const float d   = fp16_to_float(d_raw);
    const float min = fp16_to_float(dmin_raw);

    const uint8_t* scales = raw + 4;
    const uint8_t* qh     = raw + 16;
    const uint8_t* ql     = raw + 48;

    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < Q5K_BLOCK_SIZE; j += 64) {
        get_scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc;
        const float m1 = min * m;
        get_scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc;
        const float m2 = min * m;
        for (int l = 0; l < 32; ++l) {
            *dst++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            *dst++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

bool dequant_q5_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q5K_BLOCK_SIZE, Q5K_RAW_BLOCK_BYTES,
                            dequant_q5_k_block);
}

// ---------------------------------------------------------------------------
// Q6_K block dequantization — reference: dequantize_row_q6_K (ggml-quants.c)
//
// Block layout (210 bytes per 256-element block):
//   [0..127]   ql: lower 4 bits of each quant
//   [128..191] qh: upper 2 bits of each quant (2 bits per element)
//   [192..207] scales: 16 x INT8 sub-block scales (signed, 8-bit)
//   [208..209] d (FP16) super-scale
// ---------------------------------------------------------------------------
void dequant_q6_k_block(const uint8_t* raw, float* dst) noexcept {
    const uint8_t* ql = raw;            // [0..127]
    const uint8_t* qh = raw + 128;      // [128..191]
    const int8_t*  sc = reinterpret_cast<const int8_t*>(raw + 192); // [192..207]
    uint16_t d_raw;
    std::memcpy(&d_raw, raw + 208, 2);
    const float d = fp16_to_float(d_raw);

    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            dst[l + 0]   = d * sc[is + 0] * q1;
            dst[l + 32]  = d * sc[is + 2] * q2;
            dst[l + 64]  = d * sc[is + 4] * q3;
            dst[l + 96]  = d * sc[is + 6] * q4;
        }
        dst += 128;
        ql  += 64;
        qh  += 32;
        sc  += 8;
    }
}

bool dequant_q6_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q6K_BLOCK_SIZE, Q6K_RAW_BLOCK_BYTES,
                            dequant_q6_k_block);
}

// ---------------------------------------------------------------------------
// Q8_K block dequantization — reference: dequantize_row_q8_K (ggml-quants.c)
//
// Block layout (292 bytes per 256-element block):
//   [0..3]     d     (FP32): block scale
//   [4..259]   qs    (256 x INT8): quantized values
//   [260..291] bsums (16 x INT16): sub-block sums (not needed for dequant)
// ---------------------------------------------------------------------------
void dequant_q8_k_block(const uint8_t* raw, float* dst) noexcept {
    float d;
    std::memcpy(&d, raw, 4);
    const int8_t* qs = reinterpret_cast<const int8_t*>(raw + 4);
    for (int j = 0; j < Q8K_BLOCK_SIZE; ++j) {
        dst[j] = d * static_cast<float>(qs[j]);
    }
}

bool dequant_q8_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            Q8K_BLOCK_SIZE, Q8K_RAW_BLOCK_BYTES,
                            dequant_q8_k_block);
}

// ---------------------------------------------------------------------------
// IQ4_NL / IQ4_XS lookup table (ggml-common.h: kvalues_iq4nl)
// ---------------------------------------------------------------------------
static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// ---------------------------------------------------------------------------
// IQ4_NL block dequantization — reference: dequantize_row_iq4_nl (ggml-quants.c)
//
// Block layout (18 bytes per 32-element block):
//   [0..1]   d  (FP16) scale
//   [2..17]  qs 16 bytes: low nibble -> element j, high nibble -> element j+16
// ---------------------------------------------------------------------------
void dequant_iq4_nl_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw;
    std::memcpy(&d_raw, raw, 2);
    const float d = fp16_to_float(d_raw);
    const uint8_t* qs = raw + 2;

    for (int j = 0; j < IQ4NL_BLOCK_SIZE / 2; ++j) {
        dst[j + 0]  = d * static_cast<float>(kValuesIQ4NL[qs[j] & 0x0F]);
        dst[j + 16] = d * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
    }
}

bool dequant_iq4_nl(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            IQ4NL_BLOCK_SIZE, IQ4NL_RAW_BLOCK_BYTES,
                            dequant_iq4_nl_block);
}

// ---------------------------------------------------------------------------
// IQ4_XS block dequantization — reference: dequantize_row_iq4_xs (ggml-quants.c)
//
// Block layout (136 bytes per 256-element block):
//   [0..1]    d        (FP16) super-scale
//   [2..3]    scales_h (uint16 LE): 2 high bits per sub-block (8 x 2 = 16 bits)
//   [4..7]    scales_l (uint8[4]):  4 low bits per sub-block (8 nibbles)
//   [8..135]  qs       (uint8[128]): 8 sub-blocks x 16 bytes -> 256 4-bit indices
// ---------------------------------------------------------------------------
void dequant_iq4_xs_block(const uint8_t* raw, float* dst) noexcept {
    uint16_t d_raw, scales_h;
    std::memcpy(&d_raw,    raw + 0, 2);
    std::memcpy(&scales_h, raw + 2, 2);
    const float    d        = fp16_to_float(d_raw);
    const uint8_t* scales_l = raw + 4;
    const uint8_t* qs       = raw + 8;

    for (int ib = 0; ib < IQ4XS_BLOCK_SIZE / 32; ++ib) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                     | (((scales_h >> (2 * ib)) & 0x03) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            dst[j + 0]  = dl * static_cast<float>(kValuesIQ4NL[qs[j] & 0x0F]);
            dst[j + 16] = dl * static_cast<float>(kValuesIQ4NL[qs[j] >> 4]);
        }
        dst += 32;
        qs  += 16;
    }
}

bool dequant_iq4_xs(const void* raw_data, float* dst, uint64_t n_elements) noexcept {
    return parallel_dequant(raw_data, dst, n_elements,
                            IQ4XS_BLOCK_SIZE, IQ4XS_RAW_BLOCK_BYTES,
                            dequant_iq4_xs_block);
}

// ---------------------------------------------------------------------------
// Direct row dequantizer (single token / row, no thread-pool spawn overhead)
// ---------------------------------------------------------------------------
bool dequant_row(GGMLType type, const void* raw_row,
                 float* dst, uint32_t n_cols) noexcept {
    if (!raw_row || !dst || n_cols == 0) return false;
    const uint32_t bs = ggml_type_block_size(type);
    const uint32_t bb = ggml_type_block_bytes(type);
    if (bs == 0 || (n_cols % bs) != 0) return false;

    const uint8_t* src = static_cast<const uint8_t*>(raw_row);
    const uint32_t nb  = n_cols / bs;

    switch (type) {
        case GGMLType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n_cols) * sizeof(float));
            return true;
        case GGMLType::F16: {
            const uint16_t* s16 = static_cast<const uint16_t*>(raw_row);
            for (uint32_t i = 0; i < n_cols; ++i) dst[i] = fp16_to_float(s16[i]);
            return true;
        }
        case GGMLType::Q4_0:
            for (uint32_t b = 0; b < nb; ++b) dequant_q4_0_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q4_1:
            for (uint32_t b = 0; b < nb; ++b) dequant_q4_1_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q5_0:
            for (uint32_t b = 0; b < nb; ++b) dequant_q5_0_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q5_1:
            for (uint32_t b = 0; b < nb; ++b) dequant_q5_1_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q8_0:
            for (uint32_t b = 0; b < nb; ++b) dequant_q8_0_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q2_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q2_k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q3_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q3k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q4_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q4k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q5_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q5_k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q6_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q6_k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::Q8_K:
            for (uint32_t b = 0; b < nb; ++b) dequant_q8_k_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::IQ4_NL:
            for (uint32_t b = 0; b < nb; ++b) dequant_iq4_nl_block(src + b * bb, dst + b * bs);
            return true;
        case GGMLType::IQ4_XS:
            for (uint32_t b = 0; b < nb; ++b) dequant_iq4_xs_block(src + b * bb, dst + b * bs);
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Direct quantized row dot product: dot(dequant(raw_row), x)
// Avoids intermediate heap buffers by operating directly on quantized blocks.
// ---------------------------------------------------------------------------
float dot_quant_row(GGMLType type, const void* raw_row,
                    const float* x, uint32_t n_cols) noexcept {
    if (!raw_row || !x || n_cols == 0) return 0.0f;
    const uint8_t* src = static_cast<const uint8_t*>(raw_row);

    switch (type) {
        case GGMLType::F32: {
            const float* w = static_cast<const float*>(raw_row);
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            uint32_t k = 0;
            for (; k + 8 <= n_cols; k += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(w + k),     vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vld1q_f32(w + k + 4), vld1q_f32(x + k + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(a0, a1));
            for (; k < n_cols; ++k) acc += w[k] * x[k];
            return acc;
#else
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            uint32_t k = 0;
            for (; k + 4 <= n_cols; k += 4) {
                s0 += w[k + 0] * x[k + 0];
                s1 += w[k + 1] * x[k + 1];
                s2 += w[k + 2] * x[k + 2];
                s3 += w[k + 3] * x[k + 3];
            }
            float acc = (s0 + s1) + (s2 + s3);
            for (; k < n_cols; ++k) acc += w[k] * x[k];
            return acc;
#endif
        }
        case GGMLType::F16: {
            const uint16_t* w = static_cast<const uint16_t*>(raw_row);
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            uint32_t k = 0;
            for (; k + 8 <= n_cols; k += 8) {
                float16x8_t hw = vld1q_f16(reinterpret_cast<const __fp16*>(w + k));
                a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(hw)),  vld1q_f32(x + k));
                a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(hw)), vld1q_f32(x + k + 4));
            }
            float acc = vaddvq_f32(vaddq_f32(a0, a1));
            for (; k < n_cols; ++k) acc += fp16_to_float(w[k]) * x[k];
            return acc;
#else
            float acc = 0.0f;
            for (uint32_t k = 0; k < n_cols; ++k) {
                acc += fp16_to_float(w[k]) * x[k];
            }
            return acc;
#endif
        }
        case GGMLType::Q4_0: {
            const uint32_t nb = n_cols / Q4_0_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q4_0_BLOCK_BYTES;
                uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
                const float d = fp16_to_float(d_raw);
                const uint8_t* qs = blk + 2;
                const float* xb = x + b * Q4_0_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    const int v0 = (qs[j] & 0x0F) - 8;
                    const int v1 = (qs[j] >> 4)   - 8;
                    bsum += static_cast<float>(v0) * xb[j] + static_cast<float>(v1) * xb[j + 16];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::Q8_0: {
            const uint32_t nb = n_cols / Q8_0_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q8_0_BLOCK_BYTES;
                uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
                const float d = fp16_to_float(d_raw);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float* xb = x + b * Q8_0_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    bsum += static_cast<float>(qs[j]) * xb[j];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::IQ4_NL: {
            const uint32_t nb = n_cols / IQ4NL_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * IQ4NL_RAW_BLOCK_BYTES;
                uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
                const float d = fp16_to_float(d_raw);
                const uint8_t* qs = blk + 2;
                const float* xb = x + b * IQ4NL_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    bsum += static_cast<float>(kValuesIQ4NL[qs[j] & 0x0F]) * xb[j]
                          + static_cast<float>(kValuesIQ4NL[qs[j] >> 4])   * xb[j + 16];
                }
                sum += d * bsum;
            }
            return sum;
        }
        case GGMLType::IQ4_XS: {
            const uint32_t nb = n_cols / IQ4XS_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * IQ4XS_RAW_BLOCK_BYTES;
                uint16_t d_raw, scales_h;
                std::memcpy(&d_raw,    blk + 0, 2);
                std::memcpy(&scales_h, blk + 2, 2);
                const float d = fp16_to_float(d_raw);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs       = blk + 8;
                const float*   xb       = x + b * IQ4XS_BLOCK_SIZE;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                                 | (((scales_h >> (2 * ib)) & 0x03) << 4);
                    const float dl = d * static_cast<float>(ls - 32);
                    float ssum = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        ssum += static_cast<float>(kValuesIQ4NL[qs[j] & 0x0F]) * xb[j]
                              + static_cast<float>(kValuesIQ4NL[qs[j] >> 4])   * xb[j + 16];
                    }
                    sum += dl * ssum;
                    qs += 16;
                    xb += 32;
                }
            }
            return sum;
        }
        case GGMLType::Q4_K: {
            const uint32_t nb = n_cols / Q4K_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q4K_RAW_BLOCK_BYTES;
                uint16_t d_raw, dmin_raw;
                std::memcpy(&d_raw,    blk + 0, 2);
                std::memcpy(&dmin_raw, blk + 2, 2);
                const float d   = fp16_to_float(d_raw);
                const float min = fp16_to_float(dmin_raw);
                const uint8_t* scales = blk + 4;
                const uint8_t* q      = blk + 16;
                const float*   xb     = x + b * Q4K_BLOCK_SIZE;
                int is = 0;
                uint8_t sc, m;
                for (int j = 0; j < Q4K_BLOCK_SIZE; j += 64) {
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc;
                    const float m1 = min * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc;
                    const float m2 = min * m;
                    float s1 = 0.0f, s1x = 0.0f, s2 = 0.0f, s2x = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        s1  += static_cast<float>(q[l] & 0xF) * xb[l];
                        s1x += xb[l];
                        s2  += static_cast<float>(q[l] >> 4)  * xb[l + 32];
                        s2x += xb[l + 32];
                    }
                    sum += d1 * s1 - m1 * s1x + d2 * s2 - m2 * s2x;
                    q  += 32;
                    xb += 64;
                    is += 2;
                }
            }
            return sum;
        }
        case GGMLType::Q5_K: {
            const uint32_t nb = n_cols / Q5K_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q5K_RAW_BLOCK_BYTES;
                uint16_t d_raw, dmin_raw;
                std::memcpy(&d_raw,    blk + 0, 2);
                std::memcpy(&dmin_raw, blk + 2, 2);
                const float d   = fp16_to_float(d_raw);
                const float min = fp16_to_float(dmin_raw);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh     = blk + 16;
                const uint8_t* ql     = blk + 48;
                const float*   xb     = x + b * Q5K_BLOCK_SIZE;
                int is = 0;
                uint8_t sc, m;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < Q5K_BLOCK_SIZE; j += 64) {
                    get_scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc;
                    const float m1 = min * m;
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc;
                    const float m2 = min * m;
                    float s1 = 0.0f, s1x = 0.0f, s2 = 0.0f, s2x = 0.0f;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t v1 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                        const uint8_t v2 = (ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
                        s1  += static_cast<float>(v1) * xb[l];
                        s1x += xb[l];
                        s2  += static_cast<float>(v2) * xb[l + 32];
                        s2x += xb[l + 32];
                    }
                    sum += d1 * s1 - m1 * s1x + d2 * s2 - m2 * s2x;
                    ql += 32;
                    xb += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return sum;
        }
        case GGMLType::Q6_K: {
            const uint32_t nb = n_cols / Q6K_BLOCK_SIZE;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q6K_RAW_BLOCK_BYTES;
                const uint8_t* ql  = blk;
                const uint8_t* qh  = blk + 128;
                const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t d_raw; std::memcpy(&d_raw, blk + 208, 2);
                const float d = fp16_to_float(d_raw);
                const float* xb = x + b * Q6K_BLOCK_SIZE;
                float bsum = 0.0f;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        bsum += static_cast<float>(sc[is + 0] * q1) * xb[l + 0]
                              + static_cast<float>(sc[is + 2] * q2) * xb[l + 32]
                              + static_cast<float>(sc[is + 4] * q3) * xb[l + 64]
                              + static_cast<float>(sc[is + 6] * q4) * xb[l + 96];
                    }
                    xb += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
                sum += d * bsum;
            }
            return sum;
        }
        default: {
            const uint32_t bs = ggml_type_block_size(type);
            const uint32_t bb = ggml_type_block_bytes(type);
            if (bs == 0 || bs > 256 || (n_cols % bs) != 0) return 0.0f;
            float tmp[256];
            const uint32_t nb = n_cols / bs;
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                if (!dequant_row(type, src + b * bb, tmp, bs)) return 0.0f;
                const float* xb = x + b * bs;
                for (uint32_t j = 0; j < bs; ++j) sum += tmp[j] * xb[j];
            }
            return sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 39: Pre-quantized Q8_0 / Q8_K activation quantization & SIMD dot ops
// ---------------------------------------------------------------------------
bool quant_supports_q8_dot(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::Q8_0:
        case GGMLType::IQ4_NL:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool quant_uses_q8_k_dot(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::IQ4_XS:
            return true;
        default:
            return false;
    }
}

namespace {

[[maybe_unused]] inline int32_t dot_i8_32_scalar(const int8_t* a, const int8_t* b) noexcept {
    int32_t acc = 0;
    for (int i = 0; i < 32; ++i) acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return acc;
}

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
inline int32_t hsum_s32(int32x4_t v) noexcept { return vaddvq_s32(v); }

inline int32x4_t dot_i8x16_acc(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a),  vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vpaddlq_s16(vaddq_s16(p0, p1)));
#endif
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
// Keep all AVX2/AVX-512 helpers strictly noinline so MSVC/GCC/Clang never hoist
// VEX/EVEX instructions into callers on CPUs without those ISA extensions.
#if defined(_MSC_VER)
#define AGR_AVX2_FN   __declspec(noinline)
#define AGR_AVX512_FN __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define AGR_AVX2_FN   __attribute__((noinline, target("avx2,fma")))
#define AGR_AVX512_FN __attribute__((noinline, target("avx512f,avx512bw")))
#else
#define AGR_AVX2_FN
#define AGR_AVX512_FN
#endif

static inline const CPUInfo& cachedX86CpuInfo() noexcept {
    static const CPUInfo kCpu = CPUDetector::detect();
    return kCpu;
}

inline bool cpuHasAvx2Fma() noexcept {
    const auto& c = cachedX86CpuInfo();
    return c.has_avx2 && c.has_fma;
}

inline bool cpuHasAvx512Bw() noexcept {
    const auto& c = cachedX86CpuInfo();
    return c.has_avx512f && c.has_avx512bw;
}

AGR_AVX2_FN
inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

AGR_AVX2_FN
inline int32_t dot_i8_32_avx2(const int8_t* a, const int8_t* b) noexcept {
    const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
    const __m256i ax = _mm256_sign_epi8(va, va);
    const __m256i sy = _mm256_sign_epi8(vb, va);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum_epi32_avx2(p32);
}

AGR_AVX512_FN
inline int32_t dot_i8_64_avx512bw(const int8_t* a, const int8_t* b) noexcept {
    // Manual sign-magnitude transform (no AVX512_VNNI required; uses only F+BW).
    const __m512i va = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(a));
    const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(b));
    const __mmask64 neg_mask = _mm512_cmpgt_epi8_mask(_mm512_setzero_si512(), va);
    const __m512i ax = _mm512_mask_sub_epi8(va, neg_mask, _mm512_setzero_si512(), va);
    const __m512i sy = _mm512_mask_sub_epi8(vb, neg_mask, _mm512_setzero_si512(), vb);
    const __m512i p16 = _mm512_maddubs_epi16(ax, sy);
    const __m512i p32 = _mm512_madd_epi16(p16, _mm512_set1_epi16(1));
    const __m256i lo256 = _mm512_castsi512_si256(p32);
    const __m256i hi256 = _mm512_extracti32x8_epi32(p32, 1);
    const __m256i s256 = _mm256_add_epi32(lo256, hi256);
    __m128i lo = _mm256_castsi256_si128(s256);
    __m128i hi = _mm256_extracti128_si256(s256, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_hadd_epi32(lo, lo);
    lo = _mm_hadd_epi32(lo, lo);
    return _mm_cvtsi128_si32(lo);
}

AGR_AVX2_FN
inline int32_t dot_i8_32_runtime(const int8_t* a, const int8_t* b) noexcept {
    return dot_i8_32_avx2(a, b);
}

AGR_AVX2_FN
inline float dot_q8_0_q8_0_avx2(const uint8_t* raw_row, const BlockQ8_0* y, uint32_t nb) noexcept {
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw_row + b * Q8_0_BLOCK_BYTES;
        uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
        const float d = fp16_to_float(d_raw);
        sum += d * y[b].d * static_cast<float>(dot_i8_32_avx2(reinterpret_cast<const int8_t*>(blk + 2), y[b].qs));
    }
    return sum;
}

AGR_AVX2_FN
inline float dot_iq4_xs_q8_K_avx2(const uint8_t* raw_row, const BlockQ8_K* y, uint32_t nb) noexcept {
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
    const __m256i lut = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask = _mm256_set1_epi8(0x0F);
    float sum = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw_row + b * IQ4XS_RAW_BLOCK_BYTES;
        uint16_t d_raw, scales_h;
        std::memcpy(&d_raw, blk, 2);
        std::memcpy(&scales_h, blk + 2, 2);
        const float d = fp16_to_float(d_raw) * y[b].d;
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        int32_t bsum = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                         | (((scales_h >> (2 * ib)) & 0x03) << 4);
            const __m128i qraw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            const __m128i qhi = _mm_srli_epi16(qraw, 4);
            const __m256i qpair = _mm256_inserti128_si256(_mm256_castsi128_si256(qraw), qhi, 1);
            const __m256i w = _mm256_shuffle_epi8(lut, _mm256_and_si256(qpair, mask));
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs + ib * 32));
            const __m256i ax = _mm256_sign_epi8(w, w);
            const __m256i sy = _mm256_sign_epi8(xv, w);
            const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
            bsum += (ls - 32) * hsum_epi32_avx2(p32);
        }
        sum += d * static_cast<float>(bsum);
    }
    return sum;
}

AGR_AVX2_FN
inline void quantize_row_q8_0_avx2(const float* x, BlockQ8_0* y, uint32_t nb) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);
        for (int i = 0; i < 32; i += 16) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), vid));
            __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i q8 = _mm_packs_epi16(s0, s1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[b].qs + i), q8);
        }
        y[b].sum = 0;
        for (int i = 0; i < 32; ++i) y[b].sum += y[b].qs[i];
    }
}

AGR_AVX2_FN
inline void quantize_row_q8_K_avx2(const float* x, BlockQ8_K* y, uint32_t nb) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        const float amax = _mm_cvtss_f32(m128);
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            std::memset(y[b].qs, 0, 256);
            std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[b].d = 1.0f / iscale;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < 16; ++j) {
            const float* xp = xb + j * 16;
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp), vis));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xp + 8), vis));
            __m128i s0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i s1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i q8 = _mm_packs_epi16(s0, s1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[b].qs + j * 16), q8);
            __m128i lo16 = _mm_cvtepi8_epi16(q8);
            __m128i hi16 = _mm_cvtepi8_epi16(_mm_srli_si128(q8, 8));
            __m128i sum16 = _mm_add_epi16(lo16, hi16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            sum16 = _mm_hadd_epi16(sum16, sum16);
            y[b].bsums[j] = static_cast<int16_t>(_mm_extract_epi16(sum16, 0));
        }
    }
}

inline int32_t dot_i8_32_x86(const int8_t* a, const int8_t* b) noexcept {
    if (cpuHasAvx2Fma()) return dot_i8_32_runtime(a, b);
    int32_t s = 0;
    for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    return s;
}
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
/// A half-precision number, converted by the processor instead of by fp16_to_float().
inline float half_at(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(v))), 0);
}

/// dot_legacy_q8 for a token count fixed at compile time, which keeps every accumulator in a register.
template <GGMLType T, uint32_t N>
void dot_legacy_neon(const uint8_t* src, const void* const* acts, uint32_t nb, float* out) noexcept {
    constexpr bool kMin  = T == GGMLType::Q4_1 || T == GGMLType::Q5_1;
    constexpr bool kFive = T == GGMLType::Q5_0 || T == GGMLType::Q5_1;
    constexpr bool kByte = T == GGMLType::Q8_0;
    constexpr uint32_t kHead  = kMin ? 4u : 2u;
    constexpr uint32_t kBytes = kHead + (kFive ? 4u : 0u) + (kByte ? 32u : 16u);
    constexpr int kOffset = T == GGMLType::Q5_0 ? 16 : T == GGMLType::Q4_0 ? 8 : 0;
    static const uint8_t kBits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    static const uint8_t kSpread[32] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    const uint8x16_t low = vdupq_n_u8(0x0F), sixteen = vdupq_n_u8(0x10), bits = vld1q_u8(kBits);
    const uint8x16_t spread0 = vld1q_u8(kSpread), spread1 = vld1q_u8(kSpread + 16);
    const int8x16_t off = vdupq_n_s8(kOffset);
    const BlockQ8_0* y[N];
    // Four sums in turn, so consecutive blocks do not wait for each other.
    constexpr uint32_t kSums = 4;
    float32x4_t sums[kSums][N];
    float mins_[kSums][N];
    for (uint32_t t = 0; t < N; ++t) {
        y[t] = static_cast<const BlockQ8_0*>(acts[t]);
        for (uint32_t k = 0; k < kSums; ++k) {
            sums[k][t] = vdupq_n_f32(0.0f);
            mins_[k][t] = 0.0f;
        }
    }
    const auto block = [&](uint32_t b, float32x4_t* acc, float* mins) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBytes;
        const float d = half_at(blk), m = kMin ? half_at(blk + 2) : 0.0f;
        const uint8x16_t q = vld1q_u8(blk + kBytes - 16);
        uint8x16_t lo = kByte ? vld1q_u8(blk + kHead) : vandq_u8(q, low), hi = kByte ? q : vshrq_n_u8(q, 4);
        if (kFive) {
            uint32_t h;
            std::memcpy(&h, blk + kHead, 4);
            const uint8x16_t high = vreinterpretq_u8_u32(vdupq_n_u32(h));
            lo = vorrq_u8(lo, vandq_u8(vtstq_u8(vqtbl1q_u8(high, spread0), bits), sixteen));
            hi = vorrq_u8(hi, vandq_u8(vtstq_u8(vqtbl1q_u8(high, spread1), bits), sixteen));
        }
        int8x16_t w0 = vreinterpretq_s8_u8(lo), w1 = vreinterpretq_s8_u8(hi);
        if (kOffset != 0) {
            w0 = vsubq_s8(w0, off);
            w1 = vsubq_s8(w1, off);
        }
        for (uint32_t t = 0; t < N; ++t) {
            const BlockQ8_0& a = y[t][b];
            const int32x4_t s = dot_i8x16_acc(dot_i8x16_acc(vdupq_n_s32(0), w0, vld1q_s8(a.qs)), w1, vld1q_s8(a.qs + 16));
            acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(s), d * a.d);
            if (kMin) mins[t] += m * a.d * static_cast<float>(a.sum);
        }
    };
    uint32_t b = 0;
    for (; b + kSums <= nb; b += kSums) {
        block(b, sums[0], mins_[0]);
        block(b + 1, sums[1], mins_[1]);
        block(b + 2, sums[2], mins_[2]);
        block(b + 3, sums[3], mins_[3]);
    }
    for (; b < nb; ++b) block(b, sums[b % kSums], mins_[b % kSums]);
    for (uint32_t t = 0; t < N; ++t) {
        out[t] = vaddvq_f32(vaddq_f32(vaddq_f32(sums[0][t], sums[1][t]), vaddq_f32(sums[2][t], sums[3][t])));
        if (kMin) out[t] += (mins_[0][t] + mins_[1][t]) + (mins_[2][t] + mins_[3][t]);
    }
}

/// The eight 6-bit scales and minimums of a Q4_K or Q5_K block: 12 bytes to 16, without a loop. Both halves are put
/// together before they go to a vector register; inserting parts there made every block wait for the one before.
inline uint8x16_t scales_mins_k4(const uint8_t* packed) noexcept {
    constexpr uint64_t kSix = 0x3f3f3f3f, kFour = 0x0f0f0f0f, kTwo = 0x03030303;
    uint32_t in[3];
    std::memcpy(in, packed, 12);
    const uint64_t scales = (in[0] & kSix) | (((in[2] & kFour) | (((in[0] >> 6) & kTwo) << 4)) << 32);
    const uint64_t mins = (in[1] & kSix) | ((((in[2] >> 4) & kFour) | (((in[1] >> 6) & kTwo) << 4)) << 32);
    return vcombine_u8(vcreate_u8(scales), vcreate_u8(mins));
}

/// Widens eight scales to two vectors of four. The empty statement keeps the compiler from widening every scale on its own
/// again right before the multiplication, which costs two instructions each.
inline void widen(int16x8_t v, int32x4_t& a, int32x4_t& b) noexcept {
    a = vmovl_s16(vget_low_s16(v));
    b = vmovl_high_s16(v);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+w"(a), "+w"(b));
#endif
}

/// The formats with blocks of 256 weights against BlockQ8_K activations, for a token count fixed at compile time.
/// Everything inside a block is exact integer arithmetic, so the order of the additions does not matter.
template <GGMLType T, uint32_t N>
void dot_super_neon(const uint8_t* src, const void* const* acts, uint32_t nb, float* out) noexcept {
    constexpr bool kMin = T == GGMLType::Q4_K || T == GGMLType::Q5_K;
    constexpr uint32_t kBytes = T == GGMLType::Q4_K ? Q4K_RAW_BLOCK_BYTES : T == GGMLType::Q5_K ? Q5K_RAW_BLOCK_BYTES
                              : T == GGMLType::Q6_K ? Q6K_RAW_BLOCK_BYTES : IQ4XS_RAW_BLOCK_BYTES;
    const uint8x16_t low = vdupq_n_u8(0x0F);
    const int8x16_t table = vld1q_s8(kValuesIQ4NL);
    for (uint32_t b = 0; b < nb; ++b, src += kBytes) {
        const BlockQ8_K* y[N];
        // Four sums per token, so that consecutive groups do not wait for each other.
        int32x4_t sum[N][4];
        int32_t mins[N] = {};
        for (uint32_t t = 0; t < N; ++t) {
            y[t] = static_cast<const BlockQ8_K*>(acts[t]) + b;
            sum[t][0] = sum[t][1] = sum[t][2] = sum[t][3] = vdupq_n_s32(0);
        }
        /// Adds 32 weights, group `G`, times the scale in lane G % 4.
        const auto group = [&](auto at, int8x16_t w0, int8x16_t w1, int32x4_t scale) {
                constexpr int G = decltype(at)::value;
            for (uint32_t t = 0; t < N; ++t) {
                const int8_t* x = y[t]->qs + G * 32;
                const int32x4_t s = dot_i8x16_acc(dot_i8x16_acc(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x + 16));
                sum[t][G % 4] = vmlaq_laneq_s32(sum[t][G % 4], s, scale, G % 4);
            }
        };
        float d, dm = 0.0f;
        if constexpr (T == GGMLType::Q6_K) {
            d = half_at(src + 208);
            const int16x8_t s0 = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t*>(src + 192)));
            const int16x8_t s1 = vmovl_s8(vld1_s8(reinterpret_cast<const int8_t*>(src + 200)));
            int32x4_t scale[4];
            widen(s0, scale[0], scale[1]);
            widen(s1, scale[2], scale[3]);
            // The weights are stored 32 too high. Instead of lowering each, take 32 * scale * (sum of 16 values) off the result.
            for (uint32_t t = 0; t < N; ++t) {
                const int16x8_t x0 = vld1q_s16(y[t]->bsums), x1 = vld1q_s16(y[t]->bsums + 8);
                const int32x4_t low_ = vmlal_s16(vmull_s16(vget_low_s16(s0), vget_low_s16(x0)), vget_low_s16(s1), vget_low_s16(x1));
                mins[t] = vaddvq_s32(vmlal_high_s16(vmlal_high_s16(low_, s0, x0), s1, x1));
            }
            const uint8x16_t two = vdupq_n_u8(0x30);
            /// 16 weights with a scale of their own.
            const auto add = [&](auto at, uint8x16_t q) {
                constexpr int G = decltype(at)::value;
                const int8x16_t w = vreinterpretq_s8_u8(q);
                for (uint32_t t = 0; t < N; ++t) {
                    sum[t][G % 4] = vmlaq_laneq_s32(sum[t][G % 4], dot_i8x16_acc(vdupq_n_s32(0), w, vld1q_s8(y[t]->qs + G * 16)), scale[G / 4], G % 4);
                }
            };
            const auto part = [&](auto at) {
                constexpr int H = decltype(at)::value;
                const uint8x16_t l0 = vld1q_u8(src + H * 64), l1 = vld1q_u8(src + H * 64 + 16);
                const uint8x16_t l2 = vld1q_u8(src + H * 64 + 32), l3 = vld1q_u8(src + H * 64 + 48);
                const uint8x16_t h0 = vld1q_u8(src + 128 + H * 32), h1 = vld1q_u8(src + 128 + H * 32 + 16);
                add(std::integral_constant<int, H * 8 + 0>{}, vorrq_u8(vandq_u8(l0, low), vandq_u8(vshlq_n_u8(h0, 4), two)));
                add(std::integral_constant<int, H * 8 + 1>{}, vorrq_u8(vandq_u8(l1, low), vandq_u8(vshlq_n_u8(h1, 4), two)));
                add(std::integral_constant<int, H * 8 + 2>{}, vorrq_u8(vandq_u8(l2, low), vandq_u8(vshlq_n_u8(h0, 2), two)));
                add(std::integral_constant<int, H * 8 + 3>{}, vorrq_u8(vandq_u8(l3, low), vandq_u8(vshlq_n_u8(h1, 2), two)));
                add(std::integral_constant<int, H * 8 + 4>{}, vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h0, two)));
                add(std::integral_constant<int, H * 8 + 5>{}, vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(h1, two)));
                add(std::integral_constant<int, H * 8 + 6>{}, vorrq_u8(vshrq_n_u8(l2, 4), vandq_u8(vshrq_n_u8(h0, 2), two)));
                add(std::integral_constant<int, H * 8 + 7>{}, vorrq_u8(vshrq_n_u8(l3, 4), vandq_u8(vshrq_n_u8(h1, 2), two)));
            };
            part(std::integral_constant<int, 0>{});
            part(std::integral_constant<int, 1>{});
        } else if constexpr (T == GGMLType::IQ4_XS) {
            d = half_at(src);
            uint16_t high;
            uint32_t lows;
            std::memcpy(&high, src + 2, 2);
            std::memcpy(&lows, src + 4, 4);
            static const int16_t kShift[8] = {0, -2, -4, -6, -8, -10, -12, -14};
            const uint8x8_t packed = vreinterpret_u8_u32(vdup_n_u32(lows));
            const uint8x8_t nibbles = vzip1_u8(vand_u8(packed, vdup_n_u8(15)), vshr_n_u8(packed, 4));
            const uint16x8_t top = vandq_u16(vshlq_u16(vdupq_n_u16(high), vld1q_s16(kShift)), vdupq_n_u16(3));
            const int16x8_t ls = vsubq_s16(vreinterpretq_s16_u16(vorrq_u16(vmovl_u8(nibbles), vshlq_n_u16(top, 4))), vdupq_n_s16(32));
            int32x4_t s0, s1;
            widen(ls, s0, s1);
            const auto part = [&](auto at, int32x4_t scale) {
                constexpr int G = decltype(at)::value;
                const uint8x16_t q = vld1q_u8(src + 8 + G * 16);
                group(at, vqtbl1q_s8(table, vandq_u8(q, low)), vqtbl1q_s8(table, vshrq_n_u8(q, 4)), scale);
            };
            part(std::integral_constant<int, 0>{}, s0);
            part(std::integral_constant<int, 1>{}, s0);
            part(std::integral_constant<int, 2>{}, s0);
            part(std::integral_constant<int, 3>{}, s0);
            part(std::integral_constant<int, 4>{}, s1);
            part(std::integral_constant<int, 5>{}, s1);
            part(std::integral_constant<int, 6>{}, s1);
            part(std::integral_constant<int, 7>{}, s1);
        } else {
            d = half_at(src);
            dm = half_at(src + 2);
            const uint8x16_t sm = scales_mins_k4(src + 4);
            const int16x8_t mn = vreinterpretq_s16_u16(vmovl_high_u8(sm));
            int32x4_t s0, s1;
            widen(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(sm))), s0, s1);
            for (uint32_t t = 0; t < N; ++t) {
                const int16x8_t x = vpaddq_s16(vld1q_s16(y[t]->bsums), vld1q_s16(y[t]->bsums + 8));
                mins[t] = vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(mn), vget_low_s16(x)), mn, x));
            }
            const uint8x16_t sixteen = vdupq_n_u8(16);
            uint8x16_t h0{}, h1{};
            if constexpr (T == GGMLType::Q5_K) {
                h0 = vld1q_u8(src + 16);
                h1 = vld1q_u8(src + 32);
            }
            const auto part = [&](auto at, int32x4_t scale) {
                constexpr int G = decltype(at)::value;
                const uint8_t* q = src + (T == GGMLType::Q5_K ? 48 : 16) + G * 32;
                const uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
                uint8x16_t a0 = vandq_u8(q0, low), a1 = vandq_u8(q1, low), b0 = vshrq_n_u8(q0, 4), b1 = vshrq_n_u8(q1, 4);
                if constexpr (T == GGMLType::Q5_K) {
                    const uint8x16_t lo = vdupq_n_u8(static_cast<uint8_t>(1 << (2 * G))), hi = vdupq_n_u8(static_cast<uint8_t>(2 << (2 * G)));
                    a0 = vorrq_u8(a0, vandq_u8(vtstq_u8(h0, lo), sixteen));
                    a1 = vorrq_u8(a1, vandq_u8(vtstq_u8(h1, lo), sixteen));
                    b0 = vorrq_u8(b0, vandq_u8(vtstq_u8(h0, hi), sixteen));
                    b1 = vorrq_u8(b1, vandq_u8(vtstq_u8(h1, hi), sixteen));
                }
                group(std::integral_constant<int, 2 * G>{}, vreinterpretq_s8_u8(a0), vreinterpretq_s8_u8(a1), scale);
                group(std::integral_constant<int, 2 * G + 1>{}, vreinterpretq_s8_u8(b0), vreinterpretq_s8_u8(b1), scale);
            };
            part(std::integral_constant<int, 0>{}, s0);
            part(std::integral_constant<int, 1>{}, s0);
            part(std::integral_constant<int, 2>{}, s1);
            part(std::integral_constant<int, 3>{}, s1);
        }
        for (uint32_t t = 0; t < N; ++t) {
            const int32_t total = vaddvq_s32(vaddq_s32(vaddq_s32(sum[t][0], sum[t][1]), vaddq_s32(sum[t][2], sum[t][3])))
                                - (T == GGMLType::Q6_K ? 32 * mins[t] : 0);
            if (kMin) out[t] += y[t]->d * (d * static_cast<float>(total) - dm * static_cast<float>(mins[t]));
            else out[t] += d * y[t]->d * static_cast<float>(total);
        }
    }
}

template <GGMLType T>
void dot_super(const uint8_t* src, const void* const* acts, uint32_t n_tok, uint32_t nb, float* out) noexcept {
    switch (n_tok) {
        case 1: dot_super_neon<T, 1>(src, acts, nb, out); return;
        case 2: dot_super_neon<T, 2>(src, acts, nb, out); return;
        case 3: dot_super_neon<T, 3>(src, acts, nb, out); return;
        default: dot_super_neon<T, 4>(src, acts, nb, out); return;
    }
}
#endif

/// Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 against Q8_0 activations. With w = d*q + m the block dot product is
/// d*yd*sum(q*y) + m*yd*sum(y), so the weights never have to be expanded to floats.
template <GGMLType T>
void dot_legacy_q8(const uint8_t* src, const void* const* acts, uint32_t n_tok, uint32_t nb, float* out) noexcept {
    constexpr bool kMin  = T == GGMLType::Q4_1 || T == GGMLType::Q5_1;
    constexpr bool kFive = T == GGMLType::Q5_0 || T == GGMLType::Q5_1;
    constexpr uint32_t kHead  = kMin ? 4u : 2u;
    constexpr bool kByte = T == GGMLType::Q8_0;
    constexpr uint32_t kBytes = kHead + (kFive ? 4u : 0u) + (kByte ? 32u : 16u);
    constexpr int kOffset = T == GGMLType::Q5_0 ? 16 : T == GGMLType::Q4_0 ? 8 : 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    (void)kHead; (void)kBytes; (void)kOffset;
    switch (n_tok) {
        case 1: dot_legacy_neon<T, 1>(src, acts, nb, out); return;
        case 2: dot_legacy_neon<T, 2>(src, acts, nb, out); return;
        case 3: dot_legacy_neon<T, 3>(src, acts, nb, out); return;
        default: dot_legacy_neon<T, 4>(src, acts, nb, out); return;
    }
#else
    for (uint32_t t = 0; t < n_tok; ++t) out[t] = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBytes;
        uint16_t head[2] = {};
        std::memcpy(head, blk, kHead);
        const float d = fp16_to_float(head[0]), m = kMin ? fp16_to_float(head[1]) : 0.0f;
        const uint8_t* q = blk + kBytes - 16;
        uint32_t high = 0;
        if (kFive) std::memcpy(&high, blk + kHead, 4);
        int8_t w[32];
        if (kByte) std::memcpy(w, blk + kHead, 32);
        for (int j = 0; j < 16 && !kByte; ++j) {
            w[j]      = static_cast<int8_t>(((q[j] & 0x0F) | (((high >> j) & 1u) << 4)) - kOffset);
            w[j + 16] = static_cast<int8_t>(((q[j] >> 4) | (((high >> (j + 16)) & 1u) << 4)) - kOffset);
        }
        for (uint32_t t = 0; t < n_tok; ++t) {
            const auto* y = static_cast<const BlockQ8_0*>(acts[t]) + b;
#if defined(__x86_64__) || defined(_M_X64)
            const int32_t s = dot_i8_32_x86(w, y->qs);
#else
            const int32_t s = dot_i8_32_scalar(w, y->qs);
#endif
            out[t] += y->d * (d * static_cast<float>(s) + m * static_cast<float>(y->sum));
        }
    }
#endif
}

} // namespace

bool dequant_cpu_has_fast_int_dot() noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return true;
#elif defined(__x86_64__) || defined(_M_X64)
    return cpuHasAvx512Bw() || cpuHasAvx2Fma();
#else
    return false;
#endif
}

void quantize_row_q8_0(const float* x, BlockQ8_0* y, uint32_t n_cols) noexcept {
    if (!x || !y) return;
    const uint32_t nb = n_cols / 32;
#if defined(__x86_64__) || defined(_M_X64)
    if (cpuHasAvx2Fma()) {
        quantize_row_q8_0_avx2(x, y, nb);
        return;
    }
#endif
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(xb + i)));
        }
        const float amax = vmaxvq_f32(mx);
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = d;
        const float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < 32; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vid));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(y[b].qs + i, vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1)));
        }
#else
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = d;
        for (int i = 0; i < 32; ++i) {
            long v = std::lround(xb[i] * id);
            y[b].qs[i] = static_cast<int8_t>(std::max(-127L, std::min(127L, v)));
        }
#endif
        y[b].sum = 0;
        for (int i = 0; i < 32; ++i) y[b].sum += y[b].qs[i];
    }
}

void quantize_row_q8_K(const float* x, BlockQ8_K* y, uint32_t n_cols) noexcept {
    if (!x || !y) return;
    const uint32_t nb = n_cols / 256;
#if defined(__x86_64__) || defined(_M_X64)
    if (cpuHasAvx2Fma()) {
        quantize_row_q8_K_avx2(x, y, nb);
        return;
    }
#endif
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t mx0 = vdupq_n_f32(0.0f);
        float32x4_t mx1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 8) {
            mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(xb + i)));
            mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(xb + i + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(mx0, mx1));
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            std::memset(y[b].qs, 0, 256);
            std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[b].d = 1.0f / iscale;
        const float32x4_t vis = vdupq_n_f32(iscale);
        for (int j = 0; j < 16; ++j) {
            const float* xp = xb + j * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 0), vis));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 4), vis));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 8), vis));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp + 12), vis));
            int16x8_t s0 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s1 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t qv = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
            vst1q_s8(y[b].qs + j * 16, qv);
            y[b].bsums[j] = static_cast<int16_t>(vaddvq_s16(vpaddlq_s8(qv)));
        }
#else
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(xb[i]));
        if (amax == 0.0f) {
            y[b].d = 0.0f;
            std::memset(y[b].qs, 0, 256);
            std::memset(y[b].bsums, 0, sizeof(y[b].bsums));
            continue;
        }
        const float iscale = 127.0f / amax;
        y[b].d = 1.0f / iscale;
        for (int j = 0; j < 16; ++j) {
            int32_t bs = 0;
            for (int i = 0; i < 16; ++i) {
                long v = std::lround(xb[j * 16 + i] * iscale);
                int8_t q = static_cast<int8_t>(std::max(-127L, std::min(127L, v)));
                y[b].qs[j * 16 + i] = q;
                bs += q;
            }
            y[b].bsums[j] = static_cast<int16_t>(bs);
        }
#endif
    }
}

void dot_quant_row_q8_batch4(GGMLType type, const void* raw_row,
                             const void* const* q8_acts, uint32_t n_tok,
                             uint32_t n_cols, float* out) noexcept {
    if (!raw_row || !q8_acts || !out || n_tok == 0 || n_tok > 4 || n_cols == 0) return;
    for (uint32_t t = 0; t < n_tok; ++t) out[t] = 0.0f;
    const uint8_t* src = static_cast<const uint8_t*>(raw_row);

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    switch (type) {
        case GGMLType::Q4_K:   dot_super<GGMLType::Q4_K>(src, q8_acts, n_tok, n_cols / 256, out); return;
        case GGMLType::Q5_K:   dot_super<GGMLType::Q5_K>(src, q8_acts, n_tok, n_cols / 256, out); return;
        case GGMLType::Q6_K:   dot_super<GGMLType::Q6_K>(src, q8_acts, n_tok, n_cols / 256, out); return;
        case GGMLType::IQ4_XS: dot_super<GGMLType::IQ4_XS>(src, q8_acts, n_tok, n_cols / 256, out); return;
        default: break;
    }
#endif
    switch (type) {
        case GGMLType::Q8_0: dot_legacy_q8<GGMLType::Q8_0>(src, q8_acts, n_tok, n_cols / 32, out); return;
        case GGMLType::Q4_0: dot_legacy_q8<GGMLType::Q4_0>(src, q8_acts, n_tok, n_cols / 32, out); return;
        case GGMLType::Q4_1: dot_legacy_q8<GGMLType::Q4_1>(src, q8_acts, n_tok, n_cols / 32, out); return;
        case GGMLType::Q5_0: dot_legacy_q8<GGMLType::Q5_0>(src, q8_acts, n_tok, n_cols / 32, out); return;
        case GGMLType::Q5_1: dot_legacy_q8<GGMLType::Q5_1>(src, q8_acts, n_tok, n_cols / 32, out); return;
        case GGMLType::IQ4_XS: {
            const uint32_t nb = n_cols / IQ4XS_BLOCK_SIZE;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * IQ4XS_RAW_BLOCK_BYTES;
                uint16_t d_raw, scales_h;
                std::memcpy(&d_raw, blk + 0, 2);
                std::memcpy(&scales_h, blk + 2, 2);
                const float dw = fp16_to_float(d_raw);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                int32_t bsum[4] = {0, 0, 0, 0};
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                                 | (((scales_h >> (2 * ib)) & 0x03) << 4)) - 32;
                    int8_t w[32];
                    for (int j = 0; j < 16; ++j) {
                        w[j]      = kValuesIQ4NL[qs[ib * 16 + j] & 0x0F];
                        w[j + 16] = kValuesIQ4NL[qs[ib * 16 + j] >> 4];
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        bsum[t] += ls * dot_i8_32_x86(w, yb->qs + ib * 32);
                    }
#else
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        bsum[t] += ls * dot_i8_32_scalar(w, yb->qs + ib * 32);
                    }
#endif
                }
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                    out[t] += dw * yb->d * static_cast<float>(bsum[t]);
                }
            }
            return;
        }
        case GGMLType::IQ4_NL: {
            const uint32_t nb = n_cols / IQ4NL_BLOCK_SIZE;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const int8x16_t lut = vld1q_s8(kValuesIQ4NL);
            const uint8x16_t mask = vdupq_n_u8(0x0F);
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * IQ4NL_RAW_BLOCK_BYTES;
                uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
                const float dw = fp16_to_float(d_raw);
                const uint8x16_t qraw = vld1q_u8(blk + 2);
                const int8x16_t wlo = vqtbl1q_s8(lut, vandq_u8(qraw, mask));
                const int8x16_t whi = vqtbl1q_s8(lut, vshrq_n_u8(qraw, 4));
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_0*>(q8_acts[t]) + b;
                    int32x4_t acc = vdupq_n_s32(0);
                    acc = dot_i8x16_acc(acc, wlo, vld1q_s8(yb->qs));
                    acc = dot_i8x16_acc(acc, whi, vld1q_s8(yb->qs + 16));
                    out[t] += dw * yb->d * static_cast<float>(hsum_s32(acc));
                }
            }
#else
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * IQ4NL_RAW_BLOCK_BYTES;
                uint16_t d_raw; std::memcpy(&d_raw, blk, 2);
                const float dw = fp16_to_float(d_raw);
                int8_t w[32];
                for (int j = 0; j < 16; ++j) {
                    w[j]      = kValuesIQ4NL[blk[2 + j] & 0x0F];
                    w[j + 16] = kValuesIQ4NL[blk[2 + j] >> 4];
                }
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_0*>(q8_acts[t]) + b;
#if defined(__x86_64__) || defined(_M_X64)
                    out[t] += dw * yb->d * static_cast<float>(dot_i8_32_x86(w, yb->qs));
#else
                    out[t] += dw * yb->d * static_cast<float>(dot_i8_32_scalar(w, yb->qs));
#endif
                }
            }
#endif
            return;
        }
        case GGMLType::Q4_K: {
            const uint32_t nb = n_cols / Q4K_BLOCK_SIZE;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q4K_RAW_BLOCK_BYTES;
                uint16_t d_raw, dm_raw;
                std::memcpy(&d_raw, blk, 2);
                std::memcpy(&dm_raw, blk + 2, 2);
                const float dw = fp16_to_float(d_raw);
                const float dm = fp16_to_float(dm_raw);
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                int32_t sumi[4] = {0, 0, 0, 0};
                int32_t summ[4] = {0, 0, 0, 0};
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    int8_t wlo[32], whi[32];
                    for (int l = 0; l < 32; ++l) {
                        wlo[l] = static_cast<int8_t>(q[g * 32 + l] & 0x0F);
                        whi[l] = static_cast<int8_t>(q[g * 32 + l] >> 4);
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        sumi[t] += static_cast<int32_t>(sc0) * dot_i8_32_x86(wlo, yb->qs + g * 64)
                                 + static_cast<int32_t>(sc1) * dot_i8_32_x86(whi, yb->qs + g * 64 + 32);
                        summ[t] += static_cast<int32_t>(m0) * (yb->bsums[g * 4 + 0] + yb->bsums[g * 4 + 1])
                                 + static_cast<int32_t>(m1) * (yb->bsums[g * 4 + 2] + yb->bsums[g * 4 + 3]);
                    }
#else
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        sumi[t] += static_cast<int32_t>(sc0) * dot_i8_32_scalar(wlo, yb->qs + g * 64)
                                 + static_cast<int32_t>(sc1) * dot_i8_32_scalar(whi, yb->qs + g * 64 + 32);
                        summ[t] += static_cast<int32_t>(m0) * (yb->bsums[g * 4 + 0] + yb->bsums[g * 4 + 1])
                                 + static_cast<int32_t>(m1) * (yb->bsums[g * 4 + 2] + yb->bsums[g * 4 + 3]);
                    }
#endif
                }
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                    out[t] += yb->d * (dw * static_cast<float>(sumi[t]) - dm * static_cast<float>(summ[t]));
                }
            }
            return;
        }
        case GGMLType::Q5_K: {
            const uint32_t nb = n_cols / Q5K_BLOCK_SIZE;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q5K_RAW_BLOCK_BYTES;
                uint16_t d_raw, dm_raw;
                std::memcpy(&d_raw, blk, 2);
                std::memcpy(&dm_raw, blk + 2, 2);
                const float dw = fp16_to_float(d_raw);
                const float dm = fp16_to_float(dm_raw);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                int32_t sumi[4] = {0, 0, 0, 0};
                int32_t summ[4] = {0, 0, 0, 0};
                uint8_t u1 = 1, u2 = 2;
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(2 * g + 0, scales, sc0, m0);
                    get_scale_min_k4(2 * g + 1, scales, sc1, m1);
                    int8_t wlo[32], whi[32];
                    for (int l = 0; l < 32; ++l) {
                        wlo[l] = static_cast<int8_t>((ql[g * 32 + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                        whi[l] = static_cast<int8_t>((ql[g * 32 + l] >> 4)   + ((qh[l] & u2) ? 16 : 0));
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        sumi[t] += static_cast<int32_t>(sc0) * dot_i8_32_x86(wlo, yb->qs + g * 64)
                                 + static_cast<int32_t>(sc1) * dot_i8_32_x86(whi, yb->qs + g * 64 + 32);
                        summ[t] += static_cast<int32_t>(m0) * (yb->bsums[g * 4 + 0] + yb->bsums[g * 4 + 1])
                                 + static_cast<int32_t>(m1) * (yb->bsums[g * 4 + 2] + yb->bsums[g * 4 + 3]);
                    }
#else
                    for (uint32_t t = 0; t < n_tok; ++t) {
                        const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                        sumi[t] += static_cast<int32_t>(sc0) * dot_i8_32_scalar(wlo, yb->qs + g * 64)
                                 + static_cast<int32_t>(sc1) * dot_i8_32_scalar(whi, yb->qs + g * 64 + 32);
                        summ[t] += static_cast<int32_t>(m0) * (yb->bsums[g * 4 + 0] + yb->bsums[g * 4 + 1])
                                 + static_cast<int32_t>(m1) * (yb->bsums[g * 4 + 2] + yb->bsums[g * 4 + 3]);
                    }
#endif
                    u1 <<= 2;
                    u2 <<= 2;
                }
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                    out[t] += yb->d * (dw * static_cast<float>(sumi[t]) - dm * static_cast<float>(summ[t]));
                }
            }
            return;
        }
        case GGMLType::Q6_K: {
            const uint32_t nb = n_cols / Q6K_BLOCK_SIZE;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * Q6K_RAW_BLOCK_BYTES;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t d_raw; std::memcpy(&d_raw, blk + 208, 2);
                const float dw = fp16_to_float(d_raw);
                int32_t bsum[4] = {0, 0, 0, 0};
                for (int n = 0; n < 2; ++n) {
                    int8_t w0[32], w1[32], w2[32], w3[32];
                    for (int l = 0; l < 32; ++l) {
                        w0[l] = static_cast<int8_t>(((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                        w1[l] = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                        w2[l] = static_cast<int8_t>(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                        w3[l] = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    }
                    const int8_t* warr[4] = {w0, w1, w2, w3};
                    for (int g = 0; g < 4; ++g) {
                        for (uint32_t t = 0; t < n_tok; ++t) {
                            const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                            const int8_t* xptr = yb->qs + n * 128 + g * 32;
                            int32_t s0 = 0, s1 = 0;
                            for (int i = 0; i < 16; ++i) {
                                s0 += static_cast<int32_t>(warr[g][i]) * xptr[i];
                                s1 += static_cast<int32_t>(warr[g][i + 16]) * xptr[i + 16];
                            }
                            bsum[t] += static_cast<int32_t>(sc[g * 2 + 0]) * s0
                                     + static_cast<int32_t>(sc[g * 2 + 1]) * s1;
                        }
                    }
                    ql += 64; qh += 32; sc += 8;
                }
                for (uint32_t t = 0; t < n_tok; ++t) {
                    const auto* yb = static_cast<const BlockQ8_K*>(q8_acts[t]) + b;
                    out[t] += dw * yb->d * static_cast<float>(bsum[t]);
                }
            }
            return;
        }
        default:
            return;
    }
}

float dot_quant_row_q8(GGMLType type, const void* raw_row,
                       const void* q8_act, uint32_t n_cols) noexcept {
    if (!raw_row || !q8_act || n_cols == 0) return 0.0f;
#if defined(__x86_64__) || defined(_M_X64)
    if (cpuHasAvx2Fma()) {
        if (type == GGMLType::IQ4_XS) {
            return dot_iq4_xs_q8_K_avx2(static_cast<const uint8_t*>(raw_row),
                                        static_cast<const BlockQ8_K*>(q8_act),
                                        n_cols / IQ4XS_BLOCK_SIZE);
        }
        if (type == GGMLType::Q8_0) {
            return dot_q8_0_q8_0_avx2(static_cast<const uint8_t*>(raw_row),
                                      static_cast<const BlockQ8_0*>(q8_act),
                                      n_cols / Q8_0_BLOCK_SIZE);
        }
    }
#endif
    float res = 0.0f;
    const void* acts[1] = {q8_act};
    dot_quant_row_q8_batch4(type, raw_row, acts, 1, n_cols, &res);
    return res;
}

// ---------------------------------------------------------------------------
// Unified tensor dequantization dispatcher
// ---------------------------------------------------------------------------
bool dequantize_tensor(GGMLType type, const void* raw_data,
                       float* dst, uint64_t n_elements) noexcept {
    if (!raw_data || !dst || n_elements == 0) return false;

    switch (type) {
        case GGMLType::F32:
            std::memcpy(dst, raw_data, static_cast<size_t>(n_elements) * sizeof(float));
            return true;
        case GGMLType::F16:
            dequant_f16(raw_data, dst, n_elements);
            return true;
        case GGMLType::Q4_0:   return dequant_q4_0(raw_data, dst, n_elements);
        case GGMLType::Q4_1:   return dequant_q4_1(raw_data, dst, n_elements);
        case GGMLType::Q5_0:   return dequant_q5_0(raw_data, dst, n_elements);
        case GGMLType::Q5_1:   return dequant_q5_1(raw_data, dst, n_elements);
        case GGMLType::Q8_0:   return dequant_q8_0(raw_data, dst, n_elements);
        case GGMLType::Q2_K:   return dequant_q2_k(raw_data, dst, n_elements);
        case GGMLType::Q3_K:   return dequant_q3k(raw_data, dst, n_elements);
        case GGMLType::Q4_K:   return dequant_q4k(raw_data, dst, n_elements);
        case GGMLType::Q5_K:   return dequant_q5_k(raw_data, dst, n_elements);
        case GGMLType::Q6_K:   return dequant_q6_k(raw_data, dst, n_elements);
        case GGMLType::Q8_K:   return dequant_q8_k(raw_data, dst, n_elements);
        case GGMLType::IQ4_NL: return dequant_iq4_nl(raw_data, dst, n_elements);
        case GGMLType::IQ4_XS: return dequant_iq4_xs(raw_data, dst, n_elements);
        default:
            return false;
    }
}

} // namespace hydroxl
} // namespace agr
