// src/hydroxl/HydroXLDequant.h
// Phase 19 / Phase 27: Quantized tensor dequantization for HydroXL.
//
// Implements reference-equivalent dequantization for all 13 prioritized GGML
// tensor formats:
//   - F32, F16
//   - Q4_0, Q4_1, Q5_0, Q5_1, Q8_0
//   - Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K
//
// Reference: ggml/src/ggml-quants.h, ggml/src/ggml-quants.c (bundled).
// Numerical equivalence with that reference is enforced by
// tests/hydroxl/test_p19_dequant_ref.cpp and tests/hydroxl/test_p27_quant_decoders.cpp.

#pragma once

#include "hydroxl/HydroXLTypes.h"

#include <cstddef>
#include <cstdint>

namespace agr {
namespace hydroxl {

/// Convert an IEEE 754 FP16 (half-precision) value to float32.
float fp16_to_float(uint16_t h) noexcept;

/// Dequantize an F16 tensor (fp16->f32 conversion).
void dequant_f16(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q4_0 dequantization (GGML_TYPE_Q4_0 = 2)
// 32 elements per block, 18 bytes per block
// Block: [d_fp16 (2)][qs nibbles (16)]
// x[j] = d * ((qs[j] & 0xF) - 8), x[j+16] = d * ((qs[j] >> 4) - 8)
void dequant_q4_0_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q4_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q4_1 dequantization (GGML_TYPE_Q4_1 = 3)
// 32 elements per block, 20 bytes per block
// Block: [d_fp16 (2)][m_fp16 (2)][qs nibbles (16)]
// x[j] = d * (qs[j] & 0xF) + m, x[j+16] = d * (qs[j] >> 4) + m
void dequant_q4_1_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q4_1(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q5_0 dequantization (GGML_TYPE_Q5_0 = 6)
// 32 elements per block, 22 bytes per block
// Block: [d_fp16 (2)][qh uint32 (4) high bits][qs nibbles (16)]
// x[j] = d * (((qs[j] & 0xF) | highbit(j)) - 16), high bit plane in qh
void dequant_q5_0_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q5_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q5_1 dequantization (GGML_TYPE_Q5_1 = 7)
// 32 elements per block, 24 bytes per block
// Block: [d_fp16 (2)][m_fp16 (2)][qh uint32 (4)][qs nibbles (16)]
// x[j] = d * ((qs[j] & 0xF) | highbit(j)) + m  (additive FP16 minimum)
void dequant_q5_1_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q5_1(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q8_0 dequantization (GGML_TYPE_Q8_0 = 8)
// 32 elements per block, 34 bytes per block
void dequant_q8_0_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q8_0(const void* raw_data, float* dst, uint64_t n_elements) noexcept;
/// The reverse, for weights derived at load time. Writes n_elements / 32 blocks of 34 bytes.
void encode_q8_0(const float* src, uint8_t* raw, uint64_t n_elements) noexcept;

// Q2_K dequantization (GGML_TYPE_Q2_K = 10)
// 256 elements per block, 84 bytes per block
// Block: [scales (16)][qs (64)][d_fp16 (2)][dmin_fp16 (2)]
void dequant_q2_k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q2_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q3_K dequantization (GGML_TYPE_Q3_K = 11)
// 256 elements per block, 110 bytes per block
void dequant_q3k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q3k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q4_K dequantization (GGML_TYPE_Q4_K = 12)
// 256 elements per block, 144 bytes per block
void dequant_q4k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q4k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q5_K dequantization (GGML_TYPE_Q5_K = 13)
// 256 elements per block, 176 bytes per block
// Block: [d_fp16 (2)][dmin_fp16 (2)][scales (12)][qh (32)][qs (128)]
void dequant_q5_k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q5_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q6_K dequantization (GGML_TYPE_Q6_K = 14)
// 256 elements per block, 210 bytes per block
// Block: [ql lower-4-bits (128)][qh upper-2-bits (64)][int8 scales (16)][d_fp16 (2)]
void dequant_q6_k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q6_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// Q8_K dequantization (GGML_TYPE_Q8_K = 15)
// 256 elements per block, 292 bytes per block
// Block: [d_fp32 (4)][qs int8 (256)][bsums int16 (32)]
void dequant_q8_k_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_q8_k(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// IQ4_NL dequantization (GGML_TYPE_IQ4_NL = 20)
// 32 elements per block, 18 bytes per block
// Block: [d_fp16 (2)][qs nibbles (16)]
void dequant_iq4_nl_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_iq4_nl(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

// IQ4_XS dequantization (GGML_TYPE_IQ4_XS = 23)
// 256 elements per block, 136 bytes per block
// Block: [d_fp16 (2)][scales_h uint16 (2)][scales_l (4)][qs nibbles (128)]
void dequant_iq4_xs_block(const uint8_t* raw, float* dst) noexcept;
bool dequant_iq4_xs(const void* raw_data, float* dst, uint64_t n_elements) noexcept;

/// Direct quantized row dequantization helper (single row of n_cols elements).
bool dequant_row(GGMLType type, const void* raw_row,
                 float* dst, uint32_t n_cols) noexcept;

/// Direct quantized row dot product: dot(dequant(raw_row[0..n_cols)), x[0..n_cols)).
/// Computes directly against quantized blocks without allocating a float buffer.
float dot_quant_row(GGMLType type, const void* raw_row,
                    const float* x, uint32_t n_cols) noexcept;

// ---------------------------------------------------------------------------
// Phase 39: Pre-quantized activation formats (Q8_0 / Q8_K) for SIMD integer
// dot products across ARM64 NEON+DotProd, x86_64 AVX2+FMA, and scalar fallback.
// ---------------------------------------------------------------------------
struct alignas(32) BlockQ8_0 {
    float   d = 0.0f;
    int32_t sum = 0;   ///< sum of qs, for weight formats with an additive minimum
    int8_t  qs[32]{};
};

struct alignas(32) BlockQ8_K {
    float   d = 0.0f;
    int8_t  qs[256]{};
    int16_t bsums[16]{}; // 16-element sub-sums matching ggml block_q8_K
};

/// Returns true if `type` has an accelerated Q8 activation dot-product path.
bool quant_supports_q8_dot(GGMLType type) noexcept;

/// Returns true if `type` uses Q8_K (256-elem super-blocks) rather than Q8_0 (32-elem).
bool quant_uses_q8_k_dot(GGMLType type) noexcept;

/// Quantize a float32 activation vector into Q8_0 blocks (n_cols % 32 == 0).
void quantize_row_q8_0(const float* x, BlockQ8_0* y, uint32_t n_cols) noexcept;

/// Quantize a float32 activation vector into Q8_K super-blocks (n_cols % 256 == 0).
void quantize_row_q8_K(const float* x, BlockQ8_K* y, uint32_t n_cols) noexcept;

/// Dot product between one quantized weight row and one pre-quantized activation row.
float dot_quant_row_q8(GGMLType type, const void* raw_row,
                       const void* q8_act, uint32_t n_cols) noexcept;

/// Batched dot product: computes out[t] = dot(dequant(raw_row), q8_acts[t]) for t in [0, n_tok)
/// with 1 <= n_tok <= 4, reusing the weight row unpack across all n_tok tokens.
void dot_quant_row_q8_batch4(GGMLType type, const void* raw_row,
                             const void* const* q8_acts, uint32_t n_tok,
                             uint32_t n_cols, float* out) noexcept;

/// Returns true if runtime CPU supports AVX2+FMA (x86_64) or NEON+DotProd (arm64).
bool dequant_cpu_has_fast_int_dot() noexcept;

/// Unified dispatcher for any supported GGMLType.
/// Validates block-size divisibility and non-null pointers.
bool dequantize_tensor(GGMLType type, const void* raw_data,
                       float* dst, uint64_t n_elements) noexcept;

} // namespace hydroxl
} // namespace agr
