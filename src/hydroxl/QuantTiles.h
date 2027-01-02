// src/hydroxl/QuantTiles.h
// Products of quantized matrices with many input vectors at once, for reading prompts on the CPU.
//
// dot_quant_row_q8_batch4() multiplies one row with up to four vectors. The kernels here take four rows and four vectors
// per step and use the matrix instructions of newer ARM processors (I8MM: Apple M2 and later). The integer sums are the
// same; the order in which blocks are added differs for some formats, so results may differ in the last bits.

#pragma once

#include "hydroxl/HydroXLDequant.h"

#include <cstdint>
#include <vector>

namespace agr {
namespace hydroxl {

/// Batches from this size use the kernels here and BLAS, which round differently from single steps. Smaller ones stay
/// exact, so that checking guessed tokens (at most SpeculativeDecoder's max_pass) gives the scores single steps would.
inline constexpr uint32_t kFastBatch = 16;

/// Input vectors, already quantized, stored two by two as the kernels read them.
class TileInputs {
public:
    /// Room for `pairs` pairs of vectors. `super`: BlockQ8_K (see quant_uses_q8_k_dot), otherwise BlockQ8_0.
    void reset(bool super, uint32_t pairs, uint32_t cols);
    /// Stores a pair. Different pairs may be stored by different threads. `b` may be null.
    void set(uint32_t pair, const void* a, const void* b) noexcept;

    bool super = false;
    uint32_t cols = 0, blocks = 0;
    std::vector<int8_t> q;     ///< [pair][cols / 8][8 values of a, 8 of b]
    std::vector<float> d;      ///< [pair][block]{a, b, a, b}
    std::vector<float> sum;    ///< The same for d * sum of the values; not for super blocks
    std::vector<int16_t> sums; ///< [pair][block][2][8] sums of 32 values; only for super blocks
};

/// Converts float vectors and stores them as pairs. Keeps its buffers, so a thread should keep its writer.
class PairWriter {
public:
    /// `b` may be null.
    void write(TileInputs& in, uint32_t pair, const float* a, const float* b);

private:
    std::vector<BlockQ8_K> super_;
    std::vector<BlockQ8_0> small_;
};

/// Whether this processor and this format can use quant_tiles_multiply().
bool quant_tiles_supported(GGMLType type, uint32_t cols) noexcept;

/// out[t * out_stride + r] = row r of `rows` times vector t, for n_rows rows and n_vec vectors from pair `first_pair` on.
void quant_tiles_multiply(GGMLType type, const uint8_t* rows, uint64_t row_bytes, uint32_t n_rows,
                          const TileInputs& in, uint32_t first_pair, uint32_t n_vec,
                          float* out, uint32_t out_stride) noexcept;

} // namespace hydroxl
} // namespace agr
