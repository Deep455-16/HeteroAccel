// tests/hydroxl/test_quant_tiles.cpp
// The products for whole batches (QuantTiles, matmul_quant_shared) give the results of the single ones for every format,
// for sizes that do not fill the kernels, and for several matrices at once. Runs on every processor; without I8MM the
// batches take the other path, and the comparison still has to hold.

#include "mini_test.h"

#include "hydroxl/HydroXLOps.h"
#include "hydroxl/QuantTiles.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace agr::hydroxl;

namespace {

const GGMLType kTypes[] = {GGMLType::Q4_0, GGMLType::Q4_1, GGMLType::Q5_0, GGMLType::Q5_1, GGMLType::Q8_0,
                           GGMLType::IQ4_NL, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::IQ4_XS};

struct Matrix {
    GGMLType type;
    uint32_t rows;
    uint64_t row_bytes;
    std::vector<uint8_t> data;
};

/// Random blocks with every bit in use. Only the half-precision factors are kept in a sensible range.
Matrix randomMatrix(GGMLType type, uint32_t rows, uint32_t cols, std::mt19937& rng) {
    const uint32_t bytes = ggml_type_block_bytes(type);
    Matrix m{type, rows, static_cast<uint64_t>(cols) / ggml_type_block_size(type) * bytes, {}};
    m.data.resize(m.row_bytes * rows);
    for (auto& b : m.data) b = static_cast<uint8_t>(rng());
    const bool min = type == GGMLType::Q4_1 || type == GGMLType::Q5_1 || type == GGMLType::Q4_K || type == GGMLType::Q5_K;
    for (size_t at = 0; at < m.data.size(); at += bytes) {
        for (uint32_t i = 0; i < (min ? 2u : 1u); ++i) {
            const uint16_t half = static_cast<uint16_t>(0x1000u | (rng() & 0x3ffu));
            std::memcpy(m.data.data() + at + (type == GGMLType::Q6_K ? 208u : 2u * i), &half, 2);
        }
    }
    return m;
}

/// Largest difference, relative to the largest value.
double difference(const std::vector<float>& a, const std::vector<float>& b) {
    double most = 0.0, size = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return 1e9;
        most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
        size = std::max(size, std::fabs(static_cast<double>(b[i])));
    }
    return most / std::max(size, 1e-30);
}

std::vector<float> randomVectors(uint32_t n, uint32_t cols, std::mt19937& rng) {
    std::normal_distribution<float> normal;
    std::vector<float> x(static_cast<size_t>(n) * cols);
    for (auto& v : x) v = normal(rng);
    return x;
}

std::vector<float> oneByOne(const Matrix& m, const std::vector<float>& x, uint32_t n, uint32_t cols) {
    std::vector<float> out(static_cast<size_t>(n) * m.rows);
    for (uint32_t t = 0; t < n; ++t) {
        matvec_quant(m.type, m.data.data(), x.data() + static_cast<size_t>(t) * cols, out.data() + static_cast<size_t>(t) * m.rows, m.rows, cols, m.row_bytes);
    }
    return out;
}

void testFormats() {
    std::mt19937 rng(7);
    for (const GGMLType type : kTypes) {
        double worst = 0.0;
        for (const uint32_t cols : {256u, 1280u}) {
            for (const uint32_t rows : {8u, 9u, 35u, 64u}) {
                const Matrix m = randomMatrix(type, rows, cols, rng);
                for (const uint32_t n : {16u, 17u, 18u, 19u, 41u}) {
                    const auto x = randomVectors(n, cols, rng);
                    std::vector<float> out(static_cast<size_t>(n) * rows, NAN);
                    AGR_CHECK(matmul_quant(type, m.data.data(), x.data(), out.data(), n, rows, cols, m.row_bytes));
                    worst = std::max(worst, difference(out, oneByOne(m, x, n, cols)));
                }
            }
        }
        std::cout << "  type " << static_cast<int>(type) << (quant_tiles_supported(type, 256) ? ", matrix instructions" : "")
                  << ": largest difference " << worst << "\n";
        AGR_CHECK(worst < 2e-5);
    }
    AGR_CHECK(!quant_tiles_supported(GGMLType::Q4_K, 128) && !quant_tiles_supported(GGMLType::F32, 256));
}

/// Checks the rows against plain floating point, so that both paths cannot be wrong in the same way.
void testAgainstFloats() {
    std::mt19937 rng(8);
    constexpr uint32_t kCols = 512, kRows = 12, kBatch = 20;
    for (const GGMLType type : kTypes) {
        const Matrix m = randomMatrix(type, kRows, kCols, rng);
        const auto x = randomVectors(kBatch, kCols, rng);
        std::vector<float> out(kBatch * kRows), ref(out.size()), row(kCols);
        AGR_CHECK(matmul_quant(type, m.data.data(), x.data(), out.data(), kBatch, kRows, kCols, m.row_bytes));
        for (uint32_t r = 0; r < kRows; ++r) {
            AGR_CHECK(dequantize_tensor(type, m.data.data() + r * m.row_bytes, row.data(), kCols));
            for (uint32_t t = 0; t < kBatch; ++t) {
                double sum = 0.0;
                for (uint32_t c = 0; c < kCols; ++c) sum += static_cast<double>(row[c]) * x[t * kCols + c];
                ref[t * kRows + r] = static_cast<float>(sum);
            }
        }
        AGR_CHECK(difference(out, ref) < 0.03);  // the vectors are rounded to 8 bits
    }
}

void testSeveralMatrices() {
    std::mt19937 rng(9);
    constexpr uint32_t kCols = 768;
    const Matrix a = randomMatrix(GGMLType::Q4_K, 40, kCols, rng), b = randomMatrix(GGMLType::Q8_0, 7, kCols, rng),
                 c = randomMatrix(GGMLType::IQ4_XS, 129, kCols, rng);
    for (const uint32_t n : {1u, 16u, 33u}) {
        const auto x = randomVectors(n, kCols, rng);
        std::vector<float> oa(static_cast<size_t>(n) * a.rows), ob(static_cast<size_t>(n) * b.rows), oc(static_cast<size_t>(n) * c.rows);
        const SharedInputMatrix all[] = {{a.type, a.data.data(), a.row_bytes, a.rows, oa.data()},
                                         {b.type, b.data.data(), b.row_bytes, b.rows, ob.data()},
                                         {c.type, c.data.data(), c.row_bytes, c.rows, oc.data()}};
        const bool done = matmul_quant_shared(all, 3, x.data(), n, kCols);
        AGR_CHECK(done == (n == 1 || quant_tiles_supported(a.type, kCols)));
        if (!done) continue;
        AGR_CHECK(difference(oa, oneByOne(a, x, n, kCols)) < 2e-5);
        AGR_CHECK(difference(oc, oneByOne(c, x, n, kCols)) < 2e-5);
        std::vector<float> ref(ob.size());
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t r = 0; r < b.rows; ++r) ref[t * b.rows + r] = dot_quant_row(b.type, b.data.data() + r * b.row_bytes, x.data() + static_cast<size_t>(t) * kCols, kCols);
        }
        AGR_CHECK(difference(ob, ref) < 0.03);
    }
    std::vector<float> x(4 * kCols), out(4 * a.rows);
    const SharedInputMatrix one{a.type, a.data.data(), a.row_bytes, a.rows, out.data()}, floats{GGMLType::F32, a.data.data(), a.row_bytes, a.rows, out.data()};
    AGR_CHECK(!matmul_quant_shared(&one, 1, x.data(), 4, kCols));     // small batches must equal single steps exactly
    AGR_CHECK(!matmul_quant_shared(&floats, 1, x.data(), 1, kCols));
}

void testActivations() {
    std::vector<float> gate, up;
    for (float v = -200.0f; v < 200.0f; v += 0.171f) {
        gate.push_back(v);
        up.push_back(1.0f + 0.001f * v);
    }
    std::vector<float> out(gate.size());
    swiglu(gate.data(), up.data(), out.data(), static_cast<uint32_t>(gate.size()));
    double worst = 0.0;
    for (size_t i = 0; i < gate.size(); ++i) {
        const double right = static_cast<double>(gate[i]) / (1.0 + std::exp(-static_cast<double>(gate[i]))) * up[i];
        worst = std::max(worst, std::fabs(out[i] - right) / std::max(1e-3, std::fabs(right)));
    }
    AGR_CHECK(worst < 1e-5);

    for (const uint32_t n : {1u, 3u, 4u, 7u, 130u}) {
        std::mt19937 rng(n);
        std::vector<float> x = randomVectors(1, n, rng), p = x;
        for (auto& v : x) v *= 20.0f;
        p = x;
        softmax_inplace(p.data(), n);
        double total = 0.0, sum = 0.0, off = 0.0;
        for (const float v : x) total += std::exp(static_cast<double>(v));
        for (uint32_t i = 0; i < n; ++i) {
            sum += p[i];
            off = std::max(off, std::fabs(p[i] - std::exp(static_cast<double>(x[i])) / total));
        }
        AGR_CHECK(std::fabs(sum - 1.0) < 1e-5 && off < 1e-5);
    }
}

/// Attention for a batch against one token at a time, with a start inside the sequence and with a window.
void testAttention() {
    constexpr uint32_t kHeads = 4, kKv = 2, kDim = 16, kMax = 200, kBatch = 90, kStart = 37;
    std::mt19937 rng(11);
    const auto q = randomVectors(kBatch, kHeads * kDim, rng), k = randomVectors(kKv * kMax, kDim, rng), v = randomVectors(kKv * kMax, kDim, rng);
    for (const uint32_t window : {0u, 20u, 64u}) {
        std::vector<float> all(q.size()), one(q.size()), scores(kMax);
        AGR_CHECK(causal_attention_batch(q.data(), k.data(), v.data(), all.data(), kStart, kBatch, kHeads, kKv, kDim, kMax, 0.25f, 0.0f, window));
        for (uint32_t t = 0; t < kBatch; ++t) {
            AGR_CHECK(causal_attention(q.data() + t * kHeads * kDim, k.data(), v.data(), one.data() + t * kHeads * kDim, kStart + t + 1, kHeads, kKv, kDim,
                                       kMax, 0.25f, scores.data(), 0.0f, window));
        }
        AGR_CHECK(difference(all, one) < 1e-5);
    }
}

} // namespace

int main() {
    testFormats();
    testAgainstFloats();
    testSeveralMatrices();
    testActivations();
    testAttention();
    AGR_TEST_MAIN_END()
}
