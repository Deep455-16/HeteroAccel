// tests/metal/test_metal_matrix_units.mm
// The prompt kernels for the GPU's matrix units against a plain reference in double precision: every weight format,
// batches that do not fill a tile, uneven expert groups, and attention from the middle of a context with and without
// a sliding window. Where the units are missing (older GPUs, older systems) only the refusal is checked.

#import <Metal/Metal.h>

#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/MetalMatrixUnits.h"

#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::hydroxl;

namespace {

int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::cerr << "[FAIL] " << what << "\n";
}

id<MTLDevice>       g_device;
id<MTLCommandQueue> g_queue;
MetalMatrixUnits    g_units;
std::mt19937        g_rng(7);

std::vector<float> noise(size_t n, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g_rng);
    return v;
}
template <class T> id<MTLBuffer> buffer(const std::vector<T>& v, size_t spare = 0) {
    id<MTLBuffer> b = [g_device newBufferWithLength:(v.size() + spare) * sizeof(T) options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, b.length);
    std::memcpy(b.contents, v.data(), v.size() * sizeof(T));
    return b;
}
std::vector<__fp16> halves(const std::vector<float>& v) { return std::vector<__fp16>(v.begin(), v.end()); }

bool run(const std::function<void(id<MTLComputeCommandEncoder>)>& encode) {
    id<MTLCommandBuffer> c = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    encode(e);
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    return c.status == MTLCommandBufferStatusCompleted;
}

/// The units work in half precision, where one rounding is up to 0.05 %. Measured against the typical size of the
/// expected values, the typical error stays near one or two of those; no single value may be far off either.
void compare(const std::string& what, const std::vector<double>& want, const std::function<double(size_t)>& got,
             double largest = 2e-2) {
    double size = 0, sum = 0, worst = 0;
    bool finite = true;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = std::abs(got(i) - want[i]);
        finite = finite && std::isfinite(d);
        size += want[i] * want[i];
        sum += d * d;
        worst = std::max(worst, d);
    }
    size = std::sqrt(size / want.size()) + 1e-30;
    const double typical = std::sqrt(sum / want.size()) / size;
    worst /= size;
    check(finite && typical < 2e-3 && worst < largest,
          what + ": typical error " + std::to_string(typical) + ", largest " + std::to_string(worst));
}

struct Packed {
    std::vector<uint8_t> bytes;
    std::vector<float>   plain;
    uint64_t row_bytes = 0;
};
Packed pack(GGMLType t, uint32_t rows, uint32_t cols) {
    Packed p;
    const auto src = noise(size_t(rows) * cols, 0.05f);
    p.row_bytes = uint64_t(cols) / ggml_type_block_size(t) * ggml_type_block_bytes(t);
    p.bytes.resize(p.row_bytes * rows);
    p.plain.resize(src.size());
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = src.data() + size_t(r) * cols;
        void* y = p.bytes.data() + r * p.row_bytes;
        switch (t) {
            case GGMLType::IQ4_XS: quantize_row_iq4_xs_ref(x, static_cast<block_iq4_xs*>(y), cols); break;
            case GGMLType::Q4_K:   quantize_row_q4_K_ref(x, static_cast<block_q4_K*>(y), cols); break;
            case GGMLType::Q5_K:   quantize_row_q5_K_ref(x, static_cast<block_q5_K*>(y), cols); break;
            case GGMLType::Q6_K:   quantize_row_q6_K_ref(x, static_cast<block_q6_K*>(y), cols); break;
            case GGMLType::Q8_0:   ::quantize_row_q8_0_ref(x, static_cast<block_q8_0*>(y), cols); break;
            case GGMLType::Q4_1:   quantize_row_q4_1_ref(x, static_cast<block_q4_1*>(y), cols); break;
            case GGMLType::Q5_1:   quantize_row_q5_1_ref(x, static_cast<block_q5_1*>(y), cols); break;
            case GGMLType::F16:    for (uint32_t c = 0; c < cols; ++c) static_cast<__fp16*>(y)[c] = static_cast<__fp16>(x[c]); break;
            default:               std::memcpy(y, x, cols * sizeof(float)); break;
        }
    }
    if (t == GGMLType::F32) p.plain = src;
    else check(dequantize_tensor(t, p.bytes.data(), p.plain.data(), p.plain.size()), "reference weights");
    return p;
}
MetalMatrixUnits::Weights weights(const Packed& p, GGMLType t, uint32_t rows, uint32_t cols, uint32_t experts = 1) {
    return {buffer(p.bytes), 0, p.row_bytes, p.row_bytes * rows / experts, rows / experts, cols, static_cast<uint32_t>(t)};
}
double product(const float* w, const float* x, uint32_t n) {
    double s = 0;
    for (uint32_t i = 0; i < n; ++i) s += double(w[i]) * x[i];
    return s;
}

void testMultiply() {
    const uint32_t rows = 160, cols = 512;
    for (GGMLType t : {GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0, GGMLType::Q4_1, GGMLType::Q5_1, GGMLType::F32, GGMLType::F16}) {
        const auto p = pack(t, rows, cols);
        const auto w = weights(p, t, rows, cols);
        check(g_units.supports(w), std::string("supports ") + toString(t));
        for (uint32_t batch : {16u, 33u, 50u, 64u, 101u}) {
            const auto x = noise(size_t(batch) * cols, 1.0f);
            id<MTLBuffer> bx = buffer(x, 64 * cols), out = buffer(std::vector<float>(size_t(batch + 64) * rows));
            check(run([&](id<MTLComputeCommandEncoder> e) { g_units.multiply(e, w, bx, out, batch); }), "multiply runs");
            std::vector<double> want(size_t(batch) * rows);
            for (uint32_t b = 0; b < batch; ++b)
                for (uint32_t r = 0; r < rows; ++r) want[size_t(b) * rows + r] = product(&p.plain[size_t(r) * cols], &x[size_t(b) * cols], cols);
            const float* got = static_cast<const float*>(out.contents);
            compare(std::string("multiply ") + toString(t) + " batch " + std::to_string(batch), want, [&](size_t i) { return got[i]; });
        }
    }
}

/// The size of a SIMD group's share depends on the matrix and the batch; results must not.
void testTiles() {
    const uint32_t rows = 2048, cols = 256;
    for (GGMLType t : {GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0, GGMLType::Q4_1, GGMLType::Q5_1}) {
        const auto p = pack(t, rows, cols);
        const auto w = weights(p, t, rows, cols);
        const bool small = t == GGMLType::Q6_K || t == GGMLType::Q8_0;
        for (auto [batch, tile] : {std::pair{50u, 16u}, {101u, 32u}, {150u, small ? 32u : 64u}}) {
            const std::string name = std::string("tiles of ") + std::to_string(tile) + " tokens " + toString(t);
            check(MetalMatrixUnits::tokensPerTile(w, batch) == tile, name + " are used");
            const auto x = noise(size_t(batch) * cols, 1.0f);
            id<MTLBuffer> bx = buffer(x, 64 * cols), out = buffer(std::vector<float>(size_t(batch + 64) * rows));
            check(run([&](id<MTLComputeCommandEncoder> e) { g_units.multiply(e, w, bx, out, batch); }), name + " run");
            std::vector<double> want(size_t(batch) * rows);
            for (uint32_t b = 0; b < batch; ++b)
                for (uint32_t r = 0; r < rows; ++r) want[size_t(b) * rows + r] = product(&p.plain[size_t(r) * cols], &x[size_t(b) * cols], cols);
            const float* got = static_cast<const float*>(out.contents);
            compare(name, want, [&](size_t i) { return got[i]; }, 3e-2);
            bool clean = true;
            for (size_t i = want.size(); i < size_t(batch + 64) * rows; ++i) clean = clean && got[i] == 0.0f;
            check(clean, name + " write nothing beyond the batch");
        }
    }
}

/// What prompts use beyond the plain product: unpacked weights, half precision on either side, the activation inside.
void testVariants() {
    const uint32_t rows = 160, cols = 512, most = 450;
    const std::vector<GGMLType> types = {GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0, GGMLType::Q4_1, GGMLType::Q5_1};
    std::vector<Packed> ps, qs;
    std::vector<MetalMatrixUnits::Weights> up, gate, all;
    for (GGMLType t : types) {
        ps.push_back(pack(t, rows, cols));
        qs.push_back(pack(t, rows, cols));
        up.push_back(weights(ps.back(), t, rows, cols));
        gate.push_back(weights(qs.back(), t, rows, cols));
        all.push_back(up.back());
    }
    check(g_units.unpackedBytes(all, 64) == 0 && g_units.unpackedBytes(all, most) == uint64_t(rows) * cols * 2, "room to unpack");
    check(g_units.prepare(all, {}, {}, most), "the kernels can be prepared");
    for (size_t k = 0; k < types.size(); ++k) {
        for (uint32_t batch : {16u, 50u, 320u, 333u, most}) {
            const std::string name = std::string(toString(types[k])) + " batch " + std::to_string(batch);
            const auto x = noise(size_t(batch) * cols, 1.0f);
            id<MTLBuffer> bx = buffer(x, 64 * cols), hx = buffer(halves(x), 64 * cols);
            const auto room = [&] { return buffer(std::vector<float>(size_t(batch + 64) * rows)); };
            id<MTLBuffer> plain = room(), from_half = room(), a = room(), b = room();
            std::string ran;
            id<MTLCommandBuffer> c = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            g_units.restart();
            ran = g_units.multiply(e, up[k], bx, plain, batch);
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            g_units.multiply(e, up[k], hx, from_half, batch, {.half_x = true});
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // As in a feed-forward layer: the second product may start before the first is finished.
            g_units.multiply(e, gate[k], bx, a, batch, {.half_out = true, .next = up[k]});
            g_units.multiply(e, up[k], bx, b, batch, {.same_x = true, .gate = a, .next = gate[(k + 1) % types.size()]});
            [e endEncoding];
            [c commit];
            [c waitUntilCompleted];
            check(c.status == MTLCommandBufferStatusCompleted, name + " runs");
            const bool unpacks = batch >= 320 && types[k] != GGMLType::Q8_0;
            check(ran == (unpacks ? "matrix_units_multiply_unpacked" : "matrix_units_multiply"), name + " uses " + ran);
            std::vector<double> want(size_t(batch) * rows), first(want.size()), both(want.size());
            for (uint32_t t = 0; t < batch; ++t) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const size_t i = size_t(t) * rows + r;
                    want[i] = product(&ps[k].plain[size_t(r) * cols], &x[size_t(t) * cols], cols);
                    first[i] = product(&qs[k].plain[size_t(r) * cols], &x[size_t(t) * cols], cols);
                    both[i] = first[i] / (1.0 + std::exp(-first[i])) * want[i];
                }
            }
            const float *f = static_cast<const float*>(plain.contents), *h = static_cast<const float*>(from_half.contents);
            const __fp16 *g = static_cast<const __fp16*>(a.contents), *u = static_cast<const __fp16*>(b.contents);
            compare("product " + name, want, [&](size_t i) { return f[i]; });
            compare("product of halves " + name, want, [&](size_t i) { return h[i]; });
            compare("product into halves " + name, first, [&](size_t i) { return g[i]; });
            // Two products multiplied: each brings its own error.
            compare("activated product " + name, both, [&](size_t i) { return u[i]; }, 4e-2);
        }
    }
}

void testExperts() {
    const uint32_t n_experts = 9, ff = 256, dim = 512, batch = 150;
    // Tokens per expert: none, a few, just over a tile, more than one threadgroup's share.
    const std::vector<uint32_t> counts = {0, 3, 49, 150, 17, 1, 33, 60, 25};
    std::vector<uint32_t> offsets(n_experts), tokens, active;
    for (uint32_t x = 0; x < n_experts; ++x) {
        offsets[x] = static_cast<uint32_t>(tokens.size());
        if (counts[x]) active.push_back(x);
        for (uint32_t i = 0; i < counts[x]; ++i) tokens.push_back((i * 7 + x) % batch);
    }
    active.resize(n_experts, 0xFFFFFFFFu);
    const uint32_t pairs = static_cast<uint32_t>(tokens.size());
    const MetalMatrixUnits::Groups g{buffer(counts), buffer(offsets), buffer(tokens), buffer(active), n_experts, pairs, batch};
    const auto x = noise(size_t(batch) * dim, 1.0f);

    const std::pair<GGMLType, GGMLType> kinds[] = {
        {GGMLType::IQ4_XS, GGMLType::IQ4_XS}, {GGMLType::Q4_K, GGMLType::Q4_K}, {GGMLType::Q6_K, GGMLType::Q5_K}, {GGMLType::Q8_0, GGMLType::Q8_0}, {GGMLType::Q4_1, GGMLType::Q4_1}, {GGMLType::Q5_1, GGMLType::Q5_1}};
    for (const auto& [tg, td] : kinds) {
        const auto gate = pack(tg, n_experts * ff, dim), up = pack(tg, n_experts * ff, dim), down = pack(td, n_experts * dim, ff);
        const auto wg = weights(gate, tg, n_experts * ff, dim, n_experts), wu = weights(up, tg, n_experts * ff, dim, n_experts),
                   wd = weights(down, td, n_experts * dim, ff, n_experts);
        id<MTLBuffer> bx = buffer(x), gathered = buffer(std::vector<__fp16>(size_t(pairs + 64) * dim)),
                      act = buffer(std::vector<__fp16>(size_t(pairs + 64) * ff)), out = buffer(std::vector<__fp16>(size_t(pairs + 64) * dim));
        check(run([&](id<MTLComputeCommandEncoder> e) {
            g_units.gather(e, g, bx, gathered, dim);
            g_units.gateUp(e, wg, wu, g, gathered, act);
            g_units.down(e, wd, g, act, out);
        }), "experts run");

        std::vector<double> want_act(size_t(pairs) * ff), want_out(size_t(pairs) * dim);
        for (uint32_t e = 0, i = 0; e < n_experts; ++e) {
            for (uint32_t c = 0; c < counts[e]; ++c, ++i) {
                std::vector<float> a(ff);
                for (uint32_t r = 0; r < ff; ++r) {
                    const size_t at = (size_t(e) * ff + r) * dim;
                    const double z = product(&gate.plain[at], &x[size_t(tokens[i]) * dim], dim);
                    want_act[size_t(i) * ff + r] = z / (1.0 + std::exp(-z)) * product(&up.plain[at], &x[size_t(tokens[i]) * dim], dim);
                    a[r] = static_cast<float>(want_act[size_t(i) * ff + r]);
                }
                for (uint32_t r = 0; r < dim; ++r) want_out[size_t(i) * dim + r] = product(&down.plain[(size_t(e) * dim + r) * ff], a.data(), ff);
            }
        }
        const __fp16* ga = static_cast<const __fp16*>(act.contents);
        const __fp16* go = static_cast<const __fp16*>(out.contents);
        compare(std::string("gate/up ") + toString(tg), want_act, [&](size_t i) { return double(ga[i]); });
        compare(std::string("down ") + toString(td), want_out, [&](size_t i) { return double(go[i]); });

        // The same experts by address, as when they are scattered over a cache.
        std::vector<MetalMatrixUnits::Expert> list;
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (!counts[e]) continue;
            list.push_back({wg.buf.gpuAddress + e * wg.slice_bytes, wu.buf.gpuAddress + e * wu.slice_bytes, wd.buf.gpuAddress + e * wd.slice_bytes, offsets[e], counts[e]});
        }
        const uint32_t n = static_cast<uint32_t>(list.size());
        id<MTLBuffer> bl = buffer(list), act2 = buffer(std::vector<__fp16>(size_t(pairs + 64) * ff)), out2 = buffer(std::vector<__fp16>(size_t(pairs + 64) * dim));
        check(g_units.prepareAt(wg, wu, wd), "experts by address can be prepared");
        check(run([&](id<MTLComputeCommandEncoder> e) {
            for (id<MTLBuffer> b : {wg.buf, wu.buf, wd.buf}) [e useResource:b usage:MTLResourceUsageRead];
            g_units.gateUp(e, wg, wu, bl, n, 150, gathered, act2);
            g_units.down(e, wd, bl, n, 150, act2, out2);
        }), "experts by address run");
        check(std::memcmp(act.contents, act2.contents, act.length) == 0 && std::memcmp(out.contents, out2.contents, out.length) == 0,
              std::string("experts by address give the same ") + toString(tg));
    }
}

void testAttention() {
    for (uint32_t dim : {32u, 64u, 128u, 192u, 256u}) {
        for (uint32_t window : {0u, 40u}) {
            for (bool by_position : {false, true}) {  // the cache: all positions of a head, or all heads of a position, together
            for (const auto& [start, batch] : {std::pair<uint32_t, uint32_t>{0, 45}, {37, 16}, {200, 130}}) {
                const uint32_t heads = 4, kv = 2, seq = 384, layer = 1;
                const size_t cells = size_t(layer + 1) * kv * seq * dim;
                const auto k = noise(cells, 1.0f), v = noise(cells, 1.0f), q = noise(size_t(batch) * heads * dim, 1.5f);
                const auto hk = halves(k), hv = halves(v);
                const size_t first = size_t(layer) * kv * seq * dim, per_head = by_position ? dim : size_t(seq) * dim, stride = by_position ? kv * dim : dim;
                const MetalMatrixUnits::Attention a{start, batch, window, heads, kv, dim, first, per_head, static_cast<uint32_t>(stride), 1.0f / std::sqrt(float(dim))};
                check(g_units.supports(a), "supports attention");
                id<MTLBuffer> bq = buffer(q, 32 * heads * dim), bk = buffer(hk), bv = buffer(hv), out = buffer(std::vector<float>(size_t(batch + 32) * heads * dim));
                check(run([&](id<MTLComputeCommandEncoder> e) { g_units.attend(e, a, bq, bk, bv, out); }), "attention runs");
                std::vector<double> want(size_t(batch) * heads * dim);
                for (uint32_t b = 0; b < batch; ++b) {
                    for (uint32_t h = 0; h < heads; ++h) {
                        const size_t base = first + h / (heads / kv) * per_head;
                        const uint32_t own = start + b, oldest = window && own + 1 > window ? own + 1 - window : 0;
                        std::vector<double> s;
                        for (uint32_t p = oldest; p <= own; ++p) {
                            double x = 0;
                            for (uint32_t d = 0; d < dim; ++d) x += double(q[(size_t(b) * heads + h) * dim + d]) * double(hk[base + size_t(p) * stride + d]);
                            s.push_back(x * a.scale);
                        }
                        const double top = *std::max_element(s.begin(), s.end());
                        double sum = 0;
                        for (auto& x : s) sum += x = std::exp(x - top);
                        for (uint32_t p = oldest; p <= own; ++p)
                            for (uint32_t d = 0; d < dim; ++d) want[(size_t(b) * heads + h) * dim + d] += s[p - oldest] / sum * double(hv[base + size_t(p) * stride + d]);
                    }
                }
                const float* got = static_cast<const float*>(out.contents);
                compare("attention dim " + std::to_string(dim) + " window " + std::to_string(window) + " start " + std::to_string(start), want, [&](size_t i) { return got[i]; });
            }
            }
        }
    }
}

void testReduce() {
    const uint32_t batch = 21, used = 3, dim = 256, n = batch * used;
    const auto out = halves(noise(size_t(n) * dim, 2.0f));
    const auto weights = noise(n, 1.0f), hidden = noise(size_t(batch) * dim, 3.0f);
    std::vector<uint32_t> pairs(n);
    std::iota(pairs.begin(), pairs.end(), 0u);
    std::shuffle(pairs.begin(), pairs.end(), g_rng);
    id<MTLBuffer> bh = buffer(hidden), bo = buffer(out), bw = buffer(weights), bp = buffer(pairs);
    check(run([&](id<MTLComputeCommandEncoder> e) { g_units.reduce(e, bo, bw, bp, bh, batch, used, dim); }), "reduce runs");
    std::vector<double> want(hidden.begin(), hidden.end());
    for (uint32_t b = 0; b < batch; ++b)
        for (uint32_t s = b * used; s < (b + 1) * used; ++s)
            for (uint32_t d = 0; d < dim; ++d) want[size_t(b) * dim + d] += double(weights[s]) * double(out[size_t(pairs[s]) * dim + d]);
    const float* got = static_cast<const float*>(bh.contents);
    compare("reduce", want, [&](size_t i) { return got[i]; });
}

void testRest() {
    const uint32_t dim = 64;
    const auto x = noise(size_t(5) * dim, 1.0f);
    id<MTLBuffer> b = buffer(x);
    check(run([&](id<MTLComputeCommandEncoder> e) { g_units.moveRow(e, b, 3, dim); }), "move row runs");
    check(std::memcmp(b.contents, &x[3 * dim], dim * sizeof(float)) == 0, "row moved to the front");

    Packed p = pack(GGMLType::IQ4_XS, 64, 512);
    auto w = weights(p, GGMLType::IQ4_XS, 64, 512);
    w.rows = 48;
    check(!g_units.supports(w), "refuses rows that do not fill a tile");
    w.rows = 64; w.offset = 8;
    check(!g_units.supports(w), "refuses weights that are not aligned");
    w.offset = 0; w.type = static_cast<uint32_t>(GGMLType::Q2_K);
    check(!g_units.supports(w), "refuses unknown formats");
}

} // namespace

int main() {
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) { std::cout << "No Metal device: nothing to test\n"; return 0; }
        g_queue = [g_device newCommandQueue];

        setenv("HYDROXL_MATRIX_UNITS", "0", 1);
        g_units.init(g_device);
        check(!g_units.available() && !g_units.reason().empty(), "can be switched off");
        unsetenv("HYDROXL_MATRIX_UNITS");
        g_units.init(g_device);
        if (!g_units.available()) {
            check(!g_units.reason().empty(), "says why the units are not used");
            check(g_units.reason().find("do not compile") == std::string::npos, g_units.reason());  // this GPU and system have them
            std::cout << "Matrix units not used on " << g_device.name.UTF8String << ": " << g_units.reason() << "; kernels NOT tested here\n";
        } else {
            testMultiply();
            testTiles();
            testVariants();
            testExperts();
            testAttention();
            testReduce();
            testRest();
        }
    }
    std::cout << "Passed: " << g_pass << ", failed: " << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
