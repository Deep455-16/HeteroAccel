// tests/metal/test_metal_projections.mm
// The combined decode products against a plain reference in double precision: every weight format, alone and with the
// steps they take along: the norm of the input, the sum with the residual stream, gate and up.

#import <Metal/Metal.h>

#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/MetalProjections.h"

#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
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
MetalProjections    g_kernels;
std::mt19937        g_rng(11);

std::vector<float> noise(size_t n, float sigma, float mean = 0.0f) {
    std::normal_distribution<float> d(mean, sigma);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g_rng);
    return v;
}
template <class T> id<MTLBuffer> buffer(const std::vector<T>& v) {
    return [g_device newBufferWithBytes:v.data() length:v.size() * sizeof(T) options:MTLResourceStorageModeShared];
}

/// Random weights in a packed format, `skip` bytes into their buffer, and what they stand for.
struct Packed {
    std::vector<float>        plain;
    MetalProjections::Weights w;
};
Packed pack(GGMLType t, uint32_t rows, uint32_t cols, uint64_t skip = 32) {
    Packed p;
    p.plain = noise(size_t(rows) * cols, 0.05f, 0.01f);
    const uint64_t row_bytes = uint64_t(cols) / ggml_type_block_size(t) * ggml_type_block_bytes(t);
    std::vector<uint8_t> bytes(skip + row_bytes * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = p.plain.data() + size_t(r) * cols;
        void* y = bytes.data() + skip + r * row_bytes;
        switch (t) {
            case GGMLType::IQ4_XS: quantize_row_iq4_xs_ref(x, static_cast<block_iq4_xs*>(y), cols); break;
            case GGMLType::Q4_K:   quantize_row_q4_K_ref(x, static_cast<block_q4_K*>(y), cols); break;
            case GGMLType::Q5_K:   quantize_row_q5_K_ref(x, static_cast<block_q5_K*>(y), cols); break;
            case GGMLType::Q6_K:   quantize_row_q6_K_ref(x, static_cast<block_q6_K*>(y), cols); break;
            case GGMLType::Q8_0:   ::quantize_row_q8_0_ref(x, static_cast<block_q8_0*>(y), cols); break;
            default:               break;
        }
    }
    check(dequantize_tensor(t, bytes.data() + skip, p.plain.data(), p.plain.size()), "reference weights");
    p.w = {buffer(bytes), skip, row_bytes, row_bytes * rows, rows, cols, static_cast<uint32_t>(t)};
    return p;
}

std::vector<double> product(const float* w, uint32_t rows, const std::vector<double>& x) {
    std::vector<double> y(rows);
    const size_t cols = x.size();
    for (uint32_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < cols; ++c) y[r] += double(w[r * cols + c]) * x[c];
    return y;
}
std::vector<double> normed(const std::vector<float>& x, const std::vector<float>& norm, double eps) {
    double squares = 0;
    for (float v : x) squares += double(v) * v;
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = double(x[i]) * norm[i] / std::sqrt(squares / x.size() + eps);
    return y;
}
std::vector<double> plain(const std::vector<float>& x) { return {x.begin(), x.end()}; }

void run(const std::string& what, const MetalProjections::Job& job, const std::vector<double>& want) {
    check(g_kernels.prepare(job), what + " can be prepared");
    id<MTLCommandBuffer> c = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    g_kernels.encode(e, job);
    [e endEncoding];
    [c commit];
    [c waitUntilCompleted];
    check(c.status == MTLCommandBufferStatusCompleted, what + " runs");
    const float* got = static_cast<const float*>(job.out.contents);
    double size = 0, worst = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        size += want[i] * want[i];
        worst = std::isfinite(got[i]) ? std::max(worst, std::abs(got[i] - want[i])) : INFINITY;
    }
    worst /= std::max(1.0, std::sqrt(size / want.size()));  // typical results are 1 to 10; single ones may cancel out
    check(worst < 2e-5, what + ": largest error " + std::to_string(worst));
    check(got[want.size()] == 1234.0f, what + " writes nothing behind its rows");
}

id<MTLBuffer> room(const std::vector<float>& before) {
    auto v = before;
    v.push_back(1234.0f);
    return buffer(v);
}

void testFormat(GGMLType t) {
    const std::string name = toString(t);
    const float eps = 1e-5f;
    for (uint32_t cols : {256u, 768u, 1280u, 2048u}) {
        for (uint32_t rows : {1u, 7u, 66u}) {
            const std::string at = name + " " + std::to_string(rows) + " x " + std::to_string(cols);
            const auto a = pack(t, rows, cols), b = pack(t, rows, cols, 64);
            const auto x = noise(cols, 3.0f), norm = noise(cols, 0.3f, 1.0f), before = noise(rows, 1.0f);
            id<MTLBuffer> bx = buffer(x), bn = buffer(norm);
            const auto y = product(a.plain.data(), rows, plain(x)), yn = product(a.plain.data(), rows, normed(x, norm, eps));
            const auto zn = product(b.plain.data(), rows, normed(x, norm, eps));
            auto sum = y, sum_n = yn, act = yn;
            for (uint32_t r = 0; r < rows; ++r) {
                sum[r] += before[r];
                sum_n[r] += before[r];
                act[r] = yn[r] / (1.0 + std::exp(-yn[r])) * zn[r];
            }
            run(at, {.a = a.w, .x = bx, .out = room(before)}, y);
            run(at + " with norm", {.a = a.w, .x = bx, .out = room(before), .norm = bn, .eps = eps}, yn);
            run(at + " with sum", {.a = a.w, .x = bx, .out = room(before), .add = true}, sum);
            run(at + " with norm and sum", {.a = a.w, .x = bx, .out = room(before), .norm = bn, .eps = eps, .add = true}, sum_n);
            run(at + " gate and up", {.a = a.w, .b = b.w, .x = bx, .out = room(before), .norm = bn, .eps = eps}, act);
        }
    }
}

void testRefusals() {
    auto w = pack(GGMLType::Q4_K, 4, 256).w;
    check(g_kernels.supports(w), "whole blocks are supported");
    auto odd = w;
    odd.cols = 128;
    check(!g_kernels.supports(odd), "half a block is refused");
    odd = w;
    odd.offset = 2;
    check(!g_kernels.supports(odd), "unaligned words are refused");
    odd = w;
    odd.type = static_cast<uint32_t>(GGMLType::Q4_0);
    check(!g_kernels.supports(odd), "an unknown format is refused");
    auto other = pack(GGMLType::Q6_K, 4, 256).w;
    check(!g_kernels.prepare({.a = w, .b = other, .x = w.buf, .out = w.buf}), "gate and up of different formats are refused");
}

}  // namespace

int main() {
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            std::cout << "No Metal device: nothing to test\n";
            return 0;
        }
        g_queue = [g_device newCommandQueue];
        g_kernels.init(g_device);
        check(g_kernels.available(), "the kernels compile");
        if (g_kernels.available()) {
            for (GGMLType t : {GGMLType::IQ4_XS, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::Q8_0}) testFormat(t);
            testRefusals();
        }
    }
    std::cout << "Passed: " << g_pass << ", failed: " << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
