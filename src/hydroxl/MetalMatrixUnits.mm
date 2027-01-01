#include "hydroxl/MetalMatrixUnits.h"

#include "hydroxl/HydroXLTypes.h"

#include <algorithm>
#include <cstdlib>

namespace agr {
namespace hydroxl {
namespace {

// Written after Apple's "Metal Performance Primitives Programming Guide" and measured on an M5 Pro. What mattered most:
// operands that come from memory are read directly rather than through threadgroup memory, and the accumulators of a
// SIMD group stay small (32 x 32 or 64 x 32), because more registers mean fewer threads in flight.
//
// With enough tokens it pays to unpack a matrix once and multiply from memory: that reaches 98% of what the units can do.
const char* const kSource = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant uint TYPE_A [[function_constant(0)]];
constant uint TYPE_B [[function_constant(1)]];

/// IQ4: the values of both codes in a byte.
constant half2 kIQ4[256] = {
    {-127,-127}, {-104,-127}, {-83,-127}, {-65,-127}, {-49,-127}, {-35,-127}, {-22,-127}, {-10,-127},
    {1,-127}, {13,-127}, {25,-127}, {38,-127}, {53,-127}, {69,-127}, {89,-127}, {113,-127},
    {-127,-104}, {-104,-104}, {-83,-104}, {-65,-104}, {-49,-104}, {-35,-104}, {-22,-104}, {-10,-104},
    {1,-104}, {13,-104}, {25,-104}, {38,-104}, {53,-104}, {69,-104}, {89,-104}, {113,-104},
    {-127,-83}, {-104,-83}, {-83,-83}, {-65,-83}, {-49,-83}, {-35,-83}, {-22,-83}, {-10,-83},
    {1,-83}, {13,-83}, {25,-83}, {38,-83}, {53,-83}, {69,-83}, {89,-83}, {113,-83},
    {-127,-65}, {-104,-65}, {-83,-65}, {-65,-65}, {-49,-65}, {-35,-65}, {-22,-65}, {-10,-65},
    {1,-65}, {13,-65}, {25,-65}, {38,-65}, {53,-65}, {69,-65}, {89,-65}, {113,-65},
    {-127,-49}, {-104,-49}, {-83,-49}, {-65,-49}, {-49,-49}, {-35,-49}, {-22,-49}, {-10,-49},
    {1,-49}, {13,-49}, {25,-49}, {38,-49}, {53,-49}, {69,-49}, {89,-49}, {113,-49},
    {-127,-35}, {-104,-35}, {-83,-35}, {-65,-35}, {-49,-35}, {-35,-35}, {-22,-35}, {-10,-35},
    {1,-35}, {13,-35}, {25,-35}, {38,-35}, {53,-35}, {69,-35}, {89,-35}, {113,-35},
    {-127,-22}, {-104,-22}, {-83,-22}, {-65,-22}, {-49,-22}, {-35,-22}, {-22,-22}, {-10,-22},
    {1,-22}, {13,-22}, {25,-22}, {38,-22}, {53,-22}, {69,-22}, {89,-22}, {113,-22},
    {-127,-10}, {-104,-10}, {-83,-10}, {-65,-10}, {-49,-10}, {-35,-10}, {-22,-10}, {-10,-10},
    {1,-10}, {13,-10}, {25,-10}, {38,-10}, {53,-10}, {69,-10}, {89,-10}, {113,-10},
    {-127,1}, {-104,1}, {-83,1}, {-65,1}, {-49,1}, {-35,1}, {-22,1}, {-10,1},
    {1,1}, {13,1}, {25,1}, {38,1}, {53,1}, {69,1}, {89,1}, {113,1},
    {-127,13}, {-104,13}, {-83,13}, {-65,13}, {-49,13}, {-35,13}, {-22,13}, {-10,13},
    {1,13}, {13,13}, {25,13}, {38,13}, {53,13}, {69,13}, {89,13}, {113,13},
    {-127,25}, {-104,25}, {-83,25}, {-65,25}, {-49,25}, {-35,25}, {-22,25}, {-10,25},
    {1,25}, {13,25}, {25,25}, {38,25}, {53,25}, {69,25}, {89,25}, {113,25},
    {-127,38}, {-104,38}, {-83,38}, {-65,38}, {-49,38}, {-35,38}, {-22,38}, {-10,38},
    {1,38}, {13,38}, {25,38}, {38,38}, {53,38}, {69,38}, {89,38}, {113,38},
    {-127,53}, {-104,53}, {-83,53}, {-65,53}, {-49,53}, {-35,53}, {-22,53}, {-10,53},
    {1,53}, {13,53}, {25,53}, {38,53}, {53,53}, {69,53}, {89,53}, {113,53},
    {-127,69}, {-104,69}, {-83,69}, {-65,69}, {-49,69}, {-35,69}, {-22,69}, {-10,69},
    {1,69}, {13,69}, {25,69}, {38,69}, {53,69}, {69,69}, {89,69}, {113,69},
    {-127,89}, {-104,89}, {-83,89}, {-65,89}, {-49,89}, {-35,89}, {-22,89}, {-10,89},
    {1,89}, {13,89}, {25,89}, {38,89}, {53,89}, {69,89}, {89,89}, {113,89},
    {-127,113}, {-104,113}, {-83,113}, {-65,113}, {-49,113}, {-35,113}, {-22,113}, {-10,113},
    {1,113}, {13,113}, {25,113}, {38,113}, {53,113}, {69,113}, {89,113}, {113,113}};

// ---------------------------------------------------------------- packed weights

// A cooperative tensor of 32 rows x 32 columns gives every thread four rows, and in each of them the columns
// c..c+3 and c+16..c+19. probe() checks that.
//
// A thread walks along its four rows in steps of 32 weights. `head` holds the scales of 256 weights, so that only the
// codes are read at every step.
struct Rows {
    device const uchar* at[4];
    uint  column[4];
    uint4 head[4];
    half  factor[4];
    uint  lo[4], hi[4]; // the codes; Q4_1, Q5_1: both halves in lo, scale and offset in hi
    uint  fifth[8];   // Q5_K: the fifth bits of 256 weights; Q5_1: of 32
};

inline uint word(device const uchar* p) { return as_type<uint>(uchar4(*(device const packed_uchar4*)p)); }
inline half half_at(device const uchar* p) { return *(device const half*)p; }
inline uint byte_of(uint4 h, uint i) { return (h[i >> 2] >> (8u * (i & 3u))) & 255u; }

inline uint block_bytes(uint type) { return type == 23 ? 136u : type == 12 ? 144u : type == 13 ? 176u : type == 14 ? 210u : type == 3 ? 160u : type == 7 ? 192u : 272u; }

/// The scales of the next 256 weights.
inline void read_head(uint type, thread Rows& v) {
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        device const uchar* b = v.at[r];
        if (type == 23) v.head[r].xy = *(device const uint2*)b;
        else if (type == 12 || type == 13) {
            v.head[r] = *(device const uint4*)b;
            if (type == 13) {
                v.fifth[r] = *(device const uint*)(b + 16u + v.column[r]);
                v.fifth[4 + r] = *(device const uint*)(b + 32u + v.column[r]);
            }
        }
        else if (type == 14) {
            v.head[r] = uint4(word(b + 192), word(b + 196), word(b + 200), word(b + 204));
            v.factor[r] = half_at(b + 208);
        }
    }
}

/// The codes of step s (32 weights) of the current 256.
inline void read_codes(uint type, thread Rows& v, uint s) {
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        device const uchar* b = v.at[r];
        const uint c = v.column[r];
        if (type == 23) {         // IQ4_XS: 256 weights in 136 bytes
            v.lo[r] = *(device const uint*)(b + 8u + s * 16u + c);
        } else if (type == 12) {  // Q4_K: in 144 bytes
            if (s & 1u) continue;  // one word holds the codes of two steps
            device const uchar* q = b + 16u + (s >> 1) * 32u + c;
            v.lo[r] = *(device const uint*)q;
            v.hi[r] = *(device const uint*)(q + 16);
        } else if (type == 13) {  // Q5_K: in 176 bytes
            if (s & 1u) continue;
            device const uchar* q = b + 48u + (s >> 1) * 32u + c;
            v.lo[r] = *(device const uint*)q;
            v.hi[r] = *(device const uint*)(q + 16);
        } else if (type == 14) {  // Q6_K: in 210 bytes
            const uint part = s >> 2, sub = s & 3u;
            device const uchar* q = b + part * 64u + (sub & 1u) * 32u + c;
            device const uchar* h = b + 128u + part * 32u + c;
            v.lo[r] = ((word(q) >> (4u * (sub >> 1))) & 0x0f0f0f0fu) | (((word(h) >> (2u * sub)) & 0x03030303u) << 4);
            v.hi[r] = ((word(q + 16) >> (4u * (sub >> 1))) & 0x0f0f0f0fu) |
                      (((word(h + 16) >> (2u * sub)) & 0x03030303u) << 4);
        } else if (type == 3) {   // Q4_1: 32 weights in 20 bytes
            v.hi[r] = *(device const uint*)(b + s * 20u);
            v.lo[r] = *(device const uint*)(b + s * 20u + 4u + c);
        } else if (type == 7) {   // Q5_1: 32 weights in 24 bytes
            v.hi[r] = *(device const uint*)(b + s * 24u);
            v.fifth[r] = *(device const uint*)(b + s * 24u + 4u) >> c;
            v.lo[r] = *(device const uint*)(b + s * 24u + 8u + c);
        } else {                  // Q8_0: 32 weights in 34 bytes
            v.factor[r] = half_at(b + s * 34u);
            v.lo[r] = word(b + s * 34u + 2u + c);
            v.hi[r] = word(b + s * 34u + 18u + c);
        }
    }
}

template<class T> inline void unpack(uint type, thread T& w, thread const Rows& v, uint s) {
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        half4 lo, hi;
        const uint4 h = v.head[r];
        if (type == 23) {
            const int level = int(((h.y >> (4u * s)) & 15u) | (((h.x >> (16u + 2u * s)) & 3u) << 4)) - 32;
            const half scale = half(float(as_type<half>(ushort(h.x))) * float(level));
            const uchar4 q = as_type<uchar4>(v.lo[r]);
            const half2 a = kIQ4[q.x], b = kIQ4[q.y], c = kIQ4[q.z], d = kIQ4[q.w];
            lo = half4(a.x, b.x, c.x, d.x) * scale;
            hi = half4(a.y, b.y, c.y, d.y) * scale;
        } else if (type == 12 || type == 13) {  // d, dmin, then twelve bytes with eight scales and eight minima
            uint up, down;
            if (s < 4) { up = byte_of(h, 4u + s) & 63u; down = byte_of(h, 8u + s) & 63u; }
            else {
                const uint last = byte_of(h, 8u + s);
                up = (last & 15u) | ((byte_of(h, s) & 0xC0u) >> 2);
                down = (last >> 4) | ((byte_of(h, 4u + s) & 0xC0u) >> 2);
            }
            const float2 d = float2(as_type<half2>(h.x));
            const half4 scale = half4(half(d.x * float(up))), low = half4(half(-d.y * float(down)));
            uint a = (v.lo[r] >> (4u * (s & 1u))) & 0x0f0f0f0fu, b = (v.hi[r] >> (4u * (s & 1u))) & 0x0f0f0f0fu;
            if (type == 13) {
                a |= ((v.fifth[r] >> s) & 0x01010101u) << 4;
                b |= ((v.fifth[4 + r] >> s) & 0x01010101u) << 4;
            }
            lo = fma(half4(as_type<uchar4>(a)), scale, low);
            hi = fma(half4(as_type<uchar4>(b)), scale, low);
        } else if (type == 14) {
            const float d = float(v.factor[r]);
            lo = (half4(as_type<uchar4>(v.lo[r])) - 32.0h) * half(d * float(char(byte_of(h, 2u * s))));
            hi = (half4(as_type<uchar4>(v.hi[r])) - 32.0h) * half(d * float(char(byte_of(h, 2u * s + 1u))));
        } else if (type == 3 || type == 7) {  // a byte holds weights j and j + 16
            const half2 d = as_type<half2>(v.hi[r]);
            uint a = v.lo[r] & 0x0f0f0f0fu, b = (v.lo[r] >> 4) & 0x0f0f0f0fu;
            if (type == 7) {  // four neighbouring bits each, to bit 4 of four bytes
                const uint4 bit = uint4(0, 1, 2, 3);
                a |= as_type<uint>(uchar4(((uint4(v.fifth[r]) >> bit) & 1u) << 4));
                b |= as_type<uint>(uchar4(((uint4(v.fifth[r] >> 16) >> bit) & 1u) << 4));
            }
            lo = fma(half4(as_type<uchar4>(a)), half4(d.x), half4(d.y));
            hi = fma(half4(as_type<uchar4>(b)), half4(d.x), half4(d.y));
        } else {
            lo = half4(as_type<char4>(v.lo[r])) * v.factor[r];
            hi = half4(as_type<char4>(v.hi[r])) * v.factor[r];
        }
        #pragma unroll
        for (ushort j = 0; j < 4; ++j) {
            w[r * 4 + j] = lo[j];
            w[16 + r * 4 + j] = hi[j];
        }
    }
}

// ---------------------------------------------------------------- products with packed weights

constexpr constant auto kAdd = matmul2d_descriptor::mode::multiply_accumulate;
template<class X, int N> using Rows32 = tensor<device X, extents<int, 32, N>, tensor_inline>;
template<int N> using Product = matmul2d<matmul2d_descriptor(N, 32, 32, false, true, true, kAdd), execution_simdgroup>;

/// c[token][row] = 32 rows of weights * x[token], for N tokens. The next codes are read while multiplying.
template<int N, class X, class O, class C>
inline void product(uint type, thread const O& op, thread C& c, device const uchar* rows, ulong row_bytes,
                    device X* x, uint cols) {
    auto w = op.template get_right_input_cooperative_tensor<X, half, float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    Rows v;
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        const auto first = w.get_multidimensional_index(ushort(r * 4));
        v.at[r] = rows + ulong(first[1]) * row_bytes;
        v.column[r] = uint(first[0]);
    }
    read_head(type, v);
    read_codes(type, v, 0);
    for (uint k = 0; k < cols; k += 256) {
        #pragma unroll
        for (ushort s = 0; s < 8; ++s) {
            unpack(type, w, v, s);
            if (s < 7) read_codes(type, v, s + 1);
            else if (k + 256 < cols) {
                #pragma unroll
                for (ushort r = 0; r < 4; ++r) v.at[r] += block_bytes(type);
                read_head(type, v);
                read_codes(type, v, 0);
            }
            Rows32<X, N> b(x + k + s * 32, extents<int, 32, N>(), array<int, 2>{1, int(cols)});
            op.run(b, w, c);
        }
    }
}

struct MultiplyArgs { ulong offset, row_bytes; uint rows, cols, batch, tile; };

// What becomes of a product: TYPE_B = 0 float, 1 half, 2 half after silu(gate) * product
inline half bounded(float a) { return half(clamp(a, -65504.0f, 65504.0f)); }

template<int N, class Op, class W, class C>
inline void finish(thread const Op& op, thread const W&, thread C& c, device float* Y, device half* G, constant MultiplyArgs& p,
                   uint row, uint token) {
    const auto size = dextents<int, 2>(32, min(N, int(p.batch - token)));
    const auto stride = array<int, 2>{1, int(p.rows)};
    const ulong at = ulong(token) * p.rows + row;
    if (TYPE_B == 0) {
        auto d = tensor<device float, dextents<int, 2>, tensor_inline>(Y + at, size, stride);
        c.store(d);
        return;
    }
    auto y = op.template get_destination_cooperative_tensor<Rows32<half, N>, W, half>();
    if (TYPE_B == 2) {
        auto g = tensor<device half, dextents<int, 2>, tensor_inline>(G + at, size, stride);
        y.load(g);
        #pragma unroll
        for (ushort i = 0; i < c.get_capacity(); ++i) { const float a = y[i]; y[i] = bounded(a / (1.0f + exp(-a)) * c[i]); }
    } else {
        #pragma unroll
        for (ushort i = 0; i < c.get_capacity(); ++i) y[i] = bounded(c[i]);
    }
    auto d = tensor<device half, dextents<int, 2>, tensor_inline>((device half*)Y + at, size, stride);
    y.store(d);
}

template<int N, class X> inline void multiply_tile(device const uchar* W, device X* x, device float* Y, device half* G,
                                                   constant MultiplyArgs& p, uint row, uint token) {
    const Product<N> op;
    using W32 = decltype(op.template get_right_input_cooperative_tensor<X, half, float>());
    auto c = op.template get_destination_cooperative_tensor<Rows32<X, N>, W32, float>();
    product<N>(TYPE_A, op, c, W + p.offset + row * p.row_bytes, p.row_bytes, x + ulong(token) * p.cols, p.cols);
    W32 w;
    finish<N>(op, w, c, Y, G, p, row, token);
}

#define MULTIPLY(NAME, X)                                                                                              \
    kernel void NAME(device const uchar* W [[buffer(0)]], device X* x [[buffer(1)]], device float* Y [[buffer(2)]],    \
                     constant MultiplyArgs& p [[buffer(3)]], device half* G [[buffer(4)]],                             \
                     uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],             \
                     uint sgs [[simdgroups_per_threadgroup]]) {                                                        \
        const uint row = (g.x * sgs + sg) * 32, token = g.y * p.tile;                                                  \
        if (row >= p.rows) return;                                                                                     \
        const uint left = min(p.tile, p.batch - token);                                                                \
        if (left > 32) multiply_tile<64>(W, x, Y, G, p, row, token);                                                   \
        else if (left > 16) multiply_tile<32>(W, x, Y, G, p, row, token);                                              \
        else multiply_tile<16>(W, x, Y, G, p, row, token);                                                             \
    }
MULTIPLY(multiply, float)
MULTIPLY(multiply_half, half)

kernel void to_half(device const float4* x [[buffer(0)]], device half4* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = half4(clamp(x[i], -65504.0f, 65504.0f));
}

/// out[row][column] = the weights in half precision. A SIMD group takes 32 rows and 256 columns.
kernel void unpack_weights(device const uchar* W [[buffer(0)]], device half4* out [[buffer(1)]], constant MultiplyArgs& p [[buffer(2)]],
                           uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint first = g.y * 32 + (lane >> 2), column = (lane & 3u) * 4;
    Rows v;
    #pragma unroll
    for (ushort r = 0; r < 4; ++r) {
        v.at[r] = W + p.offset + ulong(first + r * 8) * p.row_bytes + g.x * block_bytes(TYPE_A);
        v.column[r] = column;
    }
    read_head(TYPE_A, v);
    half w[32];
    #pragma unroll
    for (ushort s = 0; s < 8; ++s) {
        read_codes(TYPE_A, v, s);
        unpack(TYPE_A, w, v, s);
        #pragma unroll
        for (ushort r = 0; r < 4; ++r) {
            device half4* to = out + (ulong(first + r * 8) * p.cols + g.x * 256 + s * 32 + column) / 4;
            to[0] = half4(w[r * 4], w[r * 4 + 1], w[r * 4 + 2], w[r * 4 + 3]);
            to[4] = half4(w[16 + r * 4], w[17 + r * 4], w[18 + r * 4], w[19 + r * 4]);
        }
    }
}

template<int N> inline void unpacked_tile(device half* W, device half* X, device float* Y, device half* G, constant MultiplyArgs& p,
                                          uint row, uint token) {
    const matmul2d<matmul2d_descriptor(N, 32, 64, false, true, true, kAdd), execution_simdgroup> op;
    using TX = tensor<device half, extents<int, 64, N>, tensor_inline>;
    using TW = tensor<device half, extents<int, 64, 32>, tensor_inline>;
    auto c = op.template get_destination_cooperative_tensor<TX, TW, float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    const array<int, 2> stride{1, int(p.cols)};
    for (uint k = 0; k < p.cols; k += 64) {
        TX x(X + ulong(token) * p.cols + k, extents<int, 64, N>(), stride);
        TW w(W + ulong(row) * p.cols + k, extents<int, 64, 32>(), stride);
        op.run(x, w, c);
    }
    const Product<N> as;
    auto w = as.template get_right_input_cooperative_tensor<half, half, float>();
    finish<N>(as, w, c, Y, G, p, row, token);
}

/// The same with unpacked weights. Four SIMD groups share 64 rows and 128 tokens.
kernel void multiply_unpacked(device half* W [[buffer(0)]], device half* X [[buffer(1)]], device float* Y [[buffer(2)]],
                              constant MultiplyArgs& p [[buffer(3)]], device half* G [[buffer(4)]],
                              uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = (g.x * 2 + (sg & 1u)) * 32, token = (g.y * 2 + (sg >> 1)) * 64;
    if (row >= p.rows || token >= p.batch) return;
    if (p.batch - token > 32) unpacked_tile<64>(W, X, Y, G, p, row, token);
    else unpacked_tile<32>(W, X, Y, G, p, row, token);
}

/// Weights that are stored as numbers need no unpacking.
template<class T> inline void multiply_plain(device T* W, device float* X, device float* Y, constant MultiplyArgs& p, uint2 g) {
    const int row = int(g.x * 32), token = int(g.y * 32);
    auto A = tensor(W + p.offset / sizeof(T), dextents<int, 2>(p.cols, p.rows));
    auto B = tensor(X, dextents<int, 2>(p.cols, p.batch));
    auto Y2 = tensor(Y, dextents<int, 2>(p.rows, p.batch));
    matmul2d<matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, true), execution_simdgroup> op;
    auto a = A.slice(0, row);
    auto b = B.slice(0, token);
    auto d = Y2.slice(row, token);
    op.run(b, a, d);
}
kernel void multiply_f32(device float* W [[buffer(0)]], device float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                         constant MultiplyArgs& p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) { multiply_plain(W, X, Y, p, g); }
kernel void multiply_f16(device half* W [[buffer(0)]], device float* X [[buffer(1)]], device float* Y [[buffer(2)]],
                         constant MultiplyArgs& p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]]) { multiply_plain(W, X, Y, p, g); }

// ---------------------------------------------------------------- experts

struct GroupArgs { ulong offset_a, offset_b, slice_a, slice_b, row_a, row_b; uint rows, cols; };

kernel void gather(device const float4* x [[buffer(0)]], device const uint* tokens [[buffer(1)]], device half4* y [[buffer(2)]],
                   constant uint& dim4 [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    y[ulong(at.y) * dim4 + at.x] = half4(x[ulong(tokens[at.y]) * dim4 + at.x]);
}

/// hidden[token] += the outputs of its experts, each with its weight.
kernel void reduce(device float4* hidden [[buffer(0)]], device const half4* out [[buffer(1)]], device const float* weights [[buffer(2)]],
                   device const uint* pairs [[buffer(3)]], constant uint2& p [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    float4 sum = 0;
    for (uint s = id.y * p.y; s < (id.y + 1) * p.y; ++s) sum += weights[s] * float4(out[ulong(pairs[s]) * p.x + id.x]);
    hidden[ulong(id.y) * p.x + id.x] += sum;
}

/// Copies one row to the front.
kernel void move_row(device float4* x [[buffer(0)]], constant uint2& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    x[i] = x[ulong(p.x) * p.y + i];
}

template<int N> inline void gate_up_tile(device const uchar* A, device const uchar* B, device half* X, device half* Y,
                                         constant GroupArgs& p, uint expert, uint row, uint pair, uint count) {
    const Product<N> op;
    using W32 = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto c = op.template get_destination_cooperative_tensor<Rows32<half, N>, W32, float>();
    auto y = op.template get_destination_cooperative_tensor<Rows32<half, N>, W32, half>();
    device half* x = X + ulong(pair) * p.cols;
    product<N>(TYPE_A, op, c, A + p.offset_a + expert * p.slice_a + row * p.row_a, p.row_a, x, p.cols);
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) { const float a = c[i]; y[i] = half(min(a / (1.0f + exp(-a)), 65504.0f)); }
    product<N>(TYPE_B, op, c, B + p.offset_b + expert * p.slice_b + row * p.row_b, p.row_b, x, p.cols);
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) y[i] = half(clamp(float(y[i]) * c[i], -65504.0f, 65504.0f));
    auto d = tensor<device half, dextents<int, 2>, tensor_inline>(Y + ulong(pair) * p.rows + row,
        dextents<int, 2>(32, min(N, int(count))), array<int, 2>{1, int(p.rows)});
    y.store(d);
}

template<int N> inline void down_tile(device const uchar* A, device half* X, device half* Y, constant GroupArgs& p,
                                      uint expert, uint row, uint pair, uint count) {
    const Product<N> op;
    using W32 = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto c = op.template get_destination_cooperative_tensor<Rows32<half, N>, W32, float>();
    auto y = op.template get_destination_cooperative_tensor<Rows32<half, N>, W32, half>();
    product<N>(TYPE_A, op, c, A + p.offset_a + expert * p.slice_a + row * p.row_a, p.row_a, X + ulong(pair) * p.cols, p.cols);
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) y[i] = half(clamp(c[i], -65504.0f, 65504.0f));
    auto d = tensor<device half, dextents<int, 2>, tensor_inline>(Y + ulong(pair) * p.rows + row,
        dextents<int, 2>(32, min(N, int(count))), array<int, 2>{1, int(p.rows)});
    y.store(d);
}

// x = 32 rows per SIMD group, y = active expert, z = 128 tokens of it
#define FOR_TOKENS(CALL)                                                                    \
    const uint expert = active[g.y];                                                        \
    if (expert == 0xFFFFFFFFu) return;                                                      \
    const uint count = counts[expert], row = (g.x * sgs + sg) * 32, end = min(count, (g.z + 1) * 128); \
    if (row >= p.rows) return;                                                              \
    for (uint t = g.z * 128; t < end;) {                                                    \
        const uint left = count - t, pair = offsets[expert] + t;                            \
        if (left > 48) { CALL(64); t += 64; }                                               \
        else if (left > 32) { CALL(48); t += 48; }                                          \
        else if (left > 16) { CALL(32); t += 32; }                                          \
        else if (left > 8) { CALL(16); t += 16; }                                           \
        else { CALL(8); t += 8; }                                                           \
    }

kernel void gate_up(device const uchar* A [[buffer(0)]], device const uchar* B [[buffer(1)]], device half* X [[buffer(2)]],
                    device half* Y [[buffer(3)]], constant GroupArgs& p [[buffer(4)]], device const uint* counts [[buffer(5)]],
                    device const uint* offsets [[buffer(6)]], device const uint* active [[buffer(7)]],
                    uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
#define CALL(N) gate_up_tile<N>(A, B, X, Y, p, expert, row, pair, left)
    FOR_TOKENS(CALL)
#undef CALL
}

kernel void down(device const uchar* A [[buffer(0)]], device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
                 constant GroupArgs& p [[buffer(4)]], device const uint* counts [[buffer(5)]],
                 device const uint* offsets [[buffer(6)]], device const uint* active [[buffer(7)]],
                 uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
#define CALL(N) down_tile<N>(A, X, Y, p, expert, row, pair, left)
    FOR_TOKENS(CALL)
#undef CALL
}

/// The same for experts that lie anywhere in memory.
struct Expert { ulong gate, up, down; uint first, count; };

#define FOR_TOKENS_OF(CALL)                                                                 \
    const Expert e = experts[g.y];                                                          \
    const uint row = (g.x * sgs + sg) * 32, end = min(e.count, (g.z + 1) * 128);            \
    if (row >= p.rows) return;                                                              \
    for (uint t = g.z * 128; t < end;) {                                                    \
        const uint left = e.count - t, pair = e.first + t;                                  \
        if (left > 48) { CALL(64); t += 64; }                                               \
        else if (left > 32) { CALL(48); t += 48; }                                          \
        else if (left > 16) { CALL(32); t += 32; }                                          \
        else if (left > 8) { CALL(16); t += 16; }                                           \
        else { CALL(8); t += 8; }                                                           \
    }

kernel void gate_up_at(device const Expert* experts [[buffer(0)]], device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
                       constant GroupArgs& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
#define CALL(N) gate_up_tile<N>(reinterpret_cast<device const uchar*>(e.gate), reinterpret_cast<device const uchar*>(e.up), X, Y, p, 0, row, pair, left)
    FOR_TOKENS_OF(CALL)
#undef CALL
}

kernel void down_at(device const Expert* experts [[buffer(0)]], device half* X [[buffer(2)]], device half* Y [[buffer(3)]],
                    constant GroupArgs& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]]) {
#define CALL(N) down_tile<N>(reinterpret_cast<device const uchar*>(e.down), X, Y, p, 0, row, pair, left)
    FOR_TOKENS_OF(CALL)
#undef CALL
}

// ---------------------------------------------------------------- attention

struct AttendArgs { ulong first, per_head; uint stride, start_pos, batch, window, n_heads, n_kv_heads, dim; float scale; };

/// One head for 32 tokens. Four SIMD groups take 32 keys each and share the weights of these 128 keys; then each
/// multiplies them with D dimensions of the values. The softmax is kept exact with a running maximum per token.
template<int D> inline void attend_head(device float* Q, device half* K, device half* V, device float* Y, constant AttendArgs& p, uint2 g,
                                        uint sg, uint lane, threadgroup float (&score)[4][32 * 32], threadgroup half (&weight)[32 * 128],
                                        threadgroup float (&highest)[4][32], threadgroup float (&total)[4][32], threadgroup float (&fade)[32]) {
    const uint head = g.x, first = g.y * 32;
    const int  tokens = min(32, int(p.batch - first));
    const uint stride = p.n_heads * p.dim;
    const ulong base = p.first + head / (p.n_heads / p.n_kv_heads) * p.per_head;
    const int  keys = int(p.start_pos + first) + tokens;   // those the last of these tokens may see
    const int  own = int(p.start_pos + first + lane);      // the position of the token this thread looks after
    const int  oldest = p.window > 0 ? own + 1 - int(p.window) : 0;
    const int  start = p.window > 0 ? max(0, int(p.start_pos + first) + 1 - int(p.window)) / 128 * 128 : 0;

    auto q = tensor<device float, dextents<int, 2>, tensor_inline>(Q + ulong(first) * stride + head * p.dim,
        dextents<int, 2>(int(p.dim), tokens), array<int, 2>{1, int(stride)});
    auto k = tensor<device half, dextents<int, 2>, tensor_inline>(K + base, dextents<int, 2>(int(p.dim), keys), array<int, 2>{1, int(p.stride)});
    auto v = tensor<device half, dextents<int, 2>, tensor_inline>(V + base, dextents<int, 2>(int(p.dim), keys), array<int, 2>{1, int(p.stride)});
    auto s = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(score[sg], extents<int, 32, 32>());
    auto w = tensor<threadgroup half, extents<int, 128, 32>, tensor_inline>(weight, extents<int, 128, 32>());
    matmul2d<matmul2d_descriptor(32, 32, static_cast<int>(dynamic_extent), false, true, true), execution_simdgroup> match;
    matmul2d<matmul2d_descriptor(32, D, 128, false, false, true, kAdd), execution_simdgroup> mix;
    auto v0 = v.slice(0, 0);
    auto y = mix.template get_destination_cooperative_tensor<decltype(w), decltype(v0), float>();
    #pragma unroll
    for (ushort i = 0; i < y.get_capacity(); ++i) y[i] = 0;

    float top = -INFINITY, sum = 0;
    for (int block = start; block < keys; block += 128) {
        const int mine = block + int(sg) * 32;
        float best = -INFINITY;
        if (mine < keys) {
            auto ks = k.slice(0, mine);
            auto c = match.get_destination_cooperative_tensor<decltype(q), decltype(ks), float>();
            match.run(q, ks, c);
            c.store(s);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = 0; i < 32; ++i) {
                const int key = mine + i;
                const float x = key <= own && key >= oldest && key < keys ? score[sg][lane * 32 + i] * p.scale : -INFINITY;
                score[sg][lane * 32 + i] = x;
                best = max(best, x);
            }
        }
        highest[sg][lane] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float now = max(top, max(max(highest[0][lane], highest[1][lane]), max(highest[2][lane], highest[3][lane])));
        const float f = top == -INFINITY ? 0.0f : exp(top - now);
        if (sg == 0) fade[lane] = f;
        float part = 0;
        for (int i = 0; i < 32; ++i) {
            const float x = mine < keys ? score[sg][lane * 32 + i] : -INFINITY;
            const half e = x == -INFINITY ? 0.0h : half(exp(x - now));
            weight[lane * 128 + sg * 32 + i] = e;
            part += float(e);
        }
        total[sg][lane] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = sum * f + total[0][lane] + total[1][lane] + total[2][lane] + total[3][lane];
        top = now;
        if (sg * D < p.dim) {
            #pragma unroll
            for (ushort i = 0; i < y.get_capacity(); ++i) y[i] *= fade[y.get_multidimensional_index(i)[1]];
            auto vs = v.slice(int(sg) * D, block);
            mix.run(w, vs, y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0) fade[lane] = sum > 0 ? 1.0f / sum : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg * D >= p.dim) return;
    #pragma unroll
    for (ushort i = 0; i < y.get_capacity(); ++i) y[i] *= fade[y.get_multidimensional_index(i)[1]];
    auto d = tensor<device float, dextents<int, 2>, tensor_inline>(Y + ulong(first) * stride + head * p.dim + sg * D,
        dextents<int, 2>(D, tokens), array<int, 2>{1, int(stride)});
    y.store(d);
}

kernel void attend(device float* Q [[buffer(0)]], device half* K [[buffer(1)]], device half* V [[buffer(2)]],
                   device float* Y [[buffer(3)]], constant AttendArgs& p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float score[4][32 * 32];
    threadgroup half  weight[32 * 128];
    threadgroup float highest[4][32], total[4][32], fade[32];
    if (TYPE_A == 64) attend_head<64>(Q, K, V, Y, p, g, sg, lane, score, weight, highest, total, fade);
    else attend_head<32>(Q, K, V, Y, p, g, sg, lane, score, weight, highest, total, fade);
}

// ---------------------------------------------------------------- what the hardware does

/// Writes which weight every thread holds, for the tile sizes used above.
template<int N> inline void describe(device int* o, uint t) {
    const Product<N> op;
    auto w = op.template get_right_input_cooperative_tensor<half, half, float>();
    o[0] = int(w.get_capacity());
    for (ushort i = 0; i < 32 && i < w.get_capacity(); ++i) {
        const auto at = w.get_multidimensional_index(i);
        o[1 + i] = at[0] * 32 + at[1];
    }
}
kernel void probe(device int* o [[buffer(0)]], uint t [[thread_index_in_simdgroup]]) {
    describe<8>(o + t * 160, t);
    describe<16>(o + t * 160 + 40, t);
    describe<32>(o + t * 160 + 80, t);
    describe<64>(o + t * 160 + 120, t);
}

/// 1 if a product with unpacked weights spreads its results as one with packed weights does.
template<int N> inline int same_results() {
    const matmul2d<matmul2d_descriptor(N, 32, 64, false, true, true, kAdd), execution_simdgroup> a;
    const Product<N> b;
    auto x = a.template get_destination_cooperative_tensor<tensor<device half, extents<int, 64, N>, tensor_inline>,
                                                           tensor<device half, extents<int, 64, 32>, tensor_inline>, float>();
    using W = decltype(b.template get_right_input_cooperative_tensor<half, half, float>());
    auto y = b.template get_destination_cooperative_tensor<Rows32<half, N>, W, half>();
    auto z = b.template get_destination_cooperative_tensor<Rows32<half, N>, W, float>();
    if (x.get_capacity() != y.get_capacity() || x.get_capacity() != z.get_capacity()) return 0;
    for (ushort i = 0; i < x.get_capacity(); ++i) {
        const auto p = x.get_multidimensional_index(i), q = y.get_multidimensional_index(i), r = z.get_multidimensional_index(i);
        if (p[0] != q[0] || p[1] != q[1] || p[0] != r[0] || p[1] != r[1]) return 0;
    }
    return 1;
}
kernel void probe_results(device int* o [[buffer(0)]], uint t [[thread_index_in_simdgroup]]) {
    o[t] = same_results<16>() & same_results<32>() & same_results<64>();
}
)MSL";

struct MultiplyArgs { uint64_t offset, row_bytes; uint32_t rows, cols, batch, tile; };
struct GroupArgs { uint64_t offset_a, offset_b, slice_a, slice_b, row_a, row_b; uint32_t rows, cols; };
struct AttendArgs { uint64_t first, per_head; uint32_t stride, start_pos, batch, window, n_heads, n_kv_heads, dim; float scale; };

bool packed(uint32_t type) {
    return type == static_cast<uint32_t>(GGMLType::IQ4_XS) || type == static_cast<uint32_t>(GGMLType::Q4_K) ||
           type == static_cast<uint32_t>(GGMLType::Q5_K) || type == static_cast<uint32_t>(GGMLType::Q6_K) ||
           type == static_cast<uint32_t>(GGMLType::Q8_0) || type == static_cast<uint32_t>(GGMLType::Q4_1) ||
           type == static_cast<uint32_t>(GGMLType::Q5_1);
}

} // namespace

uint64_t MetalMatrixUnits::unpackedBytes(const std::vector<Weights>& dense, uint32_t batch) const {
    uint64_t most = 0;
    for (const auto& w : dense) {
        if (supports(w) && packed(w.type) && batch >= unpackFrom(w.type)) most = std::max(most, uint64_t(w.rows) * w.cols * 2u);
    }
    return most;
}

bool MetalMatrixUnits::prepare(const std::vector<Weights>& dense, const std::vector<std::pair<Weights, Weights>>& gate_up,
                               const std::vector<Weights>& down, uint32_t batch) {
    halves_ = unpacked_[0] = unpacked_[1] = nil;
    if (const uint64_t weights = unpackedBytes(dense, batch)) {
        uint64_t cols = 0;
        for (const auto& w : dense) cols = std::max<uint64_t>(cols, w.cols);
        halves_ = [device_ newBufferWithLength:cols * ((batch + 63u) / 64u * 64u) * 2u options:MTLResourceStorageModePrivate];
        for (auto& b : unpacked_) b = [device_ newBufferWithLength:weights options:MTLResourceStorageModePrivate];
        if (!unpacked_[0] || !unpacked_[1]) halves_ = nil;
    }
    bool ok = pipeline("attend", 32) && pipeline("gather") && pipeline("reduce") && pipeline("move_row") && pipeline("multiply_f32");
    for (const auto& w : dense) {
        if (w.type == static_cast<uint32_t>(GGMLType::F16)) ok &= pipeline("multiply_f16") != nil;
        if (!packed(w.type)) continue;
        for (uint32_t result : {0u, 1u, 2u}) ok &= pipeline("multiply", w.type, result) != nil;
        ok &= pipeline("multiply_half", w.type, 0u) != nil;
        if (halves_) ok &= pipeline("unpack_weights", w.type) != nil;
    }
    if (halves_) {
        ok &= pipeline("to_half") != nil;
        for (uint32_t result : {0u, 1u, 2u}) ok &= pipeline("multiply_unpacked", 0u, result) != nil;
    }
    for (const auto& w : gate_up) ok &= !packed(w.first.type) || !packed(w.second.type) || pipeline("gate_up", w.first.type, w.second.type);
    for (const auto& w : down) ok &= !packed(w.type) || pipeline("down", w.type);
    if (!ok) {
        available_ = false;
        reason_ = "a kernel could not be prepared";
    }
    return ok;
}

id<MTLComputePipelineState> MetalMatrixUnits::pipeline(const char* name, uint32_t a, uint32_t b) {
    const auto key = std::make_tuple(std::string(name), a, b);
    const auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    [values setConstantValue:&a type:MTLDataTypeUInt atIndex:0];
    [values setConstantValue:&b type:MTLDataTypeUInt atIndex:1];
    NSError* error = nil;
    id<MTLFunction> f = [library_ newFunctionWithName:@(name) constantValues:values error:&error];
    id<MTLComputePipelineState> p = f ? [device_ newComputePipelineStateWithFunction:f error:&error] : nil;
    // Every kernel here relies on SIMD groups of 32 threads, four to a threadgroup.
    if (p && (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)) p = nil;
    return pipelines_[key] = p;
}

bool MetalMatrixUnits::probe(id<MTLCommandQueue> queue) {
    id<MTLBuffer> out = [device_ newBufferWithLength:32 * 160 * sizeof(int) options:MTLResourceStorageModeShared];
    const auto run = [&](const char* name) {
        id<MTLComputePipelineState> p = pipeline(name);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!p || !out || !enc) return false;
        [enc setComputePipelineState:p];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.error == nil;
    };
    if (!run("probe_results")) return false;
    for (int t = 0; t < 32; ++t) if (static_cast<const int*>(out.contents)[t] != 1) return false;
    if (!run("probe")) return false;
    const int* o = static_cast<const int*>(out.contents);
    for (int size = 0; size < 4; ++size) {
        bool seen[32 * 32] = {};
        for (int t = 0; t < 32; ++t) {
            const int* w = o + t * 160 + size * 40;
            if (w[0] != 32) return false;
            for (int i = 0; i < 32; ++i) {
                const int col = w[1 + i] / 32, row = w[1 + i] % 32;
                const int lead = w[1 + (i & 15) / 4 * 4], lead_col = lead / 32;
                if (w[1 + i] < 0 || w[1 + i] >= 32 * 32 || seen[w[1 + i]]) return false;
                seen[w[1 + i]] = true;
                if (row != lead % 32 || lead_col % 4 != 0 || lead_col >= 16 || col != lead_col + i % 4 + (i >= 16 ? 16 : 0)) return false;
            }
        }
    }
    return true;
}

void MetalMatrixUnits::init(id<MTLDevice> device) {
    *this = MetalMatrixUnits();
    if (const char* off = std::getenv("HYDROXL_MATRIX_UNITS"); off && std::string(off) == "0") {
        reason_ = "switched off by HYDROXL_MATRIX_UNITS=0";
        return;
    }
    if (@available(macOS 26.0, iOS 26.0, *)) {
        if (![device supportsFamily:static_cast<MTLGPUFamily>(1010)]) {  // MTLGPUFamilyApple10: M5, A19
            reason_ = "this GPU has no matrix units";
            return;
        }
        device_ = device;
        MTLCompileOptions* options = [MTLCompileOptions new];
        options.languageVersion = static_cast<MTLLanguageVersion>(4u << 16);  // Metal 4.0; older SDKs have no name for it
        NSError* error = nil;
        library_ = [device newLibraryWithSource:@(kSource) options:options error:&error];
        if (!library_) {
            reason_ = std::string("the kernels do not compile: ") + (error ? error.localizedDescription.UTF8String : "unknown error");
            return;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue || !probe(queue)) {
            reason_ = "the matrix units spread weights over threads differently than expected";
            return;
        }
        available_ = true;
        reason_ = "in use";
    } else {
        reason_ = "needs macOS 26";
    }
}

bool MetalMatrixUnits::supports(const Weights& w) const {
    return w.buf && w.offset % 16 == 0 && w.slice_bytes % 16 == 0 && supportsShape(w);  // the headers are read as wide words
}

bool MetalMatrixUnits::supportsShape(const Weights& w) const {
    if (!available_ || w.rows % 32 != 0 || w.cols % 256 != 0 || w.rows == 0 || w.cols == 0) return false;
    return packed(w.type) || (w.type == static_cast<uint32_t>(GGMLType::F32) && w.row_bytes == uint64_t(w.cols) * 4) ||
           (w.type == static_cast<uint32_t>(GGMLType::F16) && w.row_bytes == uint64_t(w.cols) * 2);
}

bool MetalMatrixUnits::supports(const Attention& a) const {
    return available_ && a.head_dim % (a.head_dim > 128 ? 64 : 32) == 0 && a.head_dim <= 256 && a.n_kv_heads > 0 && a.n_heads % a.n_kv_heads == 0;
}

uint32_t MetalMatrixUnits::unpackFrom(uint32_t type) {
    // Measured on an M5 Pro: with fewer tokens, unpacking takes longer than it saves. Q8_0 is quick to unpack every time.
    return type == static_cast<uint32_t>(GGMLType::Q8_0) ? UINT32_MAX : 320u;
}

uint32_t MetalMatrixUnits::tokensPerTile(const Weights& w, uint32_t batch) {
    // Small tiles for the formats that need many registers to unpack, and for products that would otherwise keep only
    // a few SIMD groups busy: each of them walks a whole row of the matrix, so the slowest one decides. Measured on an
    // M5 Pro with 16 GPU cores.
    constexpr uint32_t kFewGroups = 128u;
    const bool registers = w.type == static_cast<uint32_t>(GGMLType::Q6_K) || w.type == static_cast<uint32_t>(GGMLType::Q8_0);
    uint32_t tile = registers ? 32u : 64u;
    while (tile > 16u && w.rows / 32u * ((batch + tile - 1u) / tile) <= kFewGroups) tile /= 2u;
    return tile;
}

const char* MetalMatrixUnits::multiply(id<MTLComputeCommandEncoder> enc, const Weights& w, At x, At out, uint32_t batch,
                                       const Product& how) {
    const auto wait = [&] {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    };
    if (!how.same_x) halved_ = false;
    const uint32_t tile = tokensPerTile(w, batch);
    const MultiplyArgs args{w.offset, w.row_bytes, w.rows, w.cols, batch, tile};
    if (!packed(w.type)) {
        [enc setComputePipelineState:pipeline(w.type == static_cast<uint32_t>(GGMLType::F16) ? "multiply_f16" : "multiply_f32")];
        [enc setBuffer:w.buf offset:0 atIndex:0];
        [enc setBuffer:x.buf offset:x.offset atIndex:1];
        [enc setBuffer:out.buf offset:out.offset atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(w.rows / 32, (batch + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return "matrix_units_multiply";
    }
    const At gate = how.gate.buf ? how.gate : out;
    const uint32_t result = how.gate.buf ? 2u : how.half_out ? 1u : 0u;
    const uint64_t rounded = (batch + 63u) / 64u * 64u;  // the kernels read whole tiles
    const auto unpacks = [&](const Weights& m) {
        return packed(m.type) && batch >= unpackFrom(m.type) && halves_ && rounded * m.cols * 2u <= halves_.length &&
               uint64_t(m.rows) * m.cols * 2u <= unpacked_[0].length;
    };
    // Two places take turns: while one matrix is multiplied, the next can be unpacked. Unpacking waits for memory and
    // multiplying does not, so together they take little longer than the multiplication.
    const auto unpack = [&](const Weights& m) {
        next_ ^= 1;
        held_[next_] = m.buf;
        held_at_[next_] = m.offset;
        const MultiplyArgs size{m.offset, m.row_bytes, m.rows, m.cols, batch, tile};
        [enc setComputePipelineState:pipeline("unpack_weights", m.type)];
        [enc setBuffer:m.buf offset:0 atIndex:0];
        [enc setBuffer:unpacked_[next_] offset:0 atIndex:1];
        [enc setBytes:&size length:sizeof(size) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(m.cols / 256, m.rows / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };
    if (unpacks(w)) {
        if (!how.half_x && !halved_) {
            [enc setComputePipelineState:pipeline("to_half")];
            [enc setBuffer:x.buf offset:x.offset atIndex:0];
            [enc setBuffer:halves_ offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(uint64_t(w.cols) * batch / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            halved_ = true;
        }
        if (held_[next_] != w.buf || held_at_[next_] != w.offset) unpack(w);
        wait();
        const int at = next_;
        [enc setComputePipelineState:pipeline("multiply_unpacked", 0, result)];
        [enc setBuffer:unpacked_[at] offset:0 atIndex:0];
        [enc setBuffer:(how.half_x ? x.buf : halves_) offset:(how.half_x ? x.offset : 0) atIndex:1];
        [enc setBuffer:out.buf offset:out.offset atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc setBuffer:gate.buf offset:gate.offset atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63) / 64, (batch + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (how.next.buf && unpacks(how.next)) unpack(how.next);
        return "matrix_units_multiply_unpacked";
    }
    if (how.gate.buf) wait();
    [enc setComputePipelineState:pipeline(how.half_x ? "multiply_half" : "multiply", w.type, result)];
    [enc setBuffer:w.buf offset:0 atIndex:0];
    [enc setBuffer:x.buf offset:x.offset atIndex:1];
    [enc setBuffer:out.buf offset:out.offset atIndex:2];
    [enc setBytes:&args length:sizeof(args) atIndex:3];
    [enc setBuffer:gate.buf offset:gate.offset atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 127) / 128, (batch + tile - 1) / tile, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return "matrix_units_multiply";
}

void MetalMatrixUnits::gather(id<MTLComputeCommandEncoder> enc, At tokens, uint32_t n_pairs, At x, At gathered, uint32_t dim) {
    const uint32_t dim4 = dim / 4;
    [enc setComputePipelineState:pipeline("gather")];
    [enc setBuffer:x.buf offset:x.offset atIndex:0];
    [enc setBuffer:tokens.buf offset:tokens.offset atIndex:1];
    [enc setBuffer:gathered.buf offset:gathered.offset atIndex:2];
    [enc setBytes:&dim4 length:sizeof(dim4) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(dim4, n_pairs, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::moveRow(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, uint32_t row, uint32_t dim) {
    const uint32_t args[2] = {row, dim / 4};
    [enc setComputePipelineState:pipeline("move_row")];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBytes:args length:sizeof(args) atIndex:1];
    [enc dispatchThreads:MTLSizeMake(dim / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::gateUp(id<MTLComputeCommandEncoder> enc, const Weights& gate, const Weights& up, const Groups& g,
                              id<MTLBuffer> gathered, id<MTLBuffer> act) {
    const GroupArgs args{gate.offset, up.offset, gate.slice_bytes, up.slice_bytes, gate.row_bytes, up.row_bytes, gate.rows, gate.cols};
    [enc setComputePipelineState:pipeline("gate_up", gate.type, up.type)];
    [enc setBuffer:gate.buf offset:0 atIndex:0];
    [enc setBuffer:up.buf offset:0 atIndex:1];
    [enc setBuffer:gathered offset:0 atIndex:2];
    [enc setBuffer:act offset:0 atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc setBuffer:g.counts offset:0 atIndex:5];
    [enc setBuffer:g.offsets offset:0 atIndex:6];
    [enc setBuffer:g.active offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((gate.rows + 127) / 128, std::min(g.n_experts, g.n_pairs), (g.batch + 127) / 128)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::down(id<MTLComputeCommandEncoder> enc, const Weights& w, const Groups& g, id<MTLBuffer> act, id<MTLBuffer> out) {
    const GroupArgs args{w.offset, 0, w.slice_bytes, 0, w.row_bytes, 0, w.rows, w.cols};
    [enc setComputePipelineState:pipeline("down", w.type)];
    [enc setBuffer:w.buf offset:0 atIndex:0];
    [enc setBuffer:act offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc setBuffer:g.counts offset:0 atIndex:5];
    [enc setBuffer:g.offsets offset:0 atIndex:6];
    [enc setBuffer:g.active offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 127) / 128, std::min(g.n_experts, g.n_pairs), (g.batch + 127) / 128)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::gateUp(id<MTLComputeCommandEncoder> enc, const Weights& gate, const Weights& up, At experts, uint32_t n_experts,
                              uint32_t most, At gathered, At act) {
    const GroupArgs args{0, 0, 0, 0, gate.row_bytes, up.row_bytes, gate.rows, gate.cols};
    [enc setComputePipelineState:pipeline("gate_up_at", gate.type, up.type)];
    [enc setBuffer:experts.buf offset:experts.offset atIndex:0];
    [enc setBuffer:gathered.buf offset:gathered.offset atIndex:2];
    [enc setBuffer:act.buf offset:act.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((gate.rows + 127) / 128, n_experts, (most + 127) / 128) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::down(id<MTLComputeCommandEncoder> enc, const Weights& w, At experts, uint32_t n_experts, uint32_t most, At act, At out) {
    const GroupArgs args{0, 0, 0, 0, w.row_bytes, 0, w.rows, w.cols};
    [enc setComputePipelineState:pipeline("down_at", w.type)];
    [enc setBuffer:experts.buf offset:experts.offset atIndex:0];
    [enc setBuffer:act.buf offset:act.offset atIndex:2];
    [enc setBuffer:out.buf offset:out.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 127) / 128, n_experts, (most + 127) / 128) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool MetalMatrixUnits::prepareAt(const Weights& gate, const Weights& up, const Weights& w) {
    return supportsShape(gate) && supportsShape(up) && supportsShape(w) && gate.rows == up.rows && gate.cols == up.cols &&
           pipeline("gate_up_at", gate.type, up.type) && pipeline("down_at", w.type) && pipeline("gather") && pipeline("reduce");
}

void MetalMatrixUnits::reduce(id<MTLComputeCommandEncoder> enc, At out, At weights, At pairs, At hidden, uint32_t batch, 
                              uint32_t experts_used, uint32_t dim) {
    const uint32_t args[2] = {dim / 4, experts_used};
    [enc setComputePipelineState:pipeline("reduce")];
    [enc setBuffer:hidden.buf offset:hidden.offset atIndex:0];
    [enc setBuffer:out.buf offset:out.offset atIndex:1];
    [enc setBuffer:weights.buf offset:weights.offset atIndex:2];
    [enc setBuffer:pairs.buf offset:pairs.offset atIndex:3];
    [enc setBytes:args length:sizeof(args) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(dim / 4, batch, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void MetalMatrixUnits::attend(id<MTLComputeCommandEncoder> enc, const Attention& a, At q, At keys, At values, At out) {
    const AttendArgs args{a.first, a.per_head, a.stride, a.start_pos, a.batch, a.sliding_window, a.n_heads, a.n_kv_heads, a.head_dim, a.scale};
    [enc setComputePipelineState:pipeline("attend", a.head_dim > 128 ? 64 : 32)];
    [enc setBuffer:q.buf offset:q.offset atIndex:0];
    [enc setBuffer:keys.buf offset:keys.offset atIndex:1];
    [enc setBuffer:values.buf offset:values.offset atIndex:2];
    [enc setBuffer:out.buf offset:out.offset atIndex:3];
    [enc setBytes:&args length:sizeof(args) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(a.n_heads, (a.batch + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

} // namespace hydroxl
} // namespace agr
