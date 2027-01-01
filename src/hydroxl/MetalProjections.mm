#include "hydroxl/MetalProjections.h"

#include "hydroxl/HydroXLTypes.h"

namespace agr {
namespace hydroxl {

namespace {

const char* const kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint TYPE [[function_constant(0)]];  // GGMLType of the weights
constant bool NORM [[function_constant(1)]];  // the input is normalised on the way
constant bool ADD  [[function_constant(2)]];  // the result is added to what is there
constant bool kPair [[function_constant(3)]]; // silu(A x) * (B x)

// Rows that a SIMD group looks after: as many as the registers allow
constant uint kRows  = kPair || TYPE == 12 || TYPE == 13 ? 1 : TYPE == 23 ? 4 : 2;
constant uint kLines = kPair ? 2 : kRows;   // rows of weights it reads

struct Args { ulong at_a, at_b, row_a, row_b; uint rows, cols; float eps; };

struct Input {
    device const float* x;
    device const float* norm;
    float squares;
    inline float4 at(uint i) thread {
        float4 v = *(device const float4*)(x + i);
        if (NORM) { squares += dot(v, v); v *= *(device const float4*)(norm + i); }
        return v;
    }
};

inline uint word(device const uchar* p) { return as_type<uint>(uchar4(*(device const packed_uchar4*)p)); }
/// Two words, read the way that is faster: 3 to 5% in either case
inline uint2 words(device const uchar* p) { return kPair ? *(device const uint2*)p : uint2(*(device const packed_uint2*)p); }
inline float4 whole(uint q) { return float4(as_type<uchar4>(q)); }

/// IQ4: what the codes stand for. One table gives both values of a byte, the other, which needs less memory, one of them.
struct Table { threadgroup half2* pairs; threadgroup float* single; };

/// The products of four weights in the low and four in the high halves of a word.
inline float codes(uint q, float4 low, float4 high, Table t) {
    const uint4 at = uint4(q, q >> 8, q >> 16, q >> 24);
    if (kPair) {
        const uint4 l = at & 15, h = (at >> 4) & 15;
        return dot(low, float4(t.single[l.x], t.single[l.y], t.single[l.z], t.single[l.w])) +
               dot(high, float4(t.single[h.x], t.single[h.y], t.single[h.z], t.single[h.w]));
    }
    const uint4 b = at & 255;
    const half2 v0 = t.pairs[b.x], v1 = t.pairs[b.y], v2 = t.pairs[b.z], v3 = t.pairs[b.w];
    return dot(low, float4(v0.x, v1.x, v2.x, v3.x)) + dot(high, float4(v0.y, v1.y, v2.y, v3.y));
}

struct Lines { device const uchar *a, *b, *c, *d; };

// Written out: as a loop over an array of pointers, two lines of Q4_K take 40% longer.
#define ADD_LINES(OF) \
    s.x += OF(rows.a); \
    if (kLines > 1) s.y += OF(rows.b); \
    if (kLines > 2) { s.z += OF(rows.c); s.w += OF(rows.d); }

/// This thread's part of the products of x with some rows. Together, 32 threads read every column once.
inline float4 walk(Lines rows, thread Input& in, Table table, uint cols, uint lane) {
    float4 s = 0;
    if (TYPE == 12 || TYPE == 13) {  // Q4_K, Q5_K: 8 weights of each of four sub-blocks, in every fourth block
        const uint size = TYPE == 12 ? 144 : 176, codes = TYPE == 12 ? 16 : 48;
        const uint half64 = (lane >> 2) & 1, part = (lane & 3) * 8;
        for (uint k = lane >> 3; k < cols / 256; k += 4) {
            const uint c = k * 256 + 64 * half64 + part;
            const float4 x0 = in.at(c), x1 = in.at(c + 4), x2 = in.at(c + 32), x3 = in.at(c + 36);
            const float4 x4 = in.at(c + 128), x5 = in.at(c + 132), x6 = in.at(c + 160), x7 = in.at(c + 164);
            const float4 sums(dot(x0 + x1, 1.0f), dot(x2 + x3, 1.0f), dot(x4 + x5, 1.0f), dot(x6 + x7, 1.0f));
            const auto line = [&](device const uchar* p) {
                p += k * size;
                // d, dmin (half each), then twelve bytes with eight 6-bit scales and eight 6-bit minimums
                device const ushort* h = (device const ushort*)(p + 4) + half64;
                const ushort h0 = h[0], h2 = h[2], h4 = h[4];
                const uchar4 scales = as_type<uchar4>(ushort2(h0 & 0x3f3f, (h4 & 0x0f0f) | ((h0 & 0xc0c0) >> 2)));
                const uchar4 mins = as_type<uchar4>(ushort2(h2 & 0x3f3f, ((h4 >> 4) & 0x0f0f) | ((h2 & 0xc0c0) >> 2)));
                const uint2 lo = words(p + codes + 32 * half64 + part), hi = words(p + codes + 64 + 32 * half64 + part);
                uint2 q0 = lo & 0x0f0f0f0fu, q1 = (lo >> 4) & 0x0f0f0f0fu, q2 = hi & 0x0f0f0f0fu, q3 = (hi >> 4) & 0x0f0f0f0fu;
                if (TYPE == 13) {  // the fifth bits: one of 32 weights per byte, one of eight sub-blocks per bit
                    const uint2 f = words(p + 16 + part) >> (2 * half64);
                    q0 |= (f & 0x01010101u) << 4;
                    q1 |= ((f >> 1) & 0x01010101u) << 4;
                    q2 |= ((f >> 4) & 0x01010101u) << 4;
                    q3 |= ((f >> 5) & 0x01010101u) << 4;
                }
                const float4 dots(dot(x0, whole(q0.x)) + dot(x1, whole(q0.y)), dot(x2, whole(q1.x)) + dot(x3, whole(q1.y)),
                                  dot(x4, whole(q2.x)) + dot(x5, whole(q2.y)), dot(x6, whole(q3.x)) + dot(x7, whole(q3.y)));
                const half2 d = *(device const half2*)p;
                return float(d.x) * dot(dots, float4(scales)) - float(d.y) * dot(sums, float4(mins));
            };
            ADD_LINES(line)
        }
    } else if (TYPE == 23) {  // IQ4_XS, blocks of 136 bytes: byte j of a sub-block holds weights j and j + 16
        const uint sub = (lane & 15) >> 1, part = (lane & 1) * 8;  // 16 weights of every second block
        for (uint k = lane >> 4; k < cols / 256; k += 2) {
            const uint c = k * 256 + sub * 32 + part;
            const float4 x0 = in.at(c), x1 = in.at(c + 16), x2 = in.at(c + 4), x3 = in.at(c + 20);
            const auto line = [&](device const uchar* p) {
                p += k * 136;
                device const uint* q = (device const uint*)(p + 8 + sub * 16 + part);
                const float sum = codes(q[0], x0, x1, table) + codes(q[1], x2, x3, table);
                const uint2 h = *(device const uint2*)p;
                const int level = int(((h.y >> (4 * sub)) & 15) | (((h.x >> (16 + 2 * sub)) & 3) << 4)) - 32;
                return float(as_type<half>(ushort(h.x))) * float(level) * sum;
            };
            ADD_LINES(line)
        }
    } else if (TYPE == 14) {  // Q6_K: 4 weights of each of four groups, in every second block of 210 bytes
        const uint upper = (lane >> 4), part = (lane >> 1) & 7;
        for (uint k = lane & 1; k < cols / 256; k += 2) {
            const uint c = k * 256 + upper * 128 + part * 4;
            const float4 x0 = in.at(c), x1 = in.at(c + 32), x2 = in.at(c + 64), x3 = in.at(c + 96);
            const auto line = [&](device const uchar* p) {
                p += k * 210;
                const uint q0 = word(p + upper * 64 + part * 4), q1 = word(p + upper * 64 + part * 4 + 32);
                const uint h = word(p + 128 + upper * 32 + part * 4);
                device const char* scale = (device const char*)p + 192 + upper * 8 + (part >> 2);
                const float4 dots(dot(x0, whole((q0 & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4)) - 32.0f),
                                  dot(x1, whole((q1 & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2)) - 32.0f),
                                  dot(x2, whole(((q0 >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u)) - 32.0f),
                                  dot(x3, whole(((q1 >> 4) & 0x0f0f0f0fu) | ((h & 0xc0c0c0c0u) >> 2)) - 32.0f));
                return float(*(device const half*)(p + 208)) * dot(dots, float4(scale[0], scale[2], scale[4], scale[6]));
            };
            ADD_LINES(line)
        }
    } else {  // Q8_0: 8 weights, in every eighth block of 34 bytes
        const uint part = (lane & 3) * 8;
        for (uint k = lane >> 2; k < cols / 32; k += 8) {
            const float4 x0 = in.at(k * 32 + part), x1 = in.at(k * 32 + part + 4);
            const auto line = [&](device const uchar* p) {
                p += k * 34;
                device const packed_char4* q = (device const packed_char4*)(p + 2 + part);
                return float(*(device const half*)p) * (dot(x0, float4(char4(q[0]))) + dot(x1, float4(char4(q[1]))));
            };
            ADD_LINES(line)
        }
    }
    return s;
}

constant half kIQ4[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};

kernel void project(device const uchar* A [[buffer(0)]], device const uchar* B [[buffer(1)]], device const float* x [[buffer(2)]],
                    device const float* norm [[buffer(3)]], device float* out [[buffer(4)]], constant Args& p [[buffer(5)]],
                    threadgroup half2* pairs [[threadgroup(0)]],
                    uint g [[threadgroup_position_in_grid]], uint thread_at [[thread_position_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint sgs [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float single[16];
    if (TYPE == 23) {
        if (!kPair) for (uint i = thread_at; i < 256; i += threads) pairs[i] = half2(kIQ4[i & 15], kIQ4[i >> 4]);
        else if (thread_at < 16) single[thread_at] = kIQ4[thread_at];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const Table table{pairs, single};
    const uint row = (g * sgs + sg) * kRows;
    if (row >= p.rows) return;
    device const uchar* a = A + p.at_a + ulong(row) * p.row_a;
    Lines lines;
    if (kPair) {
        lines.a = a;
        lines.b = B + p.at_b + ulong(row) * p.row_b;
    } else {  // none beyond the last
        const uint last = p.rows - 1 - row;
        lines = {a, a + min(1u, last) * p.row_a, a + min(2u, last) * p.row_a, a + min(3u, last) * p.row_a};
    }
    Input in{x, norm, 0.0f};
    float4 s = walk(lines, in, table, p.cols, lane);
    s = simd_sum(s);
    if (NORM) s *= rsqrt(simd_sum(in.squares) / float(p.cols) + p.eps);
    if (lane != 0) return;
    device float* to = out + row;
    if (kPair) to[0] = s.x / (1.0f + exp(-s.x)) * s.y;
    else for (uint r = 0; r < min(kRows, p.rows - row); ++r) to[r] = ADD ? to[r] + s[r] : s[r];
}
)MSL";

struct Args {
    uint64_t at_a, at_b, row_a, row_b;
    uint32_t rows, cols;
    float    eps;
};

constexpr uint32_t kGroups = 4;  // SIMD groups per threadgroup

uint32_t rowsPerGroup(const MetalProjections::Job& j) {
    if (j.b.buf) return 1;
    switch (static_cast<GGMLType>(j.a.type)) {
        case GGMLType::IQ4_XS: return 4;
        case GGMLType::Q6_K:
        case GGMLType::Q8_0:   return 2;
        default:               return 1;
    }
}

}  // namespace

void MetalProjections::init(id<MTLDevice> device) {
    device_ = device;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_2;
    NSError* error = nil;
    library_ = [device newLibraryWithSource:@(kSource) options:options error:&error];
    if (!library_ && error) NSLog(@"MetalProjections: %@", error.localizedDescription);
}

bool MetalProjections::supports(const Weights& w) const {
    if (!library_ || !w.buf || w.rows == 0 || w.cols == 0) return false;
    const auto aligned = [&](uint64_t bytes) { return w.offset % bytes == 0 && w.row_bytes % bytes == 0 && w.slice_bytes % bytes == 0; };
    switch (static_cast<GGMLType>(w.type)) {
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::IQ4_XS: return w.cols % 256 == 0 && aligned(8);
        case GGMLType::Q6_K:   return w.cols % 256 == 0 && aligned(2);
        case GGMLType::Q8_0:   return w.cols % 32 == 0 && aligned(2);
        default:               return false;
    }
}

id<MTLComputePipelineState> MetalProjections::pipeline(const Job& j) {
    const uint32_t type = j.a.type;
    const bool norm = j.norm != nil, add = j.add, pair = j.b.buf != nil;
    const uint32_t key = type * 8u + (pair ? 4u : 0u) + (norm ? 2u : 0u) + (add ? 1u : 0u);
    const auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    [values setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
    [values setConstantValue:&norm type:MTLDataTypeBool atIndex:1];
    [values setConstantValue:&add type:MTLDataTypeBool atIndex:2];
    [values setConstantValue:&pair type:MTLDataTypeBool atIndex:3];
    NSError* error = nil;
    id<MTLFunction> f = [library_ newFunctionWithName:@"project" constantValues:values error:&error];
    id<MTLComputePipelineState> p = f ? [device_ newComputePipelineStateWithFunction:f error:&error] : nil;
    if (p && (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32 * kGroups)) p = nil;  // 32 threads share a row
    return pipelines_[key] = p;
}

bool MetalProjections::prepare(const Job& j) {
    if (!supports(j.a) || (j.b.buf && (!supports(j.b) || j.a.type != j.b.type || j.a.rows != j.b.rows || j.a.cols != j.b.cols))) return false;
    return pipeline(j) != nil;
}

void MetalProjections::encode(id<MTLComputeCommandEncoder> enc, const Job& j) {
    const uint32_t rows = rowsPerGroup(j) * kGroups;
    const Args args{j.a.offset, j.b.offset, j.a.row_bytes, j.b.row_bytes, j.a.rows, j.a.cols, j.eps};
    [enc setComputePipelineState:pipeline(j)];
    [enc setBuffer:j.a.buf offset:0 atIndex:0];
    [enc setBuffer:(j.b.buf ? j.b.buf : j.a.buf) offset:0 atIndex:1];
    [enc setBuffer:j.x offset:0 atIndex:2];
    [enc setBuffer:(j.norm ? j.norm : j.x) offset:0 atIndex:3];
    [enc setBuffer:j.out offset:0 atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc setThreadgroupMemoryLength:(j.a.type == static_cast<uint32_t>(GGMLType::IQ4_XS) && !j.b.buf ? 1024 : 16) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((j.a.rows + rows - 1) / rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32 * kGroups, 1, 1)];
}

}  // namespace hydroxl
}  // namespace agr
