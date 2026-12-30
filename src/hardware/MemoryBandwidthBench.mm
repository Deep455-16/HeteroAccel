// src/hardware/MemoryBandwidthBench.mm
// Apple Metal sustained memory-bandwidth benchmark using GPU hardware timestamps.
#include "hardware/MemoryBandwidthBench.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace agr {

namespace {

static NSString* const kBwMsl = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void bw_read_f4(
    device const float4* src [[buffer(0)]],
    device float*        sink [[buffer(1)]],
    constant uint&       n4 [[buffer(2)]],
    uint gid  [[thread_position_in_grid]],
    uint grid [[threads_per_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    float4 acc = float4(0.0f);
    for (uint i = gid; i < n4; i += grid) {
        acc += src[i];
    }
    float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (lane == 0 && sg == 0 && s == 1.234567e30f) {
        sink[tgid & 255u] = s;
    }
}

kernel void bw_copy_f4(
    device const float4* src [[buffer(0)]],
    device float4*       dst [[buffer(1)]],
    constant uint&       n4 [[buffer(2)]],
    uint gid  [[thread_position_in_grid]],
    uint grid [[threads_per_grid]])
{
    for (uint i = gid; i < n4; i += grid) {
        dst[i] = src[i];
    }
}

kernel void bw_triad_f4(
    device const float4* a [[buffer(0)]],
    device const float4* b [[buffer(1)]],
    device float4*       c [[buffer(2)]],
    constant uint&       n4 [[buffer(3)]],
    constant float&      scalar [[buffer(4)]],
    uint gid  [[thread_position_in_grid]],
    uint grid [[threads_per_grid]])
{
    for (uint i = gid; i < n4; i += grid) {
        c[i] = a[i] + scalar * b[i];
    }
}

kernel void bw_fill_f4(
    device float4* dst [[buffer(0)]],
    constant uint& n4 [[buffer(1)]],
    constant float& val [[buffer(2)]],
    uint gid  [[thread_position_in_grid]],
    uint grid [[threads_per_grid]])
{
    float4 v = float4(val, val + 1.0f, val + 2.0f, val + 3.0f);
    for (uint i = gid; i < n4; i += grid) {
        dst[i] = v;
    }
}
)";

BandwidthStats computeStats(std::vector<double>& samples) {
    BandwidthStats st;
    if (samples.empty()) return st;
    std::sort(samples.begin(), samples.end());
    st.min_gbps = samples.front();
    st.max_gbps = samples.back();
    double sum = 0.0;
    for (double v : samples) sum += v;
    st.mean_gbps = sum / static_cast<double>(samples.size());
    size_t mid = samples.size() / 2;
    st.median_gbps = (samples.size() % 2 == 0)
                         ? 0.5 * (samples[mid - 1] + samples[mid])
                         : samples[mid];
    return st;
}

id<MTLComputePipelineState> compilePso(id<MTLDevice> dev, id<MTLLibrary> lib,
                                       NSString* name, std::string& err) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        err = std::string("Missing MSL kernel: ") + [name UTF8String];
        return nil;
    }
    NSError* nsErr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nsErr];
    if (!pso) {
        err = std::string("PSO compile failed for ") + [name UTF8String] + ": " +
              (nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

} // namespace

BandwidthBenchResult MemoryBandwidthBench::measureMetal(size_t buffer_bytes,
                                                        bool use_private,
                                                        int warmup_iters,
                                                        int measured_iters) {
    BandwidthBenchResult res;
    res.buffer_bytes = buffer_bytes;
    res.storage_mode = use_private ? "private" : "shared";
    res.timing_source = "metal_gpu_hw_timestamps";
    res.warmup_iters = warmup_iters;
    res.measured_iters = measured_iters;

    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        id<MTLDevice> dev = (devs && [devs count] > 0) ? devs[0] : MTLCreateSystemDefaultDevice();
        if (!dev) {
            res.available = false;
            res.backend = "N/A";
            res.reason = "No Metal GPU device available in this environment";
            return res;
        }
        res.backend = "Metal";
        res.device_name = (dev.name && dev.name.UTF8String) ? dev.name.UTF8String : "Apple GPU";

        if (buffer_bytes == 0 || (dev.maxBufferLength > 0 && buffer_bytes > dev.maxBufferLength)) {
            res.available = false;
            res.reason = "Requested buffer size exceeds Metal maxBufferLength";
            return res;
        }

        // Round down to multiple of 16 bytes (float4)
        const size_t aligned_bytes = (buffer_bytes / 16ULL) * 16ULL;
        const uint32_t n4 = static_cast<uint32_t>(aligned_bytes / 16ULL);
        res.buffer_bytes = aligned_bytes;

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            res.available = false;
            res.reason = "Failed to create Metal command queue";
            return res;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kBwMsl options:nil error:&err];
        if (!lib) {
            res.available = false;
            res.reason = std::string("Bandwidth MSL compile failed: ") +
                         (err ? [[err localizedDescription] UTF8String] : "unknown");
            return res;
        }

        std::string psoErr;
        id<MTLComputePipelineState> psoRead  = compilePso(dev, lib, @"bw_read_f4",  psoErr);
        id<MTLComputePipelineState> psoCopy  = compilePso(dev, lib, @"bw_copy_f4",  psoErr);
        id<MTLComputePipelineState> psoTriad = compilePso(dev, lib, @"bw_triad_f4", psoErr);
        id<MTLComputePipelineState> psoFill  = compilePso(dev, lib, @"bw_fill_f4",  psoErr);
        if (!psoRead || !psoCopy || !psoTriad || !psoFill) {
            res.available = false;
            res.reason = psoErr;
            return res;
        }

        MTLResourceOptions opts = use_private ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        id<MTLBuffer> bufA = [dev newBufferWithLength:aligned_bytes options:opts];
        id<MTLBuffer> bufB = [dev newBufferWithLength:aligned_bytes options:opts];
        id<MTLBuffer> bufC = [dev newBufferWithLength:aligned_bytes options:opts];
        id<MTLBuffer> sink = [dev newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        if (!bufA || !bufB || !bufC || !sink) {
            res.available = false;
            res.reason = "Failed to allocate Metal bandwidth test buffers";
            return res;
        }

        const uint32_t tg_size = 256u;
        const uint32_t n_tg = std::min<uint32_t>(4096u, (n4 + tg_size - 1u) / tg_size);
        const MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(n_tg) * tg_size, 1, 1);
        const MTLSize tg   = MTLSizeMake(tg_size, 1, 1);

        // Initialize A and B on GPU so pages are physically backed before timing.
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            float v1 = 1.0f, v2 = 2.0f;
            [enc setComputePipelineState:psoFill];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:1];
            [enc setBytes:&v1 length:sizeof(v1) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];

            [enc setBuffer:bufB offset:0 atIndex:0];
            [enc setBytes:&v2 length:sizeof(v2) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                res.available = false;
                res.reason = "Metal buffer initialization failed";
                return res;
            }
        }

        auto runTimed = [&](double bytes_moved, auto&& encode_fn) -> std::vector<double> {
            std::vector<double> gbps;
            const int total = warmup_iters + measured_iters;
            for (int iter = 0; iter < total; ++iter) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_fn(enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return {};
                if (iter >= warmup_iters) {
                    CFTimeInterval dt = [cb GPUEndTime] - [cb GPUStartTime];
                    if (dt > 0.0) {
                        gbps.push_back((bytes_moved / dt) / 1e9);
                    }
                }
            }
            return gbps;
        };

        auto readSamples = runTimed(static_cast<double>(aligned_bytes), [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoRead];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:sink offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        });

        auto copySamples = runTimed(2.0 * static_cast<double>(aligned_bytes), [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoCopy];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufC offset:0 atIndex:1];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        });

        float scalar = 3.0f;
        auto triadSamples = runTimed(3.0 * static_cast<double>(aligned_bytes), [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:psoTriad];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufB offset:0 atIndex:1];
            [enc setBuffer:bufC offset:0 atIndex:2];
            [enc setBytes:&n4 length:sizeof(n4) atIndex:3];
            [enc setBytes:&scalar length:sizeof(scalar) atIndex:4];
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        });

        if (readSamples.empty() || copySamples.empty() || triadSamples.empty()) {
            res.available = false;
            res.reason = "Metal GPU hardware timestamp query returned empty samples";
            return res;
        }

        res.read  = computeStats(readSamples);
        res.copy  = computeStats(copySamples);
        res.triad = computeStats(triadSamples);
        res.available = true;
        return res;
    }
}

} // namespace agr
