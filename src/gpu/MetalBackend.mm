// src/gpu/MetalBackend.mm
#include "gpu/MetalBackend.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <unordered_map>

namespace agr {

namespace {

double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static NSString* const kVectorAddMsl = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       c [[buffer(2)]],
    constant uint&      n [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        c[gid] = a[gid] + b[gid];
    }
}
)";

} // namespace

struct MetalBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso = nil;
    std::unordered_map<uint64_t, id<MTLBuffer>> buffers;
    uint64_t nextId = 1;
    bool available = false;
    bool unified = false;
    size_t deviceMemBytes = 0;
    std::string deviceName;
    std::string lastError;
};

MetalBackend::MetalBackend(int deviceIndex)
    : impl_(std::make_unique<Impl>()), deviceIndex_(deviceIndex) {}

MetalBackend::~MetalBackend() {
    shutdown();
}

bool MetalBackend::initialize() {
    if (impl_->available) return true;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        NSMutableArray<id<MTLDevice>>* list = [NSMutableArray array];
        if (devs && [devs count] > 0) {
            [list addObjectsFromArray:devs];
        } else {
            id<MTLDevice> def = MTLCreateSystemDefaultDevice();
            if (def) [list addObject:def];
        }

        if ([list count] == 0) {
            impl_->lastError = "No Metal GPU device available";
            impl_->available = false;
            return false;
        }
        if (deviceIndex_ < 0 || static_cast<NSUInteger>(deviceIndex_) >= [list count]) {
            impl_->lastError = "Metal device index " + std::to_string(deviceIndex_) +
                               " out of range (" + std::to_string([list count]) + " device(s))";
            impl_->available = false;
            return false;
        }

        impl_->device = [list objectAtIndex:static_cast<NSUInteger>(deviceIndex_)];
        impl_->deviceName = (impl_->device.name && impl_->device.name.UTF8String)
                                ? impl_->device.name.UTF8String
                                : "Apple Metal GPU";
        impl_->unified = impl_->device.hasUnifiedMemory ? true : false;
        impl_->deviceMemBytes = static_cast<size_t>(impl_->device.recommendedMaxWorkingSetSize);

        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            impl_->lastError = "Failed to create Metal command queue";
            impl_->available = false;
            return false;
        }

        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithSource:kVectorAddMsl options:nil error:&err];
        if (!impl_->library) {
            impl_->lastError = std::string("Metal shader compile failed: ") +
                               (err ? err.localizedDescription.UTF8String : "unknown error");
            impl_->available = false;
            return false;
        }

        id<MTLFunction> fn = [impl_->library newFunctionWithName:@"vector_add"];
        if (!fn) {
            impl_->lastError = "Metal function 'vector_add' not found in compiled library";
            impl_->available = false;
            return false;
        }

        impl_->pso = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
        if (!impl_->pso) {
            impl_->lastError = std::string("Metal compute pipeline creation failed: ") +
                               (err ? err.localizedDescription.UTF8String : "unknown error");
            impl_->available = false;
            return false;
        }

        impl_->available = true;
        impl_->lastError.clear();
        return true;
    }
}

bool MetalBackend::isAvailable() const {
    return impl_->available;
}

std::string MetalBackend::deviceName() const {
    return impl_->deviceName;
}

std::string MetalBackend::lastError() const {
    return impl_->lastError;
}

bool MetalBackend::isUnifiedMemory() const {
    return impl_->unified;
}

size_t MetalBackend::deviceMemoryBytes() const {
    return impl_->deviceMemBytes;
}

Buffer MetalBackend::createBuffer(size_t sizeBytes) {
    if (!impl_->available || sizeBytes == 0) {
        impl_->lastError = !impl_->available ? "Metal backend not initialized" : "Cannot allocate zero-byte buffer";
        return Buffer{};
    }
    @autoreleasepool {
        if (impl_->device.maxBufferLength > 0 && sizeBytes > impl_->device.maxBufferLength) {
            impl_->lastError = "Requested Metal buffer exceeds maxBufferLength";
            return Buffer{};
        }
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(sizeBytes)
                                                      options:opts];
        if (!buf) {
            impl_->lastError = "MTLDevice newBufferWithLength failed";
            return Buffer{};
        }
        uint64_t id = impl_->nextId++;
        impl_->buffers[id] = buf;
        Buffer out;
        out.id = id;
        out.size_bytes = sizeBytes;
        return out;
    }
}

void MetalBackend::destroyBuffer(Buffer& buffer) {
    if (buffer.id == 0) return;
    impl_->buffers.erase(buffer.id);
    buffer.id = 0;
    buffer.size_bytes = 0;
}

bool MetalBackend::upload(const Buffer& buffer, const float* data, size_t count, double* outMs) {
    if (!impl_->available || buffer.id == 0 || !data || count == 0) {
        impl_->lastError = "Invalid Metal upload arguments";
        return false;
    }
    size_t bytes = count * sizeof(float);
    if (bytes > buffer.size_bytes) {
        impl_->lastError = "Upload byte count exceeds Metal buffer size";
        return false;
    }
    auto it = impl_->buffers.find(buffer.id);
    if (it == impl_->buffers.end()) {
        impl_->lastError = "Invalid Metal buffer handle";
        return false;
    }
    double t0 = nowMs();
    void* dst = [it->second contents];
    if (!dst) {
        impl_->lastError = "Metal buffer contents pointer is null";
        return false;
    }
    std::memcpy(dst, data, bytes);
    if (outMs) *outMs = nowMs() - t0;
    return true;
}

bool MetalBackend::download(const Buffer& buffer, float* data, size_t count, double* outMs) {
    if (!impl_->available || buffer.id == 0 || !data || count == 0) {
        impl_->lastError = "Invalid Metal download arguments";
        return false;
    }
    size_t bytes = count * sizeof(float);
    if (bytes > buffer.size_bytes) {
        impl_->lastError = "Download byte count exceeds Metal buffer size";
        return false;
    }
    auto it = impl_->buffers.find(buffer.id);
    if (it == impl_->buffers.end()) {
        impl_->lastError = "Invalid Metal buffer handle";
        return false;
    }
    double t0 = nowMs();
    const void* src = [it->second contents];
    if (!src) {
        impl_->lastError = "Metal buffer contents pointer is null";
        return false;
    }
    std::memcpy(data, src, bytes);
    if (outMs) *outMs = nowMs() - t0;
    return true;
}

bool MetalBackend::executeVectorAdd(const Buffer& a, const Buffer& b, Buffer& c,
                                    uint32_t elementCount, double* outExecuteMs) {
    if (!impl_->available || elementCount == 0) {
        impl_->lastError = !impl_->available ? "Metal backend not initialized" : "elementCount == 0";
        return false;
    }
    size_t reqBytes = static_cast<size_t>(elementCount) * sizeof(float);
    if (a.size_bytes < reqBytes || b.size_bytes < reqBytes || c.size_bytes < reqBytes) {
        impl_->lastError = "Metal vector_add buffer smaller than elementCount";
        return false;
    }
    auto ita = impl_->buffers.find(a.id);
    auto itb = impl_->buffers.find(b.id);
    auto itc = impl_->buffers.find(c.id);
    if (ita == impl_->buffers.end() || itb == impl_->buffers.end() || itc == impl_->buffers.end()) {
        impl_->lastError = "Invalid Metal buffer handle passed to executeVectorAdd";
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) {
            impl_->lastError = "Failed to create Metal command buffer";
            return false;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            impl_->lastError = "Failed to create Metal compute encoder";
            return false;
        }

        [enc setComputePipelineState:impl_->pso];
        [enc setBuffer:ita->second offset:0 atIndex:0];
        [enc setBuffer:itb->second offset:0 atIndex:1];
        [enc setBuffer:itc->second offset:0 atIndex:2];
        [enc setBytes:&elementCount length:sizeof(elementCount) atIndex:3];

        NSUInteger maxTG = impl_->pso.maxTotalThreadsPerThreadgroup;
        NSUInteger tgWidth = std::min<NSUInteger>(256, std::max<NSUInteger>(1, maxTG));
        MTLSize grid = MTLSizeMake(elementCount, 1, 1);
        MTLSize tg = MTLSizeMake(tgWidth, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        double t0 = nowMs();
        [cmd commit];
        [cmd waitUntilCompleted];
        double dt = nowMs() - t0;
        if (outExecuteMs) *outExecuteMs = dt;

        if (cmd.status != MTLCommandBufferStatusCompleted) {
            impl_->lastError = std::string("Metal command buffer failed: ") +
                               (cmd.error ? cmd.error.localizedDescription.UTF8String : "unknown");
            return false;
        }
        return true;
    }
}

void MetalBackend::shutdown() {
    if (!impl_) return;
    @autoreleasepool {
        impl_->buffers.clear();
        impl_->pso = nil;
        impl_->library = nil;
        impl_->queue = nil;
        impl_->device = nil;
        impl_->available = false;
    }
}

} // namespace agr
