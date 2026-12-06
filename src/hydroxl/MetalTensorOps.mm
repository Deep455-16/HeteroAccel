// src/hydroxl/MetalTensorOps.mm
#include "hydroxl/MetalTensorOps.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace agr {
namespace hydroxl {

namespace {

static NSString* const kHydroXLMsl = @R"(
#include <metal_stdlib>
using namespace metal;

struct MatvecPC {
    uint m_rows;
    uint k_cols;
};

struct RmsPC {
    uint n;
    float eps;
};

struct ElemPC {
    uint n;
    uint op_type;
};

struct SoftmaxPC {
    uint n;
};

kernel void hydroxl_matvec(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant MatvecPC&  pc [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (row >= pc.m_rows) return;
    threadgroup float partials[256];
    float sum = 0.0f;
    uint base = row * pc.k_cols;
    for (uint k = tid; k < pc.k_cols; k += tg_size) {
        sum += A[base + k] * x[k];
    }
    partials[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            partials[tid] += partials[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out[row] = partials[0];
    }
}

kernel void hydroxl_rmsnorm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant RmsPC&     pc [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[256];
    float sum_sq = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float v = x[i];
        sum_sq += v * v;
    }
    partials[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            partials[tid] += partials[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float rms_inv = rsqrt(partials[0] / float(pc.n) + pc.eps);
    for (uint i = tid; i < pc.n; i += tg_size) {
        out[i] = x[i] * rms_inv * w[i];
    }
}

kernel void hydroxl_elemwise(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant ElemPC&    pc [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= pc.n) return;
    float va = a[gid];
    if (pc.op_type == 0) {
        out[gid] = va + b[gid];
    } else if (pc.op_type == 1) {
        out[gid] = va / (1.0f + exp(-va));
    } else if (pc.op_type == 2) {
        out[gid] = (va / (1.0f + exp(-va))) * b[gid];
    } else if (pc.op_type == 3) {
        constexpr float SQRT_2_OVER_PI = 0.79788456080286535588f;
        constexpr float GELU_COEF_A    = 0.044715f;
        float inner = SQRT_2_OVER_PI * (va + GELU_COEF_A * va * va * va);
        float gelu_val = 0.5f * va * (1.0f + tanh(inner));
        out[gid] = gelu_val * b[gid];
    }
}

kernel void hydroxl_softmax(
    device float*       x [[buffer(0)]],
    constant SoftmaxPC& pc [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float partials[256];

    float local_max = -INFINITY;
    for (uint i = tid; i < pc.n; i += tg_size) {
        local_max = max(local_max, x[i]);
    }
    partials[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            partials[tid] = max(partials[tid], partials[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = partials[0];

    float local_sum = 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        float e = exp(x[i] - max_val);
        x[i] = e;
        local_sum += e;
    }
    partials[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            partials[tid] += partials[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = (partials[0] > 0.0f) ? (1.0f / partials[0]) : 0.0f;
    for (uint i = tid; i < pc.n; i += tg_size) {
        x[i] *= inv_sum;
    }
}
)";

struct MatvecPC { uint32_t m_rows; uint32_t k_cols; };
struct RmsPC { uint32_t n; float eps; };
struct ElemPC { uint32_t n; uint32_t op_type; };
struct SoftmaxPC { uint32_t n; };

struct NamedTensor {
    id<MTLBuffer> buf = nil;
    uint32_t n_elements = 0;
    size_t bytes = 0;
};

} // namespace

struct MetalTensorOps::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> psoMatvec = nil;
    id<MTLComputePipelineState> psoRms = nil;
    id<MTLComputePipelineState> psoElem = nil;
    id<MTLComputePipelineState> psoSoftmax = nil;

    std::unordered_map<std::string, NamedTensor> tensors;
    std::unordered_map<uint64_t, id<MTLBuffer>> transients;
    uint64_t nextTransientId = 1;

    id<MTLBuffer> tmpX = nil;
    id<MTLBuffer> tmpOut = nil;
    id<MTLBuffer> tmpB = nil;
    uint32_t tmpXElems = 0;
    uint32_t tmpOutElems = 0;
    uint32_t tmpBElems = 0;

    bool ready = false;
    bool unified = false;
    std::string deviceName;
    std::string lastError;
    size_t memUsedBytes = 0;

    bool ensureTmp(__strong id<MTLBuffer>& buf, uint32_t& capElems, uint32_t needed) {
        if (buf != nil && capElems >= needed) return true;
        uint32_t allocElems = std::max(needed, 4096u);
        size_t bytes = static_cast<size_t>(allocElems) * sizeof(float);
        id<MTLBuffer> nb = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!nb) {
            lastError = "Failed to allocate shared Metal transient buffer";
            return false;
        }
        buf = nb;
        capElems = allocElems;
        return true;
    }
};

MetalTensorOps::MetalTensorOps(int deviceIndex)
    : impl_(std::make_unique<Impl>()), deviceIndex_(deviceIndex) {}

MetalTensorOps::~MetalTensorOps() {
    shutdown();
}

bool MetalTensorOps::initialize(std::string& error_out) {
    if (impl_->ready) return true;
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
            error_out = impl_->lastError;
            return false;
        }
        if (deviceIndex_ < 0 || static_cast<NSUInteger>(deviceIndex_) >= [list count]) {
            impl_->lastError = "Metal device index out of range";
            error_out = impl_->lastError;
            return false;
        }

        impl_->device = [list objectAtIndex:static_cast<NSUInteger>(deviceIndex_)];
        impl_->deviceName = (impl_->device.name && impl_->device.name.UTF8String)
                                ? impl_->device.name.UTF8String
                                : "Apple Metal GPU";
        impl_->unified = impl_->device.hasUnifiedMemory ? true : false;
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            impl_->lastError = "Failed to create Metal command queue";
            error_out = impl_->lastError;
            return false;
        }

        NSError* err = nil;
        impl_->library = [impl_->device newLibraryWithSource:kHydroXLMsl options:nil error:&err];
        if (!impl_->library) {
            impl_->lastError = std::string("Metal HydroXL shader compilation failed: ") +
                               (err ? err.localizedDescription.UTF8String : "unknown");
            error_out = impl_->lastError;
            return false;
        }

        auto makePso = [&](NSString* fnName, __strong id<MTLComputePipelineState>& pso) -> bool {
            id<MTLFunction> fn = [impl_->library newFunctionWithName:fnName];
            if (!fn) {
                impl_->lastError = std::string("Missing Metal kernel: ") + fnName.UTF8String;
                return false;
            }
            NSError* pErr = nil;
            pso = [impl_->device newComputePipelineStateWithFunction:fn error:&pErr];
            if (!pso) {
                impl_->lastError = std::string("Pipeline build failed for ") + fnName.UTF8String + ": " +
                                   (pErr ? pErr.localizedDescription.UTF8String : "unknown");
                return false;
            }
            return true;
        };

        if (!makePso(@"hydroxl_matvec", impl_->psoMatvec) ||
            !makePso(@"hydroxl_rmsnorm", impl_->psoRms) ||
            !makePso(@"hydroxl_elemwise", impl_->psoElem) ||
            !makePso(@"hydroxl_softmax", impl_->psoSoftmax)) {
            error_out = impl_->lastError;
            shutdown();
            return false;
        }

        impl_->ready = true;
        impl_->lastError.clear();
        return true;
    }
}

bool MetalTensorOps::isReady() const { return impl_->ready; }
std::string MetalTensorOps::lastError() const { return impl_->lastError; }
const std::string& MetalTensorOps::deviceName() const { return impl_->deviceName; }
bool MetalTensorOps::isUnifiedMemory() const { return impl_->unified; }
size_t MetalTensorOps::memoryUsedBytes() const { return impl_->memUsedBytes; }

bool MetalTensorOps::uploadTensor(const std::string& name, const float* data, uint32_t n_elements) {
    if (!impl_->ready || !data || n_elements == 0) {
        impl_->lastError = "Invalid uploadTensor arguments";
        return false;
    }
    @autoreleasepool {
        size_t bytes = static_cast<size_t>(n_elements) * sizeof(float);
        auto it = impl_->tensors.find(name);
        if (it != impl_->tensors.end() && it->second.n_elements == n_elements && it->second.buf != nil) {
            std::memcpy([it->second.buf contents], data, bytes);
            return true;
        }
        if (it != impl_->tensors.end()) {
            if (impl_->memUsedBytes >= it->second.bytes) impl_->memUsedBytes -= it->second.bytes;
            impl_->tensors.erase(it);
        }
        id<MTLBuffer> buf = [impl_->device newBufferWithBytes:data
                                                      length:bytes
                                                     options:MTLResourceStorageModeShared];
        if (!buf) {
            impl_->lastError = "Failed to allocate Metal buffer for tensor '" + name + "'";
            return false;
        }
        NamedTensor nt;
        nt.buf = buf;
        nt.n_elements = n_elements;
        nt.bytes = bytes;
        impl_->tensors[name] = std::move(nt);
        impl_->memUsedBytes += bytes;
        return true;
    }
}

bool MetalTensorOps::downloadTensor(const std::string& name, float* dst, uint32_t n_elements) {
    if (!impl_->ready || !dst || n_elements == 0) return false;
    auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end() || it->second.n_elements < n_elements) {
        impl_->lastError = "Tensor not found or size mismatch: " + name;
        return false;
    }
    std::memcpy(dst, [it->second.buf contents], static_cast<size_t>(n_elements) * sizeof(float));
    return true;
}

GPUBackend::Buffer MetalTensorOps::allocTransient(uint32_t n_elements) {
    if (!impl_->ready || n_elements == 0) return GPUBackend::Buffer{};
    @autoreleasepool {
        size_t bytes = static_cast<size_t>(n_elements) * sizeof(float);
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) return GPUBackend::Buffer{};
        uint64_t id = impl_->nextTransientId++;
        impl_->transients[id] = buf;
        return GPUBackend::Buffer{id, bytes};
    }
}

void MetalTensorOps::freeTransient(GPUBackend::Buffer& buf) {
    if (buf.id == 0) return;
    impl_->transients.erase(buf.id);
    buf.id = 0;
    buf.size_bytes = 0;
}

bool MetalTensorOps::matvec(const std::string& A_name, const GPUBackend::Buffer& x_buf,
                            GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols) {
    if (!impl_->ready || m_rows == 0 || k_cols == 0) return false;
    auto itA = impl_->tensors.find(A_name);
    auto itX = impl_->transients.find(x_buf.id);
    auto itO = impl_->transients.find(out_buf.id);
    if (itA == impl_->tensors.end() || itX == impl_->transients.end() || itO == impl_->transients.end()) {
        impl_->lastError = "Invalid tensor or transient buffer in Metal matvec";
        return false;
    }
    if (itA->second.n_elements < static_cast<size_t>(m_rows) * k_cols) {
        impl_->lastError = "Matrix buffer smaller than m_rows * k_cols";
        return false;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->psoMatvec];
        [enc setBuffer:itA->second.buf offset:0 atIndex:0];
        [enc setBuffer:itX->second offset:0 atIndex:1];
        [enc setBuffer:itO->second offset:0 atIndex:2];
        MatvecPC pc{m_rows, k_cols};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

bool MetalTensorOps::matvecHost(const std::string& A_name,
                                const float* x_host, float* out_host,
                                uint32_t m_rows, uint32_t k_cols) {
    if (!impl_->ready || !x_host || !out_host || m_rows == 0 || k_cols == 0) return false;
    auto itA = impl_->tensors.find(A_name);
    if (itA == impl_->tensors.end() || itA->second.n_elements < static_cast<size_t>(m_rows) * k_cols) {
        impl_->lastError = "Tensor missing or too small for matvecHost: " + A_name;
        return false;
    }
    if (!impl_->ensureTmp(impl_->tmpX, impl_->tmpXElems, k_cols) ||
        !impl_->ensureTmp(impl_->tmpOut, impl_->tmpOutElems, m_rows)) {
        return false;
    }
    std::memcpy([impl_->tmpX contents], x_host, static_cast<size_t>(k_cols) * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->psoMatvec];
        [enc setBuffer:itA->second.buf offset:0 atIndex:0];
        [enc setBuffer:impl_->tmpX offset:0 atIndex:1];
        [enc setBuffer:impl_->tmpOut offset:0 atIndex:2];
        MatvecPC pc{m_rows, k_cols};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(m_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            impl_->lastError = "Metal matvecHost command buffer failed";
            return false;
        }
    }
    std::memcpy(out_host, [impl_->tmpOut contents], static_cast<size_t>(m_rows) * sizeof(float));
    return true;
}

bool MetalTensorOps::rmsnorm(const float* x_host, const std::string& weight_name,
                             float* out_host, uint32_t n, float eps) {
    if (!impl_->ready || !x_host || !out_host || n == 0) return false;
    auto itW = impl_->tensors.find(weight_name);
    if (itW == impl_->tensors.end() || itW->second.n_elements < n) {
        impl_->lastError = "Weight tensor missing or too small for rmsnorm: " + weight_name;
        return false;
    }
    if (!impl_->ensureTmp(impl_->tmpX, impl_->tmpXElems, n) ||
        !impl_->ensureTmp(impl_->tmpOut, impl_->tmpOutElems, n)) {
        return false;
    }
    std::memcpy([impl_->tmpX contents], x_host, static_cast<size_t>(n) * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->psoRms];
        [enc setBuffer:impl_->tmpX offset:0 atIndex:0];
        [enc setBuffer:itW->second.buf offset:0 atIndex:1];
        [enc setBuffer:impl_->tmpOut offset:0 atIndex:2];
        RmsPC pc{n, eps};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            impl_->lastError = "Metal rmsnorm command buffer failed";
            return false;
        }
    }
    std::memcpy(out_host, [impl_->tmpOut contents], static_cast<size_t>(n) * sizeof(float));
    return true;
}

bool MetalTensorOps::elemwise(const float* a_host, const float* b_host,
                              float* out_host, uint32_t n, uint32_t op_type) {
    if (!impl_->ready || !a_host || !out_host || n == 0) return false;
    if (op_type != 1 && !b_host) return false;
    if (!impl_->ensureTmp(impl_->tmpX, impl_->tmpXElems, n) ||
        !impl_->ensureTmp(impl_->tmpB, impl_->tmpBElems, n) ||
        !impl_->ensureTmp(impl_->tmpOut, impl_->tmpOutElems, n)) {
        return false;
    }
    std::memcpy([impl_->tmpX contents], a_host, static_cast<size_t>(n) * sizeof(float));
    if (b_host) {
        std::memcpy([impl_->tmpB contents], b_host, static_cast<size_t>(n) * sizeof(float));
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->psoElem];
        [enc setBuffer:impl_->tmpX offset:0 atIndex:0];
        [enc setBuffer:impl_->tmpB offset:0 atIndex:1];
        [enc setBuffer:impl_->tmpOut offset:0 atIndex:2];
        ElemPC pc{n, op_type};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        NSUInteger tg = std::min<NSUInteger>(256, std::max<NSUInteger>(1, impl_->psoElem.maxTotalThreadsPerThreadgroup));
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            impl_->lastError = "Metal elemwise command buffer failed";
            return false;
        }
    }
    std::memcpy(out_host, [impl_->tmpOut contents], static_cast<size_t>(n) * sizeof(float));
    return true;
}

bool MetalTensorOps::softmax(float* x_host, uint32_t n) {
    if (!impl_->ready || !x_host || n == 0) return false;
    if (!impl_->ensureTmp(impl_->tmpX, impl_->tmpXElems, n)) return false;
    std::memcpy([impl_->tmpX contents], x_host, static_cast<size_t>(n) * sizeof(float));

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->psoSoftmax];
        [enc setBuffer:impl_->tmpX offset:0 atIndex:0];
        SoftmaxPC pc{n};
        [enc setBytes:&pc length:sizeof(pc) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            impl_->lastError = "Metal softmax command buffer failed";
            return false;
        }
    }
    std::memcpy(x_host, [impl_->tmpX contents], static_cast<size_t>(n) * sizeof(float));
    return true;
}

bool MetalTensorOps::healthCheck(std::string& detail_out) {
    if (!impl_->ready) {
        detail_out = impl_->lastError.empty() ? "MetalTensorOps not initialized" : impl_->lastError;
        return false;
    }
    const float A[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float x[2] = {5.0f, 6.0f};
    float out[2] = {0.0f, 0.0f};
    if (!uploadTensor("__health_A", A, 4) || !matvecHost("__health_A", x, out, 2, 2)) {
        detail_out = impl_->lastError;
        return false;
    }
    if (std::fabs(out[0] - 17.0f) > 1e-4f || std::fabs(out[1] - 39.0f) > 1e-4f) {
        detail_out = "MetalTensorOps matvec health check mismatch";
        return false;
    }
    detail_out = "MetalTensorOps (" + impl_->deviceName + ") healthy";
    return true;
}

void MetalTensorOps::shutdown() {
    if (!impl_) return;
    @autoreleasepool {
        impl_->tensors.clear();
        impl_->transients.clear();
        impl_->tmpX = nil;
        impl_->tmpOut = nil;
        impl_->tmpB = nil;
        impl_->psoMatvec = nil;
        impl_->psoRms = nil;
        impl_->psoElem = nil;
        impl_->psoSoftmax = nil;
        impl_->library = nil;
        impl_->queue = nil;
        impl_->device = nil;
        impl_->ready = false;
        impl_->memUsedBytes = 0;
    }
}

} // namespace hydroxl
} // namespace agr
