// src/hydroxl/MetalTensorOps.h
// Phase 36: Native Apple Metal compute operations for HydroXL tensor inference.
// Uses runtime-compiled MSL kernels and MTLResourceStorageModeShared for
// unified-memory zero-copy buffer access on Apple Silicon.
#pragma once

#include "gpu/GPUBackend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace agr {
namespace hydroxl {

class MetalTensorOps {
public:
    explicit MetalTensorOps(int deviceIndex = 0);
    ~MetalTensorOps();

    bool initialize(std::string& error_out);
    bool isReady() const;
    std::string lastError() const;
    const std::string& deviceName() const;
    bool isUnifiedMemory() const;
    int deviceIndex() const { return deviceIndex_; }
    size_t memoryUsedBytes() const;

    bool uploadTensor(const std::string& name, const float* data, uint32_t n_elements);
    bool downloadTensor(const std::string& name, float* dst, uint32_t n_elements);

    GPUBackend::Buffer allocTransient(uint32_t n_elements);
    void freeTransient(GPUBackend::Buffer& buf);

    bool matvec(const std::string& A_name, const GPUBackend::Buffer& x_buf,
                GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols);

    bool matvecHost(const std::string& A_name,
                    const float* x_host, float* out_host,
                    uint32_t m_rows, uint32_t k_cols);

    bool rmsnorm(const float* x_host, const std::string& weight_name,
                 float* out_host, uint32_t n, float eps);

    // op_type: 0 = residual add (a + b), 1 = silu(a), 2 = swiglu(a, b), 3 = geglu(a, b)
    bool elemwise(const float* a_host, const float* b_host,
                  float* out_host, uint32_t n, uint32_t op_type);

    bool softmax(float* x_host, uint32_t n);

    bool healthCheck(std::string& detail_out);

    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int deviceIndex_ = 0;
};

} // namespace hydroxl
} // namespace agr
