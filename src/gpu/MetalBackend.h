// src/gpu/MetalBackend.h
#pragma once
#include "gpu/GPUBackend.h"

#include <memory>
#include <string>

namespace agr {

// Apple Metal compute backend implementing GPUBackend.
// Compiles MSL kernels at runtime (no Xcode shader build step required) and
// uses MTLResourceStorageModeShared on unified-memory Apple Silicon devices
// for zero-copy host/GPU transfers.
class MetalBackend : public GPUBackend {
public:
    explicit MetalBackend(int deviceIndex = 0);
    ~MetalBackend() override;

    bool initialize() override;
    bool isAvailable() const override;
    std::string deviceName() const override;
    std::string lastError() const override;
    std::string backendName() const override { return "Metal"; }
    bool isUnifiedMemory() const override;
    size_t deviceMemoryBytes() const override;

    Buffer createBuffer(size_t sizeBytes) override;
    void destroyBuffer(Buffer& buffer) override;

    bool upload(const Buffer& buffer, const float* data, size_t count, double* outMs = nullptr) override;
    bool download(const Buffer& buffer, float* data, size_t count, double* outMs = nullptr) override;

    bool executeVectorAdd(const Buffer& a, const Buffer& b, Buffer& c,
                          uint32_t elementCount, double* outExecuteMs = nullptr) override;

    void shutdown() override;

    int deviceIndex() const { return deviceIndex_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int deviceIndex_ = 0;
};

} // namespace agr
