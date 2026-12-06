// src/hydroxl/MetalTensorOpsStub.cpp
#include "hydroxl/MetalTensorOps.h"
#include <memory>
#include <string>

namespace agr {
namespace hydroxl {

struct MetalTensorOps::Impl {
    std::string deviceName;
    std::string lastError;
};

MetalTensorOps::MetalTensorOps(int deviceIndex)
    : impl_(std::make_unique<Impl>()), deviceIndex_(deviceIndex) {
#if defined(__APPLE__)
    impl_->lastError = "Built without HETEROACCEL_ENABLE_METAL";
#else
    impl_->lastError = "Apple Metal is only supported on macOS";
#endif
}

MetalTensorOps::~MetalTensorOps() = default;

bool MetalTensorOps::initialize(std::string& error_out) {
    error_out = impl_->lastError;
    return false;
}
bool MetalTensorOps::isReady() const { return false; }
std::string MetalTensorOps::lastError() const { return impl_->lastError; }
const std::string& MetalTensorOps::deviceName() const { return impl_->deviceName; }
bool MetalTensorOps::isUnifiedMemory() const { return false; }
size_t MetalTensorOps::memoryUsedBytes() const { return 0; }
bool MetalTensorOps::uploadTensor(const std::string&, const float*, uint32_t) { return false; }
bool MetalTensorOps::downloadTensor(const std::string&, float*, uint32_t) { return false; }
GPUBackend::Buffer MetalTensorOps::allocTransient(uint32_t) { return GPUBackend::Buffer{}; }
void MetalTensorOps::freeTransient(GPUBackend::Buffer&) {}
bool MetalTensorOps::matvec(const std::string&, const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t, uint32_t) { return false; }
bool MetalTensorOps::matvecHost(const std::string&, const float*, float*, uint32_t, uint32_t) { return false; }
bool MetalTensorOps::rmsnorm(const float*, const std::string&, float*, uint32_t, float) { return false; }
bool MetalTensorOps::elemwise(const float*, const float*, float*, uint32_t, uint32_t) { return false; }
bool MetalTensorOps::softmax(float*, uint32_t) { return false; }
bool MetalTensorOps::healthCheck(std::string& detail_out) { detail_out = impl_->lastError; return false; }
void MetalTensorOps::shutdown() {}

} // namespace hydroxl
} // namespace agr
