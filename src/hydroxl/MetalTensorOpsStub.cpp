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
bool MetalTensorOps::ranOutOfMemory() const { return false; }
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
bool MetalTensorOps::registerMappedRegion(const void*, size_t) { return false; }
bool MetalTensorOps::uploadQuantTensor(const std::string&, const QuantTensorView&) { return false; }
bool MetalTensorOps::matvecQuantHost(const std::string&, uint32_t, const float*, float*, uint32_t, uint32_t) { return false; }
bool MetalTensorOps::prepareTransformerState(const Qwen2HParams&, uint32_t, uint32_t, bool) { return false; }
bool MetalTensorOps::forwardTokenGpu(const HydroXLModel&, uint32_t, uint32_t, float*, bool, bool, uint32_t*, GpuSampleFilter*, bool) { return false; }
void MetalTensorOps::finishAhead() {}
bool MetalTensorOps::forwardBatchGpu(const HydroXLModel&, const uint32_t*, uint32_t, uint32_t, float*, bool, uint32_t*, GpuSampleFilter*) { return false; }
size_t MetalTensorOps::kvCacheMemoryBytes() const { return 0; }
uint32_t MetalTensorOps::maxBatchLen() const { return 1; }
uint32_t MetalTensorOps::preferredBatch(const Qwen2HParams&) const { return 1; }
uint64_t MetalTensorOps::batchScratchBytes(const Qwen2HParams&, uint32_t) { return 0; }
const std::string& MetalTensorOps::matrixUnits() const { return impl_->lastError; }
void MetalTensorOps::setOpTraceEnabled(bool) {}
void MetalTensorOps::resetTelemetry() {}
void MetalTensorOps::consumeTelemetry(ExecutionTransparencyReport&) {}
MetalMemoryBreakdown MetalTensorOps::memoryBreakdown() const { return MetalMemoryBreakdown{}; }
uint64_t MetalTensorOps::recommendedMaxWorkingSetBytes() const { return 0; }
size_t MetalTensorOps::totalWorkingSetEstimateBytes() const { return 0; }
bool MetalTensorOps::healthCheck(std::string& detail_out) { detail_out = impl_->lastError; return false; }
void MetalTensorOps::shutdown() {}

} // namespace hydroxl
} // namespace agr
