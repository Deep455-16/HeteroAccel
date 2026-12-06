// src/gpu/MetalBackendStub.cpp
#include "gpu/MetalBackend.h"
#include <memory>
#include <string>

namespace agr {

struct MetalBackend::Impl {
    std::string err;
};

MetalBackend::MetalBackend(int deviceIndex)
    : impl_(std::make_unique<Impl>()), deviceIndex_(deviceIndex) {
#if defined(__APPLE__)
    impl_->err = "Built without HETEROACCEL_ENABLE_METAL";
#else
    impl_->err = "Apple Metal backend is only supported on macOS";
#endif
}

MetalBackend::~MetalBackend() = default;

bool MetalBackend::initialize() { return false; }
bool MetalBackend::isAvailable() const { return false; }
std::string MetalBackend::deviceName() const { return ""; }
std::string MetalBackend::lastError() const { return impl_->err; }
bool MetalBackend::isUnifiedMemory() const { return false; }
size_t MetalBackend::deviceMemoryBytes() const { return 0; }
Buffer MetalBackend::createBuffer(size_t) { return Buffer{}; }
void MetalBackend::destroyBuffer(Buffer&) {}
bool MetalBackend::upload(const Buffer&, const float*, size_t, double*) { return false; }
bool MetalBackend::download(const Buffer&, float*, size_t, double*) { return false; }
bool MetalBackend::executeVectorAdd(const Buffer&, const Buffer&, Buffer&, uint32_t, double*) { return false; }
void MetalBackend::shutdown() {}

} // namespace agr
