// src/hardware/MetalDetectorStub.cpp
#include "hardware/MetalDetector.h"

namespace agr {

MetalInfo MetalDetector::detect() {
    MetalInfo info;
    info.available = false;
#if defined(__APPLE__)
    info.unavailable_reason = "Built without HETEROACCEL_ENABLE_METAL";
#else
    info.unavailable_reason = "Apple Metal is only supported on macOS";
#endif
    return info;
}

} // namespace agr
