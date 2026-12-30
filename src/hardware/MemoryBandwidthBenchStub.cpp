// src/hardware/MemoryBandwidthBenchStub.cpp
// Non-Metal fallback stub: explicitly reports unavailable with reason.
#include "hardware/MemoryBandwidthBench.h"

namespace agr {

BandwidthBenchResult MemoryBandwidthBench::measureMetal(size_t buffer_bytes,
                                                        bool use_private,
                                                        int warmup_iters,
                                                        int measured_iters) {
    BandwidthBenchResult res;
    res.available = false;
    res.backend = "N/A";
    res.storage_mode = use_private ? "private" : "shared";
    res.buffer_bytes = buffer_bytes;
    res.warmup_iters = warmup_iters;
    res.measured_iters = measured_iters;
    res.reason = "Metal backend is disabled in this build (HETEROACCEL_ENABLE_METAL=OFF)";
    return res;
}

} // namespace agr
