// src/hardware/MemoryBandwidthBench.h
// Portable GPU memory-bandwidth benchmark interface.
// Measures sustained sequential Read, Copy, and STREAM Triad bandwidth using
// hardware GPU timestamps where available (Metal). Non-Metal builds explicitly
// report available = false with a reason; numbers are never fabricated.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace agr {

struct BandwidthStats {
    double mean_gbps = 0.0;
    double median_gbps = 0.0;
    double min_gbps = 0.0;
    double max_gbps = 0.0;
};

struct BandwidthBenchResult {
    bool available = false;
    std::string reason;
    std::string backend;       // "Metal" | "N/A"
    std::string device_name;
    std::string storage_mode;  // "private" | "shared"
    std::string timing_source; // "metal_gpu_hw_timestamps"
    size_t buffer_bytes = 0;
    int warmup_iters = 2;
    int measured_iters = 10;

    BandwidthStats read;   // Sequential read (1 * buffer_bytes)
    BandwidthStats copy;   // Copy dst=src (2 * buffer_bytes)
    BandwidthStats triad;  // STREAM Triad c=a+s*b (3 * buffer_bytes)
};

class MemoryBandwidthBench {
public:
    /// Measure sustained Metal GPU memory bandwidth.
    /// @param buffer_bytes Per-buffer size in bytes (default 256 MiB).
    /// @param use_private  True for MTLResourceStorageModePrivate, false for Shared.
    static BandwidthBenchResult measureMetal(size_t buffer_bytes = 256ULL * 1024ULL * 1024ULL,
                                             bool use_private = true,
                                             int warmup_iters = 2,
                                             int measured_iters = 10);
};

} // namespace agr
