// src/hydroxl/ExpertStats.h
// What the expert cache of a paged mixture-of-experts model did during a run.

#pragma once

#include <array>
#include <cstdint>

namespace agr {
namespace hydroxl {

struct ExpertCacheStats {
    static constexpr uint32_t kReuseBuckets = 12;

    bool     active = false;             ///< False when the model does not page its experts
    uint64_t tokens = 0;

    // Every selected expert is counted once per layer and batch, in exactly one of these three.
    uint64_t hits = 0;                   ///< Already in memory
    uint64_t late = 0;                   ///< Being prefetched, but not finished in time
    uint64_t misses = 0;                 ///< Read only once it was needed
    uint64_t prefetch_hits = 0;          ///< Part of `hits`: in memory only because of a prefetch

    uint64_t prefetch_issued = 0;
    uint64_t prefetch_used = 0;          ///< Needed by the layer they were fetched for
    uint64_t prefetch_unused = 0;        ///< Not needed by that layer (may still serve later tokens)
    uint64_t prefetch_cancelled = 0;     ///< Dropped before reading began
    uint64_t predicted = 0;              ///< Experts named by the predictor, cached or not
    uint64_t predicted_right = 0;        ///< Of those, how many the router then selected
    uint64_t prediction_targets = 0;     ///< Experts selected in layers that had a prediction

    uint64_t evictions = 0;
    uint64_t bytes_read = 0;
    uint64_t experts_read = 0;
    uint64_t read_latency_ns = 0;        ///< Summed over experts: request to ready
    uint64_t io_busy_ns = 0;             ///< Time with at least one read in flight
    uint64_t stall_ns = 0;               ///< Inference thread waiting for reads
    uint64_t execution_ns = 0;           ///< Multiplying with expert weights (CPU graph only)

    uint64_t budget_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t expert_bytes = 0;           ///< One expert, as read from the file
    uint32_t resident_experts = 0;
    uint32_t total_experts = 0;
    uint32_t distinct_used = 0;
    double   top_tenth_share = 0.0;      ///< Share of selections that went to the busiest 10%
    uint32_t pressure_shrinks = 0;
    uint32_t growth_refusals = 0;

    /// reuse[i]: selections whose previous one was 2^i .. 2^(i+1)-1 tokens earlier (last: or more).
    std::array<uint64_t, kReuseBuckets> reuse{};

    uint64_t selections() const { return hits + late + misses; }
    double hitRate() const { return ratio(hits, selections()); }
    double predictionRecall() const { return ratio(predicted_right, prediction_targets); }
    double prefetchAccuracy() const { return ratio(prefetch_used, prefetch_used + prefetch_unused); }
    double readGBps() const { return io_busy_ns ? static_cast<double>(bytes_read) / static_cast<double>(io_busy_ns) : 0.0; }
    double readLatencyMs() const { return ratio(read_latency_ns, experts_read) / 1e6; }
    double perTokenMs(uint64_t ns) const { return ratio(ns, tokens) / 1e6; }
    double readMBPerToken() const { return ratio(bytes_read, tokens) / 1e6; }

private:
    static double ratio(uint64_t a, uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; }
};

} // namespace hydroxl
} // namespace agr
