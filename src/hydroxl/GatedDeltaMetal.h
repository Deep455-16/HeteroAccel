// src/hydroxl/GatedDeltaMetal.h
// Apple GPU execution of Gated DeltaNet hybrids (qwen3next), the counterpart of GatedDeltaGraph.
//
// Every layer runs on the GPU: recurrence, attention, router, experts, shared expert and the output
// projection. The CPU looks up the token embedding, picks the experts from the router's scores, and
// brings them into the ExpertCache, whose arena the GPU reads directly.
//
// The GPU needs the CPU's choice in the middle of every layer. While decoding, one command buffer
// covers the whole token and the two sides signal through shared memory (a few microseconds per
// layer). Where the system or device does not support that, and for prompts, a layer ends its command buffer instead.

#pragma once

#include "hydroxl/HydroXLModel.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

class GatedDeltaMetal {
public:
    struct Stats {
        uint64_t tokens = 0;
        uint64_t command_buffers = 0;
        uint64_t dispatches = 0;          ///< GPU kernels run
        uint64_t cpu_ops = 0;             ///< Embedding look-ups and expert selections
        uint64_t handoffs = 0;            ///< GPU -> CPU -> GPU round trips
        double   gpu_ms = 0.0;            ///< GPU time, including waiting for the CPU
        double   serve_ms = 0.0;          ///< CPU time from a layer's scores to its experts being ready
        double   encode_ms = 0.0;
        uint64_t memory_recoveries = 0;   ///< Times the GPU was out of memory and the run went on with fewer experts in memory
    };

    GatedDeltaMetal();
    ~GatedDeltaMetal();
    GatedDeltaMetal(const GatedDeltaMetal&) = delete;
    GatedDeltaMetal& operator=(const GatedDeltaMetal&) = delete;

    /// Copies everything but the experts to the GPU and puts those into a cache of at most
    /// `expert_budget` bytes. `model` must outlive this object.
    bool init(HydroXLModel& model, uint32_t max_seq, uint64_t expert_budget, std::string& error);

    /// Same contract as GatedDeltaGraph::run. `every` allows at most kMaxEvery tokens. If the GPU runs out of memory,
    /// this gives part of the experts back, rebuilds the state and tries again, a few times at most.
    static constexpr uint32_t kMaxEvery = 8;
    bool run(const uint32_t* tokens, uint32_t count, uint32_t pos_start, std::vector<float>& logits,
             bool compute_logits, std::string& error, bool every = false);

    /// Keep a copy of the recurrent state, and go back to it. The copy is made by the GPU, in order
    /// with the work before and after.
    bool save(std::string& error);
    bool restore(std::string& error);

    uint32_t nextPosition() const;        ///< UINT32_MAX after a failed run
    uint32_t maxBatch() const;
    /// Why long prompts do not run on the GPU's matrix units, in passes of more than 32 tokens; "" if they do.
    const std::string& unitsReason() const;
    std::string deviceName() const;
    uint64_t gpuBytes() const;            ///< Weights, state and buffers, without the expert arena
    bool     sharedSignalling() const;    ///< False: a command buffer per layer
    /// gpu_wait_polls: how often the GPU looks for the CPU's answer before giving up. 0 gives up
    /// at once, which is how tests provoke the recovery.
    void     setSharedSignalling(bool on, uint32_t gpu_wait_polls = 1u << 24);
    /// Why shared signalling was given up while running; "" if it was not. The run itself recovers.
    const std::string& fallbackReason() const;

    Stats stats() const;
    void  resetStats();

    /// The most memory this device should be asked to hold for a model; 0 without a device.
    static uint64_t workingSetLimit();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hydroxl
} // namespace agr
