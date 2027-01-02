// src/hydroxl/GatedDeltaGraph.h
// CPU execution of Gated DeltaNet hybrids (general.architecture = "qwen3next").
//
// Every full_attn_interval-th layer is gated softmax attention with a KV cache
// slot. All other layers are Gated DeltaNet: a short causal convolution feeds a
// linear-attention memory S (one head_dim x head_dim matrix per value head)
// that is decayed and corrected once per token. Every layer ends in an MoE FFN
// with a shared expert.
//
// The recurrent state cannot be rewound. Sequences must be fed in order, and a
// session restarts by feeding position 0.

#pragma once

#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

/// One Gated DeltaNet memory step for a single head, exposed for unit tests:
///   S <- S * decay;  S <- S + beta * (v - S k) k^T;  out <- S q
/// S is row-major [dim_v][dim_k].
void gated_delta_step(float* S, const float* q, const float* k, const float* v,
                      float decay, float beta, uint32_t dim, float* out) noexcept;

class GatedDeltaGraph {
public:
    void attach(const HydroXLModel* model, HydroXLKVCache* kv);

    /// Run `count` consecutive tokens from pos_start; optionally produce the last token's logits,
    /// or with `every` those after each token [count * vocab].
    bool run(const uint32_t* tokens, uint32_t count, uint32_t pos_start,
             std::vector<float>& logits, bool compute_logits, std::string& error, bool every = false,
             const std::function<bool()>& stop = {});

    /// Keep a copy of the recurrent state, and go back to it. The KV cache needs no copy.
    void save();
    bool restore();

    /// Position the recurrent state expects next (UINT32_MAX after a failed run).
    uint32_t nextPosition() const { return next_pos_; }

    /// Bytes held by the convolution and memory state.
    size_t stateBytes() const;

private:
    void reset();
    void deltaLayer(uint32_t l, const float* x, uint32_t count, float* out);
    bool attentionLayer(uint32_t l, const float* x, uint32_t count, uint32_t pos_start, float* out,
                        std::string& error);

    const HydroXLModel* model_ = nullptr;
    HydroXLKVCache*     kv_    = nullptr;
    uint32_t next_pos_ = 0, saved_pos_ = UINT32_MAX;

    std::vector<std::vector<float>> conv_state_;  ///< per layer [(conv-1) * conv_channels], oldest first
    std::vector<std::vector<float>> memory_;      ///< per layer [v_heads * dim * dim]
    std::vector<std::vector<float>> saved_conv_, saved_memory_;
};

} // namespace hydroxl
} // namespace agr
