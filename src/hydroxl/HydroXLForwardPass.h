// src/hydroxl/HydroXLForwardPass.h
// Phase 17: Qwen2 transformer forward pass for HydroXL.
//
// Implements incremental (single-token) forward pass using the loaded model
// weights and the KV cache. Produces logits over the vocabulary.
//
// Pipeline per token:
//   1. Embedding lookup
//   2. For each layer:
//      a. attn_norm (RMSNorm)
//      b. QKV projection + bias
//      c. RoPE on Q and K
//      d. Write K, V to KV cache
//      e. Causal attention (GQA)
//      f. Output projection
//      g. Residual add
//      h. ffn_norm (RMSNorm)
//      i. FFN: gate + up projections, SwiGLU, down projection
//      j. Residual add
//   3. Final RMSNorm
//   4. LM head projection → logits [vocab_size]

#pragma once

#include "hydroxl/GatedDeltaGraph.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLDebugTrace.h"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace agr {
namespace hydroxl {

class HydroXLForwardPass {
public:
    HydroXLForwardPass() = default;

    /// Attach model and KV cache (non-owning pointers).
    /// model and kv_cache must outlive this object.
    void attach(const HydroXLModel* model, HydroXLKVCache* kv_cache);

    bool isReady() const { return model_ && kv_cache_ && kv_cache_->isAllocated(); }

    /// Run one forward pass for the given token at position pos.
    /// When compute_logits is true (default), fills logits[0..vocab_size-1].
    /// When compute_logits is false (non-final prefill tokens), updates the KV
    /// cache across all layers and skips the final RMSNorm + LM-head matvec.
    /// Returns false on error. lastError() contains the reason.
    bool forward(uint32_t token_id, uint32_t pos,
                 std::vector<float>& logits,
                 bool compute_logits = true);

    /// Phase 39: Batched prefill forward pass for `count` consecutive tokens
    /// starting at `pos_start`. Uses matmul_quant / matmul, parallel batched
    /// attention, and expert-grouped MoE dispatch. When `compute_logits` is true,
    /// writes final-token logits into `logits[0..vocab_size-1]`, or with `every` the logits after
    /// each token [count * vocab_size].
    bool forwardBatch(const uint32_t* tokens, uint32_t count, uint32_t pos_start,
                      std::vector<float>& logits,
                      bool compute_logits = true, bool every = false);

    /// Asked before every layer of forwardBatch(). Once it says yes, the pass ends with an error, and what was fed since the
    /// last reset is unusable.
    void setStop(std::function<bool()> stop) { stop_ = std::move(stop); }

    /// Recurrent state only: keep a copy, and go back to it.
    void saveState() { delta_graph_.save(); }
    bool restoreState() { return delta_graph_.restore(); }

    /// Whether the next token may be fed at `pos`. Always true without recurrent state.
    bool canResumeAt(uint32_t pos) const {
        return !model_ || !model_->hparams().hasRecurrentState() || delta_graph_.nextPosition() == pos;
    }

    /// Attach optional stage-tracing instrumentation (zero overhead when null or disabled).
    void setDebugTrace(HydroXLDebugTrace* trace) noexcept { debug_trace_ = trace; }
    HydroXLDebugTrace* debugTrace() const noexcept { return debug_trace_; }

    std::string lastError() const { return last_error_; }

private:
    const HydroXLModel* model_       = nullptr;
    HydroXLKVCache*     kv_cache_    = nullptr;
    HydroXLDebugTrace*  debug_trace_ = nullptr;

    GatedDeltaGraph delta_graph_;  ///< used when hparams().graph == GATED_DELTA_HYBRID

    std::function<bool()> stop_;

    mutable std::string last_error_;

    // Scratch buffers (reused across tokens to avoid repeated allocation)
    std::vector<float> hidden_;     ///< [n_embd]
    std::vector<float> normed_;     ///< [n_embd]
    std::vector<float> q_buf_;      ///< [n_heads * head_dim]
    std::vector<float> k_buf_;      ///< [n_kv_heads * head_dim]
    std::vector<float> v_buf_;      ///< [n_kv_heads * head_dim]
    std::vector<float> attn_out_;   ///< [n_heads * head_dim]
    std::vector<float> proj_out_;   ///< [n_embd]
    std::vector<float> gate_buf_;   ///< [n_ff]
    std::vector<float> up_buf_;     ///< [n_ff]
    std::vector<float> ffn_buf_;    ///< [n_ff or n_ff_exp]
    std::vector<float> ffn_out_;    ///< [n_embd]
    std::vector<float> attn_scores_;///< [max_seq_len] scratch for causal attention
};

/// Sets a stop condition for as long as it lives, or until end().
class StopScope {
public:
    StopScope(HydroXLForwardPass& pass, std::function<bool()> stop) : pass_(pass) { pass_.setStop(std::move(stop)); }
    ~StopScope() { end(); }
    StopScope(const StopScope&) = delete;
    StopScope& operator=(const StopScope&) = delete;
    void end() { pass_.setStop(nullptr); }

private:
    HydroXLForwardPass& pass_;
};

} // namespace hydroxl
} // namespace agr
