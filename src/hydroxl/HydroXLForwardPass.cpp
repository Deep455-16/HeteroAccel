// src/hydroxl/HydroXLForwardPass.cpp
// Phase 17 / Phase 27: Universal transformer forward pass — incremental decoding.

#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace agr {
namespace hydroxl {

namespace {

inline bool matvec_auto(const std::vector<float>& f32,
                        const QuantTensorView& view,
                        uint32_t slice,
                        const float* x,
                        float* out,
                        uint32_t m_rows,
                        uint32_t k_cols) noexcept {
    if (!f32.empty() && slice == 0) {
        return matvec(f32.data(), x, out, m_rows, k_cols);
    }
    const uint8_t* ptr = view.sliceData(slice);
    if (!ptr) return false;
    return matvec_quant(view.type, ptr, x, out, m_rows, k_cols, view.row_bytes);
}

} // namespace

void HydroXLForwardPass::attach(const HydroXLModel* model,
                                 HydroXLKVCache*    kv_cache) {
    model_    = model;
    kv_cache_ = kv_cache;
}

bool HydroXLForwardPass::forward(uint32_t token_id, uint32_t pos,
                                  std::vector<float>& logits,
                                  bool compute_logits) {
    if (!model_ || !kv_cache_) {
        last_error_ = "Forward pass not attached to model/cache";
        return false;
    }
    if (!model_->isLoaded()) {
        last_error_ = "Model is not loaded";
        return false;
    }
    if (!kv_cache_->isAllocated()) {
        last_error_ = "KV cache not allocated";
        return false;
    }

    const Qwen2HParams& hp = model_->hparams();
    uint32_t n_embd     = hp.n_embd;
    uint32_t n_heads    = hp.n_heads;
    uint32_t n_kv       = hp.n_kv_heads;
    uint32_t head_dim   = hp.n_head_dim;
    uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    uint32_t n_ff       = hp.is_moe ? hp.n_ff_exp : hp.n_ff;
    uint32_t vocab      = hp.vocab_size;
    float    rope_base  = hp.rope_freq_base;
    float    rope_scale = hp.rope_freq_scale;
    bool     neox_rope  = (hp.rope_type == RoPEType::NEOX);
    float    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    hidden_.resize(n_embd);
    normed_.resize(n_embd);
    q_buf_.resize(n_heads * head_dim);
    k_buf_.resize(n_kv   * head_dim);
    v_buf_.resize(n_kv   * head_dim);
    attn_out_.resize(n_heads * head_dim);
    proj_out_.resize(n_embd);
    gate_buf_.resize(n_ff);
    up_buf_.resize(n_ff);
    ffn_buf_.resize(n_ff);
    ffn_out_.resize(n_embd);
    if (hp.is_moe) {
        exp_out_.resize(n_embd);
        router_logits_.resize(hp.n_experts);
    }
    attn_scores_.resize(kv_cache_->maxSeqLen());
    logits.resize(vocab);

    // ---- Step 1: Embedding lookup (+ Gemma sqrt(n_embd) scaling) ----
    if (!model_->embedToken(token_id, hidden_.data())) {
        last_error_ = "Invalid token_id=" + std::to_string(token_id);
        return false;
    }
    if (hp.embedding_scale != 1.0f) {
        for (uint32_t i = 0; i < n_embd; ++i) {
            hidden_[i] *= hp.embedding_scale;
        }
    }

    // ---- Step 2: Transformer layers ----
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const Qwen2LayerWeights& w = model_->layer(l);

        // --- 2a. Attention RMSNorm ---
        if (!rms_norm(hidden_.data(), w.attn_norm.data(), normed_.data(),
                      n_embd, hp.rms_norm_eps)) {
            last_error_ = "rms_norm failed at layer " + std::to_string(l);
            return false;
        }

        // --- 2b. QKV projections ---
        matvec_auto(w.attn_q, w.attn_q_view, 0, normed_.data(), q_buf_.data(),
                    n_heads * head_dim, n_embd);
        matvec_auto(w.attn_k, w.attn_k_view, 0, normed_.data(), k_buf_.data(),
                    n_kv   * head_dim, n_embd);
        matvec_auto(w.attn_v, w.attn_v_view, 0, normed_.data(), v_buf_.data(),
                    n_kv   * head_dim, n_embd);

        // Add biases if present (Qwen2 / Phi-3)
        if (!w.attn_q_bias.empty()) {
            for (uint32_t i = 0; i < n_heads * head_dim; ++i)
                q_buf_[i] += w.attn_q_bias[i];
        }
        if (!w.attn_k_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i)
                k_buf_[i] += w.attn_k_bias[i];
        }
        if (!w.attn_v_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i)
                v_buf_[i] += w.attn_v_bias[i];
        }

        // --- 2b-ii. Per-head QK RMSNorm (Qwen3 / Qwen3-MoE, BEFORE RoPE) ---
        if (!w.attn_q_norm.empty()) {
            per_head_rms_norm(q_buf_.data(), w.attn_q_norm.data(),
                              n_heads, head_dim, hp.rms_norm_eps);
        }
        if (!w.attn_k_norm.empty()) {
            per_head_rms_norm(k_buf_.data(), w.attn_k_norm.data(),
                              n_kv, head_dim, hp.rms_norm_eps);
        }

        // --- 2c. RoPE (NORM or NEOX, partial rope_dim) ---
        rope_apply_ext(q_buf_.data(), n_heads,
                       k_buf_.data(), n_kv,
                       head_dim, rope_dim, pos,
                       rope_base, rope_scale, neox_rope);

        // --- 2d. Write K, V to cache ---
        if (!kv_cache_->writeKV(l, pos, k_buf_.data(), v_buf_.data())) {
            last_error_ = "KV cache write failed at layer " + std::to_string(l);
            return false;
        }

        // --- 2e. Causal attention (GQA, optional softcapping & sliding window) ---
        uint32_t seq_len = pos + 1;
        if (!causal_attention(q_buf_.data(),
                              kv_cache_->kLayer(l),
                              kv_cache_->vLayer(l),
                              attn_out_.data(),
                              seq_len,
                              n_heads, n_kv, head_dim,
                              kv_cache_->maxSeqLen(),
                              attn_scale,
                              attn_scores_.data(),
                              hp.attn_logit_softcap,
                              hp.sliding_window)) {
            last_error_ = "causal_attention failed at layer " + std::to_string(l);
            return false;
        }

        // --- 2f. Output projection (+ optional Gemma 2 post-attention norm) ---
        matvec_auto(w.attn_out, w.attn_out_view, 0, attn_out_.data(), proj_out_.data(),
                    n_embd, n_heads * head_dim);
        if (!w.post_attn_norm.empty()) {
            rms_norm(proj_out_.data(), w.post_attn_norm.data(), proj_out_.data(),
                     n_embd, hp.rms_norm_eps);
        }

        // --- 2g. Residual add (attention) ---
        residual_add(hidden_.data(), proj_out_.data(), n_embd);

        // --- 2h. FFN RMSNorm ---
        if (!rms_norm(hidden_.data(), w.ffn_norm.data(), normed_.data(),
                      n_embd, hp.rms_norm_eps)) {
            last_error_ = "ffn rms_norm failed at layer " + std::to_string(l);
            return false;
        }

        // --- 2i. MoE or Dense SwiGLU / GeGLU FFN ---
        if (hp.is_moe) {
            matvec(w.ffn_gate_inp.data(), normed_.data(), router_logits_.data(),
                   hp.n_experts, n_embd);
            softmax_inplace(router_logits_.data(), hp.n_experts);

            std::vector<uint32_t> order(hp.n_experts);
            std::iota(order.begin(), order.end(), 0u);
            const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
            std::partial_sort(order.begin(), order.begin() + k_used, order.end(),
                              [&](uint32_t a, uint32_t b) {
                                  if (router_logits_[a] != router_logits_[b]) {
                                      return router_logits_[a] > router_logits_[b];
                                  }
                                  return a < b;
                              });

            float w_sum = 0.0f;
            for (uint32_t i = 0; i < k_used; ++i) {
                w_sum += router_logits_[order[i]];
            }
            const float norm_div = hp.norm_expert_weights
                                       ? std::max(w_sum, 6.103515625e-5f)
                                       : 1.0f;
            std::fill(ffn_out_.begin(), ffn_out_.end(), 0.0f);
            for (uint32_t i = 0; i < k_used; ++i) {
                const uint32_t eid = order[i];
                const float ew = (router_logits_[eid] / norm_div) * hp.expert_weights_scale;
                matvec_auto({}, w.ffn_gate_exps_view, eid, normed_.data(), gate_buf_.data(), n_ff, n_embd);
                matvec_auto({}, w.ffn_up_exps_view,   eid, normed_.data(), up_buf_.data(),   n_ff, n_embd);
                swiglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
                matvec_auto({}, w.ffn_down_exps_view, eid, ffn_buf_.data(), exp_out_.data(), n_embd, n_ff);
                for (uint32_t j = 0; j < n_embd; ++j) {
                    ffn_out_[j] += ew * exp_out_[j];
                }
            }
        } else {
            matvec_auto(w.ffn_gate, w.ffn_gate_view, 0, normed_.data(), gate_buf_.data(), n_ff, n_embd);
            matvec_auto(w.ffn_up,   w.ffn_up_view,   0, normed_.data(), up_buf_.data(),   n_ff, n_embd);
            if (hp.ffn_activation == FFNActivation::GEGLU) {
                geglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
            } else {
                swiglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
            }
            matvec_auto(w.ffn_down, w.ffn_down_view, 0, ffn_buf_.data(), ffn_out_.data(), n_embd, n_ff);
            if (!w.post_ffn_norm.empty()) {
                rms_norm(ffn_out_.data(), w.post_ffn_norm.data(), ffn_out_.data(),
                         n_embd, hp.rms_norm_eps);
            }
        }

        // --- 2j. Residual add (FFN) ---
        residual_add(hidden_.data(), ffn_out_.data(), n_embd);
    }

    if (!compute_logits) {
        return true;
    }

    // ---- Step 3: Final RMSNorm ----
    if (!rms_norm(hidden_.data(), model_->outputNorm().data(), normed_.data(),
                  n_embd, hp.rms_norm_eps)) {
        last_error_ = "Final rms_norm failed";
        return false;
    }

    // ---- Step 4: LM head -> logits (+ optional Gemma 2 final logit softcapping) ----
    matvec_auto(model_->lmHead(), model_->lmHeadView(), 0,
                normed_.data(), logits.data(), vocab, n_embd);
    if (hp.final_logit_softcap > 0.0f) {
        softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }

    return true;
}

} // namespace hydroxl
} // namespace agr
