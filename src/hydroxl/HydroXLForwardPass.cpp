// src/hydroxl/HydroXLForwardPass.cpp
// Phase 17 / Phase 27: Universal transformer forward pass — incremental decoding.

#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLOps.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace agr {
namespace hydroxl {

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
    uint32_t n_ff       = hp.n_ff;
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
    attn_scores_.resize(kv_cache_->maxSeqLen());
    logits.resize(vocab);

    // ---- Step 1: Embedding lookup (+ Gemma sqrt(n_embd) scaling) ----
    if (!embed_lookup(model_->tokenEmbedding().data(), token_id,
                      vocab, n_embd, hidden_.data())) {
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
        matvec(w.attn_q.data(), normed_.data(), q_buf_.data(),
               n_heads * head_dim, n_embd);
        matvec(w.attn_k.data(), normed_.data(), k_buf_.data(),
               n_kv   * head_dim, n_embd);
        matvec(w.attn_v.data(), normed_.data(), v_buf_.data(),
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
        matvec(w.attn_out.data(), attn_out_.data(), proj_out_.data(),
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

        // --- 2i. SwiGLU / GeGLU FFN (+ optional Gemma 2 post-FFN norm) ---
        matvec(w.ffn_gate.data(), normed_.data(), gate_buf_.data(), n_ff, n_embd);
        matvec(w.ffn_up.data(),   normed_.data(), up_buf_.data(),   n_ff, n_embd);
        if (hp.ffn_activation == FFNActivation::GEGLU) {
            geglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
        } else {
            swiglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
        }
        matvec(w.ffn_down.data(), ffn_buf_.data(), ffn_out_.data(), n_embd, n_ff);
        if (!w.post_ffn_norm.empty()) {
            rms_norm(ffn_out_.data(), w.post_ffn_norm.data(), ffn_out_.data(),
                     n_embd, hp.rms_norm_eps);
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

    // ---- Step 4: LM head → logits (+ optional Gemma 2 final logit softcapping) ----
    matvec(model_->lmHead().data(), normed_.data(), logits.data(), vocab, n_embd);
    if (hp.final_logit_softcap > 0.0f) {
        softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }

    return true;
}

} // namespace hydroxl
} // namespace agr
