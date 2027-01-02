// src/hydroxl/HydroXLForwardPass.cpp
// Phase 17 / Phase 27 / Phase 39: Universal transformer forward pass with
// 2-dispatch parallel MoE decode (shared Q8_K/Q8_0 activation) and batched
// prefill (`forwardBatch`) with expert-grouped MoE execution.

#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/ExpertCache.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLMoE.h"
#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace agr {
namespace hydroxl {

namespace {

inline void scale_inplace(std::vector<float>& x, float s) noexcept {
    if (s == 1.0f) return;
    for (float& v : x) v *= s;
}

} // namespace

void HydroXLForwardPass::attach(const HydroXLModel* model,
                                 HydroXLKVCache*    kv_cache) {
    model_    = model;
    kv_cache_ = kv_cache;
    if (model && model->hparams().graph == GraphKind::GATED_DELTA_HYBRID) delta_graph_.attach(model, kv_cache);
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
    if (pos >= kv_cache_->maxSeqLen()) {
        last_error_ = "Position " + std::to_string(pos) +
                      " exceeds KV cache max_seq_len " + std::to_string(kv_cache_->maxSeqLen());
        return false;
    }

    if (ExpertCache* c = model_->expertCache()) c->tick(1);
    const Qwen2HParams& hp = model_->hparams();
    if (hp.graph == GraphKind::GATED_DELTA_HYBRID) {
        return delta_graph_.run(&token_id, 1, pos, logits, compute_logits, last_error_);
    }
    uint32_t n_embd     = hp.n_embd;
    uint32_t n_heads    = hp.n_heads;
    uint32_t n_kv       = hp.n_kv_heads;
    uint32_t head_dim   = hp.n_head_dim;
    uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    uint32_t n_ff       = hp.is_moe ? hp.n_ff_exp : hp.n_ff;
    uint32_t vocab      = hp.vocab_size;
    const float* rope_factors = hp.rope_factors.empty() ? nullptr : hp.rope_factors.data();
    bool     neox_rope  = (hp.rope_type == RoPEType::NEOX);
    float    attn_scale = hp.attn_scale != 0.0f ? hp.attn_scale
                                                    : 1.0f / std::sqrt(static_cast<float>(head_dim));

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

    const bool trace_on = (debug_trace_ && debug_trace_->enabled);
    if (trace_on) {
        debug_trace_->recordInputTokens(&token_id, 1u);
    }

    if (!model_->embedToken(token_id, hidden_.data())) {
        last_error_ = "Invalid token_id=" + std::to_string(token_id);
        return false;
    }
    if (hp.embedding_scale != 1.0f) {
        for (uint32_t i = 0; i < n_embd; ++i) hidden_[i] *= hp.embedding_scale;
    }
    if (trace_on) {
        debug_trace_->recordFloatStage("embedding_out", -1, pos, "token_embd",
                                       {n_embd}, hidden_.data(), n_embd);
    }

    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const Qwen2LayerWeights& w = model_->layer(l);
        const bool trace_layer = trace_on && debug_trace_->shouldTraceLayer(l, hp.n_layers);

        if (!rms_norm(hidden_.data(), w.attn_norm.data(), normed_.data(),
                      n_embd, hp.rms_norm_eps)) {
            last_error_ = "rms_norm failed at layer " + std::to_string(l);
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_norm", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".attn_norm",
                                           {n_embd}, normed_.data(), n_embd);
        }

        matmuls_auto({{w.attn_q, w.attn_q_view, n_heads * head_dim, q_buf_.data()},
                      {w.attn_k, w.attn_k_view, n_kv * head_dim, k_buf_.data()},
                      {w.attn_v, w.attn_v_view, n_kv * head_dim, v_buf_.data()}}, normed_.data(), 1, n_embd);

        if (!w.attn_q_bias.empty()) residual_add(q_buf_.data(), w.attn_q_bias.data(), n_heads * head_dim);
        if (!w.attn_k_bias.empty()) residual_add(k_buf_.data(), w.attn_k_bias.data(), n_kv * head_dim);
        if (!w.attn_v_bias.empty()) residual_add(v_buf_.data(), w.attn_v_bias.data(), n_kv * head_dim);

        if (trace_layer) {
            const std::string lp = "blk." + std::to_string(l) + ".";
            debug_trace_->recordFloatStage("q_proj", static_cast<int32_t>(l), pos, lp + "Q",
                                           {n_heads, head_dim}, q_buf_.data(), q_buf_.size());
            debug_trace_->recordFloatStage("k_proj", static_cast<int32_t>(l), pos, lp + "K",
                                           {n_kv, head_dim}, k_buf_.data(), k_buf_.size());
            debug_trace_->recordFloatStage("v_proj", static_cast<int32_t>(l), pos, lp + "V",
                                           {n_kv, head_dim}, v_buf_.data(), v_buf_.size());
        }

        if (!w.attn_q_norm.empty()) {
            per_head_rms_norm(q_buf_.data(), w.attn_q_norm.data(),
                              n_heads, head_dim, hp.rms_norm_eps);
        }
        if (!w.attn_k_norm.empty()) {
            per_head_rms_norm(k_buf_.data(), w.attn_k_norm.data(),
                              n_kv, head_dim, hp.rms_norm_eps);
        }

        if (hp.layerUsesRope(l)) {
            rope_apply_ext(q_buf_.data(), n_heads, k_buf_.data(), n_kv, head_dim, rope_dim, pos,
                           hp.layerRopeBase(l), hp.layerRopeScale(l), neox_rope, rope_factors);
        }

        if (trace_layer) {
            const std::string lp = "blk." + std::to_string(l) + ".";
            debug_trace_->recordFloatStage("q_normed_roped", static_cast<int32_t>(l), pos, lp + "Qcur",
                                           {n_heads, head_dim}, q_buf_.data(), q_buf_.size());
            debug_trace_->recordFloatStage("k_normed_roped", static_cast<int32_t>(l), pos, lp + "Kcur",
                                           {n_kv, head_dim}, k_buf_.data(), k_buf_.size());
        }

        if (!kv_cache_->writeKV(l, pos, k_buf_.data(), v_buf_.data())) {
            last_error_ = "KV cache write failed at layer " + std::to_string(l);
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("kv_cache_write", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".kv_k_pos",
                                           {n_kv, head_dim}, k_buf_.data(), k_buf_.size());
        }

        if (!causal_attention(q_buf_.data(),
                              kv_cache_->kLayer(l), kv_cache_->vLayer(l),
                              attn_out_.data(), pos + 1,
                              n_heads, n_kv, head_dim,
                              kv_cache_->maxSeqLen(), attn_scale,
                              attn_scores_.data(), hp.attn_logit_softcap,
                              hp.layerWindow(l))) {
            last_error_ = "causal_attention failed at layer " + std::to_string(l);
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_out", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".attn_out",
                                           {n_heads, head_dim}, attn_out_.data(), attn_out_.size());
        }

        matvec_auto(w.attn_out, w.attn_out_view, 0, attn_out_.data(), proj_out_.data(),
                    n_embd, n_heads * head_dim);
        if (!w.post_attn_norm.empty()) {
            rms_norm(proj_out_.data(), w.post_attn_norm.data(), proj_out_.data(),
                     n_embd, hp.rms_norm_eps);
        }
        scale_inplace(proj_out_, hp.residual_scale);
        residual_add(hidden_.data(), proj_out_.data(), n_embd);
        if (trace_layer) {
            debug_trace_->recordFloatStage("ffn_inp", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".ffn_inp",
                                           {n_embd}, hidden_.data(), n_embd);
        }

        if (!rms_norm(hidden_.data(), w.ffn_norm.data(), normed_.data(),
                      n_embd, hp.rms_norm_eps)) {
            last_error_ = "ffn rms_norm failed at layer " + std::to_string(l);
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("ffn_norm", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".ffn_norm",
                                           {n_embd}, normed_.data(), n_embd);
        }

        if (hp.is_moe) {
            if (l + 1 < hp.n_layers) moe_prefetch(hp, model_->layer(l + 1), hidden_.data(), 1);
            MoeRouting routing;
            if (!moe_ffn_batch(hp, w, normed_.data(), 1, ffn_out_.data(), last_error_, trace_layer ? &routing : nullptr)) return false;
            if (trace_layer) {
                debug_trace_->recordFloatStage("moe_router_probs", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".router_probs",
                                               {hp.n_experts}, routing.probs.data(), hp.n_experts, true);
                debug_trace_->recordExpertSelection(static_cast<int32_t>(l), pos, routing.experts.data(),
                                                    routing.weights.data(), static_cast<uint32_t>(routing.experts.size()));
            }
            if (trace_layer) {
                debug_trace_->recordFloatStage("moe_ffn_out", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".ffn_moe_out",
                                               {n_embd}, ffn_out_.data(), n_embd);
            }
        } else {
            matmuls_auto({{w.ffn_gate, w.ffn_gate_view, n_ff, gate_buf_.data()}, {w.ffn_up, w.ffn_up_view, n_ff, up_buf_.data()}},
                         normed_.data(), 1, n_embd);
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
            if (trace_layer) {
                debug_trace_->recordFloatStage("dense_ffn_out", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".ffn_out",
                                               {n_embd}, ffn_out_.data(), n_embd);
            }
        }

        scale_inplace(ffn_out_, hp.residual_scale);
        residual_add(hidden_.data(), ffn_out_.data(), n_embd);
        if (trace_layer) {
            debug_trace_->recordFloatStage("layer_out", static_cast<int32_t>(l), pos,
                                           "blk." + std::to_string(l) + ".l_out",
                                           {n_embd}, hidden_.data(), n_embd);
        }
    }

    if (!compute_logits) return true;

    if (!rms_norm(hidden_.data(), model_->outputNorm().data(), normed_.data(),
                  n_embd, hp.rms_norm_eps)) {
        last_error_ = "Final rms_norm failed";
        return false;
    }
    if (trace_on) {
        debug_trace_->recordFloatStage("final_norm", -1, pos, "result_norm",
                                       {n_embd}, normed_.data(), n_embd);
    }

    matvec_auto(model_->lmHead(), model_->lmHeadView(), 0,
                normed_.data(), logits.data(), vocab, n_embd);
    scale_inplace(logits, hp.logit_scale);
    if (hp.final_logit_softcap > 0.0f) {
        softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }
    if (trace_on) {
        debug_trace_->recordFloatStage("final_logits", -1, pos, "result_output",
                                       {vocab}, logits.data(), vocab, true);
        const auto* st = debug_trace_->findStage("final_logits", -1);
        if (st && !st->top_k.empty()) {
            debug_trace_->recordSelectedToken(st->top_k[0].index, st->top_k[0].value, pos);
        }
    }
    return true;
}

bool HydroXLForwardPass::forwardBatch(const uint32_t* tokens, uint32_t count, uint32_t pos_start,
                                       std::vector<float>& logits,
                                       bool compute_logits, bool every) {
    if (!tokens || count == 0) {
        last_error_ = "forwardBatch called with empty token list";
        return false;
    }
    if (count == 1) {
        return forward(tokens[0], pos_start, logits, compute_logits);
    }
    if (!model_ || !kv_cache_ || !model_->isLoaded() || !kv_cache_->isAllocated()) {
        last_error_ = "Forward pass not ready";
        return false;
    }
    if (pos_start + count > kv_cache_->maxSeqLen()) {
        last_error_ = "forwardBatch exceeds KV cache max_seq_len";
        return false;
    }

    if (ExpertCache* c = model_->expertCache()) c->tick(count);
    const Qwen2HParams& hp = model_->hparams();
    if (hp.graph == GraphKind::GATED_DELTA_HYBRID) {
        return delta_graph_.run(tokens, count, pos_start, logits, compute_logits, last_error_, every, stop_);
    }
    const uint32_t n_embd     = hp.n_embd;
    const uint32_t n_heads    = hp.n_heads;
    const uint32_t n_kv       = hp.n_kv_heads;
    const uint32_t head_dim   = hp.n_head_dim;
    const uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    const uint32_t q_dim      = n_heads * head_dim;
    const uint32_t kv_dim     = n_kv * head_dim;
    const uint32_t n_ff       = hp.is_moe ? hp.n_ff_exp : hp.n_ff;
    const uint32_t vocab      = hp.vocab_size;
    const float*   rope_factors = hp.rope_factors.empty() ? nullptr : hp.rope_factors.data();
    const bool     neox_rope  = (hp.rope_type == RoPEType::NEOX);
    const float    attn_scale = hp.attn_scale != 0.0f ? hp.attn_scale
                                                    : 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> hidden_b(static_cast<size_t>(count) * n_embd);
    std::vector<float> normed_b(static_cast<size_t>(count) * n_embd);
    std::vector<float> q_b(static_cast<size_t>(count) * q_dim);
    std::vector<float> k_b(static_cast<size_t>(count) * kv_dim);
    std::vector<float> v_b(static_cast<size_t>(count) * kv_dim);
    std::vector<float> attn_b(static_cast<size_t>(count) * q_dim);
    std::vector<float> proj_b(static_cast<size_t>(count) * n_embd);
    std::vector<float> ffn_out_b(static_cast<size_t>(count) * n_embd);

    const bool trace_on = (debug_trace_ && debug_trace_->enabled);
    if (trace_on) {
        debug_trace_->recordInputTokens(tokens, count);
    }

    for (uint32_t t = 0; t < count; ++t) {
        float* h = hidden_b.data() + static_cast<size_t>(t) * n_embd;
        if (!model_->embedToken(tokens[t], h)) {
            last_error_ = "Invalid token_id=" + std::to_string(tokens[t]);
            return false;
        }
        if (hp.embedding_scale != 1.0f) {
            for (uint32_t i = 0; i < n_embd; ++i) h[i] *= hp.embedding_scale;
        }
    }
    const uint32_t last_t = count - 1u;
    const uint32_t last_pos = pos_start + last_t;
    if (trace_on) {
        debug_trace_->recordFloatStage("embedding_out", -1, last_pos, "token_embd",
                                       {n_embd}, hidden_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
    }

    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (stop_ && stop_()) {
            last_error_ = "Stopped";
            return false;
        }
        const Qwen2LayerWeights& w = model_->layer(l);
        const bool trace_layer = trace_on && debug_trace_->shouldTraceLayer(l, hp.n_layers);

        for_tokens(count, [&](uint32_t t) {
            rms_norm(hidden_b.data() + static_cast<size_t>(t) * n_embd,
                     w.attn_norm.data(),
                     normed_b.data() + static_cast<size_t>(t) * n_embd,
                     n_embd, hp.rms_norm_eps);
        });
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_norm", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".attn_norm",
                                           {n_embd}, normed_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
        }

        matmuls_auto({{w.attn_q, w.attn_q_view, q_dim, q_b.data()},
                      {w.attn_k, w.attn_k_view, kv_dim, k_b.data()},
                      {w.attn_v, w.attn_v_view, kv_dim, v_b.data()}}, normed_b.data(), count, n_embd);

        for_tokens(count, [&](uint32_t t) {
            float* qt = q_b.data() + static_cast<size_t>(t) * q_dim;
            float* kt = k_b.data() + static_cast<size_t>(t) * kv_dim;
            float* vt = v_b.data() + static_cast<size_t>(t) * kv_dim;
            if (!w.attn_q_bias.empty()) residual_add(qt, w.attn_q_bias.data(), q_dim);
            if (!w.attn_k_bias.empty()) residual_add(kt, w.attn_k_bias.data(), kv_dim);
            if (!w.attn_v_bias.empty()) residual_add(vt, w.attn_v_bias.data(), kv_dim);
            if (trace_layer && t == last_t) {
                const std::string lp = "blk." + std::to_string(l) + ".";
                debug_trace_->recordFloatStage("q_proj", static_cast<int32_t>(l), last_pos, lp + "Q",
                                               {n_heads, head_dim}, qt, q_dim);
                debug_trace_->recordFloatStage("k_proj", static_cast<int32_t>(l), last_pos, lp + "K",
                                               {n_kv, head_dim}, kt, kv_dim);
                debug_trace_->recordFloatStage("v_proj", static_cast<int32_t>(l), last_pos, lp + "V",
                                               {n_kv, head_dim}, vt, kv_dim);
            }
            if (!w.attn_q_norm.empty()) per_head_rms_norm(qt, w.attn_q_norm.data(), n_heads, head_dim, hp.rms_norm_eps);
            if (!w.attn_k_norm.empty()) per_head_rms_norm(kt, w.attn_k_norm.data(), n_kv, head_dim, hp.rms_norm_eps);
            if (hp.layerUsesRope(l)) {
                rope_apply_ext(qt, n_heads, kt, n_kv, head_dim, rope_dim, pos_start + t,
                               hp.layerRopeBase(l), hp.layerRopeScale(l), neox_rope, rope_factors);
            }
            if (trace_layer && t == last_t) {
                const std::string lp = "blk." + std::to_string(l) + ".";
                debug_trace_->recordFloatStage("q_normed_roped", static_cast<int32_t>(l), last_pos, lp + "Qcur",
                                               {n_heads, head_dim}, qt, q_dim);
                debug_trace_->recordFloatStage("k_normed_roped", static_cast<int32_t>(l), last_pos, lp + "Kcur",
                                               {n_kv, head_dim}, kt, kv_dim);
            }
        });
        for (uint32_t t = 0; t < count; ++t) {
            if (!kv_cache_->writeKV(l, pos_start + t, k_b.data() + static_cast<size_t>(t) * kv_dim,
                                    v_b.data() + static_cast<size_t>(t) * kv_dim)) {
                last_error_ = "KV cache write failed in forwardBatch";
                return false;
            }
        }

        if (!causal_attention_batch(q_b.data(),
                                    kv_cache_->kLayer(l), kv_cache_->vLayer(l),
                                    attn_b.data(), pos_start, count,
                                    n_heads, n_kv, head_dim,
                                    kv_cache_->maxSeqLen(), attn_scale,
                                    hp.attn_logit_softcap, hp.layerWindow(l))) {
            last_error_ = "causal_attention_batch failed";
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_out", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".attn_out",
                                           {n_heads, head_dim}, attn_b.data() + static_cast<size_t>(last_t) * q_dim, q_dim);
        }

        matmul_auto(w.attn_out, w.attn_out_view, 0, attn_b.data(), proj_b.data(), count, n_embd, q_dim);
        scale_inplace(proj_b, hp.residual_scale);
        for_tokens(count, [&](uint32_t t) {
            float* pt = proj_b.data() + static_cast<size_t>(t) * n_embd;
            if (!w.post_attn_norm.empty()) {
                rms_norm(pt, w.post_attn_norm.data(), pt, n_embd, hp.rms_norm_eps);
            }
            float* ht = hidden_b.data() + static_cast<size_t>(t) * n_embd;
            residual_add(ht, pt, n_embd);
            rms_norm(ht, w.ffn_norm.data(), normed_b.data() + static_cast<size_t>(t) * n_embd,
                     n_embd, hp.rms_norm_eps);
        });
        if (trace_layer) {
            debug_trace_->recordFloatStage("ffn_inp", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".ffn_inp",
                                           {n_embd}, hidden_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
            debug_trace_->recordFloatStage("ffn_norm", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".ffn_norm",
                                           {n_embd}, normed_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
        }

        if (hp.is_moe) {
            if (l + 1 < hp.n_layers) moe_prefetch(hp, model_->layer(l + 1), hidden_b.data(), count);
            MoeRouting routing;
            if (!moe_ffn_batch(hp, w, normed_b.data(), count, ffn_out_b.data(), last_error_, trace_layer ? &routing : nullptr)) return false;
            if (trace_layer) {
                debug_trace_->recordFloatStage("moe_router_probs", static_cast<int32_t>(l), last_pos,
                                               "blk." + std::to_string(l) + ".router_probs",
                                               {hp.n_experts}, routing.probs.data(), hp.n_experts, true);
                debug_trace_->recordExpertSelection(static_cast<int32_t>(l), last_pos, routing.experts.data(),
                                                    routing.weights.data(),
                                                    static_cast<uint32_t>(routing.experts.size()));
            }
        } else {
            std::vector<float> g_b(static_cast<size_t>(count) * n_ff);
            std::vector<float> u_b(static_cast<size_t>(count) * n_ff);
            std::vector<float> a_b(static_cast<size_t>(count) * n_ff);
            matmuls_auto({{w.ffn_gate, w.ffn_gate_view, n_ff, g_b.data()}, {w.ffn_up, w.ffn_up_view, n_ff, u_b.data()}},
                         normed_b.data(), count, n_embd);
            if (hp.ffn_activation == FFNActivation::GEGLU) {
                for_tokens(count, [&](uint32_t t) {
                    const size_t at = static_cast<size_t>(t) * n_ff;
                    geglu(g_b.data() + at, u_b.data() + at, a_b.data() + at, n_ff);
                });
            } else {
                swiglu_batch(g_b.data(), u_b.data(), a_b.data(), count, n_ff);
            }
            matmul_auto(w.ffn_down, w.ffn_down_view, 0, a_b.data(), ffn_out_b.data(), count, n_embd, n_ff);
            if (!w.post_ffn_norm.empty()) {
                for (uint32_t t = 0; t < count; ++t) {
                    float* ft = ffn_out_b.data() + static_cast<size_t>(t) * n_embd;
                    rms_norm(ft, w.post_ffn_norm.data(), ft, n_embd, hp.rms_norm_eps);
                }
            }
        }

        scale_inplace(ffn_out_b, hp.residual_scale);
        residual_add(hidden_b.data(), ffn_out_b.data(), count * n_embd);
        if (trace_layer) {
            debug_trace_->recordFloatStage(hp.is_moe ? "moe_ffn_out" : "dense_ffn_out",
                                           static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + (hp.is_moe ? ".ffn_moe_out" : ".ffn_out"),
                                           {n_embd}, ffn_out_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
            debug_trace_->recordFloatStage("layer_out", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".l_out",
                                           {n_embd}, hidden_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
        }
    }

    if (!compute_logits) return true;

    if (every) {
        const size_t E = n_embd, V = vocab;
        for (uint32_t t = 0; t < count; ++t) {
            rms_norm(hidden_b.data() + t * E, model_->outputNorm().data(), normed_b.data() + t * E, n_embd, hp.rms_norm_eps);
        }
        logits.resize(count * V);
        if (!matmul_auto(model_->lmHead(), model_->lmHeadView(), 0, normed_b.data(), logits.data(), count, vocab, n_embd)) {
            last_error_ = "LM head projection failed";
            return false;
        }
        scale_inplace(logits, hp.logit_scale);
        for (uint32_t t = 0; t < count && hp.final_logit_softcap > 0.0f; ++t) {
            softcap_inplace(logits.data() + t * V, vocab, hp.final_logit_softcap);
        }
        return true;
    }
    logits.resize(vocab);
    normed_.resize(n_embd);
    const float* last_h = hidden_b.data() + static_cast<size_t>(count - 1u) * n_embd;
    if (!rms_norm(last_h, model_->outputNorm().data(), normed_.data(), n_embd, hp.rms_norm_eps)) {
        last_error_ = "Final rms_norm failed in forwardBatch";
        return false;
    }
    if (trace_on) {
        debug_trace_->recordFloatStage("final_norm", -1, last_pos, "result_norm",
                                       {n_embd}, normed_.data(), n_embd);
    }
    matvec_auto(model_->lmHead(), model_->lmHeadView(), 0,
                normed_.data(), logits.data(), vocab, n_embd);
    scale_inplace(logits, hp.logit_scale);
    if (hp.final_logit_softcap > 0.0f) {
        softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }
    if (trace_on) {
        debug_trace_->recordFloatStage("final_logits", -1, last_pos, "result_output",
                                       {vocab}, logits.data(), vocab, true);
        const auto* st = debug_trace_->findStage("final_logits", -1);
        if (st && !st->top_k.empty()) {
            debug_trace_->recordSelectedToken(st->top_k[0].index, st->top_k[0].value, last_pos);
        }
    }
    return true;
}

} // namespace hydroxl
} // namespace agr
