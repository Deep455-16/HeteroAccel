// src/hydroxl/HydroXLForwardPass.cpp
// Phase 17 / Phase 27 / Phase 39: Universal transformer forward pass with
// 2-dispatch parallel MoE decode (shared Q8_K/Q8_0 activation) and batched
// prefill (`forwardBatch`) with expert-grouped MoE execution.

#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLDequant.h"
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

inline bool matmul_auto(const std::vector<float>& f32,
                        const QuantTensorView& view,
                        uint32_t slice,
                        const float* X,
                        float* out,
                        uint32_t batch,
                        uint32_t m_rows,
                        uint32_t k_cols) noexcept {
    if (!f32.empty() && slice == 0) {
        return matmul(f32.data(), X, out, batch, m_rows, k_cols);
    }
    const uint8_t* ptr = view.sliceData(slice);
    if (!ptr) return false;
    return matmul_quant(view.type, ptr, X, out, batch, m_rows, k_cols, view.row_bytes);
}

inline float silu_f32(float g) noexcept {
    return g / (1.0f + std::exp(-g));
}

struct MoeGateUpCtx {
    const Qwen2LayerWeights* w = nullptr;
    const uint32_t* order = nullptr;
    uint32_t k_used = 0;
    uint32_t n_ff = 0;
    uint32_t n_embd = 0;
    const void* q8_normed = nullptr;
    bool use_q8 = false;
    const float* normed = nullptr;
    float* ffn_all = nullptr; // [k_used * n_ff]
};

void moe_gate_up_worker(uint32_t begin, uint32_t end, void* vctx) noexcept {
    auto* c = static_cast<MoeGateUpCtx*>(vctx);
    const auto& gv = c->w->ffn_gate_exps_view;
    const auto& uv = c->w->ffn_up_exps_view;
    for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t ei = idx / c->n_ff;
        const uint32_t r  = idx % c->n_ff;
        const uint32_t eid = c->order[ei];
        const uint8_t* grow = gv.sliceData(eid) + static_cast<size_t>(r) * gv.row_bytes;
        const uint8_t* urow = uv.sliceData(eid) + static_cast<size_t>(r) * uv.row_bytes;
        float g, u;
        if (c->use_q8) {
            g = dot_quant_row_q8(gv.type, grow, c->q8_normed, c->n_embd);
            u = dot_quant_row_q8(uv.type, urow, c->q8_normed, c->n_embd);
        } else {
            g = dot_quant_row(gv.type, grow, c->normed, c->n_embd);
            u = dot_quant_row(uv.type, urow, c->normed, c->n_embd);
        }
        c->ffn_all[idx] = silu_f32(g) * u;
    }
}

struct MoeDownCtx {
    const Qwen2LayerWeights* w = nullptr;
    const uint32_t* order = nullptr;
    uint32_t k_used = 0;
    uint32_t n_ff = 0;
    uint32_t n_embd = 0;
    const float* ffn_all = nullptr;         // [k_used * n_ff]
    const void* const* q8_ffn_ptrs = nullptr; // [k_used]
    bool use_q8 = false;
    float* exp_outs = nullptr;              // [k_used * n_embd]
};

void moe_down_worker(uint32_t begin, uint32_t end, void* vctx) noexcept {
    auto* c = static_cast<MoeDownCtx*>(vctx);
    const auto& dv = c->w->ffn_down_exps_view;
    for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t ei = idx / c->n_embd;
        const uint32_t r  = idx % c->n_embd;
        const uint32_t eid = c->order[ei];
        const uint8_t* drow = dv.sliceData(eid) + static_cast<size_t>(r) * dv.row_bytes;
        if (c->use_q8) {
            c->exp_outs[idx] = dot_quant_row_q8(dv.type, drow, c->q8_ffn_ptrs[ei], c->n_ff);
        } else {
            c->exp_outs[idx] = dot_quant_row(dv.type, drow,
                                             c->ffn_all + static_cast<size_t>(ei) * c->n_ff,
                                             c->n_ff);
        }
    }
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
    if (pos >= kv_cache_->maxSeqLen()) {
        last_error_ = "Position " + std::to_string(pos) +
                      " exceeds KV cache max_seq_len " + std::to_string(kv_cache_->maxSeqLen());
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
        const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
        exp_out_.resize(static_cast<size_t>(k_used) * n_embd);
        router_logits_.resize(hp.n_experts);
    }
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

    thread_local std::vector<float> tl_ffn_all;
    thread_local std::vector<BlockQ8_K> tl_q8k_in, tl_q8k_ffn;
    thread_local std::vector<BlockQ8_0> tl_q80_in, tl_q80_ffn;
    thread_local std::vector<const void*> tl_ffn_ptrs;
    thread_local std::vector<uint32_t> tl_order;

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

        matvec_auto(w.attn_q, w.attn_q_view, 0, normed_.data(), q_buf_.data(),
                    n_heads * head_dim, n_embd);
        matvec_auto(w.attn_k, w.attn_k_view, 0, normed_.data(), k_buf_.data(),
                    n_kv   * head_dim, n_embd);
        matvec_auto(w.attn_v, w.attn_v_view, 0, normed_.data(), v_buf_.data(),
                    n_kv   * head_dim, n_embd);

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

        rope_apply_ext(q_buf_.data(), n_heads, k_buf_.data(), n_kv,
                       head_dim, rope_dim, pos, rope_base, rope_scale, neox_rope);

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
                              hp.sliding_window)) {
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
            matvec(w.ffn_gate_inp.data(), normed_.data(), router_logits_.data(),
                   hp.n_experts, n_embd);
            softmax_inplace(router_logits_.data(), hp.n_experts);

            const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
            tl_order.resize(hp.n_experts);
            std::iota(tl_order.begin(), tl_order.end(), 0u);
            std::partial_sort(tl_order.begin(), tl_order.begin() + k_used, tl_order.end(),
                              [&](uint32_t a, uint32_t b) {
                                  if (router_logits_[a] != router_logits_[b]) {
                                      return router_logits_[a] > router_logits_[b];
                                  }
                                  return a < b;
                              });

            float w_sum = 0.0f;
            for (uint32_t i = 0; i < k_used; ++i) w_sum += router_logits_[tl_order[i]];
            const float norm_div = hp.norm_expert_weights
                                       ? std::max(w_sum, 6.103515625e-5f)
                                       : 1.0f;

            if (trace_layer) {
                debug_trace_->recordFloatStage("moe_router_probs", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".router_probs",
                                               {hp.n_experts}, router_logits_.data(), hp.n_experts, true);
                std::vector<float> top_w(k_used);
                for (uint32_t i = 0; i < k_used; ++i) {
                    top_w[i] = (router_logits_[tl_order[i]] / norm_div) * hp.expert_weights_scale;
                }
                debug_trace_->recordExpertSelection(static_cast<int32_t>(l), pos,
                                                    tl_order.data(), top_w.data(), k_used);
            }

            // Phase 39: 2-dispatch parallel MoE sharing 1 Q8 quantization of normed_.
            tl_ffn_all.resize(static_cast<size_t>(k_used) * n_ff);
            const auto gu_type = w.ffn_gate_exps_view.type;
            const bool gu_same = (gu_type == w.ffn_up_exps_view.type);
            const bool gu_use_q8k = quant_uses_q8_k_dot(gu_type);
            const bool gu_use_q8 = gu_same && quant_supports_q8_dot(gu_type) &&
                                   (gu_use_q8k ? ((n_embd % 256) == 0) : ((n_embd % 32) == 0));
            const void* q8_in_ptr = nullptr;
            if (gu_use_q8) {
                if (gu_use_q8k) {
                    tl_q8k_in.resize(n_embd / 256);
                    quantize_row_q8_K(normed_.data(), tl_q8k_in.data(), n_embd);
                    q8_in_ptr = tl_q8k_in.data();
                } else {
                    tl_q80_in.resize(n_embd / 32);
                    quantize_row_q8_0(normed_.data(), tl_q80_in.data(), n_embd);
                    q8_in_ptr = tl_q80_in.data();
                }
            }

            MoeGateUpCtx gctx;
            gctx.w = &w;
            gctx.order = tl_order.data();
            gctx.k_used = k_used;
            gctx.n_ff = n_ff;
            gctx.n_embd = n_embd;
            gctx.q8_normed = q8_in_ptr;
            gctx.use_q8 = (q8_in_ptr != nullptr);
            gctx.normed = normed_.data();
            gctx.ffn_all = tl_ffn_all.data();
            const uint32_t gu_total = k_used * n_ff;
            const uint32_t nt = std::max(1u, hydroxl_cpu_thread_count());
            hydroxl_parallel_for(gu_total, std::max(1u, gu_total / (nt * 4u)),
                                 moe_gate_up_worker, &gctx);

            const auto dn_type = w.ffn_down_exps_view.type;
            const bool dn_use_q8k = quant_uses_q8_k_dot(dn_type);
            const bool dn_use_q8 = quant_supports_q8_dot(dn_type) &&
                                   (dn_use_q8k ? ((n_ff % 256) == 0) : ((n_ff % 32) == 0));
            tl_ffn_ptrs.resize(k_used);
            if (dn_use_q8) {
                if (dn_use_q8k) {
                    const uint32_t nb = n_ff / 256;
                    tl_q8k_ffn.resize(static_cast<size_t>(k_used) * nb);
                    for (uint32_t i = 0; i < k_used; ++i) {
                        quantize_row_q8_K(tl_ffn_all.data() + static_cast<size_t>(i) * n_ff,
                                          tl_q8k_ffn.data() + static_cast<size_t>(i) * nb, n_ff);
                        tl_ffn_ptrs[i] = tl_q8k_ffn.data() + static_cast<size_t>(i) * nb;
                    }
                } else {
                    const uint32_t nb = n_ff / 32;
                    tl_q80_ffn.resize(static_cast<size_t>(k_used) * nb);
                    for (uint32_t i = 0; i < k_used; ++i) {
                        quantize_row_q8_0(tl_ffn_all.data() + static_cast<size_t>(i) * n_ff,
                                          tl_q80_ffn.data() + static_cast<size_t>(i) * nb, n_ff);
                        tl_ffn_ptrs[i] = tl_q80_ffn.data() + static_cast<size_t>(i) * nb;
                    }
                }
            }

            MoeDownCtx dctx;
            dctx.w = &w;
            dctx.order = tl_order.data();
            dctx.k_used = k_used;
            dctx.n_ff = n_ff;
            dctx.n_embd = n_embd;
            dctx.ffn_all = tl_ffn_all.data();
            dctx.q8_ffn_ptrs = tl_ffn_ptrs.data();
            dctx.use_q8 = dn_use_q8;
            dctx.exp_outs = exp_out_.data();
            const uint32_t dn_total = k_used * n_embd;
            hydroxl_parallel_for(dn_total, std::max(1u, dn_total / (nt * 4u)),
                                 moe_down_worker, &dctx);

            std::fill(ffn_out_.begin(), ffn_out_.end(), 0.0f);
            for (uint32_t i = 0; i < k_used; ++i) {
                const float ew = (router_logits_[tl_order[i]] / norm_div) * hp.expert_weights_scale;
                const float* eo = exp_out_.data() + static_cast<size_t>(i) * n_embd;
                for (uint32_t j = 0; j < n_embd; ++j) ffn_out_[j] += ew * eo[j];
            }
            if (trace_layer) {
                debug_trace_->recordFloatStage("moe_ffn_out", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".ffn_moe_out",
                                               {n_embd}, ffn_out_.data(), n_embd);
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
            if (trace_layer) {
                debug_trace_->recordFloatStage("dense_ffn_out", static_cast<int32_t>(l), pos,
                                               "blk." + std::to_string(l) + ".ffn_out",
                                               {n_embd}, ffn_out_.data(), n_embd);
            }
        }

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
                                       bool compute_logits) {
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

    const Qwen2HParams& hp = model_->hparams();
    const uint32_t n_embd     = hp.n_embd;
    const uint32_t n_heads    = hp.n_heads;
    const uint32_t n_kv       = hp.n_kv_heads;
    const uint32_t head_dim   = hp.n_head_dim;
    const uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    const uint32_t q_dim      = n_heads * head_dim;
    const uint32_t kv_dim     = n_kv * head_dim;
    const uint32_t n_ff       = hp.is_moe ? hp.n_ff_exp : hp.n_ff;
    const uint32_t vocab      = hp.vocab_size;
    const float    rope_base  = hp.rope_freq_base;
    const float    rope_scale = hp.rope_freq_scale;
    const bool     neox_rope  = (hp.rope_type == RoPEType::NEOX);
    const float    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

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
        const Qwen2LayerWeights& w = model_->layer(l);
        const bool trace_layer = trace_on && debug_trace_->shouldTraceLayer(l, hp.n_layers);

        for (uint32_t t = 0; t < count; ++t) {
            rms_norm(hidden_b.data() + static_cast<size_t>(t) * n_embd,
                     w.attn_norm.data(),
                     normed_b.data() + static_cast<size_t>(t) * n_embd,
                     n_embd, hp.rms_norm_eps);
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_norm", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".attn_norm",
                                           {n_embd}, normed_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
        }

        matmul_auto(w.attn_q, w.attn_q_view, 0, normed_b.data(), q_b.data(), count, q_dim, n_embd);
        matmul_auto(w.attn_k, w.attn_k_view, 0, normed_b.data(), k_b.data(), count, kv_dim, n_embd);
        matmul_auto(w.attn_v, w.attn_v_view, 0, normed_b.data(), v_b.data(), count, kv_dim, n_embd);

        for (uint32_t t = 0; t < count; ++t) {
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
            rope_apply_ext(qt, n_heads, kt, n_kv, head_dim, rope_dim,
                           pos_start + t, rope_base, rope_scale, neox_rope);
            if (trace_layer && t == last_t) {
                const std::string lp = "blk." + std::to_string(l) + ".";
                debug_trace_->recordFloatStage("q_normed_roped", static_cast<int32_t>(l), last_pos, lp + "Qcur",
                                               {n_heads, head_dim}, qt, q_dim);
                debug_trace_->recordFloatStage("k_normed_roped", static_cast<int32_t>(l), last_pos, lp + "Kcur",
                                               {n_kv, head_dim}, kt, kv_dim);
            }
            if (!kv_cache_->writeKV(l, pos_start + t, kt, vt)) {
                last_error_ = "KV cache write failed in forwardBatch";
                return false;
            }
        }

        if (!causal_attention_batch(q_b.data(),
                                    kv_cache_->kLayer(l), kv_cache_->vLayer(l),
                                    attn_b.data(), pos_start, count,
                                    n_heads, n_kv, head_dim,
                                    kv_cache_->maxSeqLen(), attn_scale,
                                    hp.attn_logit_softcap, hp.sliding_window)) {
            last_error_ = "causal_attention_batch failed";
            return false;
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("attn_out", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".attn_out",
                                           {n_heads, head_dim}, attn_b.data() + static_cast<size_t>(last_t) * q_dim, q_dim);
        }

        matmul_auto(w.attn_out, w.attn_out_view, 0, attn_b.data(), proj_b.data(), count, n_embd, q_dim);
        for (uint32_t t = 0; t < count; ++t) {
            float* pt = proj_b.data() + static_cast<size_t>(t) * n_embd;
            if (!w.post_attn_norm.empty()) {
                rms_norm(pt, w.post_attn_norm.data(), pt, n_embd, hp.rms_norm_eps);
            }
            float* ht = hidden_b.data() + static_cast<size_t>(t) * n_embd;
            residual_add(ht, pt, n_embd);
            rms_norm(ht, w.ffn_norm.data(), normed_b.data() + static_cast<size_t>(t) * n_embd,
                     n_embd, hp.rms_norm_eps);
        }
        if (trace_layer) {
            debug_trace_->recordFloatStage("ffn_inp", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".ffn_inp",
                                           {n_embd}, hidden_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
            debug_trace_->recordFloatStage("ffn_norm", static_cast<int32_t>(l), last_pos,
                                           "blk." + std::to_string(l) + ".ffn_norm",
                                           {n_embd}, normed_b.data() + static_cast<size_t>(last_t) * n_embd, n_embd);
        }

        if (hp.is_moe) {
            const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
            std::vector<float> router_b(static_cast<size_t>(count) * hp.n_experts);
            matmul(w.ffn_gate_inp.data(), normed_b.data(), router_b.data(), count, hp.n_experts, n_embd);

            // Group (token, weight) pairs by expert id so each active expert's weights
            // are streamed only once across all routed tokens in the batch.
            std::vector<std::vector<std::pair<uint32_t, float>>> exp_tokens(hp.n_experts);
            std::vector<uint32_t> order(hp.n_experts);
            for (uint32_t t = 0; t < count; ++t) {
                float* r = router_b.data() + static_cast<size_t>(t) * hp.n_experts;
                softmax_inplace(r, hp.n_experts);
                std::iota(order.begin(), order.end(), 0u);
                std::partial_sort(order.begin(), order.begin() + k_used, order.end(),
                                  [&](uint32_t a, uint32_t b) {
                                      return (r[a] != r[b]) ? (r[a] > r[b]) : (a < b);
                                  });
                float w_sum = 0.0f;
                for (uint32_t i = 0; i < k_used; ++i) w_sum += r[order[i]];
                const float norm_div = hp.norm_expert_weights
                                           ? std::max(w_sum, 6.103515625e-5f)
                                           : 1.0f;
                for (uint32_t i = 0; i < k_used; ++i) {
                    const uint32_t eid = order[i];
                    const float ew = (r[eid] / norm_div) * hp.expert_weights_scale;
                    exp_tokens[eid].push_back({t, ew});
                }
                if (trace_layer && t == last_t) {
                    debug_trace_->recordFloatStage("moe_router_probs", static_cast<int32_t>(l), last_pos,
                                                   "blk." + std::to_string(l) + ".router_probs",
                                                   {hp.n_experts}, r, hp.n_experts, true);
                    std::vector<float> top_w(k_used);
                    for (uint32_t i = 0; i < k_used; ++i) {
                        top_w[i] = (r[order[i]] / norm_div) * hp.expert_weights_scale;
                    }
                    debug_trace_->recordExpertSelection(static_cast<int32_t>(l), last_pos,
                                                        order.data(), top_w.data(), k_used);
                }
            }

            std::fill(ffn_out_b.begin(), ffn_out_b.end(), 0.0f);
            std::vector<float> x_grp, g_grp, u_grp, act_grp, y_grp;
            for (uint32_t eid = 0; eid < hp.n_experts; ++eid) {
                const auto& grp = exp_tokens[eid];
                if (grp.empty()) continue;
                const uint32_t gsz = static_cast<uint32_t>(grp.size());
                x_grp.resize(static_cast<size_t>(gsz) * n_embd);
                g_grp.resize(static_cast<size_t>(gsz) * n_ff);
                u_grp.resize(static_cast<size_t>(gsz) * n_ff);
                act_grp.resize(static_cast<size_t>(gsz) * n_ff);
                y_grp.resize(static_cast<size_t>(gsz) * n_embd);
                for (uint32_t i = 0; i < gsz; ++i) {
                    std::memcpy(x_grp.data() + static_cast<size_t>(i) * n_embd,
                                normed_b.data() + static_cast<size_t>(grp[i].first) * n_embd,
                                n_embd * sizeof(float));
                }
                matmul_auto({}, w.ffn_gate_exps_view, eid, x_grp.data(), g_grp.data(), gsz, n_ff, n_embd);
                matmul_auto({}, w.ffn_up_exps_view,   eid, x_grp.data(), u_grp.data(), gsz, n_ff, n_embd);
                swiglu(g_grp.data(), u_grp.data(), act_grp.data(), gsz * n_ff);
                matmul_auto({}, w.ffn_down_exps_view, eid, act_grp.data(), y_grp.data(), gsz, n_embd, n_ff);
                for (uint32_t i = 0; i < gsz; ++i) {
                    float* dst = ffn_out_b.data() + static_cast<size_t>(grp[i].first) * n_embd;
                    const float* src = y_grp.data() + static_cast<size_t>(i) * n_embd;
                    const float ew = grp[i].second;
                    for (uint32_t j = 0; j < n_embd; ++j) dst[j] += ew * src[j];
                }
            }
        } else {
            std::vector<float> g_b(static_cast<size_t>(count) * n_ff);
            std::vector<float> u_b(static_cast<size_t>(count) * n_ff);
            std::vector<float> a_b(static_cast<size_t>(count) * n_ff);
            matmul_auto(w.ffn_gate, w.ffn_gate_view, 0, normed_b.data(), g_b.data(), count, n_ff, n_embd);
            matmul_auto(w.ffn_up,   w.ffn_up_view,   0, normed_b.data(), u_b.data(), count, n_ff, n_embd);
            if (hp.ffn_activation == FFNActivation::GEGLU) {
                geglu(g_b.data(), u_b.data(), a_b.data(), count * n_ff);
            } else {
                swiglu(g_b.data(), u_b.data(), a_b.data(), count * n_ff);
            }
            matmul_auto(w.ffn_down, w.ffn_down_view, 0, a_b.data(), ffn_out_b.data(), count, n_embd, n_ff);
            if (!w.post_ffn_norm.empty()) {
                for (uint32_t t = 0; t < count; ++t) {
                    float* ft = ffn_out_b.data() + static_cast<size_t>(t) * n_embd;
                    rms_norm(ft, w.post_ffn_norm.data(), ft, n_embd, hp.rms_norm_eps);
                }
            }
        }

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
