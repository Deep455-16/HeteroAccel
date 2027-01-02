// src/hydroxl/GatedDeltaGraph.cpp
#include "hydroxl/GatedDeltaGraph.h"

#include "hydroxl/HydroXLMoE.h"
#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace agr {
namespace hydroxl {

namespace {

inline float sigmoid(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) noexcept {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

void l2_normalize(float* x, uint32_t n, float eps) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0; i < n; ++i) s += x[i] * x[i];
    const float inv = 1.0f / std::max(std::sqrt(s), eps);
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

} // namespace

void gated_delta_step(float* S, const float* q, const float* k, const float* v,
                      float decay, float beta, uint32_t dim, float* out) noexcept {
    for (uint32_t r = 0; r < dim; ++r) {
        float* row = S + static_cast<size_t>(r) * dim;
        float pred = 0.0f;
        for (uint32_t c = 0; c < dim; ++c) {
            row[c] *= decay;
            pred += row[c] * k[c];
        }
        const float delta = beta * (v[r] - pred);
        float o = 0.0f;
        for (uint32_t c = 0; c < dim; ++c) {
            row[c] += delta * k[c];
            o += row[c] * q[c];
        }
        out[r] = o;
    }
}

void GatedDeltaGraph::attach(const HydroXLModel* model, HydroXLKVCache* kv) {
    model_ = model;
    kv_ = kv;
    const auto& hp = model->hparams();
    const size_t dim = hp.gdn_head_dim;
    const size_t channels = dim * (2 * hp.gdn_k_heads + hp.gdn_v_heads);
    conv_state_.assign(hp.n_layers, {});
    memory_.assign(hp.n_layers, {});
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (!hp.isRecurrentLayer(l)) continue;
        conv_state_[l].assign((hp.gdn_conv - 1) * channels, 0.0f);
        memory_[l].assign(hp.gdn_v_heads * dim * dim, 0.0f);
    }
    next_pos_ = 0;
}

void GatedDeltaGraph::reset() {
    for (auto& v : conv_state_) std::fill(v.begin(), v.end(), 0.0f);
    for (auto& v : memory_) std::fill(v.begin(), v.end(), 0.0f);
    next_pos_ = 0;
}

void GatedDeltaGraph::save() {
    saved_conv_ = conv_state_;
    saved_memory_ = memory_;
    saved_pos_ = next_pos_;
}

bool GatedDeltaGraph::restore() {
    if (saved_pos_ == UINT32_MAX) return false;
    conv_state_.swap(saved_conv_);
    memory_.swap(saved_memory_);
    next_pos_ = saved_pos_;
    saved_pos_ = UINT32_MAX;
    return true;
}

size_t GatedDeltaGraph::stateBytes() const {
    size_t n = 0;
    for (const auto& v : conv_state_) n += v.size() * sizeof(float);
    for (const auto& v : memory_) n += v.size() * sizeof(float);
    return n;
}

void GatedDeltaGraph::deltaLayer(uint32_t l, const float* x, uint32_t count, float* out) {
    const auto& hp = model_->hparams();
    const auto& w  = model_->layer(l);
    const uint32_t dim = hp.gdn_head_dim, hk = hp.gdn_k_heads, hv = hp.gdn_v_heads;
    const uint32_t kd = dim * hk, vd = dim * hv, channels = 2 * kd + vd;
    const uint32_t width = hp.gdn_conv, rep = hv / hk;

    std::vector<float> qkv(static_cast<size_t>(count) * channels);
    std::vector<float> gate(static_cast<size_t>(count) * vd);
    std::vector<float> ba(static_cast<size_t>(count) * 2 * hv);
    matmuls_auto({{w.gdn_qkv, w.gdn_qkv_view, channels, qkv.data()}, {w.gdn_gate, w.gdn_gate_view, vd, gate.data()},
                  {w.gdn_ba, w.gdn_ba_view, 2 * hv, ba.data()}}, x, count, hp.n_embd);

    // Depthwise causal convolution over [state | new tokens], then SiLU.
    std::vector<float>& st = conv_state_[l];
    const size_t hist = static_cast<size_t>(width - 1) * channels;
    std::vector<float> seq(hist + qkv.size());
    std::copy(st.begin(), st.end(), seq.begin());
    std::copy(qkv.begin(), qkv.end(), seq.begin() + static_cast<std::ptrdiff_t>(hist));
    const float* kernel = w.gdn_conv.data();  // [channels][width]
    for_tokens(count, [&](uint32_t t) {
        float* o = qkv.data() + static_cast<size_t>(t) * channels;
        for (uint32_t c = 0; c < channels; ++c) {
            float s = 0.0f;
            for (uint32_t j = 0; j < width; ++j) {
                s += seq[static_cast<size_t>(t + j) * channels + c] * kernel[static_cast<size_t>(c) * width + j];
            }
            o[c] = s * sigmoid(s);
        }
    });
    std::copy(seq.end() - static_cast<std::ptrdiff_t>(hist), seq.end(), st.begin());

    // Normalise keys/queries; the 1/sqrt(dim) attention scale lands on the query.
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for_tokens(count, [&](uint32_t t) {
        float* q = qkv.data() + static_cast<size_t>(t) * channels;
        float* k = q + kd;
        for (uint32_t h = 0; h < hk; ++h) {
            l2_normalize(q + static_cast<size_t>(h) * dim, dim, hp.rms_norm_eps);
            l2_normalize(k + static_cast<size_t>(h) * dim, dim, hp.rms_norm_eps);
        }
        for (uint32_t i = 0; i < kd; ++i) q[i] *= q_scale;
    });

    // Value heads are independent, so they are the unit of parallelism.
    std::vector<float> mixed(static_cast<size_t>(count) * vd);
    struct Ctx {
        const float *qkv, *ba, *gate, *a, *dt, *norm;
        float *S, *mixed;
        uint32_t dim, hk, kd, vd, channels, rep, count, hv;
        float eps;
    } ctx{qkv.data(), ba.data(), gate.data(), w.gdn_a.data(), w.gdn_dt.data(), w.gdn_norm.data(),
          memory_[l].data(), mixed.data(), dim, hk, kd, vd, channels, rep, count, hv, hp.rms_norm_eps};
    hydroxl_parallel_for(hv, 1, [](uint32_t begin, uint32_t end, void* p) {
        const Ctx& c = *static_cast<const Ctx*>(p);
        for (uint32_t h = begin; h < end; ++h) {
            const uint32_t kh = h / c.rep;
            float* S = c.S + static_cast<size_t>(h) * c.dim * c.dim;
            for (uint32_t t = 0; t < c.count; ++t) {
                const float* row = c.qkv + static_cast<size_t>(t) * c.channels;
                // ba is laid out per key head: [rep betas | rep alphas].
                const float* b = c.ba + static_cast<size_t>(t) * 2 * c.hv + static_cast<size_t>(kh) * 2 * c.rep;
                const float beta  = sigmoid(b[h % c.rep]);
                const float decay = std::exp(softplus(b[c.rep + h % c.rep] + c.dt[h]) * c.a[h]);
                float* o = c.mixed + static_cast<size_t>(t) * c.vd + static_cast<size_t>(h) * c.dim;
                gated_delta_step(S, row + static_cast<size_t>(kh) * c.dim,
                                 row + c.kd + static_cast<size_t>(kh) * c.dim,
                                 row + 2 * static_cast<size_t>(c.kd) + static_cast<size_t>(h) * c.dim,
                                 decay, beta, c.dim, o);
                rms_norm(o, c.norm, o, c.dim, c.eps);
                const float* z = c.gate + static_cast<size_t>(t) * c.vd + static_cast<size_t>(h) * c.dim;
                for (uint32_t i = 0; i < c.dim; ++i) o[i] *= z[i] * sigmoid(z[i]);
            }
        }
    }, &ctx);
    matmul_auto(w.gdn_out, w.gdn_out_view, 0, mixed.data(), out, count, hp.n_embd, vd);
}

bool GatedDeltaGraph::attentionLayer(uint32_t l, const float* x, uint32_t count, uint32_t pos_start,
                                     float* out, std::string& error) {
    const auto& hp = model_->hparams();
    const auto& w  = model_->layer(l);
    const uint32_t hd = hp.n_head_dim, nh = hp.n_heads, nkv = hp.n_kv_heads;
    const uint32_t qd = nh * hd, kvd = nkv * hd, slot = hp.kvSlot(l);

    // The query projection yields [query | gate] per head.
    std::vector<float> qg(static_cast<size_t>(count) * 2 * qd);
    std::vector<float> q(static_cast<size_t>(count) * qd), g(static_cast<size_t>(count) * qd);
    std::vector<float> k(static_cast<size_t>(count) * kvd), v(static_cast<size_t>(count) * kvd);
    matmuls_auto({{w.attn_q, w.attn_q_view, 2 * qd, qg.data()}, {w.attn_k, w.attn_k_view, kvd, k.data()},
                  {w.attn_v, w.attn_v_view, kvd, v.data()}}, x, count, hp.n_embd);
    for (size_t h = 0; h < static_cast<size_t>(count) * nh; ++h) {
        std::memcpy(q.data() + h * hd, qg.data() + 2 * h * hd, hd * sizeof(float));
        std::memcpy(g.data() + h * hd, qg.data() + (2 * h + 1) * hd, hd * sizeof(float));
    }
    for_tokens(count, [&](uint32_t t) {
        float* qt = q.data() + static_cast<size_t>(t) * qd;
        float* kt = k.data() + static_cast<size_t>(t) * kvd;
        per_head_rms_norm(qt, w.attn_q_norm.data(), nh, hd, hp.rms_norm_eps);
        per_head_rms_norm(kt, w.attn_k_norm.data(), nkv, hd, hp.rms_norm_eps);
        rope_apply_ext(qt, nh, kt, nkv, hd, hp.n_rope_dim, pos_start + t, hp.rope_freq_base,
                       hp.rope_freq_scale, hp.rope_type == RoPEType::NEOX);
    });
    for (uint32_t t = 0; t < count; ++t) {
        if (!kv_->writeKV(slot, pos_start + t, k.data() + static_cast<size_t>(t) * kvd, v.data() + static_cast<size_t>(t) * kvd)) {
            error = "KV cache write failed at layer " + std::to_string(l);
            return false;
        }
    }
    std::vector<float> a(static_cast<size_t>(count) * qd);
    if (!causal_attention_batch(q.data(), kv_->kLayer(slot), kv_->vLayer(slot), a.data(), pos_start, count,
                                nh, nkv, hd, kv_->maxSeqLen(), 1.0f / std::sqrt(static_cast<float>(hd)))) {
        error = "Attention failed at layer " + std::to_string(l);
        return false;
    }
    for_tokens(count, [&](uint32_t t) {
        for (size_t i = static_cast<size_t>(t) * qd; i < static_cast<size_t>(t + 1) * qd; ++i) a[i] *= sigmoid(g[i]);
    });
    matmul_auto(w.attn_out, w.attn_out_view, 0, a.data(), out, count, hp.n_embd, qd);
    return true;
}

bool GatedDeltaGraph::run(const uint32_t* tokens, uint32_t count, uint32_t pos_start,
                          std::vector<float>& logits, bool compute_logits, std::string& error, bool every,
                          const std::function<bool()>& stop) {
    const auto& hp = model_->hparams();
    if (pos_start == 0) reset();
    if (pos_start != next_pos_) {
        error = "Recurrent state is at position " + std::to_string(next_pos_) + " and cannot resume at " +
                std::to_string(pos_start);
        return false;
    }
    if (static_cast<uint64_t>(pos_start) + count > kv_->maxSeqLen()) {
        error = "Sequence exceeds KV cache max_seq_len " + std::to_string(kv_->maxSeqLen());
        return false;
    }
    const uint32_t E = hp.n_embd;
    std::vector<float> hidden(static_cast<size_t>(count) * E), normed(hidden.size()), out(hidden.size());
    for (uint32_t t = 0; t < count; ++t) {
        if (!model_->embedToken(tokens[t], hidden.data() + static_cast<size_t>(t) * E)) {
            error = "Invalid token_id=" + std::to_string(tokens[t]);
            return false;
        }
    }
    // A failure below leaves layers at different positions; only position 0 is valid then.
    next_pos_ = UINT32_MAX;
    auto normAll = [&](const std::vector<float>& weight) {
        for_tokens(count, [&](uint32_t t) {
            const size_t o = static_cast<size_t>(t) * E;
            rms_norm(hidden.data() + o, weight.data(), normed.data() + o, E, hp.rms_norm_eps);
        });
    };
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        if (stop && stop()) {
            error = "Stopped";
            return false;
        }
        const auto& w = model_->layer(l);
        normAll(w.attn_norm);
        if (hp.isRecurrentLayer(l)) {
            deltaLayer(l, normed.data(), count, out.data());
        } else if (!attentionLayer(l, normed.data(), count, pos_start, out.data(), error)) {
            return false;
        }
        residual_add(hidden.data(), out.data(), count * E);
        if (l + 1 < hp.n_layers) moe_prefetch(hp, model_->layer(l + 1), hidden.data(), count);
        normAll(w.ffn_norm);
        if (!moe_ffn_batch(hp, w, normed.data(), count, out.data(), error)) return false;
        residual_add(hidden.data(), out.data(), count * E);
    }
    next_pos_ = pos_start + count;
    if (!compute_logits) return true;

    const uint32_t rows = every ? count : 1;
    std::vector<float> last(static_cast<size_t>(rows) * E);
    for (uint32_t t = 0; t < rows; ++t) {
        rms_norm(hidden.data() + static_cast<size_t>(count - rows + t) * E, model_->outputNorm().data(),
                 last.data() + static_cast<size_t>(t) * E, E, hp.rms_norm_eps);
    }
    logits.resize(static_cast<size_t>(rows) * hp.vocab_size);
    if (!matmul_auto(model_->lmHead(), model_->lmHeadView(), 0, last.data(), logits.data(), rows, hp.vocab_size, E)) {
        error = "LM head projection failed";
        return false;
    }
    return true;
}

} // namespace hydroxl
} // namespace agr
