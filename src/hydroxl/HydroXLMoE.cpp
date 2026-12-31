// src/hydroxl/HydroXLMoE.cpp
#include "hydroxl/HydroXLMoE.h"

#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <utility>

namespace agr {
namespace hydroxl {

bool matvec_auto(const std::vector<float>& f32, const QuantTensorView& view, uint32_t slice,
                 const float* x, float* out, uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!f32.empty() && slice == 0) {
        return matvec(f32.data(), x, out, m_rows, k_cols);
    }
    const uint8_t* ptr = view.sliceData(slice);
    if (!ptr) return false;
    return matvec_quant(view.type, ptr, x, out, m_rows, k_cols, view.row_bytes);
}

bool matmul_auto(const std::vector<float>& f32, const QuantTensorView& view, uint32_t slice,
                 const float* X, float* out, uint32_t batch, uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!f32.empty() && slice == 0) {
        return matmul(f32.data(), X, out, batch, m_rows, k_cols);
    }
    const uint8_t* ptr = view.sliceData(slice);
    if (!ptr) return false;
    return matmul_quant(view.type, ptr, X, out, batch, m_rows, k_cols, view.row_bytes);
}

void moe_add_shared_expert(const ModelHParams& hp, const TransformerLayerWeights& w, const float* x,
                           uint32_t count, float* out) {
    if (hp.n_ff_shexp == 0) return;
    const uint32_t E = hp.n_embd, F = hp.n_ff_shexp;
    std::vector<float> g(static_cast<size_t>(count) * F), u(g.size()), a(g.size());
    std::vector<float> y(static_cast<size_t>(count) * E);
    matmul_auto(w.shexp_gate, w.shexp_gate_view, 0, x, g.data(), count, F, E);
    matmul_auto(w.shexp_up, w.shexp_up_view, 0, x, u.data(), count, F, E);
    swiglu(g.data(), u.data(), a.data(), count * F);
    matmul_auto(w.shexp_down, w.shexp_down_view, 0, a.data(), y.data(), count, E, F);
    for (uint32_t t = 0; t < count; ++t) {
        const float* xt = x + static_cast<size_t>(t) * E;
        float scale = 1.0f;
        if (hp.shexp_gated) {
            float s = 0.0f;
            for (uint32_t i = 0; i < E; ++i) s += w.shexp_gate_inp[i] * xt[i];
            scale = 1.0f / (1.0f + std::exp(-s));
        }
        float* o = out + static_cast<size_t>(t) * E;
        const float* yt = y.data() + static_cast<size_t>(t) * E;
        for (uint32_t i = 0; i < E; ++i) o[i] += scale * yt[i];
    }
}

void moe_ffn_batch(const ModelHParams& hp, const TransformerLayerWeights& w, const float* x,
                   uint32_t count, float* out, MoeRouting* last_routing) {
    const uint32_t n_embd = hp.n_embd;
    const uint32_t n_ff   = hp.n_ff_exp;
    const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
    std::vector<float> router(static_cast<size_t>(count) * hp.n_experts);
    matmul(w.ffn_gate_inp.data(), x, router.data(), count, hp.n_experts, n_embd);

    std::vector<std::vector<std::pair<uint32_t, float>>> exp_tokens(hp.n_experts);
    std::vector<uint32_t> order(hp.n_experts);
    for (uint32_t t = 0; t < count; ++t) {
        float* r = router.data() + static_cast<size_t>(t) * hp.n_experts;
        softmax_inplace(r, hp.n_experts);
        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + k_used, order.end(),
                          [&](uint32_t a, uint32_t b) {
                              return (r[a] != r[b]) ? (r[a] > r[b]) : (a < b);
                          });
        float w_sum = 0.0f;
        for (uint32_t i = 0; i < k_used; ++i) w_sum += r[order[i]];
        const float norm_div = hp.norm_expert_weights ? std::max(w_sum, 6.103515625e-5f) : 1.0f;
        const bool record = last_routing && t == count - 1u;
        if (record) {
            last_routing->probs.assign(r, r + hp.n_experts);
            last_routing->experts.assign(order.begin(), order.begin() + k_used);
            last_routing->weights.clear();
        }
        for (uint32_t i = 0; i < k_used; ++i) {
            const uint32_t eid = order[i];
            const float ew = (r[eid] / norm_div) * hp.expert_weights_scale;
            exp_tokens[eid].push_back({t, ew});
            if (record) last_routing->weights.push_back(ew);
        }
    }

    std::fill(out, out + static_cast<size_t>(count) * n_embd, 0.0f);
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
                        x + static_cast<size_t>(grp[i].first) * n_embd, n_embd * sizeof(float));
        }
        matmul_auto({}, w.ffn_gate_exps_view, eid, x_grp.data(), g_grp.data(), gsz, n_ff, n_embd);
        matmul_auto({}, w.ffn_up_exps_view,   eid, x_grp.data(), u_grp.data(), gsz, n_ff, n_embd);
        swiglu(g_grp.data(), u_grp.data(), act_grp.data(), gsz * n_ff);
        matmul_auto({}, w.ffn_down_exps_view, eid, act_grp.data(), y_grp.data(), gsz, n_embd, n_ff);
        for (uint32_t i = 0; i < gsz; ++i) {
            float* dst = out + static_cast<size_t>(grp[i].first) * n_embd;
            const float* src = y_grp.data() + static_cast<size_t>(i) * n_embd;
            const float ew = grp[i].second;
            for (uint32_t j = 0; j < n_embd; ++j) dst[j] += ew * src[j];
        }
    }
    moe_add_shared_expert(hp, w, x, count, out);
}

} // namespace hydroxl
} // namespace agr
