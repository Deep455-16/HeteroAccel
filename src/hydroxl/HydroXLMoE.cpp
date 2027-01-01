// src/hydroxl/HydroXLMoE.cpp
#include "hydroxl/HydroXLMoE.h"

#include "hydroxl/ExpertCache.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <type_traits>
#include <utility>

namespace agr {
namespace hydroxl {

namespace {

struct ExpertRun {
    uint32_t expert, first, count;  ///< `count` consecutive (expert, token) pairs starting at `first`
    ExpertWeights weights;
};

/// Input vectors prepared once in the integer format their weight type multiplies with.
class Activations {
public:
    void prepare(const float* x, uint32_t rows, uint32_t cols, std::initializer_list<GGMLType> weights) {
        x_ = x;
        cols_ = cols;
        k_.clear();
        b_.clear();
        for (GGMLType t : weights) {
            if (!quant_supports_q8_dot(t)) continue;
            if (quant_uses_q8_k_dot(t)) {
                if (cols % 256 != 0 || !k_.empty()) continue;
                k_.resize(static_cast<size_t>(rows) * (cols / 256));
                for (uint32_t r = 0; r < rows; ++r) quantize_row_q8_K(x + static_cast<size_t>(r) * cols, k_.data() + static_cast<size_t>(r) * (cols / 256), cols);
            } else {
                if (cols % 32 != 0 || !b_.empty()) continue;
                b_.resize(static_cast<size_t>(rows) * (cols / 32));
                for (uint32_t r = 0; r < rows; ++r) quantize_row_q8_0(x + static_cast<size_t>(r) * cols, b_.data() + static_cast<size_t>(r) * (cols / 32), cols);
            }
        }
    }

    /// out[j] = row `row` of the matrix at `matrix`, in the format of `w`, times input vector ids[j], for n <= 4 vectors.
    void dot(const QuantTensorView& w, const uint8_t* matrix, uint32_t row, const uint32_t* ids, uint32_t n, float* out) const noexcept {
        const uint8_t* data = matrix + static_cast<size_t>(row) * w.row_bytes;
        const bool q8 = quant_supports_q8_dot(w.type), super = quant_uses_q8_k_dot(w.type);
        if (q8 && !(super ? k_.empty() : b_.empty())) {
            const void* acts[4];
            for (uint32_t j = 0; j < n; ++j) {
                acts[j] = super ? static_cast<const void*>(k_.data() + static_cast<size_t>(ids[j]) * (cols_ / 256))
                                : static_cast<const void*>(b_.data() + static_cast<size_t>(ids[j]) * (cols_ / 32));
            }
            if (n == 1) out[0] = dot_quant_row_q8(w.type, data, acts[0], cols_);
            else dot_quant_row_q8_batch4(w.type, data, acts, n, cols_, out);
            return;
        }
        for (uint32_t j = 0; j < n; ++j) out[j] = dot_quant_row(w.type, data, x_ + static_cast<size_t>(ids[j]) * cols_, cols_);
    }

private:
    const float* x_ = nullptr;
    uint32_t cols_ = 0;
    std::vector<BlockQ8_K> k_;
    std::vector<BlockQ8_0> b_;
};

struct ExpertToken {
    uint32_t expert, token;
    float weight;
};

/// Buffers of moe_ffn_batch, kept between calls: it runs once per layer per token, where
/// allocating them anew costs several percent of the decode time.
struct MoeScratch {
    std::vector<float> router, hidden, y;
    std::vector<uint32_t> order, tokens, self, ids;
    std::vector<ExpertWeights> weights;
    std::vector<ExpertToken> pairs;
    std::vector<ExpertRun> runs;
    Activations in, mid;
};

template <typename Fn>
void parallelRows(uint32_t total, Fn&& fn) {
    hydroxl_parallel_for(total, std::max(1u, total / (std::max(1u, hydroxl_cpu_thread_count()) * 4u)),
                         [](uint32_t b, uint32_t e, void* p) { (*static_cast<std::remove_reference_t<Fn>*>(p))(b, e); }, &fn);
}

} // namespace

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

void moe_prefetch(const ModelHParams& hp, const TransformerLayerWeights& next, const float* hidden, uint32_t count) {
    if (!next.expert_cache || next.router_q8.empty() || !next.expert_cache->prefetchWorthwhile()) return;
    ExpertCache& cache = *next.expert_cache;
    const uint32_t n_embd = hp.n_embd, n_exp = hp.n_experts;
    // A few more than will be used: on Qwen3-Coder-Next this finds 90% of them instead of 84%.
    const uint32_t width = std::min(n_exp, hp.n_experts_used + std::max(1u, hp.n_experts_used / 5));
    thread_local std::vector<float> normed, score;
    thread_local std::vector<BlockQ8_0> act;
    thread_local std::vector<uint32_t> order, votes;
    normed.resize(n_embd);
    score.resize(n_exp);
    act.resize(n_embd / 32);
    order.resize(n_exp);
    votes.assign(n_exp, 0);
    const size_t row_bytes = static_cast<size_t>(n_embd) / 32 * 34;
    for (uint32_t t = 0; t < count; ++t) {
        rms_norm(hidden + static_cast<size_t>(t) * n_embd, next.ffn_norm.data(), normed.data(), n_embd, hp.rms_norm_eps);
        quantize_row_q8_0(normed.data(), act.data(), n_embd);
        for (uint32_t e = 0; e < n_exp; ++e) {
            score[e] = dot_quant_row_q8(GGMLType::Q8_0, next.router_q8.data() + e * row_bytes, act.data(), n_embd);
        }
        std::iota(order.begin(), order.end(), 0u);
        std::nth_element(order.begin(), order.begin() + width - 1, order.end(), [&](uint32_t a, uint32_t b) { return score[a] > score[b]; });
        for (uint32_t i = 0; i < width; ++i) ++votes[order[i]];
    }
    // For a batch, the experts most tokens agree on. The rest of the cache stays as it is.
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return votes[a] != votes[b] ? votes[a] > votes[b] : a < b; });
    uint32_t n = 0;
    while (n < n_exp && n < cache.capacity() / 4 && votes[order[n]] > 0) ++n;
    cache.prefetch(next.index, order.data(), n);
}

bool moe_ffn_batch(const ModelHParams& hp, const TransformerLayerWeights& w, const float* x,
                   uint32_t count, float* out, std::string& error, MoeRouting* last_routing) {
    const uint32_t n_embd = hp.n_embd;
    const uint32_t n_ff   = hp.n_ff_exp;
    const uint32_t k_used = std::min(hp.n_experts_used, hp.n_experts);
    thread_local MoeScratch scratch;
    MoeScratch& s = scratch;  // the lambdas below must use the caller's instance, not a worker's
    auto& router = s.router;
    router.resize(static_cast<size_t>(count) * hp.n_experts);
    matmul(w.ffn_gate_inp.data(), x, router.data(), count, hp.n_experts, n_embd);

    auto& pair_list = s.pairs;
    pair_list.clear();
    auto& order = s.order;
    order.resize(hp.n_experts);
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
            pair_list.push_back({eid, t, ew});
            if (record) last_routing->weights.push_back(ew);
        }
    }

    // Group by expert, so that each active expert's weights are read once.
    std::sort(pair_list.begin(), pair_list.end(), [](const ExpertToken& a, const ExpertToken& b) {
        return a.expert != b.expert ? a.expert < b.expert : a.token < b.token;
    });
    const uint32_t pairs = static_cast<uint32_t>(pair_list.size());
    auto& runs = s.runs;
    auto& tokens = s.tokens;
    runs.clear();
    tokens.resize(pairs);
    for (uint32_t p = 0; p < pairs; ++p) {
        if (p == 0 || pair_list[p].expert != pair_list[p - 1].expert) runs.push_back({pair_list[p].expert, p, 0, {}});
        ++runs.back().count;
        tokens[p] = pair_list[p].token;
    }
    auto& hidden = s.hidden;
    auto& y = s.y;
    hidden.resize(static_cast<size_t>(pairs) * n_ff);
    y.resize(static_cast<size_t>(pairs) * n_embd);

    const Activations& in = s.in;
    const Activations& mid = s.mid;
    s.in.prepare(x, count, n_embd, {w.ffn_gate_exps_view.type, w.ffn_up_exps_view.type});
    auto& self = s.self;
    self.resize(pairs);
    std::iota(self.begin(), self.end(), 0u);

    // All rows of the experts runs[first, last) form one parallel loop. Synchronising per matrix
    // instead costs more than the multiplication itself for small experts.
    const auto multiply = [&](uint32_t first, uint32_t last) {
        const uint32_t n_runs = last - first;
        const uint32_t pair0 = runs[first].first, n_pairs = runs[last - 1].first + runs[last - 1].count - pair0;
        parallelRows(n_runs * n_ff, [&, first](uint32_t begin, uint32_t end) {
            float g[4], u[4];
            for (uint32_t i = begin; i < end; ++i) {
                const ExpertRun& run = runs[first + i / n_ff];
                const uint32_t r = i % n_ff;
                for (uint32_t k = 0; k < run.count; k += 4) {
                    const uint32_t n = std::min(4u, run.count - k);
                    in.dot(w.ffn_gate_exps_view, run.weights.gate, r, tokens.data() + run.first + k, n, g);
                    in.dot(w.ffn_up_exps_view, run.weights.up, r, tokens.data() + run.first + k, n, u);
                    for (uint32_t j = 0; j < n; ++j) {
                        hidden[static_cast<size_t>(run.first + k + j) * n_ff + r] = g[j] / (1.0f + std::exp(-g[j])) * u[j];
                    }
                }
            }
        });
        s.mid.prepare(hidden.data() + static_cast<size_t>(pair0) * n_ff, n_pairs, n_ff, {w.ffn_down_exps_view.type});
        parallelRows(n_runs * n_embd, [&, first, pair0](uint32_t begin, uint32_t end) {
            float d[4];
            for (uint32_t i = begin; i < end; ++i) {
                const ExpertRun& run = runs[first + i / n_embd];
                const uint32_t r = i % n_embd;
                for (uint32_t k = 0; k < run.count; k += 4) {
                    const uint32_t n = std::min(4u, run.count - k);
                    mid.dot(w.ffn_down_exps_view, run.weights.down, r, self.data() + run.first - pair0 + k, n, d);
                    for (uint32_t j = 0; j < n; ++j) y[static_cast<size_t>(run.first + k + j) * n_embd + r] = d[j];
                }
            }
        });
    };
    const uint32_t n_runs = static_cast<uint32_t>(runs.size());
    if (w.expert_cache) {
        // A small cache may not hold every expert of a batch at once: work in groups that fit.
        ExpertCache& cache = *w.expert_cache;
        const uint32_t group = std::max(1u, cache.capacity() / 2);
        s.ids.resize(n_runs);
        s.weights.resize(n_runs);
        for (uint32_t i = 0; i < n_runs; ++i) s.ids[i] = runs[i].expert;
        for (uint32_t first = 0; first < n_runs; first += group) {
            const uint32_t n = std::min(group, n_runs - first);
            if (!cache.acquire(w.index, s.ids.data() + first, n, s.weights.data() + first, error)) return false;
            for (uint32_t i = first; i < first + n; ++i) runs[i].weights = s.weights[i];
            const auto t0 = std::chrono::steady_clock::now();
            multiply(first, first + n);
            cache.addExecutionTime(static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
            cache.release(w.index, s.ids.data() + first, n);
        }
    } else {
        for (auto& run : runs) {
            run.weights = {w.ffn_gate_exps_view.sliceData(run.expert), w.ffn_up_exps_view.sliceData(run.expert),
                           w.ffn_down_exps_view.sliceData(run.expert)};
        }
        multiply(0, n_runs);
    }
    std::fill(out, out + static_cast<size_t>(count) * n_embd, 0.0f);
    for (uint32_t p = 0; p < pairs; ++p) {
        float* dst = out + static_cast<size_t>(tokens[p]) * n_embd;
        const float* src = y.data() + static_cast<size_t>(p) * n_embd;
        for (uint32_t j = 0; j < n_embd; ++j) dst[j] += pair_list[p].weight * src[j];
    }
    moe_add_shared_expert(hp, w, x, count, out);
    return true;
}

} // namespace hydroxl
} // namespace agr
