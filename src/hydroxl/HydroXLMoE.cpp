// src/hydroxl/HydroXLMoE.cpp
#include "hydroxl/HydroXLMoE.h"

#include "hydroxl/ExpertCache.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/QuantTiles.h"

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
    std::vector<uint32_t> tokens, self, ids;
    std::vector<ExpertWeights> weights;
    std::vector<ExpertToken> pairs;
    std::vector<ExpertRun> runs;
    std::vector<uint32_t> first_pair;
    Activations in, mid;
    TileInputs tiles[2], mid_tiles;  ///< tiles[1] for super blocks
};

/// gate * up, activation and down of the experts runs[first, last) with the kernels for whole batches.
/// `x` holds the tokens; `hidden` and `y` have one row per (expert, token) pair.
void multiplyTiles(MoeScratch& s, const TransformerLayerWeights& w, const float* x, uint32_t first, uint32_t last,
                   uint32_t n_embd, uint32_t n_ff) {
    constexpr uint32_t kRows = 32;
    const QuantTensorView &gate = w.ffn_gate_exps_view, &up = w.ffn_up_exps_view, &down = w.ffn_down_exps_view;
    const auto& runs = s.runs;
    const uint32_t n_runs = last - first;
    auto& first_pair = s.first_pair;  // an expert with an odd number of tokens leaves half a pair empty
    first_pair.resize(n_runs + 1);
    first_pair[0] = 0;
    for (uint32_t i = 0; i < n_runs; ++i) first_pair[i + 1] = first_pair[i] + (runs[first + i].count + 1) / 2;
    const uint32_t n_pairs = first_pair[n_runs];

    const bool gate_super = quant_uses_q8_k_dot(gate.type), up_super = quant_uses_q8_k_dot(up.type);
    for (const bool super : {false, true}) {
        if (gate_super == super || up_super == super) s.tiles[super].reset(super, n_pairs, n_embd);
    }
    s.mid_tiles.reset(quant_uses_q8_k_dot(down.type), n_pairs, n_ff);

    /// write(pair, a, b) for every pair, where a and b count the (expert, token) pairs; b is ~0u for half a pair.
    const auto eachPair = [&](const auto& write) {
        hydroxl_parallel_rows(n_pairs, [&](uint32_t begin, uint32_t end) {
            uint32_t run = static_cast<uint32_t>(std::upper_bound(first_pair.begin(), first_pair.end(), begin) - first_pair.begin()) - 1;
            write(begin, end, [&](uint32_t pair) {
                while (pair >= first_pair[run + 1]) ++run;
                const uint32_t k = 2 * (pair - first_pair[run]);
                const ExpertRun& r = runs[first + run];
                return std::pair<uint32_t, uint32_t>{r.first + k, k + 1 < r.count ? r.first + k + 1 : ~0u};
            });
        });
    };
    const auto fill = [&](TileInputs& in, const auto& row) {
        eachPair([&](uint32_t begin, uint32_t end, const auto& at) {
            thread_local PairWriter writer;
            for (uint32_t pair = begin; pair < end; ++pair) {
                const auto [a, b] = at(pair);
                writer.write(in, pair, row(a), b == ~0u ? nullptr : row(b));
            }
        });
    };
    for (const bool super : {false, true}) {
        if (gate_super == super || up_super == super) {
            fill(s.tiles[super], [&](uint32_t p) { return x + static_cast<size_t>(s.tokens[p]) * n_embd; });
        }
    }
    const uint32_t ff_parts = (n_ff + kRows - 1) / kRows, embd_parts = (n_embd + kRows - 1) / kRows;
    hydroxl_parallel_rows(n_runs * ff_parts, [&](uint32_t begin, uint32_t end) {
        thread_local std::vector<float> g, u;
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t run = i / ff_parts, r = i % ff_parts * kRows, rows = std::min(kRows, n_ff - r);
            const ExpertRun& e = runs[first + run];
            g.resize(static_cast<size_t>(e.count) * kRows);
            u.resize(g.size());
            quant_tiles_multiply(gate.type, e.weights.gate + r * gate.row_bytes, gate.row_bytes, rows, s.tiles[gate_super],
                                 first_pair[run], e.count, g.data(), kRows);
            quant_tiles_multiply(up.type, e.weights.up + r * up.row_bytes, up.row_bytes, rows, s.tiles[up_super],
                                 first_pair[run], e.count, u.data(), kRows);
            for (uint32_t k = 0; k < e.count; ++k) {
                swiglu(g.data() + k * kRows, u.data() + k * kRows, s.hidden.data() + static_cast<size_t>(e.first + k) * n_ff + r, rows);
            }
        }
    });
    fill(s.mid_tiles, [&](uint32_t p) { return s.hidden.data() + static_cast<size_t>(p) * n_ff; });
    hydroxl_parallel_rows(n_runs * embd_parts, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t run = i / embd_parts, r = i % embd_parts * kRows;
            const ExpertRun& e = runs[first + run];
            quant_tiles_multiply(down.type, e.weights.down + r * down.row_bytes, down.row_bytes, std::min(kRows, n_embd - r), s.mid_tiles,
                                 first_pair[run], e.count, s.y.data() + static_cast<size_t>(e.first) * n_embd + r, n_embd);
        }
    });
}

} // namespace

void swiglu_batch(const float* gate, const float* up, float* out, uint32_t count, uint32_t n) {
    for_tokens(count, [&](uint32_t t) {
        const size_t at = static_cast<size_t>(t) * n;
        swiglu(gate + at, up + at, out + at, n);
    });
}

bool matvec_auto(const std::vector<float>& f32, const QuantTensorView& view, uint32_t slice,
                 const float* x, float* out, uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!f32.empty() && slice == 0) {
        return matvec(f32.data(), x, out, m_rows, k_cols);
    }
    const uint8_t* ptr = view.sliceData(slice);
    if (!ptr) return false;
    return matvec_quant(view.type, ptr, x, out, m_rows, k_cols, view.row_bytes);
}

void matmuls_auto(std::initializer_list<MatrixOut> matrices, const float* X, uint32_t batch, uint32_t k_cols) noexcept {
    SharedInputMatrix shared[4];
    uint32_t n = 0;
    for (const MatrixOut& m : matrices) {
        if (!m.f32.empty() || !m.view.sliceData(0) || n == 4) { n = 0; break; }
        shared[n++] = {m.view.type, m.view.sliceData(0), m.view.row_bytes, m.rows, m.out};
    }
    if (n > 0 && matmul_quant_shared(shared, n, X, batch, k_cols)) return;
    for (const MatrixOut& m : matrices) matmul_auto(m.f32, m.view, 0, X, m.out, batch, m.rows, k_cols);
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
    matmuls_auto({{w.shexp_gate, w.shexp_gate_view, F, g.data()}, {w.shexp_up, w.shexp_up_view, F, u.data()}}, x, count, E);
    swiglu_batch(g.data(), u.data(), a.data(), count, F);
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
    pair_list.resize(static_cast<size_t>(count) * k_used);
    if (last_routing) last_routing->weights.assign(k_used, 0.0f);
    for_tokens(count, [&](uint32_t t) {
        thread_local std::vector<uint32_t> order;
        order.resize(hp.n_experts);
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
        }
        for (uint32_t i = 0; i < k_used; ++i) {
            const uint32_t eid = order[i];
            const float ew = (r[eid] / norm_div) * hp.expert_weights_scale;
            pair_list[static_cast<size_t>(t) * k_used + i] = {eid, t, ew};
            if (record) last_routing->weights[i] = ew;
        }
    });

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
    const bool tiles = count >= kFastBatch && quant_tiles_supported(w.ffn_gate_exps_view.type, n_embd) &&
                       quant_tiles_supported(w.ffn_up_exps_view.type, n_embd) && quant_tiles_supported(w.ffn_down_exps_view.type, n_ff);
    if (!tiles) s.in.prepare(x, count, n_embd, {w.ffn_gate_exps_view.type, w.ffn_up_exps_view.type});
    auto& self = s.self;
    self.resize(pairs);
    std::iota(self.begin(), self.end(), 0u);

    // All rows of the experts runs[first, last) form one parallel loop. Synchronising per matrix
    // instead costs more than the multiplication itself for small experts.
    const auto multiply = [&](uint32_t first, uint32_t last) {
        if (tiles) return multiplyTiles(s, w, x, first, last, n_embd, n_ff);
        const uint32_t n_runs = last - first;
        const uint32_t pair0 = runs[first].first, n_pairs = runs[last - 1].first + runs[last - 1].count - pair0;
        hydroxl_parallel_rows(n_runs * n_ff, [&, first](uint32_t begin, uint32_t end) {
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
        }, 1, count == 1);
        s.mid.prepare(hidden.data() + static_cast<size_t>(pair0) * n_ff, n_pairs, n_ff, {w.ffn_down_exps_view.type});
        hydroxl_parallel_rows(n_runs * n_embd, [&, first, pair0](uint32_t begin, uint32_t end) {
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
        }, 1, count == 1);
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
    const auto addUp = [&](uint32_t begin, uint32_t end) {  // for the tokens [begin, end)
        std::fill(out + static_cast<size_t>(begin) * n_embd, out + static_cast<size_t>(end) * n_embd, 0.0f);
        for (uint32_t p = 0; p < pairs; ++p) {
            if (tokens[p] < begin || tokens[p] >= end) continue;
            float* dst = out + static_cast<size_t>(tokens[p]) * n_embd;
            const float* src = y.data() + static_cast<size_t>(p) * n_embd;
            for (uint32_t j = 0; j < n_embd; ++j) dst[j] += pair_list[p].weight * src[j];
        }
    };
    if (count >= kFastBatch) hydroxl_parallel_rows(count, addUp);
    else addUp(0, count);
    moe_add_shared_expert(hp, w, x, count, out);
    return true;
}

} // namespace hydroxl
} // namespace agr
