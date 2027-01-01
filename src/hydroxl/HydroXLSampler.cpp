// src/hydroxl/HydroXLSampler.cpp
// Phase 17: Logits sampler implementation.

#include "hydroxl/HydroXLSampler.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <vector>

namespace agr {
namespace hydroxl {

HydroXLSampler::HydroXLSampler(const SamplerParams& p)
    : params_(p), rng_state_(p.seed)
{}

void HydroXLSampler::reset(uint32_t seed) {
    rng_state_ = seed;
    params_.seed = seed;
}

// LCG random number generator (Knuth/MMIX constants)
float HydroXLSampler::nextRandom() {
    rng_state_ = rng_state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t bits = static_cast<uint32_t>(rng_state_ >> 33);
    return static_cast<float>(bits) / static_cast<float>(UINT32_MAX);
}

TokenID HydroXLSampler::sample(const float* logits, uint32_t vocab_size,
                                const std::vector<TokenID>& past_tokens) {
    if (!logits || vocab_size == 0) return TOKEN_INVALID;

    // ---- Make a mutable copy (reusing scratch buffer) & sanitize NaN ----
    scores_.resize(vocab_size);
    bool any_valid = false;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) {
            scores_[i] = -std::numeric_limits<float>::infinity();
        } else {
            scores_[i] = v;
            if (!std::isinf(v) || v > 0.0f) any_valid = true;
        }
    }
    if (!any_valid) {
        return TOKEN_INVALID;  // a failed forward pass, not a choice of token 0
    }
    std::vector<float>& scores = scores_;

    // ---- Repetition penalty (zero-alloc deduplicated via sorted scratch vector) ----
    if (params_.repeat_penalty != 1.0f && !past_tokens.empty()) {
        seen_tokens_.clear();
        seen_tokens_.reserve(past_tokens.size());
        for (TokenID t : past_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < vocab_size) {
                seen_tokens_.push_back(t);
            }
        }
        std::sort(seen_tokens_.begin(), seen_tokens_.end());
        auto last = std::unique(seen_tokens_.begin(), seen_tokens_.end());
        for (auto it = seen_tokens_.begin(); it != last; ++it) {
            float& s = scores[static_cast<uint32_t>(*it)];
            if (std::isfinite(s)) {
                if (s > 0.0f) s /= params_.repeat_penalty;
                else          s *= params_.repeat_penalty;
            }
        }
    }

    // ---- Greedy (temperature == 0) ----
    if (params_.temperature <= 0.0f) {
        return static_cast<TokenID>(
            std::distance(scores.begin(),
                          std::max_element(scores.begin(), scores.end())));
    }

    // ---- Fast path: temperature > 0 with top_k < vocab_size ----
    // Select top-k raw logits in a single linear pass BEFORE expf/softmax.
    // Mathematically identical to full-vocab softmax followed by top-k filtering
    // because the softmax partition function cancels on renormalization.
    const float inv_temp = 1.0f / params_.temperature;
    if (params_.top_k > 0 && params_.top_k < static_cast<int>(vocab_size)) {
        const size_t k = static_cast<size_t>(params_.top_k);
        indices_.resize(k);

        // Maintain a min-heap of the top-k candidates (worst of top-k at index 0).
        // Tie-break deterministically by lower token ID.
        auto better = [&](uint32_t a, uint32_t b) {
            const float sa = scores[a], sb = scores[b];
            return (sa > sb) || (sa == sb && a < b);
        };

        for (size_t i = 0; i < k; ++i) {
            indices_[i] = static_cast<uint32_t>(i);
        }
        std::make_heap(indices_.begin(), indices_.end(), better); // top = worst (smallest score)

        uint32_t min_idx = indices_[0];
        float min_val = scores[min_idx];
        for (uint32_t i = static_cast<uint32_t>(k); i < vocab_size; ++i) {
            const float v = scores[i];
            if (v > min_val || (v == min_val && i < min_idx)) {
                std::pop_heap(indices_.begin(), indices_.end(), better);
                indices_.back() = i;
                std::push_heap(indices_.begin(), indices_.end(), better);
                min_idx = indices_[0];
                min_val = scores[min_idx];
            }
        }
        // Sort the k candidates descending by score (then ascending token ID).
        std::sort(indices_.begin(), indices_.end(), better);

        // Compute temperature-scaled softmax only over the k surviving candidates.
        float max_s = -std::numeric_limits<float>::infinity();
        for (uint32_t idx : indices_) {
            const float scaled = scores[idx] * inv_temp;
            if (scaled > max_s) max_s = scaled;
        }
        if (!std::isfinite(max_s)) {
            return static_cast<TokenID>(indices_[0]);
        }

        double sum = 0.0;
        std::vector<float> probs(k, 0.0f);
        for (size_t i = 0; i < k; ++i) {
            const float scaled = scores[indices_[i]] * inv_temp;
            const float p = std::isfinite(scaled) ? std::exp(scaled - max_s) : 0.0f;
            probs[i] = p;
            sum += static_cast<double>(p);
        }
        if (sum <= 0.0 || !std::isfinite(sum)) {
            return static_cast<TokenID>(indices_[0]);
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (float& p : probs) p *= inv_sum;

        // Top-P (nucleus) filtering within top-k
        size_t keep = k;
        if (params_.top_p < 1.0f) {
            float cumsum = 0.0f;
            keep = 0;
            for (size_t i = 0; i < k; ++i) {
                cumsum += probs[i];
                ++keep;
                if (cumsum >= params_.top_p) break;
            }
        }

        float sub_sum = 0.0f;
        for (size_t i = 0; i < keep; ++i) sub_sum += probs[i];
        const float r = nextRandom() * sub_sum;
        float running = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            running += probs[i];
            if (running >= r) return static_cast<TokenID>(indices_[i]);
        }
        return static_cast<TokenID>(indices_[0]);
    }

    // ---- Full-vocab path (top_k == 0 or top_k >= vocab_size) ----
    for (auto& s : scores) s *= inv_temp;

    // ---- Softmax ----
    float max_s = *std::max_element(scores.begin(), scores.end());
    float sum = 0.0f;
    for (auto& s : scores) {
        s = std::isfinite(s) ? std::exp(s - max_s) : 0.0f;
        sum += s;
    }
    if (sum <= 0.0f || !std::isfinite(sum)) {
        return static_cast<TokenID>(
            std::distance(scores.begin(),
                          std::max_element(scores.begin(), scores.end())));
    }
    for (auto& s : scores) s /= sum;

    if (indices_.size() != vocab_size) {
        indices_.resize(vocab_size);
    }
    std::iota(indices_.begin(), indices_.end(), 0u);
    std::vector<uint32_t>& indices = indices_;

    std::sort(indices.begin(), indices.end(),
              [&](uint32_t a, uint32_t b){ return scores[a] > scores[b]; });

    // ---- Top-P (nucleus) filtering ----
    if (params_.top_p < 1.0f) {
        float cumsum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < indices.size(); ++i) {
            cumsum += scores[indices[i]];
            ++keep;
            if (cumsum >= params_.top_p) break;
        }
        indices.resize(keep);
    }

    // ---- Sample from the remaining candidates ----
    float sub_sum = 0.0f;
    for (uint32_t idx : indices) sub_sum += scores[idx];

    float r = nextRandom() * sub_sum;
    float running = 0.0f;
    for (uint32_t idx : indices) {
        running += scores[idx];
        if (running >= r) return static_cast<TokenID>(idx);
    }

    return static_cast<TokenID>(indices[0]);
}

TokenID HydroXLSampler::sampleCandidates(const float* cand_vals,
                                         const uint32_t* cand_idxs,
                                         uint32_t count) {
    if (!cand_vals || !cand_idxs || count == 0) return TOKEN_INVALID;

    indices_.resize(count);
    std::iota(indices_.begin(), indices_.end(), 0u);
    auto better = [&](uint32_t a, uint32_t b) {
        const float sa = cand_vals[a], sb = cand_vals[b];
        const bool fa = !std::isnan(sa), fb = !std::isnan(sb);
        if (fa != fb) return fa;
        if (!fa && !fb) return cand_idxs[a] < cand_idxs[b];
        return (sa > sb) || (sa == sb && cand_idxs[a] < cand_idxs[b]);
    };
    std::sort(indices_.begin(), indices_.end(), better);

    if (std::isnan(cand_vals[indices_[0]])) return TOKEN_INVALID;
    if (params_.temperature <= 0.0f) {
        return static_cast<TokenID>(cand_idxs[indices_[0]]);
    }

    size_t k = count;
    if (params_.top_k > 0 && static_cast<size_t>(params_.top_k) < k) {
        k = static_cast<size_t>(params_.top_k);
    }

    const float inv_temp = 1.0f / params_.temperature;
    float max_s = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < k; ++i) {
        const float v = cand_vals[indices_[i]];
        if (!std::isnan(v)) {
            const float sc = v * inv_temp;
            if (sc > max_s) max_s = sc;
        }
    }
    if (!std::isfinite(max_s)) {
        return max_s > 0.0f ? static_cast<TokenID>(cand_idxs[indices_[0]]) : TOKEN_INVALID;
    }

    scores_.resize(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const float v = cand_vals[indices_[i]];
        const float sc = std::isnan(v) ? -std::numeric_limits<float>::infinity() : (v * inv_temp);
        const float p = std::isfinite(sc) ? std::exp(sc - max_s) : 0.0f;
        scores_[i] = p;
        sum += static_cast<double>(p);
    }
    if (sum <= 0.0 || !std::isfinite(sum)) {
        return static_cast<TokenID>(cand_idxs[indices_[0]]);
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < k; ++i) scores_[i] *= inv_sum;

    size_t keep = k;
    if (params_.top_p < 1.0f) {
        float cumsum = 0.0f;
        keep = 0;
        for (size_t i = 0; i < k; ++i) {
            cumsum += scores_[i];
            ++keep;
            if (cumsum >= params_.top_p) break;
        }
    }

    float sub_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) sub_sum += scores_[i];
    const float r = nextRandom() * sub_sum;
    float running = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        running += scores_[i];
        if (running >= r) return static_cast<TokenID>(cand_idxs[indices_[i]]);
    }
    return static_cast<TokenID>(cand_idxs[indices_[0]]);
}

} // namespace hydroxl
} // namespace agr
