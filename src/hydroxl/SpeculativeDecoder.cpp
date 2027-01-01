// src/hydroxl/SpeculativeDecoder.cpp
#include "hydroxl/SpeculativeDecoder.h"

#include <algorithm>
#include <chrono>

namespace agr {
namespace hydroxl {

namespace {
constexpr double kForget = 0.93;  ///< Weight left to earlier guesses after each new one
} // namespace

uint32_t PromptLookup::find(const std::vector<uint32_t>& text, uint32_t* out, uint32_t max, uint32_t& match) {
    match = 0;
    const size_t n = text.size();
    size_t best = 0;
    for (size_t end = n > 0 ? n - 1 : 0; end >= kMinMatch; --end) {  // text[end] follows the candidate; latest first
        uint32_t m = 0;
        while (m < kMaxMatch && m < end && text[end - 1 - m] == text[n - 1 - m]) ++m;
        if (m > match) {
            match = m;
            best = end;
            if (m == kMaxMatch) break;
        }
    }
    if (match < kMinMatch) {
        match = 0;
        return 0;
    }
    const uint32_t k = static_cast<uint32_t>(std::min<size_t>(max, n - best));
    std::copy_n(text.begin() + static_cast<std::ptrdiff_t>(best), k, out);
    return k;
}

SpeculativeDecoder::SpeculativeDecoder(Model model, std::vector<uint32_t> text)
    : model_(std::move(model)), text_(std::move(text)), pass_ms_(model_.max_pass + 2, 0.0) {}

void SpeculativeDecoder::learn(uint32_t b, bool right) {
    right_[b] = right_[b] * kForget + (right ? 1.0 : 0.0);
    seen_[b] = seen_[b] * kForget + 1.0;
}

double SpeculativeDecoder::passMs(uint32_t n) const {
    const double one = pass_ms_[1];
    if (n < pass_ms_.size() && pass_ms_[n] > 0.0) return pass_ms_[n];
    return one * (1.0 + 0.4 * (n - 1));  // until measured
}

uint32_t SpeculativeDecoder::depthFor(uint32_t match, uint32_t available) const {
    if (match < PromptLookup::kMinMatch || pass_ms_[1] <= 0.0) return 0;
    const uint32_t b = bucket(match);
    const double p = right_[b] / seen_[b];
    const bool recurrent = static_cast<bool>(model_.restore);
    uint32_t best = 0;
    double best_rate = model_.min_gain / pass_ms_[1];
    for (uint32_t k = 1; k <= available && k < model_.max_pass; ++k) {
        // q guesses right and the next one wrong: q + 1 tokens for the pass. Recurrent state then needs
        // another pass over those and the right token, which yields that token's scores as well.
        double tokens = 0.0, ms = passMs(k + 1), reach = 1.0;
        for (uint32_t q = 0; q < k; ++q) {
            const double here = reach * (1.0 - p);
            tokens += here * (q + (recurrent ? 2 : 1));
            if (recurrent) ms += here * passMs(q + 2);
            reach *= p;
        }
        tokens += reach * (k + 1);
        if (tokens / ms > best_rate) {
            best_rate = tokens / ms;
            best = k;
        }
    }
    return best;
}

bool SpeculativeDecoder::timed(const uint32_t* tokens, uint32_t n, uint32_t pos, bool every, std::vector<float>& out,
                               std::string& error) {
    const auto now = [&] {
        return model_.now_ms ? model_.now_ms()
                             : std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double t0 = now();
    if (!model_.run(tokens, n, pos, every, out, error)) return false;
    const double ms = now() - t0;
    if (n < pass_ms_.size()) pass_ms_[n] = pass_ms_[n] > 0.0 ? pass_ms_[n] * 0.85 + ms * 0.15 : ms;
    return true;
}

/// Undoes the guesses that were not used, then feeds `extra`.
bool SpeculativeDecoder::rewind(const uint32_t* extra, uint32_t n_extra, std::vector<float>* scores, std::string& error) {
    ++stats_.rewinds;
    std::vector<uint32_t> again;
    uint32_t pos = pass_pos_ + used_;
    if (model_.restore) {
        if (!model_.restore(error)) return false;
        model_.truncate(pass_pos_);
        again.assign(pass_.begin(), pass_.begin() + used_);
        pos = pass_pos_;
    } else {
        model_.truncate(pos);
    }
    again.insert(again.end(), extra, extra + n_extra);
    pass_.clear();
    if (again.empty()) return true;
    std::vector<float> unused;
    const uint32_t n = static_cast<uint32_t>(again.size());
    return timed(again.data(), n, pos, false, scores ? *scores : unused, error);
}

bool SpeculativeDecoder::step(uint32_t token, uint32_t pos, uint32_t remaining, std::vector<float>& scores, std::string& error) {
    ++stats_.steps;
    if (guess_ != UINT32_MAX) learn(guess_bucket_, guess_ == token);
    guess_ = UINT32_MAX;
    text_.push_back(token);

    if (!pass_.empty()) {
        if (pass_[used_] == token) {
            ++stats_.accepted;
            const auto row = rows_.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(used_) * model_.vocab);
            scores.assign(row, row + model_.vocab);
            if (++used_ == pass_.size()) pass_.clear();  // everything was right
            else guess_ = pass_[used_];
            return true;
        }
        return rewind(&token, 1, &scores, error);
    }

    uint32_t found[64], match = 0;
    const uint32_t room = pos + 1 < model_.max_seq ? model_.max_seq - pos - 1 : 0;
    const uint32_t most = std::min({static_cast<uint32_t>(64), model_.max_pass - 1, room, remaining});
    const uint32_t n = PromptLookup::find(text_, found, std::max(1u, most), match);
    if (n > 0) {
        guess_ = found[0];
        guess_bucket_ = bucket(match);
    }
    const uint32_t k = depthFor(match, std::min(n, most));
    if (k == 0) return timed(&token, 1, pos, false, scores, error);

    if (model_.save && !model_.save(error)) return false;
    pass_.assign(1, token);
    pass_.insert(pass_.end(), found, found + k);
    pass_pos_ = pos;
    used_ = 1;
    ++stats_.passes;
    stats_.guessed += k;
    if (!timed(pass_.data(), k + 1, pos, true, rows_, error)) {
        pass_.clear();
        return false;
    }
    scores.assign(rows_.begin(), rows_.begin() + model_.vocab);
    return true;
}

bool SpeculativeDecoder::settle(std::string& error) {
    guess_ = UINT32_MAX;
    return pass_.empty() || rewind(nullptr, 0, nullptr, error);
}

} // namespace hydroxl
} // namespace agr
