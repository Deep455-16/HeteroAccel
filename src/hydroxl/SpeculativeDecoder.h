// src/hydroxl/SpeculativeDecoder.h
// Checks several guessed tokens in one pass of the model, when that pays off.
//
// The guesses continue the longest earlier occurrence of the latest tokens ("prompt lookup"), which
// suits text that repeats its input, such as edited code. No second model is needed. The caller still
// samples every token from the model's own scores, so guesses only affect speed, never the choice.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

/// The longest match of the last tokens earlier in the text, and what followed it.
struct PromptLookup {
    static constexpr uint32_t kMinMatch = 3, kMaxMatch = 32;
    /// Writes up to `max` tokens that followed the match. Returns how many; `match` is its length.
    static uint32_t find(const std::vector<uint32_t>& text, uint32_t* out, uint32_t max, uint32_t& match);
};

class SpeculativeDecoder {
public:
    struct Model {
        uint32_t vocab = 0;
        uint32_t max_seq = 0;
        uint32_t max_pass = 8;  ///< Most tokens in one checking pass
        double   min_gain = 1.10;  ///< Expected speedup below which single steps are kept
        std::function<double()> now_ms;  ///< Replaces the clock in tests
        /// Run n tokens from pos. `every`: scores after each token [n * vocab], else after the last one.
        std::function<bool(const uint32_t* tokens, uint32_t n, uint32_t pos, bool every, std::vector<float>& scores,
                           std::string& error)> run;
        /// Forget everything from `pos` on. Without recurrent state this is all that rewinding takes.
        std::function<void(uint32_t pos)> truncate;
        /// Recurrent state cannot be truncated: save() keeps a copy and restore() returns to it.
        /// Leave both empty for models without.
        std::function<bool(std::string& error)> save, restore;
    };

    struct Stats {
        uint64_t steps = 0;      ///< Tokens asked for
        uint64_t passes = 0;     ///< Checking passes
        uint64_t guessed = 0;    ///< Tokens guessed in them
        uint64_t accepted = 0;   ///< Of those, how many were what the sampler chose
        uint64_t rewinds = 0;    ///< Passes that had to be undone in part
    };

    /// `text`: the tokens already fed to the model.
    SpeculativeDecoder(Model model, std::vector<uint32_t> text);

    /// Scores after feeding `token` at `pos`. At most `remaining` further tokens will be wanted.
    bool step(uint32_t token, uint32_t pos, uint32_t remaining, std::vector<float>& scores, std::string& error);

    /// Leaves the model with exactly the tokens passed to step(), so the conversation can continue.
    bool settle(std::string& error);

    const Stats& stats() const { return stats_; }
    /// How many tokens to guess given a match of this length; 0 if single steps are expected to be faster.
    uint32_t depthFor(uint32_t match, uint32_t available) const;

private:
    static constexpr uint32_t kBuckets = 3;
    static uint32_t bucket(uint32_t match) { return match < 6 ? 0 : match < 12 ? 1 : 2; }
    void   learn(uint32_t b, bool right);
    double passMs(uint32_t tokens) const;
    bool   rewind(const uint32_t* extra, uint32_t n_extra, std::vector<float>* scores, std::string& error);
    bool   timed(const uint32_t* tokens, uint32_t n, uint32_t pos, bool every, std::vector<float>& out, std::string& error);

    Model model_;
    std::vector<uint32_t> text_;
    Stats stats_;

    std::vector<uint32_t> pass_;      ///< Tokens of the last checking pass; [0] was not a guess
    std::vector<float>    rows_;      ///< Scores after each of them
    uint32_t pass_pos_ = 0, used_ = 0;  ///< Its position, and how many of its tokens turned out right

    uint32_t guess_ = UINT32_MAX, guess_bucket_ = 0;  ///< What lookup expects next, whether or not it was checked
    double   right_[kBuckets] = {2, 2, 2}, seen_[kBuckets] = {4, 4, 4};
    std::vector<double> pass_ms_;     ///< Measured per pass size; 0 = not yet
};

} // namespace hydroxl
} // namespace agr
