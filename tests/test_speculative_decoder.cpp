// tests/test_speculative_decoder.cpp
// Speculation must never change what a model answers, with or without recurrent state.
#include "hydroxl/SpeculativeDecoder.h"
#include "mini_test.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace agr::hydroxl;

namespace {

constexpr uint32_t VOCAB = 50, SEQ = 600;

/// Its scores depend on every token fed, in order, so any slip in rewinding changes all later answers.
struct ToyModel {
    bool recurrent;
    uint32_t period;                 ///< Repeats itself with this period; 0 = never
    int token_us = 0, pass_us = 0;   ///< Time per token, and per pass
    std::vector<uint32_t> fed;       ///< Like a KV cache
    uint64_t state = 1, saved = 0;   ///< Like recurrent state: cannot be truncated
    size_t saved_at = 0;
    bool broken = false;
    int fail_after = -1;

    static uint64_t mix(uint64_t h, uint64_t x) { return (h ^ x) * 1099511628211ull + 7; }

    void row(float* out) const {
        uint64_t h = state;
        if (!recurrent) {
            h = 1;
            for (uint32_t t : fed) h = mix(h, t);
        }
        std::mt19937_64 rng(h);
        for (uint32_t i = 0; i < VOCAB; ++i) out[i] = static_cast<float>(rng() % 1000) / 1000.0f;
        if (period > 0 && fed.size() > period && h % 37 != 0) out[fed[fed.size() - period]] = 2.0f;
    }

    bool run(const uint32_t* tokens, uint32_t n, uint32_t pos, bool every, std::vector<float>& out, std::string& error) {
        if (fail_after >= 0 && fail_after-- == 0) {
            error = "toy failure";
            return false;
        }
        broken |= pos != fed.size();
        out.resize(every ? size_t(n) * VOCAB : VOCAB);
        for (uint32_t i = 0; i < n; ++i) {
            fed.push_back(tokens[i]);
            state = mix(state, tokens[i]);
            if (every || i + 1 == n) row(out.data() + (every ? size_t(i) * VOCAB : 0));
        }
        if (token_us + pass_us > 0) {  // spin: sleeping is too coarse
            const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(pass_us + token_us * static_cast<int>(n));
            while (std::chrono::steady_clock::now() < end) {}
        }
        return true;
    }

    SpeculativeDecoder::Model callbacks() {
        SpeculativeDecoder::Model m;
        m.vocab = VOCAB;
        m.max_seq = SEQ;
        m.run = [this](const uint32_t* t, uint32_t n, uint32_t p, bool e, std::vector<float>& o, std::string& err) { return run(t, n, p, e, o, err); };
        m.truncate = [this](uint32_t pos) {
            broken |= pos > fed.size() || (recurrent && pos != saved_at);
            fed.resize(pos);
        };
        if (recurrent) {
            m.save = [this](std::string&) { saved = state; saved_at = fed.size(); return true; };
            m.restore = [this](std::string&) { state = saved; return true; };
        }
        return m;
    }
};

uint32_t best(const std::vector<float>& v) { return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin()); }

/// Generates `count` tokens after a prompt, with or without the decoder.
std::vector<uint32_t> generate(ToyModel& m, uint32_t count, bool speculate, SpeculativeDecoder::Stats* stats = nullptr) {
    std::vector<uint32_t> prompt;
    for (uint32_t i = 0; i < 40; ++i) prompt.push_back((i * i + 3) % VOCAB);
    std::vector<float> scores;
    std::string err;
    AGR_CHECK(m.run(prompt.data(), 40, 0, false, scores, err));
    SpeculativeDecoder d(m.callbacks(), prompt);
    std::vector<uint32_t> out;
    bool ok = true;
    for (uint32_t i = 0; i < count; ++i) {
        out.push_back(best(scores));
        const uint32_t pos = 40 + i;
        ok &= speculate ? d.step(out.back(), pos, count - i - 1, scores, err) : m.run(&out.back(), 1, pos, false, scores, err);
    }
    ok &= d.settle(err);
    AGR_CHECK(ok && !m.broken && m.fed.size() == 40 + count);
    if (stats) *stats = d.stats();
    return out;
}

void testSameAnswers() {
    for (const bool recurrent : {false, true}) {
        for (const uint32_t period : {0u, 7u, 20u, 39u}) {
            ToyModel plain{recurrent, period}, fast{recurrent, period, 2, 40};
            SpeculativeDecoder::Stats s;
            const auto a = generate(plain, 500, false), b = generate(fast, 500, true, &s);
            AGR_CHECK(a == b);
            AGR_CHECK(plain.fed == fast.fed && (!recurrent || plain.state == fast.state));
            std::printf("  %s, period %2u: %llu passes, %llu of %llu guesses right, %llu rewinds\n", recurrent ? "recurrent" : "KV cache ",
                        period, static_cast<unsigned long long>(s.passes), static_cast<unsigned long long>(s.accepted),
                        static_cast<unsigned long long>(s.guessed), static_cast<unsigned long long>(s.rewinds));
            if (period > 0) AGR_CHECK(s.passes > 0 && s.accepted * 2 > s.guessed);
        }
    }
}

/// Where a pass over n tokens costs n single steps, guessing cannot help and must not happen.
void testStaysOutWhenUseless() {
    ToyModel linear{false, 20, 60, 0};
    SpeculativeDecoder::Stats s;
    (void)generate(linear, 400, true, &s);
    std::printf("  no gain possible: %llu passes in 400 steps\n", static_cast<unsigned long long>(s.passes));
    AGR_CHECK(s.passes < 20);  // it has to measure a few passes to find out
}

void testLimitsAndFailures() {
    uint32_t out[8], match = 0;
    AGR_CHECK(PromptLookup::find({}, out, 8, match) == 0 && PromptLookup::find({1, 2, 3}, out, 8, match) == 0);
    AGR_CHECK(PromptLookup::find({1, 2, 3, 9, 8, 1, 2, 3}, out, 8, match) == 5 && match == 3 && out[0] == 9 && out[1] == 8);
    AGR_CHECK(PromptLookup::find({5, 1, 2, 3, 7, 6, 1, 2, 3, 9, 5, 1, 2, 3}, out, 1, match) == 1 && match == 4 && out[0] == 7);

    // Up to the very end of the context, and with an error in the middle.
    ToyModel full{true, 7, 1, 40};
    (void)generate(full, SEQ - 40, true);
    ToyModel bad{true, 7, 1, 40};
    std::vector<uint32_t> prompt;
    for (uint32_t i = 0; i < 40; ++i) prompt.push_back(i % 7);
    std::vector<float> scores;
    std::string err;
    AGR_CHECK(bad.run(prompt.data(), 40, 0, false, scores, err));
    SpeculativeDecoder d(bad.callbacks(), prompt);
    bad.fail_after = 10;
    bool ok = true;
    for (uint32_t i = 0; i < 200 && ok; ++i) ok = d.step(best(scores), 40 + i, 200 - i, scores, err);
    AGR_CHECK(!ok && err == "toy failure");
}

} // namespace

int main() {
    std::printf("=== Same answers with and without speculation ===\n");
    testSameAnswers();
    std::printf("=== Only when it helps ===\n");
    testStaysOutWhenUseless();
    std::printf("=== Limits and failures ===\n");
    testLimitsAndFailures();
    AGR_TEST_MAIN_END()
}
