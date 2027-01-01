// src/generation/LoopGuard.cpp
#include "generation/LoopGuard.h"

#include <algorithm>
#include <cctype>

namespace agr {
namespace generation {

namespace {

constexpr size_t kWindow = 1200;    // words kept
constexpr size_t kMaxPeriod = 250;  // longest repeated block, in words

/// Back-to-back copies of a block of `period` words before it counts as a loop. Short blocks
/// occur in legitimate text (tables, data, verse), long ones practically never do.
size_t copiesNeeded(size_t period, bool code) {
    const size_t n = period == 1 ? 40 : period <= 3 ? 20 : period <= 8 ? 8 : period <= 25 ? 4 : 3;
    if (code && period > 60) return 4;  // whole functions
    return code ? n * 4 : n;
}

/// Phrases a model uses when it restarts an answer instead of finishing it.
bool restartsAnswer(const std::string& s) {
    for (const char* p : {"let me", "actually", "let's", "wait", "exact result", "correct result", "correct answer", "exact answer", "recalculate",
                          "final answer", "apologize", "precise result", "exact value"}) {
        if (s.find(p) != std::string::npos) return true;
    }
    return false;
}

} // namespace

bool LoopGuard::asksForRepetition(const std::string& m) {
    std::string s = m;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s.find("repeat") != std::string::npos || s.find("over and over") != std::string::npos ||
           (s.find(" times") != std::string::npos && (s.find("write") != std::string::npos || s.find("say") != std::string::npos ||
                                                      s.find("print") != std::string::npos));
}

bool LoopGuard::stop(const char* why, size_t keep) {
    looping_ = true;
    reason_ = why;
    keep_ = keep;
    return true;
}

bool LoopGuard::feed(const std::string& chunk) {
    if (off_ || looping_) return looping_;
    for (char c : chunk) {
        ++pos_;
        ticks_ = c == '`' ? ticks_ + 1 : 0;
        if (ticks_ == 3) code_ = !code_;
        const bool space = std::isspace(static_cast<unsigned char>(c)) != 0;
        if (space) {
            run_.clear();
            const bool end = c == '\n' || (!word_.empty() && (word_.back() == '.' || word_.back() == '!' || word_.back() == '?' || word_.back() == ':'));
            endWord();
            if (!looping_ && end) endSentence();
        } else {
            word_ += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            // Text without spaces still has to be noticed.
            if (word_.size() >= 48) endWord();
            run_ += c;
            if (!looping_ && run_.size() % 16 == 0 && longWordLoops()) return true;
        }
        if (looping_) return true;
    }
    return false;
}

/// "test_pop_and_push_and_peek_and_push_and_peek_and…": four copies and 100 characters without a space.
bool LoopGuard::longWordLoops() {
    if (run_.size() > 1200) run_.erase(0, 600);
    for (size_t p = 1; p <= 150 && 4 * p <= run_.size(); ++p) {
        const size_t need = std::max<size_t>(3 * p, 100 - std::min<size_t>(p, 100));  // the first copy is not counted
        size_t same = 0;
        while (same < need && same + p < run_.size() && run_[run_.size() - 1 - same] == run_[run_.size() - 1 - same - p]) ++same;
        if (same < need) continue;
        if (p < 12) return false;  // a line of dashes, "\\u0000\\u0000", "&nbsp;&nbsp;"
        const bool letters = std::any_of(run_.end() - static_cast<std::ptrdiff_t>(p), run_.end(), [](unsigned char c) { return std::isalpha(c) || c >= 0x80; });
        if (letters) return stop("the same text kept repeating", pos_ - same);
    }
    return false;
}

void LoopGuard::endWord() {
    if (word_.empty()) return;
    raw_sentence_ += word_ + ' ';
    std::string shape;
    for (char c : word_) {
        if (c >= '0' && c <= '9') { if (shape.empty() || shape.back() != '#') shape += '#'; }
        else if (!(c == ',' && !shape.empty() && shape.back() == '#')) shape += c;
    }
    sentence_ += shape + ' ';
    ++sentence_words_;
    words_.push_back({std::move(word_), pos_});
    word_.clear();
    if (words_.size() > 2 * kWindow) words_.erase(words_.begin(), words_.begin() + static_cast<long>(kWindow));

    const size_t n = words_.size();
    suspects_ = false;
    for (size_t p = 1; p <= std::min(kMaxPeriod, n / 2); ++p) {
        if (words_[n - 1].text != words_[n - 1 - p].text) continue;
        const size_t need = copiesNeeded(p, code_) * p, most = std::min(need, n);
        size_t same = p;
        while (same < most && words_[n - 1 - (same - p)].text == words_[n - 1 - same].text) ++same;
        if (same >= std::max(2 * p, need / 2)) suspects_ = true;
        if (same >= need) {
            stop("the same text kept repeating", words_[n - need + p - 1].end);
            return;
        }
    }
}

void LoopGuard::endSentence() {
    const size_t words = sentence_words_;
    const std::string shape = std::move(sentence_), raw = std::move(raw_sentence_);
    sentence_.clear();
    raw_sentence_.clear();
    sentence_words_ = 0;
    // Sentences only: source code and table rows repeat lines legitimately.
    if (code_ || words < 3 || raw.find_first_of(";{}|[]") != std::string::npos) return;
    auto& s = seen_[raw];
    s.push_back(pos_);
    const auto recent = [&](const std::vector<size_t>& at, size_t n) { return at.size() >= n && pos_ - at[at.size() - n] < 400 * n; };
    // The same full sentence again and again, even with other text in between.
    const bool restart = restartsAnswer(raw);
    const char last = raw[raw.size() - 2];
    if ((words >= 6 && (last == '.' || last == '!' || last == '?') && recent(s, 5)) || (restart && recent(s, 3))) {
        stop("the same sentence kept repeating", s[s.size() - (restart ? 3 : 5)]);
        return;
    }
    if (restart) {
        // "Actually, the exact result is 9,031…" with a different number each time.
        auto& r = restatements_[shape];
        r.push_back(pos_);
        if (recent(r, 4)) stop("the answer kept being restated", r[r.size() - 4]);
    }
}

} // namespace generation
} // namespace agr
