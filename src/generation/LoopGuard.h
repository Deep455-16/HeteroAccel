// src/generation/LoopGuard.h
// Detects a model that has stopped making progress and repeats itself. It only watches the
// text; sampling is unchanged, so ordinary output is unaffected.
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace agr {
namespace generation {

class LoopGuard {
public:
    /// `repetition_requested`: the user asked for repeated text; only the token limit applies.
    explicit LoopGuard(bool repetition_requested = false) : off_(repetition_requested) {}

    /// Feed generated text. True once the text is looping; the caller should stop generating.
    bool feed(const std::string& chunk);

    bool looping() const { return looping_; }
    /// Length of the text worth keeping: up to the end of the first occurrence of the loop.
    size_t keep() const { return keep_; }
    const char* reason() const { return reason_; }
    /// The last words may be the beginning of a loop: what follows is better held back until that is clear.
    bool suspects() const { return suspects_; }

    static bool asksForRepetition(const std::string& user_message);

private:
    struct Word { std::string text; size_t end; };
    void endWord();
    void endSentence();
    bool longWordLoops();
    bool stop(const char* why, size_t keep);

    bool off_ = false, looping_ = false, suspects_ = false, code_ = false;
    int ticks_ = 0;
    size_t pos_ = 0, keep_ = 0;
    const char* reason_ = "";
    std::string word_, sentence_, raw_sentence_;
    std::string run_;  ///< Text since the last space
    size_t sentence_words_ = 0;
    std::vector<Word> words_;
    std::map<std::string, std::vector<size_t>> seen_;        ///< sentence -> end positions
    std::map<std::string, std::vector<size_t>> restatements_; ///< the same without numbers
};

} // namespace generation
} // namespace agr
