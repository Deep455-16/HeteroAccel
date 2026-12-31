// src/generation/ReasoningParser.h
// Universal chunk-boundary-safe streaming reasoning/answer splitter.
//
// Supports multiple reasoning delimiter conventions without assuming Qwen's
// <think>...</think> exclusively.

#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace agr {
namespace generation {

struct ReasoningDelimiterPair {
    std::string open_tag;
    std::string close_tag;
};

struct SplitReasoningResult {
    std::string reasoning;
    std::string answer;
    bool saw_reasoning = false;
};

/// Default reasoning tag pairs supported across model families.
const std::vector<ReasoningDelimiterPair>& defaultReasoningDelimiters();

class ReasoningStreamParser {
public:
    using TextCallback = std::function<void(const std::string& text)>;

    ReasoningStreamParser(bool initial_in_reasoning,
                          TextCallback on_reasoning = nullptr,
                          TextCallback on_answer = nullptr,
                          std::vector<ReasoningDelimiterPair> delimiters = defaultReasoningDelimiters());

    void feed(const std::string& chunk);
    void finish();

    bool inReasoning() const noexcept { return in_reasoning_; }
    bool sawReasoning() const noexcept { return saw_reasoning_; }
    const std::string& reasoningText() const noexcept { return reasoning_; }
    const std::string& answerText() const noexcept { return answer_; }

private:
    void emit(const std::string& text);
    void process(bool flushing);

    bool in_reasoning_ = false;
    bool saw_reasoning_ = false;
    bool trim_answer_lead_nl_ = false;
    size_t active_pair_idx_ = 0;
    size_t max_tag_len_ = 0;
    std::string buf_;
    std::string reasoning_;
    std::string answer_;
    TextCallback on_reasoning_;
    TextCallback on_answer_;
    std::vector<ReasoningDelimiterPair> delimiters_;
};

/// Non-streaming convenience wrapper for splitting reasoning from final answer.
SplitReasoningResult splitReasoning(const std::string& raw_text,
                                    bool initial_in_reasoning = false,
                                    std::vector<ReasoningDelimiterPair> delimiters = defaultReasoningDelimiters());

} // namespace generation
} // namespace agr
