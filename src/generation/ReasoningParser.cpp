// src/generation/ReasoningParser.cpp
#include "generation/ReasoningParser.h"

#include <algorithm>

namespace agr {
namespace generation {

const std::vector<ReasoningDelimiterPair>& defaultReasoningDelimiters() {
    static const std::vector<ReasoningDelimiterPair> kPairs = {
        {"<think>", "</think>"},
        {"[THINK]", "[/THINK]"},
        {"<thought>", "</thought>"},
        {"<|thought|>", "<|/thought|>"},
    };
    return kPairs;
}

ReasoningStreamParser::ReasoningStreamParser(bool initial_in_reasoning,
                                             TextCallback on_reasoning,
                                             TextCallback on_answer,
                                             std::vector<ReasoningDelimiterPair> delimiters)
    : in_reasoning_(initial_in_reasoning),
      saw_reasoning_(initial_in_reasoning),
      on_reasoning_(std::move(on_reasoning)),
      on_answer_(std::move(on_answer)),
      delimiters_(std::move(delimiters)) {
    for (const auto& d : delimiters_) {
        max_tag_len_ = std::max(max_tag_len_, std::max(d.open_tag.size(), d.close_tag.size()));
    }
}

void ReasoningStreamParser::emit(const std::string& text) {
    if (text.empty()) return;
    if (in_reasoning_) {
        reasoning_ += text;
        if (on_reasoning_) on_reasoning_(text);
        return;
    }
    size_t start = 0;
    if (trim_answer_lead_nl_) {
        while (start < text.size() && (text[start] == '\n' || text[start] == '\r')) {
            ++start;
        }
        if (start < text.size()) {
            trim_answer_lead_nl_ = false;
        }
    }
    if (start < text.size()) {
        std::string piece = (start == 0) ? text : text.substr(start);
        answer_ += piece;
        if (on_answer_) on_answer_(piece);
    }
}

void ReasoningStreamParser::feed(const std::string& chunk) {
    if (chunk.empty()) return;
    buf_ += chunk;
    process(false);
}

void ReasoningStreamParser::finish() {
    process(true);
    if (!buf_.empty()) {
        emit(buf_);
        buf_.clear();
    }
}

void ReasoningStreamParser::process(bool flushing) {
    while (!buf_.empty()) {
        // Find the earliest opening or closing marker relevant to current state.
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        size_t best_pair = 0;
        bool best_is_open = false;

        if (in_reasoning_) {
            // Look for matching close tag first; also check any close tag if initially in reasoning.
            for (size_t i = 0; i < delimiters_.size(); ++i) {
                const std::string& tag = delimiters_[i].close_tag;
                if (tag.empty()) continue;
                const size_t p = buf_.find(tag);
                if (p != std::string::npos && (p < best_pos || (p == best_pos && tag.size() > best_len))) {
                    best_pos = p;
                    best_len = tag.size();
                    best_pair = i;
                    best_is_open = false;
                }
            }
        } else {
            for (size_t i = 0; i < delimiters_.size(); ++i) {
                const std::string& tag = delimiters_[i].open_tag;
                if (tag.empty()) continue;
                const size_t p = buf_.find(tag);
                if (p != std::string::npos && (p < best_pos || (p == best_pos && tag.size() > best_len))) {
                    best_pos = p;
                    best_len = tag.size();
                    best_pair = i;
                    best_is_open = true;
                }
            }
        }

        if (best_pos != std::string::npos) {
            if (best_pos > 0) {
                emit(buf_.substr(0, best_pos));
            }
            buf_.erase(0, best_pos + best_len);
            if (best_is_open) {
                in_reasoning_ = true;
                saw_reasoning_ = true;
                active_pair_idx_ = best_pair;
            } else {
                in_reasoning_ = false;
                active_pair_idx_ = best_pair;
                trim_answer_lead_nl_ = true;
            }
            continue;
        }

        if (flushing) {
            break;
        }

        // Hold back the longest suffix that could be a proper prefix of any active marker.
        size_t hold = 0;
        const size_t max_check = std::min(buf_.size(), max_tag_len_ > 0 ? max_tag_len_ - 1 : 0);
        for (size_t k = max_check; k > 0; --k) {
            bool prefix_match = false;
            for (const auto& d : delimiters_) {
                const std::string& tag = in_reasoning_ ? d.close_tag : d.open_tag;
                if (tag.size() > k && buf_.compare(buf_.size() - k, k, tag, 0, k) == 0) {
                    prefix_match = true;
                    break;
                }
            }
            if (prefix_match) {
                hold = k;
                break;
            }
        }

        const size_t flush_len = buf_.size() - hold;
        if (flush_len > 0) {
            emit(buf_.substr(0, flush_len));
            buf_.erase(0, flush_len);
        }
        break;
    }
}

SplitReasoningResult splitReasoning(const std::string& raw_text,
                                    bool initial_in_reasoning,
                                    std::vector<ReasoningDelimiterPair> delimiters) {
    ReasoningStreamParser parser(initial_in_reasoning, nullptr, nullptr, std::move(delimiters));
    parser.feed(raw_text);
    parser.finish();
    SplitReasoningResult r;
    r.reasoning = parser.reasoningText();
    r.answer = parser.answerText();
    r.saw_reasoning = parser.sawReasoning();
    return r;
}

} // namespace generation
} // namespace agr
