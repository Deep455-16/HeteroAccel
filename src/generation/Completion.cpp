// src/generation/Completion.cpp
#include "generation/Completion.h"
#include "generation/GenerationBudget.h"

namespace agr {
namespace generation {

const char* completionName(Completion c) noexcept {
    switch (c) {
        case Completion::COMPLETED_EOS:            return "COMPLETED_EOS";
        case Completion::COMPLETED_STOP_SEQUENCE:  return "COMPLETED_STOP_SEQUENCE";
        case Completion::USER_INTERRUPTED:         return "USER_INTERRUPTED";
        case Completion::USER_TOKEN_LIMIT_REACHED: return "USER_TOKEN_LIMIT_REACHED";
        case Completion::TIME_LIMIT_REACHED:       return "TIME_LIMIT_REACHED";
        case Completion::CONTEXT_EXHAUSTED:        return "CONTEXT_EXHAUSTED";
        case Completion::REPETITION_STOPPED:       return "REPETITION_STOPPED";
        case Completion::BACKEND_ERROR:            return "BACKEND_ERROR";
    }
    return "BACKEND_ERROR";
}

bool isComplete(Completion c) noexcept {
    return c == Completion::COMPLETED_EOS || c == Completion::COMPLETED_STOP_SEQUENCE;
}

Completion completionOf(const std::string& reason, bool success) noexcept {
    // These two also come with success == false: the caller did not get what was asked for.
    if (reason == finish::kCancelled) return Completion::USER_INTERRUPTED;
    if (reason == finish::kContextLimit) return Completion::CONTEXT_EXHAUSTED;
    if (!success) return Completion::BACKEND_ERROR;
    if (reason == finish::kEos) return Completion::COMPLETED_EOS;
    if (reason == finish::kStopSequence) return Completion::COMPLETED_STOP_SEQUENCE;
    if (reason == finish::kMaxTokens) return Completion::USER_TOKEN_LIMIT_REACHED;
    if (reason == finish::kTimeBudget) return Completion::TIME_LIMIT_REACHED;
    return Completion::BACKEND_ERROR;  // an engine that does not say why it stopped has not finished
}

bool parseTokenLimit(const std::string& text, int& limit) noexcept {
    std::string s;
    for (char c : text) s += (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    if (s == "unlimited" || s == "auto" || s == "-1") {
        limit = kUntilDone;
        return true;
    }
    if (s.empty() || s.size() > 9) return false;
    int n = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        n = 10 * n + (c - '0');
    }
    if (n <= 0) return false;
    limit = n;
    return true;
}

std::string tokenLimitText(int limit) { return limit > 0 ? std::to_string(limit) : "unlimited"; }

} // namespace generation
} // namespace agr
