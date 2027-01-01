// src/generation/Completion.h
// How a reply ended. Every engine reports a reason string (generation::finish); this is the one place
// that decides what it means, so that no model or backend can present a cut-off reply as a finished one.
#pragma once

#include <string>

namespace agr {
namespace generation {

/// InferenceRequest::max_new_tokens: generate until the model is done. The context is then the only limit.
constexpr int kUntilDone = -1;

enum class Completion {
    COMPLETED_EOS,             ///< The model ended its reply
    COMPLETED_STOP_SEQUENCE,   ///< The reply reached a stop sequence of its chat format
    USER_INTERRUPTED,
    USER_TOKEN_LIMIT_REACHED,  ///< A limit somebody set; there is none by default
    TIME_LIMIT_REACHED,
    CONTEXT_EXHAUSTED,         ///< No room left in the context, or the request did not fit
    REPETITION_STOPPED,        ///< The model only repeated itself and could not be brought back
    BACKEND_ERROR,             ///< Also anything that cannot be explained otherwise
};

const char* completionName(Completion c) noexcept;

/// True only if the model itself finished the reply.
bool isComplete(Completion c) noexcept;

/// What an engine's result means. `success` is InferenceResult::success.
Completion completionOf(const std::string& finish_reason, bool success) noexcept;

/// "unlimited", "auto" and "-1" are kUntilDone; otherwise a positive number. False if it is neither.
bool parseTokenLimit(const std::string& text, int& limit) noexcept;
std::string tokenLimitText(int limit);

} // namespace generation
} // namespace agr
