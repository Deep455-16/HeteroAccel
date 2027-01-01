// src/orchestration/ResponseGenerator.h
// One reply to the newest message of a conversation, for any model on any backend.
//
// The engines generate tokens; this decides what becomes of them: it separates reasoning from the answer, keeps repeated
// text out, makes room when the context fills up, gets a looping model back on track, and says how the reply ended.
// Nothing here knows a model family: formats and stop sequences come from ModelChatProfile, end tokens and context size
// from the engine.
#pragma once

#include "generation/Completion.h"
#include "generation/ConversationManager.h"
#include "orchestration/IInferenceEngine.h"

#include <functional>
#include <string>

namespace agr {
namespace orchestration {

struct ReplyOptions {
    bool think = false;
    /// The user asked for repeated text, so none is left out.
    bool repetition_requested = false;
    /// Sampling, limits and the cancel flag. The prompt and its stop sequences are filled in.
    /// max_new_tokens covers everything the model generates for this reply, including reasoning.
    InferenceRequest request;
};

struct ReplyEvents {
    std::function<void(const std::string&)> on_thought;  ///< Reasoning, as it comes
    std::function<void(const std::string&)> on_text;     ///< The answer, as it comes, without repeats
    std::function<void(const std::string&)> on_note;     ///< What the user should know, in words
};

struct Reply {
    generation::Completion status = generation::Completion::BACKEND_ERROR;
    std::string detail;      ///< Why the reply is not complete. Empty if it is.
    std::string text;        ///< Exactly what on_text got
    std::string keep;        ///< What belongs into the conversation: `text` without a loop that was shown
    std::string reasoning;
    bool sent = false;       ///< False if the message was too long for the context, so the model never saw it
    int passes = 0;          ///< Times the engine was run
    int recoveries = 0;      ///< Of these, to get a looping model back on track
    int passages_left_out = 0, code_blocks_left_out = 0;
    int context_used = 0;    ///< Tokens in the context at the end
    InferenceResult result;  ///< Of the last pass, with the output tokens and the speed of all of them
};

/// Blocks until the reply is over. Does not add it to the conversation. Needs the newest message to be the user's.
Reply generateReply(IInferenceEngine& engine, generation::ConversationManager& conversation,
                    const ReplyOptions& options, const ReplyEvents& events = {});

/// What to tell the user about how the reply ended, in words. Empty if it is complete. `limit`: max_new_tokens.
std::string replyEnding(const Reply& reply, int limit);

} // namespace orchestration
} // namespace agr
