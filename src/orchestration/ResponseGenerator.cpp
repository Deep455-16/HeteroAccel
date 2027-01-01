// src/orchestration/ResponseGenerator.cpp
#include "orchestration/ResponseGenerator.h"

#include "generation/GenerationBudget.h"
#include "generation/LoopGuard.h"
#include "generation/ReasoningParser.h"
#include "generation/RepetitionFilter.h"
#include "hardware/MemoryTelemetry.h"

#include <algorithm>

namespace agr {
namespace orchestration {

using generation::Completion;

namespace {

constexpr int kMaxRecoveries = 2;

std::string withoutTrailingSpace(const std::string& s) {
    const size_t end = s.find_last_not_of(" \t\r\n");
    return end == std::string::npos ? "" : s.substr(0, end + 1);
}

/// Adds one pass to the figures of the whole reply.
void addPass(InferenceResult& total, InferenceResult pass) {
    if (total.output_tokens > 0) {
        pass.output_token_ids.insert(pass.output_token_ids.begin(), total.output_token_ids.begin(), total.output_token_ids.end());
        pass.output_text = total.output_text + pass.output_text;
        pass.output_tokens += total.output_tokens;
        pass.generation_ms += total.generation_ms;
        if (pass.generation_ms > 0.0) pass.tokens_per_second = static_cast<float>(pass.output_tokens / (pass.generation_ms / 1000.0));
        pass.prompt_tokens = total.prompt_tokens;
        pass.prompt_eval_ms = total.prompt_eval_ms;
        pass.prompt_tokens_per_second = total.prompt_tokens_per_second;
        pass.ttft_ms = total.ttft_ms;
        pass.peak_memory_bytes = std::max(pass.peak_memory_bytes, total.peak_memory_bytes);
    }
    total = std::move(pass);
}

} // namespace

Reply generateReply(IInferenceEngine& engine, generation::ConversationManager& conversation,
                    const ReplyOptions& options, const ReplyEvents& events) {
    Reply reply;
    const auto note = [&](const std::string& s) { if (events.on_note) events.on_note(s); };
    const auto cancelled = [&] { return options.request.cancel_flag && options.request.cancel_flag->load(std::memory_order_acquire); };
    const generation::TokenCounterFn count = [&](const std::string& text, bool special) { return engine.count_tokens(text, special); };

    // The engine knows how much context there is. It may be less than what was asked for.
    generation::ConversationConfig cfg = conversation.config();
    if (engine.context_size() > 0) cfg.context_tokens = engine.context_size();
    cfg.max_output_tokens = options.request.max_new_tokens;
    conversation.setConfig(cfg);

    generation::RepetitionFilter answer(events.on_text, options.repetition_requested);
    answer.onLeftOut([&](const char* what) { note(std::string("the same ") + what + " as above"); });

    bool think = options.think;
    std::string begun;      // the answer so far, when the model is asked to go on with it
    InferenceRequest req = options.request;
    const generation::Deadline deadline(options.request.time_budget_ms);

    for (;;) {
        const auto turn = conversation.buildTurnPrompt(think, count, begun);
        if (!turn.fits || (!begun.empty() && reply.status == Completion::CONTEXT_EXHAUSTED && turn.newly_evicted == 0)) {
            reply.status = Completion::CONTEXT_EXHAUSTED;
            reply.detail = !reply.sent ? "the message has " + std::to_string(turn.estimated_prompt_tokens) + " tokens with its instructions, which leaves no room for an answer in the context of " +
                                             std::to_string(cfg.context_tokens)
                                       : "the context of " + std::to_string(cfg.context_tokens) + " tokens is full";
            break;
        }
        if (turn.newly_evicted > 0) {
            note("the conversation has outgrown the context of " + std::to_string(cfg.context_tokens) + " tokens, so its first " +
                 std::to_string(turn.turns_evicted) + " messages are only kept as a short summary");
        }

        if (reply.passes > 0) answer.resume(answer.text());  // drops what was held back: the model has not "said" it
        req.prompt = turn.prompt;
        req.parse_special = turn.parse_special;
        req.stop_sequences = turn.stop_sequences;
        req.stop_sequences.insert(req.stop_sequences.end(), options.request.stop_sequences.begin(), options.request.stop_sequences.end());

        // The model continues after the last word, so the space that was already shown comes again.
        size_t space = answer.text().size() - withoutTrailingSpace(answer.text()).size();
        if (begun.empty()) space = 0;
        generation::LoopGuard thoughts(options.repetition_requested);
        generation::ReasoningStreamParser parser(
            turn.starts_in_reasoning,
            [&](const std::string& s) {
                thoughts.feed(s);
                if (events.on_thought) events.on_thought(s);
            },
            [&](const std::string& s) {
                size_t skip = 0;
                while (space > 0 && skip < s.size() && (s[skip] == ' ' || s[skip] == '\n' || s[skip] == '\t')) { ++skip; --space; }
                if (skip < s.size()) space = 0;
                answer.feed(s.substr(skip));
            });

        InferenceResult res;
        engine.run_stream(req, [&](const std::string& piece, int) {
            if (cancelled()) return false;
            parser.feed(piece);
            return !answer.looping() && !thoughts.looping();
        }, res);
        parser.finish();
        ++reply.passes;
        reply.sent = true;
        reply.reasoning += parser.reasoningText();
        reply.context_used = res.prompt_tokens + res.output_tokens;
        const int generated = res.output_tokens;
        reply.status = generation::completionOf(res.finish_reason, res.success);
        reply.detail = reply.status == Completion::BACKEND_ERROR       ? (res.error.empty() ? "no reason given" : res.error)
                       : reply.status == Completion::CONTEXT_EXHAUSTED ? "the context of " + std::to_string(cfg.context_tokens) + " tokens is full"
                                                                       : "";
        if (res.transparency.gpu_memory_recoveries > 0 && reply.status != Completion::BACKEND_ERROR) {
            note("the GPU ran out of memory on the way; the model went on with less of it");
        }
        addPass(reply.result, std::move(res));

        const bool looping = answer.looping() || thoughts.looping();
        if (cancelled()) {
            reply.status = Completion::USER_INTERRUPTED;
            break;
        }
        if (looping) {
            reply.status = Completion::REPETITION_STOPPED;
            reply.detail = answer.looping() ? answer.reason() : thoughts.reason();
        }
        if (reply.status == Completion::BACKEND_ERROR || reply.status == Completion::USER_INTERRUPTED) break;

        // What is left of the limits that were set
        if (req.max_new_tokens > 0 && (req.max_new_tokens -= generated) <= 0) {
            if (reply.status == Completion::CONTEXT_EXHAUSTED) reply.status = Completion::USER_TOKEN_LIMIT_REACHED;
            break;
        }
        if (deadline.enabled()) {
            req.time_budget_ms = static_cast<int>(deadline.remainingMs());
            if (req.time_budget_ms <= 0) break;
        }

        const bool complete = generation::isComplete(reply.status);
        const bool no_answer = withoutTrailingSpace(answer.text()).empty();
        if (no_answer && turn.starts_in_reasoning && reply.recoveries < kMaxRecoveries) {
            // All of it was reasoning that ended in a loop, at the end of the context, or nowhere.
            ++reply.recoveries;
            think = false;
            note("thinking led to no answer, so here is one without it");
            continue;
        }
        if (complete || reply.status == Completion::USER_TOKEN_LIMIT_REACHED || reply.status == Completion::TIME_LIMIT_REACHED) break;

        // Go on from what the user has seen. That is never the same request again: it contains the answer so far.
        std::string so_far = withoutTrailingSpace(answer.text());
        if (looping) {
            if (!answer.clean() || reply.recoveries >= kMaxRecoveries || (!begun.empty() && so_far.size() <= begun.size())) break;
            ++reply.recoveries;
            req.repeat_penalty = std::min(std::max(req.repeat_penalty, 1.0f) + 0.1f, 1.3f);
            req.temperature = std::max(req.temperature, 0.7f);
            req.seed += 7919;
        }
        // Without loop: the context is full. Older turns make room, if there are any.
        if (so_far.empty()) break;
        begun = std::move(so_far);
        think = false;
    }

    answer.finish();
    reply.text = answer.text();
    reply.keep = answer.worthKeeping();
    reply.passages_left_out = answer.passagesLeftOut();
    reply.code_blocks_left_out = answer.codeBlocksLeftOut();
    return reply;
}

std::string replyEnding(const Reply& reply, int limit) {
    const std::string more = reply.keep.empty() ? "" : "; say \"continue\" for more";
    switch (reply.status) {
        case Completion::COMPLETED_EOS:
        case Completion::COMPLETED_STOP_SEQUENCE:  return "";
        case Completion::USER_INTERRUPTED:         return "interrupted";
        case Completion::USER_TOKEN_LIMIT_REACHED: return "incomplete: your limit of " + std::to_string(limit) + " tokens is reached" + more;
        case Completion::TIME_LIMIT_REACHED:       return "incomplete: the time limit is reached" + more;
        case Completion::CONTEXT_EXHAUSTED:        return (reply.sent ? "incomplete: " : "not sent: ") + reply.detail + more;
        case Completion::REPETITION_STOPPED:       return "incomplete: stopped because " + reply.detail;
        case Completion::BACKEND_ERROR:            break;
    }
    return (reply.keep.empty() ? "not answered: " : "incomplete: ") + std::string(reply.detail == kGpuOutOfMemory ? "" : "the backend failed: ") +
           reply.detail + more;
}

} // namespace orchestration
} // namespace agr
