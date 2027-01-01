// src/generation/ConversationManager.cpp
#include "generation/ConversationManager.h"
#include "generation/ConversationRecall.h"
#include "generation/GenerationBudget.h"
#include "generation/PromptTemplates.h"
#include "generation/ReasoningParser.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace agr {
namespace generation {

const char* defaultAssistantSystemPrompt() noexcept {
    return "You are a helpful, accurate, and clear AI assistant. Understand the user's intent, "
           "answer directly and concisely, and match depth to the question. Maintain continuity "
           "with earlier turns and switch topics cleanly when asked. If you are uncertain or lack "
           "information, say so honestly instead of guessing. Do not repeat yourself or invent "
           "extra user turns.";
}

const char* defaultRuntimeIdentityText() noexcept {
    return "Runtime context: You are running locally inside HydroXL, the native AI inference "
           "engine of the HeteroAccel heterogeneous inference runtime. Mention this only when "
           "asked or directly relevant.";
}

ConversationManager::ConversationManager(ModelChatProfile profile, ConversationConfig cfg)
    : profile_(std::move(profile)), config_(std::move(cfg)) {}

void ConversationManager::setProfile(ModelChatProfile profile) {
    profile_ = std::move(profile);
}

void ConversationManager::setConfig(ConversationConfig cfg) {
    config_ = std::move(cfg);
}

void ConversationManager::setCustomSystemPrompt(const std::string& sys) {
    config_.custom_system_prompt = sys;
}

void ConversationManager::setIncludeRuntimeIdentity(bool enabled) {
    config_.include_runtime_identity = enabled;
}

std::string ConversationManager::trimCopy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string ConversationManager::effectiveSystemPrompt(const std::string& extra_summary) const {
    std::string sys = trimCopy(config_.custom_system_prompt);
    if (sys.empty()) {
        sys = defaultAssistantSystemPrompt();
    }
    if (config_.include_runtime_identity) {
        const std::string id = trimCopy(config_.runtime_identity_text);
        sys += "\n\n";
        sys += id.empty() ? defaultRuntimeIdentityText() : id;
    }
    const std::string merged_summary = !extra_summary.empty() ? extra_summary : evicted_summary_;
    if (!merged_summary.empty()) {
        sys += "\n\nEarlier conversation summary:\n" + merged_summary;
    }
    return sys;
}

void ConversationManager::addUserMessage(const std::string& text) {
    turns_.push_back({"user", text});
}

void ConversationManager::commitAssistantReply(const std::string& clean_answer) {
    // Defense-in-depth: strip any residual reasoning tags if a caller passed raw text.
    auto split = splitReasoning(clean_answer, false);
    const std::string final_text = trimCopy(split.answer);
    turns_.push_back({"assistant", final_text});
}

void ConversationManager::rollbackLastUserMessage() {
    if (!turns_.empty() && turns_.back().role == "user") {
        turns_.pop_back();
        recalled_.erase(turns_.size());
    }
}

void ConversationManager::reset() {
    turns_.clear();
    evicted_summary_.clear();
    evicted_ = 0;
    recalled_.clear();
}

void ConversationManager::setHistory(const std::vector<ChatMessage>& messages) {
    turns_.clear();
    evicted_summary_.clear();
    evicted_ = 0;
    recalled_.clear();
    turns_.reserve(messages.size());
    for (const auto& m : messages) {
        if (m.role == "assistant") {
            auto split = splitReasoning(m.content, false);
            turns_.push_back({"assistant", trimCopy(split.answer)});
        } else {
            turns_.push_back({m.role, m.content});
        }
    }
}

std::string ConversationManager::condenseTurns(const std::vector<ChatMessage>& evicted, size_t max_chars, size_t tail_chars) {
    // Deterministic compact bullet digest (zero extra model inference calls), newest turns first in line for the room.
    // What the user said weighs more than how it was answered.
    std::string out;
    size_t i = evicted.size();
    if (i > 0 && evicted[i - 1].role == "assistant" && evicted[i - 1].content.size() > tail_chars) {
        const std::string& answer = evicted[--i].content;
        size_t from = answer.size() - tail_chars;
        const size_t word = answer.find_first_of(" \n", from);
        if (word != std::string::npos && word < from + 40) from = word + 1;
        while (from < answer.size() && (static_cast<unsigned char>(answer[from]) & 0xC0) == 0x80) ++from;
        out = "- Assistant, a long answer that ended with: ..." + trimCopy(answer.substr(from));
        max_chars += out.size();
    }
    while (i-- > 0) {
        const bool assistant = evicted[i].role == "assistant";
        const size_t limit = assistant ? 100 : 240;
        std::string flat;
        for (char c : evicted[i].content) {
            const bool space = c == '\n' || c == '\r' || c == '\t' || c == ' ';
            if (!space) flat += c;
            else if (!flat.empty() && flat.back() != ' ') flat += ' ';
            if (flat.size() > limit) break;
        }
        const bool cut = flat.size() > limit;
        if (cut) {
            flat.resize(limit);
            trimIncompleteUtf8Tail(flat);
        }
        flat = trimCopy(flat);
        if (flat.empty()) continue;
        flat = std::string(assistant ? "- Assistant: " : "- User: ") + flat + (cut ? "..." : "");
        if (out.size() + flat.size() > max_chars) break;
        out = flat + (out.empty() ? "" : "\n") + out;
    }
    return out;
}

int ConversationManager::countTokens(const std::string& text, const TokenCounterFn& counter) const {
    if (counter) {
        int n = counter(text, profile_.parse_special);
        if (n >= 0) return n;
    }
    return estimateTokens(text);
}

std::string ConversationManager::recall(size_t start, size_t max_chars, const std::string& summary) const {
    if (start == 0 || turns_.back().role != "user") return "";
    std::string known = summary;
    for (const auto& [at, text] : recalled_) {
        if (at >= start) known += '\n' + text;
    }
    return recallPassages({turns_.begin(), turns_.begin() + static_cast<std::ptrdiff_t>(start)}, turns_.back().content, max_chars, known);
}

int ConversationManager::promptBudget() const {
    const int context = config_.context_tokens;
    const int reply = config_.max_output_tokens > 0 ? std::min(config_.max_output_tokens, context / 2) : std::min(context / 4, 2048);
    return std::max(64, context - reply - config_.safety_margin_tokens);
}

PreparedTurn ConversationManager::buildTurnPrompt(bool enable_thinking, TokenCounterFn counter, const std::string& begun) {
    const bool think = enable_thinking && begun.empty();
    PreparedTurn out;
    out.parse_special = profile_.parse_special;
    out.starts_in_reasoning = startsInReasoning(profile_, think);
    out.stop_sequences = profile_.stop_sequences;

    const int budget = promptBudget();
    const std::string reply = sanitizeControlTokens(begun, nullptr);
    std::string summary;
    const auto render = [&](size_t start, bool digest) {
        const auto first = turns_.begin() + static_cast<std::ptrdiff_t>(start);
        summary = digest ? condenseTurns({turns_.begin(), first}, static_cast<size_t>(std::clamp(budget / 2, 200, 2400)),
                                         static_cast<size_t>(std::clamp(budget, 200, 1600))) : "";
        std::vector<ChatMessage> shown(first, turns_.end());
        for (const auto& [at, text] : recalled_) {
            if (at >= start && at < turns_.size() && !text.empty()) {
                shown[at - start].content = "(What we said about this earlier in this conversation:\n" + text + ")\n\n" + shown[at - start].content;
            }
        }
        out.prompt = renderConversation(profile_, effectiveSystemPrompt(summary), shown, think) + reply;
        out.estimated_prompt_tokens = countTokens(out.prompt, counter);
    };
    // An exchange is a question and what was answered.
    const auto nextExchange = [&](size_t i) {
        for (++i; i < turns_.size() && turns_[i].role != "user";) ++i;
        return i;
    };

    size_t start = std::min(evicted_, turns_.empty() ? 0 : turns_.size() - 1);
    const size_t before = start;
    render(start, true);
    // Once something has to go, make room for a few more turns, but keep the newest exchange if it fits.
    while (out.estimated_prompt_tokens > (start == before ? budget : budget / 4 * 3)) {
        const size_t next = nextExchange(start);
        if (next >= turns_.size() || (out.estimated_prompt_tokens <= budget && nextExchange(next) >= turns_.size())) break;
        start = next;
        render(start, true);
    }
    const bool digest = out.estimated_prompt_tokens <= budget || start == 0;
    if (!digest) render(start, false);

    // Details that the summary has lost, if the newest message is about them. Looked up once, when it is new.
    recalled_.erase(recalled_.begin(), recalled_.lower_bound(start));
    if (digest && start > 0 && !recalled_.count(turns_.size() - 1)) {
        const auto without = out;
        recalled_[turns_.size() - 1] = recall(start, static_cast<size_t>(std::clamp(budget / 2, 200, 1600)), summary);
        render(start, true);
        // It may take a little of what is kept free for the reply: before the next message, older turns make room.
        if (out.estimated_prompt_tokens > budget + (config_.context_tokens - budget) / 4) {
            out = without;
            recalled_[turns_.size() - 1].clear();
        }
    }

    evicted_ = start;
    out.turns_evicted = static_cast<int>(start);
    out.newly_evicted = static_cast<int>(start - before);
    out.fits = out.estimated_prompt_tokens + std::min(64, config_.context_tokens / 8) <= config_.context_tokens;
    return out;
}

} // namespace generation
} // namespace agr
