// src/generation/ConversationManager.cpp
#include "generation/ConversationManager.h"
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
    }
}

void ConversationManager::reset() {
    turns_.clear();
    evicted_summary_.clear();
}

void ConversationManager::setHistory(const std::vector<ChatMessage>& messages) {
    turns_.clear();
    evicted_summary_.clear();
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

std::string ConversationManager::condenseTurns(const std::vector<ChatMessage>& evicted) {
    if (evicted.empty()) return "";
    // Deterministic compact bullet digest (zero extra model inference calls).
    constexpr size_t kMaxSnippet = 100;
    constexpr size_t kMaxBullets = 12;
    size_t start = evicted.size() > kMaxBullets ? evicted.size() - kMaxBullets : 0;
    std::ostringstream oss;
    for (size_t i = start; i < evicted.size(); ++i) {
        std::string flat;
        flat.reserve(std::min(evicted[i].content.size(), kMaxSnippet + 8));
        bool last_sp = false;
        for (char c : evicted[i].content) {
            if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
                if (!last_sp && !flat.empty()) {
                    flat.push_back(' ');
                    last_sp = true;
                }
            } else {
                flat.push_back(c);
                last_sp = false;
            }
            if (flat.size() >= kMaxSnippet) break;
        }
        flat = trimCopy(flat);
        if (flat.empty()) continue;
        if (evicted[i].content.size() > kMaxSnippet) flat += "...";
        oss << "- " << (evicted[i].role == "assistant" ? "Assistant" : "User")
            << ": " << flat << "\n";
    }
    std::string out = oss.str();
    if (!out.empty() && out.back() == '\n') out.pop_back();
    return out;
}

int ConversationManager::countTokens(const std::string& text, const TokenCounterFn& counter) const {
    if (counter) {
        int n = counter(text, profile_.parse_special);
        if (n >= 0) return n;
    }
    return estimateTokens(text);
}

PreparedTurn ConversationManager::buildTurnPrompt(bool enable_thinking,
                                                  TokenCounterFn counter) const {
    PreparedTurn out;
    out.parse_special = profile_.parse_special;
    out.starts_in_reasoning = startsInReasoning(profile_, enable_thinking);
    out.stop_sequences = profile_.stop_sequences;

    const int budget = std::max(
        64, config_.context_tokens - config_.max_output_tokens - config_.safety_margin_tokens);

    // Try rendering full history first.
    const std::string base_sys = effectiveSystemPrompt();
    std::string rendered = renderConversation(profile_, base_sys, turns_, enable_thinking);
    int tok_count = countTokens(rendered, counter);
    if (tok_count <= budget || turns_.size() <= 1) {
        out.prompt = std::move(rendered);
        out.estimated_prompt_tokens = tok_count;
        out.turns_evicted = 0;
        return out;
    }

    // Evict oldest turns while keeping at least the latest user turn.
    std::vector<ChatMessage> evicted;
    std::vector<ChatMessage> kept = turns_;
    while (kept.size() > 1) {
        evicted.push_back(kept.front());
        kept.erase(kept.begin());
        const std::string digest = condenseTurns(evicted);
        const std::string sys_with_digest = effectiveSystemPrompt(digest);
        rendered = renderConversation(profile_, sys_with_digest, kept, enable_thinking);
        tok_count = countTokens(rendered, counter);
        if (tok_count <= budget) {
            break;
        }
    }

    // If still slightly over budget with a long digest, drop digest and keep newest turn(s).
    if (tok_count > budget) {
        rendered = renderConversation(profile_, effectiveSystemPrompt(""), kept, enable_thinking);
        tok_count = countTokens(rendered, counter);
    }

    out.prompt = std::move(rendered);
    out.estimated_prompt_tokens = tok_count;
    out.turns_evicted = static_cast<int>(evicted.size());
    return out;
}

} // namespace generation
} // namespace agr
