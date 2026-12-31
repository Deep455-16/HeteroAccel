// src/generation/ConversationManager.h
// Shared model-agnostic conversation manager (portable C++17).
//
// Responsibilities:
//   - System instruction management with strictly optional runtime identity
//     context (OFF by default so generic/API sessions stay isolated).
//   - Multi-turn history storage with clean assistant-reply commits (strips
//     residual reasoning blocks so history cannot be contaminated).
//   - Context-window budgeting with deterministic, zero-inference-overhead
//     rolling summary of evicted older turns.

#pragma once

#include "generation/ModelChatAdapter.h"

#include <functional>
#include <string>
#include <vector>

namespace agr {
namespace generation {

struct ConversationConfig {
    int context_tokens = 2048;
    int max_output_tokens = 1024;
    int safety_margin_tokens = 64;
    std::string custom_system_prompt;     ///< Empty => default concise assistant instruction
    bool include_runtime_identity = false; ///< Strictly OFF by default for session isolation
    std::string runtime_identity_text;    ///< Empty => default HydroXL runtime note when enabled
};

struct PreparedTurn {
    std::string prompt;
    bool parse_special = false;
    bool starts_in_reasoning = false;
    std::vector<std::string> stop_sequences;
    int estimated_prompt_tokens = 0;
    int turns_evicted = 0;
};

using TokenCounterFn = std::function<int(const std::string& text, bool parse_special)>;

/// Concise, model-agnostic default assistant system instruction.
const char* defaultAssistantSystemPrompt() noexcept;

/// Concise factual HydroXL runtime identity note (only included when opted in).
const char* defaultRuntimeIdentityText() noexcept;

class ConversationManager {
public:
    ConversationManager() = default;
    ConversationManager(ModelChatProfile profile, ConversationConfig cfg);

    void setProfile(ModelChatProfile profile);
    void setConfig(ConversationConfig cfg);
    void setCustomSystemPrompt(const std::string& sys);
    void setIncludeRuntimeIdentity(bool enabled);

    const ModelChatProfile& profile() const noexcept { return profile_; }
    const ConversationConfig& config() const noexcept { return config_; }
    const std::vector<ChatMessage>& history() const noexcept { return turns_; }
    const std::string& evictedSummary() const noexcept { return evicted_summary_; }

    /// Effective system prompt combining base instruction, optional isolated
    /// runtime identity, and any rolling summary of evicted early turns.
    std::string effectiveSystemPrompt(const std::string& extra_summary = "") const;

    void addUserMessage(const std::string& text);
    /// Commit a clean visible assistant reply (residual reasoning tags stripped).
    void commitAssistantReply(const std::string& clean_answer);
    void rollbackLastUserMessage();
    void reset();
    void setHistory(const std::vector<ChatMessage>& messages);

    /// Render the current conversation within the configured token budget.
    PreparedTurn buildTurnPrompt(bool enable_thinking, TokenCounterFn counter = nullptr) const;

private:
    static std::string trimCopy(const std::string& s);
    static std::string condenseTurns(const std::vector<ChatMessage>& evicted);
    int countTokens(const std::string& text, const TokenCounterFn& counter) const;

    ModelChatProfile profile_;
    ConversationConfig config_;
    std::vector<ChatMessage> turns_;
    std::string evicted_summary_;
};

} // namespace generation
} // namespace agr
