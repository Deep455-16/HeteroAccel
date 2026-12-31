// src/generation/ModelChatAdapter.h
// Universal model-agnostic chat template adapter (portable C++17).
//
// Auto-detects the native prompt format, special-token handling, reasoning
// delimiters, and turn-boundary stop sequences from GGUF metadata
// (`general.architecture` and `tokenizer.chat_template`).

#pragma once

#include <string>
#include <vector>

namespace agr {
namespace generation {

enum class ChatFormat {
    AUTO,
    CHATML,
    LLAMA3,
    MISTRAL,
    GEMMA,
    DEEPSEEK,
    PHI3,
    RAW_FALLBACK,
};

struct ChatMessage {
    std::string role;    ///< "system" | "user" | "assistant"
    std::string content;
};

struct ModelChatProfile {
    ChatFormat format = ChatFormat::RAW_FALLBACK;
    std::string format_name = "raw";
    bool parse_special = false;
    bool supports_thinking = false;
    std::string reasoning_open;
    std::string reasoning_close;
    std::vector<std::string> stop_sequences;
};

/// Detect the appropriate native chat profile for a model.
///
/// `mode_override`:
///   - "auto" (default): inspect `gguf_chat_template` first, then known chat
///     architectures; fall back to `RAW_FALLBACK` for unknown base models.
///   - "chat": force structured chat formatting (defaults to CHATML if unknown).
///   - "raw":  force plain unformatted text with conservative role-header stops.
ModelChatProfile detectModelChatProfile(const std::string& arch,
                                          const std::string& gguf_chat_template,
                                          const std::string& mode_override = "auto");

/// True when the generation prompt opens a reasoning block directly, so the
/// streaming parser must start inside reasoning mode.
bool startsInReasoning(const ModelChatProfile& profile, bool enable_thinking);

/// Render a full multi-turn conversation using the model's native format.
/// Untrusted user/assistant content is sanitized of control tokens to prevent
/// forged role boundaries.
std::string renderConversation(const ModelChatProfile& profile,
                               const std::string& system_prompt,
                               const std::vector<ChatMessage>& history,
                               bool enable_thinking);

} // namespace generation
} // namespace agr
