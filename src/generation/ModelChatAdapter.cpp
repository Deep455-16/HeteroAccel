// src/generation/ModelChatAdapter.cpp
#include "generation/ModelChatAdapter.h"
#include "generation/PromptTemplates.h"

#include <algorithm>
#include <cctype>

namespace agr {
namespace generation {

namespace {

std::string lowerCopy(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string normalizeRole(const std::string& role) {
    const std::string r = lowerCopy(role);
    if (r == "system" || r == "developer") return "system";
    if (r == "assistant" || r == "model" || r == "ai") return "assistant";
    return "user";
}

bool hasSubstr(const std::string& hay, const char* needle) {
    return hay.find(needle) != std::string::npos;
}

void applyProfileDefaults(ModelChatProfile& p, ChatFormat fmt, bool tpl_has_think,
                          bool tpl_has_bracket_think, const std::string& arch_low) {
    p.format = fmt;
    p.supports_thinking = false;
    p.reasoning_open.clear();
    p.reasoning_close.clear();
    p.stop_sequences.clear();

    const bool arch_thinks = (arch_low == "qwen3" || arch_low == "qwen3moe" ||
                              arch_low.find("deepseek-r1") != std::string::npos ||
                              arch_low.find("r1") != std::string::npos);

    switch (fmt) {
        case ChatFormat::CHATML:
            p.format_name = "chatml";
            p.parse_special = true;
            p.stop_sequences = {"<|im_end|>", "<|im_start|>", "<|endoftext|>"};
            if (tpl_has_think || arch_thinks) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::LLAMA3:
            p.format_name = "llama3";
            p.parse_special = true;
            p.stop_sequences = {"<|eot_id|>", "<|start_header_id|>", "<|end_of_text|>"};
            if (tpl_has_think) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::MISTRAL:
            p.format_name = "mistral";
            p.parse_special = true;
            p.stop_sequences = {"</s>", "[INST]", "[/INST]"};
            if (tpl_has_bracket_think) {
                p.supports_thinking = true;
                p.reasoning_open = "[THINK]";
                p.reasoning_close = "[/THINK]";
            } else if (tpl_has_think) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::GEMMA:
            p.format_name = "gemma";
            p.parse_special = true;
            p.stop_sequences = {"<end_of_turn>", "<start_of_turn>"};
            if (tpl_has_think) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::DEEPSEEK:
            p.format_name = "deepseek";
            p.parse_special = true;
            p.stop_sequences = {"<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"};
            if (tpl_has_think || arch_thinks) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::PHI3:
            p.format_name = "phi3";
            p.parse_special = true;
            p.stop_sequences = {"<|end|>", "<|user|>", "<|endoftext|>"};
            if (tpl_has_think) {
                p.supports_thinking = true;
                p.reasoning_open = "<think>";
                p.reasoning_close = "</think>";
            }
            break;
        case ChatFormat::AUTO:
        case ChatFormat::RAW_FALLBACK:
        default:
            p.format = ChatFormat::RAW_FALLBACK;
            p.format_name = "raw";
            p.parse_special = false;
            p.stop_sequences = {"\nUser:", "\nHuman:", "\nSystem:"};
            break;
    }
}

std::string sanitizeTurn(const std::string& s) {
    return sanitizeControlTokens(s, nullptr);
}

} // namespace

ModelChatProfile detectModelChatProfile(const std::string& arch,
                                          const std::string& gguf_chat_template,
                                          const std::string& mode_override) {
    ModelChatProfile profile;
    const std::string mode = lowerCopy(mode_override.empty() ? "auto" : mode_override);
    const std::string a = lowerCopy(arch);

    if (mode == "raw") {
        applyProfileDefaults(profile, ChatFormat::RAW_FALLBACK, false, false, a);
        return profile;
    }

    const bool tpl_has_think = hasSubstr(gguf_chat_template, "<think>");
    const bool tpl_has_bracket_think = hasSubstr(gguf_chat_template, "[THINK]");

    // 1. Inspect embedded GGUF tokenizer.chat_template first (most authoritative).
    if (!gguf_chat_template.empty()) {
        if (hasSubstr(gguf_chat_template, "<|im_start|>")) {
            applyProfileDefaults(profile, ChatFormat::CHATML, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
        if (hasSubstr(gguf_chat_template, "<|start_header_id|>")) {
            applyProfileDefaults(profile, ChatFormat::LLAMA3, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
        if (hasSubstr(gguf_chat_template, "<｜User｜>") ||
            hasSubstr(gguf_chat_template, "<｜Assistant｜>")) {
            applyProfileDefaults(profile, ChatFormat::DEEPSEEK, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
        if (hasSubstr(gguf_chat_template, "<start_of_turn>")) {
            applyProfileDefaults(profile, ChatFormat::GEMMA, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
        if (hasSubstr(gguf_chat_template, "<|user|>") &&
            hasSubstr(gguf_chat_template, "<|end|>")) {
            applyProfileDefaults(profile, ChatFormat::PHI3, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
        if (hasSubstr(gguf_chat_template, "[INST]")) {
            applyProfileDefaults(profile, ChatFormat::MISTRAL, tpl_has_think, tpl_has_bracket_think, a);
            return profile;
        }
    }

    // 2. Fallback to known architecture family.
    if (a == "qwen2" || a == "qwen2_vl" || a == "qwen3" || a == "qwen3moe" || a == "qwen35") {
        applyProfileDefaults(profile, ChatFormat::CHATML, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }
    if (a == "gemma" || a == "gemma2" || a == "gemma3") {
        applyProfileDefaults(profile, ChatFormat::GEMMA, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }
    if (a == "phi3" || a == "phi4") {
        applyProfileDefaults(profile, ChatFormat::PHI3, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }
    if (a == "mistral" || a == "mistral3" || a == "mixtral") {
        applyProfileDefaults(profile, ChatFormat::MISTRAL, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }
    if (a == "deepseek" || a == "deepseek2" || a == "deepseek3") {
        applyProfileDefaults(profile, ChatFormat::DEEPSEEK, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }
    if (a == "llama" && mode == "chat") {
        applyProfileDefaults(profile, ChatFormat::LLAMA3, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }

    // 3. Explicit "chat" mode on an unknown architecture defaults to ChatML.
    if (mode == "chat") {
        applyProfileDefaults(profile, ChatFormat::CHATML, tpl_has_think, tpl_has_bracket_think, a);
        return profile;
    }

    // 4. Auto mode on an unknown/base model with no template safely falls back to raw.
    applyProfileDefaults(profile, ChatFormat::RAW_FALLBACK, false, false, a);
    return profile;
}

bool startsInReasoning(const ModelChatProfile& profile, bool enable_thinking) {
    if (!profile.supports_thinking || !enable_thinking) return false;
    return profile.format == ChatFormat::CHATML || profile.format == ChatFormat::DEEPSEEK;
}

std::string renderConversation(const ModelChatProfile& profile,
                               const std::string& system_prompt,
                               const std::vector<ChatMessage>& history,
                               bool enable_thinking) {
    // Separate optional leading system messages inside history from dialog turns.
    std::string sys = sanitizeTurn(system_prompt);
    std::vector<ChatMessage> turns;
    turns.reserve(history.size());
    for (const auto& m : history) {
        const std::string r = normalizeRole(m.role);
        const std::string c = sanitizeTurn(m.content);
        if (r == "system") {
            if (!c.empty()) {
                if (!sys.empty()) sys += "\n\n";
                sys += c;
            }
            continue;
        }
        turns.push_back({r, c});
    }

    std::string out;
    switch (profile.format) {
        case ChatFormat::CHATML: {
            if (!sys.empty()) {
                out += "<|im_start|>system\n" + sys + "<|im_end|>\n";
            }
            for (const auto& m : turns) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            out += "<|im_start|>assistant\n";
            if (profile.supports_thinking) {
                out += enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
            }
            return out;
        }

        case ChatFormat::LLAMA3: {
            out += "<|begin_of_text|>";
            if (!sys.empty()) {
                out += "<|start_header_id|>system<|end_header_id|>\n\n" + sys + "<|eot_id|>";
            }
            for (const auto& m : turns) {
                out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            return out;
        }

        case ChatFormat::MISTRAL: {
            bool merged_sys = false;
            size_t i = 0;
            while (i < turns.size()) {
                if (turns[i].role == "user") {
                    std::string body = turns[i].content;
                    if (!merged_sys && !sys.empty()) {
                        body = sys + "\n\n" + body;
                        merged_sys = true;
                    }
                    out += "[INST] " + body + " [/INST]";
                    if (i + 1 < turns.size() && turns[i + 1].role == "assistant") {
                        out += turns[i + 1].content + "</s>";
                        i += 2;
                        continue;
                    }
                    ++i;
                } else {
                    out += turns[i].content + "</s>";
                    ++i;
                }
            }
            if (!merged_sys && !sys.empty()) {
                out = "[INST] " + sys + " [/INST]" + out;
            }
            return out;
        }

        case ChatFormat::GEMMA: {
            bool merged_sys = false;
            for (const auto& m : turns) {
                if (m.role == "user") {
                    std::string body = m.content;
                    if (!merged_sys && !sys.empty()) {
                        body = sys + "\n\n" + body;
                        merged_sys = true;
                    }
                    out += "<start_of_turn>user\n" + body + "<end_of_turn>\n";
                } else {
                    out += "<start_of_turn>model\n" + m.content + "<end_of_turn>\n";
                }
            }
            out += "<start_of_turn>model\n";
            return out;
        }

        case ChatFormat::DEEPSEEK: {
            out += "<｜begin▁of▁sentence｜>";
            if (!sys.empty()) {
                out += sys;
            }
            for (const auto& m : turns) {
                if (m.role == "user") {
                    out += "<｜User｜>" + m.content;
                } else {
                    out += "<｜Assistant｜>" + m.content + "<｜end▁of▁sentence｜>";
                }
            }
            out += "<｜Assistant｜>";
            if (profile.supports_thinking && enable_thinking) {
                out += "<think>\n";
            }
            return out;
        }

        case ChatFormat::PHI3: {
            if (!sys.empty()) {
                out += "<|system|>\n" + sys + "<|end|>\n";
            }
            for (const auto& m : turns) {
                out += (m.role == "assistant" ? "<|assistant|>\n" : "<|user|>\n");
                out += m.content + "<|end|>\n";
            }
            out += "<|assistant|>\n";
            return out;
        }

        case ChatFormat::AUTO:
        case ChatFormat::RAW_FALLBACK:
        default: {
            if (!sys.empty()) {
                out += sys + "\n\n";
            }
            if (turns.size() == 1 && turns[0].role == "user" && sys.empty()) {
                return turns[0].content;
            }
            for (const auto& m : turns) {
                out += (m.role == "assistant" ? "Assistant: " : "User: ") + m.content + "\n";
            }
            out += "Assistant:";
            return out;
        }
    }
}

} // namespace generation
} // namespace agr
