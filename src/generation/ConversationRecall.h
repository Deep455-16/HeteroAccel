// src/generation/ConversationRecall.h
// Finds what was said earlier about a question, for conversations that have outgrown the context.
//
// It compares words, without a model: what shares rare words with the question comes back as it was written. Words in
// every second passage count little, so it needs no list of a language's common words beyond the shortest ones.
#pragma once

#include "generation/ModelChatAdapter.h"

#include <string>
#include <vector>

namespace agr {
namespace generation {

/// Passages of `earlier` that fit `question`, in the order they were said, one "- User: …" or "- Assistant: …" each.
/// Empty if nothing fits well enough. `known`: text the model sees anyway; passages in it are not repeated.
std::string recallPassages(const std::vector<ChatMessage>& earlier, const std::string& question, size_t max_chars, const std::string& known = "");

} // namespace generation
} // namespace agr
