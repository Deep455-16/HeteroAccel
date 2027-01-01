// src/hydroxl/HydroXLTokenizer.h
// Phase 19 / Phase 27: Universal BPE tokenizer for HydroXL.
//
// Supports both GGUF tokenizer families used across supported architectures:
//   1. "gpt2"  — Byte-level BPE with explicit merge ranks (Qwen2/Qwen2.5, Llama 3, Mistral v3)
//   2. "llama" — SentencePiece BPE with token scores, '▁' (U+2581) whitespace
//                normalization, and <0xXX> byte fallback (Llama 1/2, Mistral, Phi-3, Gemma 1/2)
//
// Does NOT depend on the llama.cpp tokenizer at any point.

#pragma once

#include "hydroxl/HydroXLTypes.h"
#include "hydroxl/GGUFLoader.h"

#include <array>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace agr {
namespace hydroxl {

enum class TokenizerType : uint32_t {
    GPT2  = 0, ///< Byte-level BPE (tokenizer.ggml.model = "gpt2")
    LLAMA = 1, ///< SentencePiece BPE (tokenizer.ggml.model = "llama")
};

/// Pre-tokenizer regex family (from GGUF tokenizer.ggml.pre).
enum class PreTokenizerType : uint32_t {
    LLAMA3_DEFAULT = 0, ///< \p{N}{1,3} (llama3, llama-bpe, deepseek3, glm4, legacy default)
    QWEN2          = 1, ///< \p{N} single-digit split (qwen2, qwen35, deepseek-r1-qwen, stablelm2, megrez)
    GPT2           = 2, ///<  ?\p{N}+ and  ?\p{L}+ (gpt-2, gpt2, mpt, olmo, jais)
};

class HydroXLTokenizer {
public:
    HydroXLTokenizer() = default;

    // Non-copyable (large vocab maps)
    HydroXLTokenizer(const HydroXLTokenizer&) = delete;
    HydroXLTokenizer& operator=(const HydroXLTokenizer&) = delete;
    HydroXLTokenizer(HydroXLTokenizer&&) = default;

    /// Build the tokenizer from a GGUF file.
    /// Returns false if required metadata is missing or the tokenizer
    /// family is unsupported.
    bool loadFromGGUF(GGUFLoader& gguf);

    bool isLoaded() const { return loaded_; }

    TokenizerType tokenizerType() const { return tok_type_; }
    PreTokenizerType preTokenizerType() const { return pre_tok_type_; }
    const std::string& preTokenizerName() const { return pre_tokenizer_name_; }
    const std::string& chatTemplate() const { return chat_template_; }
    bool hasChatTemplate() const { return !chat_template_.empty(); }
    uint32_t vocabSize() const { return static_cast<uint32_t>(vocab_.size()); }
    TokenID  bosToken()  const { return bos_id_; }
    TokenID  eosToken()  const { return eos_id_; }
    TokenID  eotToken()  const { return eot_id_; }
    TokenID  unkToken()  const { return unk_id_; }

    /// Whether this tokenizer prepends BOS on encode.
    bool addsBos() const { return add_bos_; }

    /// Whether this SentencePiece tokenizer prepends a leading space.
    bool addsSpacePrefix() const { return add_space_prefix_; }

    /// Encode a UTF-8 string to a sequence of token IDs.
    /// Prepends BOS token if add_bos=true.
    /// With parse_special=true (GPT-2/BPE tokenizers only), literal control
    /// markers such as <|im_start|> are emitted as their single special token
    /// ids instead of being split into ordinary byte-level pieces. Callers must
    /// sanitize untrusted text first (see generation::sanitizeControlTokens).
    std::vector<TokenID> encode(const std::string& text, bool add_bos = true,
                                bool parse_special = false) const;

    /// True when `id` ends generation: the model EOS plus end-of-turn control
    /// tokens (<|im_end|>, <|endoftext|>, <|eot_id|>, <end_of_turn>, ...).
    bool isEndOfGeneration(TokenID id) const;

    /// The id of a control token like "<|im_start|>", which never shows up in decoded text. TOKEN_INVALID if `text` is none.
    TokenID controlToken(const std::string& text) const;

    /// Decode a sequence of token IDs to a UTF-8 string.
    std::string decode(const std::vector<TokenID>& ids, bool skip_special = true) const;

    /// Decode a single token ID. Returns empty string for invalid IDs.
    std::string decodeToken(TokenID id) const;

    /// Stateful streaming token decoder: appends the raw decoded bytes of `id`
    /// to `pending_utf8` and returns only complete UTF-8 codepoints. Any trailing
    /// incomplete multibyte UTF-8 sequence remains buffered in `pending_utf8`
    /// until continuation bytes arrive in subsequent tokens.
    std::string decodeTokenStreaming(TokenID id,
                                     std::string& pending_utf8,
                                     bool skip_special = true) const;

    std::string lastError() const { return last_error_; }

private:
    // Build the GPT-2 byte<->unicode mapping tables.
    void buildByteTables();

    // Split text into pre-tokenization pieces (GPT-2 / Qwen2 rules).
    std::vector<std::string> preTokenize(const std::string& text) const;

    // GPT-2 byte-level BPE on one pre-token piece.
    std::vector<TokenID> bpe(const std::string& piece) const;

    // SentencePiece BPE ("llama" model) on a plain text segment.
    std::vector<TokenID> encodeSentencePiece(const std::string& text,
                                             bool prepend_space = true) const;

    // Decode a single SentencePiece token string (<0xXX> or ▁ replacement).
    std::string decodeSentencePieceToken(const std::string& raw_tok) const;

    // Look up a string in the vocabulary -> token ID (or TOKEN_INVALID)
    TokenID tokenToId(const std::string& s) const;

    bool loaded_ = false;
    TokenizerType tok_type_ = TokenizerType::GPT2;
    PreTokenizerType pre_tok_type_ = PreTokenizerType::LLAMA3_DEFAULT;
    std::string pre_tokenizer_name_;
    std::string chat_template_;
    bool add_bos_ = false;
    bool add_space_prefix_ = true;
    bool ignore_merges_ = false;

    std::vector<std::string> vocab_;            ///< vocab_[id] -> token text
    std::unordered_map<std::string, TokenID> str_to_id_; ///< Reverse lookup

    // GPT-2: merge_rank_["a b"] = rank (lower = merged earlier)
    std::unordered_map<std::string, int> merge_rank_;

    // SentencePiece ("llama"): per-token merge priority score (higher = merged earlier)
    std::vector<float> scores_;
    std::array<TokenID, 256> byte_fallback_ids_{};

    std::vector<int> token_type_;   ///< 1=normal 2=unknown 3=control 4=user 5=unused 6=byte

    // GPT-2 byte-level mapping: byte -> unicode char (as UTF-8 string)
    std::array<std::string, 256> byte_to_unicode_;
    // Reverse: unicode char (UTF-8) -> byte
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;
    bool byte_tables_built_ = false;

    TokenID bos_id_ = 151643;
    TokenID eos_id_ = 151645;
    TokenID eot_id_ = TOKEN_INVALID;
    TokenID eom_id_ = TOKEN_INVALID;
    TokenID unk_id_ = TOKEN_INVALID;

    // Phase 33: literal special-token strings (control/user-defined) used when
    // encoding with parse_special, longest first; and the end-of-generation set.
    std::vector<std::pair<std::string, TokenID>> special_pieces_;
    std::unordered_set<TokenID> eog_ids_;
    void buildSpecialTables();

    // Byte-level BPE of a plain text segment (no BOS, no special parsing).
    std::vector<TokenID> encodePlainBpe(const std::string& text) const;

    mutable std::string last_error_;
};

} // namespace hydroxl
} // namespace agr
