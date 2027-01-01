// src/compat/ModelValidator.h
// Phase 34: header-only GGUF validation that runs BEFORE any weight allocation.
//
// validateModelFile() only reads the GGUF header, metadata and tensor
// descriptors (via hydroxl::GGUFLoader). It never loads or dequantizes tensor
// data, so unsupported or corrupt models are rejected cheaply with an
// actionable remediation message.

#pragma once

#include "compat/CapabilityRegistry.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace agr {
namespace compat {

enum class Severity { INFO, WARNING, ERR };

const char* toString(Severity s) noexcept;

struct Issue {
    std::string code;         ///< stable machine-readable code, e.g. TENSOR_TRUNCATED
    Severity    severity = Severity::INFO;
    /// Which engines the issue blocks: "file" (all), "hydroxl", "llamacpp".
    std::string scope = "file";
    std::string message;
    std::string remediation;
};

struct EngineVerdict {
    std::string engine;       ///< hydroxl_cpu | hydroxl_vulkan | llamacpp
    bool        usable = false;
    SupportLevel level = SupportLevel::UNSUPPORTED;
    std::string reason;
};

struct ModelInfo {
    std::string architecture;
    std::string tokenizer_model;
    std::string chat_family;
    uint64_t file_size_bytes = 0;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t n_ff = 0;
    uint32_t context_length = 0;
    uint32_t vocab_size = 0;
    uint64_t n_tensors = 0;
    std::map<std::string, uint32_t> quant_histogram;  ///< tensor type name -> tensor count
};

struct ValidateOptions {
    uint32_t requested_ctx = 0;          ///< 0 = not checked
    uint64_t available_ram_bytes = 0;    ///< 0 = memory not checked (injectable for tests)
    bool     probe_llamacpp = false;     ///< vocab-only llama.cpp load as an extra signal
};

struct ValidationReport {
    std::string path;
    ModelInfo info;
    std::vector<Issue> issues;
    std::vector<EngineVerdict> engines;
    uint64_t estimated_hydroxl_bytes = 0;
    /// MoE only: bytes that must stay resident when expert weights are paged (0 = not applicable).
    uint64_t estimated_hydroxl_min_bytes = 0;
    uint64_t estimated_llamacpp_bytes = 0;
    /// Numbers in the KV cache per token of context. HydroXL CPU stores 4 bytes each, the others 2.
    uint64_t kv_values_per_token = 0;

    bool hasErrors() const;
    /// First ERR issue whose scope is "file" or matches `scope` ("" = any scope).
    const Issue* firstError(const std::string& scope = "") const;
    const EngineVerdict* verdict(const std::string& engine) const;
    bool usableBy(const std::string& engine) const;

    std::string toJson() const;
    std::string toText() const;
};

ValidationReport validateModelFile(const std::string& path, const ValidateOptions& opt = {});

/// Preflight for engine adapters. Returns an empty string when the model may be
/// handed to the engine, otherwise a one-line message of the form
/// "Model preflight failed [CODE]: <message> Remediation: <text>".
/// `hydroxl` selects HydroXL-scoped errors; false selects llama.cpp-scoped errors.
std::string preflightError(const std::string& path, bool hydroxl);

} // namespace compat
} // namespace agr
