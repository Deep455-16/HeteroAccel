// src/compat/CapabilityRegistry.h
// Phase 34: code-owned model/format capability registry.
//
// The registry is the single source of truth for which GGUF architectures and
// GGML quantization types each engine supports, and at WHICH evidence level.
// Documentation (docs/COMPATIBILITY_MATRIX.md) is generated from it and a test
// fails when the committed file drifts from the registry.
//
// Levels are deliberately distinct:
//   RECOGNIZED            the name/type is known; nothing is promised.
//   LOADABLE              header validates and weights decode; reference-tested
//                         decoder or loader, but no end-to-end generation test.
//   GENERATES_CORRECTLY   a named test loads the pair and generates finite,
//                         valid output (and, where noted, matches llama.cpp).
//   PERFORMANCE_VALIDATED a recorded benchmark exists for the exact pair.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace agr {
namespace compat {

enum class SupportLevel : int {
    UNSUPPORTED           = 0,
    RECOGNIZED            = 1,
    LOADABLE              = 2,
    GENERATES_CORRECTLY   = 3,
    PERFORMANCE_VALIDATED = 4,
};

const char* toString(SupportLevel level) noexcept;

struct EngineSupport {
    SupportLevel level = SupportLevel::UNSUPPORTED;
    /// CTest target names (start with "test_") or repo-relative file paths.
    std::vector<std::string> evidence;
    std::string note;
};

struct ArchEntry {
    std::string name;                    ///< canonical family name
    std::vector<std::string> aliases;    ///< every accepted general.architecture
    std::string display;
    std::string chat_family;             ///< "chatml" (native template) | "plain"
    std::vector<std::string> tokenizers; ///< accepted tokenizer.ggml.model values
    std::string rope;
    std::string ffn;
    EngineSupport hydroxl_cpu;
    EngineSupport hydroxl_vulkan;
    EngineSupport hydroxl_metal;
    EngineSupport llamacpp;
};

struct QuantEntry {
    uint32_t    ggml_id = 0;
    std::string name;
    uint32_t    block_size  = 0;
    uint32_t    block_bytes = 0;
    EngineSupport hydroxl_cpu;
    EngineSupport hydroxl_vulkan;
    EngineSupport hydroxl_metal;
    EngineSupport llamacpp;
};

/// HydroXL-CPU level for one architecture x tensor-type pair.
struct PairEntry {
    std::string arch;   ///< canonical family name
    uint32_t    ggml_id = 0;
    std::string quant;
    SupportLevel level = SupportLevel::UNSUPPORTED;
    std::vector<std::string> evidence;
    std::string note;
};

class CapabilityRegistry {
public:
    static const CapabilityRegistry& instance();

    const std::vector<ArchEntry>&  archs()  const { return archs_; }
    const std::vector<QuantEntry>& quants() const { return quants_; }
    const std::vector<PairEntry>&  pairs()  const { return pairs_; }

    /// Lookup by any general.architecture alias. nullptr when unknown.
    const ArchEntry*  findArch(const std::string& gguf_arch) const;
    const QuantEntry* findQuant(uint32_t ggml_id) const;
    const PairEntry*  findPair(const std::string& gguf_arch, uint32_t ggml_id) const;

    /// Every evidence string referenced anywhere in the registry (deduplicated, sorted).
    std::vector<std::string> allEvidence() const;

    /// Deterministic renderers (LF line endings, no timestamps).
    std::string renderMarkdown() const;
    std::string renderJson() const;

private:
    CapabilityRegistry();
    std::vector<ArchEntry>  archs_;
    std::vector<QuantEntry> quants_;
    std::vector<PairEntry>  pairs_;
};

} // namespace compat
} // namespace agr
