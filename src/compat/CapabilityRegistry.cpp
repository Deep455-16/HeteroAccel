// src/compat/CapabilityRegistry.cpp
#include "compat/CapabilityRegistry.h"

#include "hydroxl/ArchRegistry.h"
#include "hydroxl/HydroXLTypes.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <sstream>

namespace agr {
namespace compat {

namespace {

using SL = SupportLevel;

const char* const kEvArch      = "test_p27_architectures";
const char* const kEvQuantDec  = "test_p27_quant_decoders";
const char* const kEvQuantRef  = "test_p19_dequant_ref";
const char* const kEvP34       = "test_p34_model_compat";
const char* const kEvRealEquiv = "test_p29_real_model_equiv";
const char* const kEvVulkan    = "test_p22_vulkan_engine";
const char* const kEvMetal     = "test_p36_metal_backend";
const char* const kEvGate      = "test_p32_release_validation";
const char* const kEvP37       = "test_p37_qwen3_moe_and_scalability";
const char* const kEvParity    = "test_arch_parity";
const char* const kEvBench     = "docs/benchmarks/p29_after_i5-1235U_IrisXe.json";

EngineSupport make(SL level, std::vector<std::string> evidence, std::string note = "") {
    EngineSupport e;
    e.level = level;
    e.evidence = std::move(evidence);
    e.note = std::move(note);
    return e;
}

std::string jsonEscape(const std::string& s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o << buf;
                } else {
                    o << static_cast<char>(c);
                }
        }
    }
    return o.str();
}

std::string jsonStrArray(const std::vector<std::string>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += ", ";
        out += "\"" + jsonEscape(v[i]) + "\"";
    }
    return out + "]";
}

std::string jsonEngine(const EngineSupport& e) {
    return std::string("{\"level\": \"") + toString(e.level) + "\", \"evidence\": " +
           jsonStrArray(e.evidence) + ", \"note\": \"" + jsonEscape(e.note) + "\"}";
}

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) out += sep;
        out += v[i];
    }
    return out;
}

std::string evCell(const EngineSupport& e) {
    std::string out = toString(e.level);
    if (!e.evidence.empty()) out += " (" + join(e.evidence, ", ") + ")";
    return out;
}

} // namespace

const char* toString(SupportLevel level) noexcept {
    switch (level) {
        case SupportLevel::UNSUPPORTED:           return "unsupported";
        case SupportLevel::RECOGNIZED:            return "recognized";
        case SupportLevel::LOADABLE:              return "loadable";
        case SupportLevel::GENERATES_CORRECTLY:   return "generates-correctly";
        case SupportLevel::PERFORMANCE_VALIDATED: return "performance-validated";
    }
    return "unsupported";
}

CapabilityRegistry::CapabilityRegistry() {
    // ----------------------------------------------------------------------
    // Architectures
    // ----------------------------------------------------------------------
    // Names, aliases and graph traits come from hydroxl::ArchRegistry; only the
    // evidence for each engine is recorded here.
    struct Ev { const char* arch; const char* cpu; const char* vulkan; const char* metal; bool bench; };
    const Ev evidence[] = {
        {"llama",    kEvArch, nullptr,   kEvMetal, false},
        {"mistral",  kEvArch, nullptr,   nullptr,  false},
        {"qwen2",    kEvArch, kEvVulkan, kEvMetal, true},
        {"qwen3",    kEvP37,  nullptr,   kEvP37,   false},
        {"qwen3moe", kEvP37,  nullptr,   kEvP37,   false},
        {"phi3",     kEvArch, nullptr,   nullptr,  false},
        {"gemma",    kEvArch, nullptr,   nullptr,  false},
        {"gemma2",   kEvArch, nullptr,   kEvParity, false},
        {"gemma3",   kEvParity, nullptr, kEvParity, false},
        {"internlm2", kEvParity, nullptr, kEvParity, false},
        {"xverse",    kEvParity, nullptr, kEvParity, false},
        {"ernie4_5",  kEvParity, nullptr, kEvParity, false},
        {"seed_oss",  kEvParity, nullptr, kEvParity, false},
        {"qwen3next", kEvParity, nullptr, kEvParity, false},
    };
    for (const auto& d : hydroxl::ArchRegistry::instance().executable()) {
        Ev ev{d.name.c_str(), kEvParity, nullptr, nullptr, false};
        for (const auto& e : evidence) if (d.name == e.arch) ev = e;

        ArchEntry a;
        a.name = d.name;
        a.aliases = d.aliases;
        a.display = d.display;
        a.chat_family = d.chat_family;
        a.tokenizers = {"gpt2", "llama"};
        a.rope = d.rope == hydroxl::RoPEType::NEOX ? "NEOX (half-split)" : "NORM (interleaved)";
        a.ffn = d.activation == hydroxl::FFNActivation::GEGLU ? "GeGLU" : "SwiGLU";
        if (d.moe == hydroxl::MoeMode::REQUIRED) a.ffn = "Top-K MoE " + a.ffn;
        if (d.moe == hydroxl::MoeMode::OPTIONAL) a.ffn += " (or Top-K MoE)";
        if (d.shared_expert) a.ffn += " + shared expert";
        if (d.qk_norm) a.ffn += " + QK-Norm";
        if (d.graph == hydroxl::GraphKind::GATED_DELTA_HYBRID) a.ffn += " + Gated DeltaNet";

        const SL reached = ev.bench ? SL::PERFORMANCE_VALIDATED : SL::GENERATES_CORRECTLY;
        std::vector<std::string> cpu_ev{ev.cpu};
        if (ev.bench) cpu_ev.push_back(kEvBench);
        a.hydroxl_cpu = make(reached, cpu_ev, "Synthetic-fixture logits compared with llama.cpp reference");
        a.llamacpp = make(reached, cpu_ev, "llama.cpp is the reference implementation");

        auto gpu = [&](bool vulkan, const char* proof, const char* proven_note) {
            if (!hydroxl::archHasGpuGraph(d, vulkan))
                return make(SL::UNSUPPORTED, {}, "Refused at load: the GPU graph lacks an operation this architecture needs");
            if (proof) return make(SL::GENERATES_CORRECTLY, {proof}, proven_note);
            return make(SL::RECOGNIZED, {kEvGate}, "Declared by the orchestrator; no end-to-end test for this family");
        };
        a.hydroxl_vulkan = gpu(true, ev.vulkan,
                               "Greedy tokens match hydroxl_cpu on a real model (needs a physical Vulkan GPU)");
        a.hydroxl_metal = gpu(false, ev.metal,
                              "Greedy tokens match hydroxl_cpu on a fixture (needs a physical Metal GPU)");
        archs_.push_back(std::move(a));
    }

    // ----------------------------------------------------------------------
    // Quantization types
    // ----------------------------------------------------------------------
    struct QDef { uint32_t id; uint32_t bs; uint32_t bb; };
    const QDef qdefs[] = {
        {0, 1, 4}, {1, 1, 2}, {2, 32, 18}, {3, 32, 20}, {6, 32, 22}, {7, 32, 24},
        {8, 32, 34}, {9, 32, 36}, {10, 256, 84}, {11, 256, 110}, {12, 256, 144},
        {13, 256, 176}, {14, 256, 210}, {15, 256, 292}, {20, 32, 18}, {23, 256, 136},
    };
    const std::set<uint32_t> smoke_types = {0, 1, 2, 8};  // exercised end-to-end by test_p34_model_compat
    const std::set<uint32_t> vulkan_gate = {0, 1, 7, 8};  // OrchestratorInit hydroxl_vulkan gate

    for (const auto& d : qdefs) {
        QuantEntry q;
        q.ggml_id = d.id;
        q.name = hydroxl::toString(static_cast<hydroxl::GGMLType>(d.id));
        q.block_size = d.bs;
        q.block_bytes = d.bb;

        const auto type = static_cast<hydroxl::GGMLType>(d.id);
        if (!hydroxl::is_quant_type_supported(type)) {
            // Q8_1: parsed by the GGUF loader (size known) but HydroXL has no decoder.
            q.name = "Q8_1";
            q.hydroxl_cpu    = make(SL::RECOGNIZED, {}, "Block size known to the GGUF parser; no HydroXL decoder");
            q.hydroxl_vulkan = make(SL::UNSUPPORTED, {}, "No decoder");
            q.hydroxl_metal  = make(SL::UNSUPPORTED, {}, "No decoder");
            q.llamacpp       = make(SL::UNSUPPORTED, {}, "Activation-side type; not used for model weights");
        } else {
            std::vector<std::string> ev = { (d.id == 20 || d.id == 23) ? kEvP37 : kEvQuantDec };
            if (d.id == 1 || d.id == 3 || d.id == 6 || d.id == 7 || d.id == 8 || d.id == 11 ||
                d.id == 12 || d.id == 14) {
                ev.push_back(kEvQuantRef);
            }
            if (d.id == 12) {
                q.hydroxl_cpu = make(SL::PERFORMANCE_VALIDATED, {kEvQuantDec, kEvQuantRef, kEvRealEquiv, kEvBench},
                                     "Q4_K_M preset of Qwen2.5-0.5B: equivalence + benchmark");
                q.llamacpp = make(SL::PERFORMANCE_VALIDATED, {kEvBench},
                                  "llamacpp_cpu / llamacpp_vulkan benchmark on Qwen2.5-0.5B Q4_K_M");
            } else if (smoke_types.count(d.id)) {
                ev.push_back(kEvP34);
                q.hydroxl_cpu = make(SL::GENERATES_CORRECTLY, ev,
                                     "Fixture load + generate across dense & MoE architectures");
                q.llamacpp = make(SL::RECOGNIZED, {},
                                  "Native ggml type; not separately exercised by this repository's tests");
            } else if (d.id == 14) {
                q.hydroxl_cpu = make(SL::GENERATES_CORRECTLY, {kEvQuantDec, kEvQuantRef, kEvRealEquiv},
                                     "Present in Q4_K_M / IQ4_XS model files; verified when the real model is available");
                q.llamacpp = make(SL::PERFORMANCE_VALIDATED, {kEvBench},
                                  "Present in the Qwen2.5-0.5B Q4_K_M mix benchmarked on llama.cpp");
            } else if (d.id == 23) {
                q.hydroxl_cpu = make(SL::GENERATES_CORRECTLY, {kEvP37},
                                     "IQ4_XS quantized mmap forward pass validated against llama.cpp reference");
                q.llamacpp = make(SL::RECOGNIZED, {kEvP37},
                                  "Native ggml IQ4_XS type validated on Qwen3-MoE fixture");
            } else {
                q.hydroxl_cpu = make(SL::LOADABLE, ev, "Reference-tested decoder; no end-to-end generation test");
                q.llamacpp = make(SL::RECOGNIZED, {},
                                  "Native ggml type; not separately exercised by this repository's tests");
            }
            if (vulkan_gate.count(d.id)) {
                q.hydroxl_vulkan = make(SL::RECOGNIZED, {kEvGate},
                                        "Orchestrator capability gate for hydroxl_vulkan");
            } else {
                q.hydroxl_vulkan = make(SL::UNSUPPORTED, {},
                                        "Routed to hydroxl_cpu or llamacpp_vulkan by the orchestrator");
            }
            if (d.id == 0 || d.id == 1 || d.id == 8) {
                q.hydroxl_metal = make(SL::GENERATES_CORRECTLY, {kEvMetal},
                                       "Verified on Metal GPU fixture against hydroxl_cpu");
            } else if (d.id == 13 || d.id == 14 || d.id == 23) {
                q.hydroxl_metal = make(SL::GENERATES_CORRECTLY, {kEvP37},
                                       "Native quantized Metal simdgroup kernel verified on Qwen3-MoE fixture");
            } else {
                q.hydroxl_metal = make(SL::RECOGNIZED, {kEvGate},
                                       "Orchestrator capability gate for hydroxl_metal quantized kernels");
            }
        }
        quants_.push_back(std::move(q));
    }

    // ----------------------------------------------------------------------
    // Pairs (HydroXL CPU)
    // ----------------------------------------------------------------------
    for (const auto& a : archs_) {
        for (const auto& q : quants_) {
            PairEntry p;
            p.arch = a.name;
            p.ggml_id = q.ggml_id;
            p.quant = q.name;
            if (q.hydroxl_cpu.level == SL::UNSUPPORTED || q.hydroxl_cpu.level == SL::RECOGNIZED) {
                p.level = q.hydroxl_cpu.level;
                p.note = "No HydroXL decoder";
            } else if (smoke_types.count(q.ggml_id) && a.hydroxl_cpu.evidence.front() == kEvParity) {
                p.level = SL::GENERATES_CORRECTLY;
                p.evidence = {kEvParity};
                p.note = "Reference logit equivalence";
            } else if (smoke_types.count(q.ggml_id)) {
                p.level = SL::GENERATES_CORRECTLY;
                if (q.ggml_id == 0) {
                    p.evidence = {a.hydroxl_cpu.evidence.front(), kEvP34};
                    p.note = "Reference logit equivalence + Phase 34/37 generation";
                } else {
                    p.evidence = {kEvP34};
                    p.note = "Fixture load + generate (finite logits)";
                }
            } else if (a.name == "qwen2" && q.ggml_id == 12) {
                p.level = SL::PERFORMANCE_VALIDATED;
                p.evidence = {kEvRealEquiv, kEvBench};
                p.note = "Real Qwen2.5-0.5B Q4_K_M";
            } else if (a.name == "qwen2" && q.ggml_id == 14) {
                p.level = SL::GENERATES_CORRECTLY;
                p.evidence = {kEvRealEquiv};
                p.note = "Q6_K tensors inside the real Qwen2.5-0.5B Q4_K_M file";
            } else if (a.name == "qwen3moe" && q.ggml_id == 23) {
                p.level = SL::GENERATES_CORRECTLY;
                p.evidence = {kEvP37};
                p.note = "Qwen3-MoE IQ4_XS quantized mmap forward pass validated";
            } else {
                p.level = SL::LOADABLE;
                p.evidence = {(q.ggml_id == 20 || q.ggml_id == 23) ? kEvP37 : kEvQuantDec};
                p.note = "Decoder verified; not generated end-to-end for this architecture";
            }
            pairs_.push_back(std::move(p));
        }
    }
}

const CapabilityRegistry& CapabilityRegistry::instance() {
    static const CapabilityRegistry reg;
    return reg;
}

const ArchEntry* CapabilityRegistry::findArch(const std::string& gguf_arch) const {
    for (const auto& a : archs_) {
        for (const auto& alias : a.aliases) {
            if (alias == gguf_arch) return &a;
        }
    }
    return nullptr;
}

const QuantEntry* CapabilityRegistry::findQuant(uint32_t ggml_id) const {
    for (const auto& q : quants_) {
        if (q.ggml_id == ggml_id) return &q;
    }
    return nullptr;
}

const PairEntry* CapabilityRegistry::findPair(const std::string& gguf_arch, uint32_t ggml_id) const {
    const ArchEntry* a = findArch(gguf_arch);
    if (!a) return nullptr;
    for (const auto& p : pairs_) {
        if (p.arch == a->name && p.ggml_id == ggml_id) return &p;
    }
    return nullptr;
}

std::vector<std::string> CapabilityRegistry::allEvidence() const {
    std::set<std::string> s;
    auto add = [&](const EngineSupport& e) { s.insert(e.evidence.begin(), e.evidence.end()); };
    for (const auto& a : archs_)  { add(a.hydroxl_cpu); add(a.hydroxl_vulkan); add(a.hydroxl_metal); add(a.llamacpp); }
    for (const auto& q : quants_) { add(q.hydroxl_cpu); add(q.hydroxl_vulkan); add(q.hydroxl_metal); add(q.llamacpp); }
    for (const auto& p : pairs_)  { s.insert(p.evidence.begin(), p.evidence.end()); }
    return std::vector<std::string>(s.begin(), s.end());
}

std::string CapabilityRegistry::renderMarkdown() const {
    std::ostringstream o;
    o << "<!-- GENERATED by `adaptive-gpu model matrix --markdown`. Do not edit by hand; "
         "tests/compat/test_p34_model_compat.cpp fails when this file drifts from the registry. -->\n";
    o << "# HeteroAccel Model Compatibility Matrix\n\n";
    o << "Support levels (each level is a separate, evidenced claim):\n\n";
    o << "| Level | Meaning |\n|---|---|\n";
    o << "| `recognized` | The name/type is known. Nothing is promised. |\n";
    o << "| `loadable` | The file validates and weights decode with a reference-tested decoder; no end-to-end generation test. |\n";
    o << "| `generates-correctly` | A named test loads the pair and produces finite, valid output. |\n";
    o << "| `performance-validated` | A recorded benchmark exists for the exact pair. |\n";
    o << "| `unsupported` | Rejected before any weight allocation, with a remediation message. |\n\n";

    o << "## Architectures\n\n";
    o << "| Family | `general.architecture` | Chat template | RoPE | FFN | hydroxl_cpu | hydroxl_vulkan | hydroxl_metal | llama.cpp |\n";
    o << "|---|---|---|---|---|---|---|---|---|\n";
    for (const auto& a : archs_) {
        o << "| " << a.display << " | `" << join(a.aliases, "`, `") << "` | " << a.chat_family
          << " | " << a.rope << " | " << a.ffn << " | " << evCell(a.hydroxl_cpu) << " | "
          << evCell(a.hydroxl_vulkan) << " | " << evCell(a.hydroxl_metal) << " | " << evCell(a.llamacpp) << " |\n";
    }
    o << "\nFamilies marked `chatml` use the native ChatML chat template. Every other family uses the plain "
         "`System/User/Assistant` fallback; no Llama-3, Gemma or Phi chat template is implemented.\n";
    o << "Supported tokenizer models (`tokenizer.ggml.model`): `gpt2`, `llama`.\n\n";

    const auto catalog = hydroxl::ArchRegistry::instance().catalog();
    size_t known_only = 0;
    for (const auto& r : catalog) known_only += findArch(r.gguf_name) == nullptr;
    o << "A further " << known_only << " architectures are recognized but **not executable** by HydroXL. They are listed in "
         "[ARCHITECTURE_INVENTORY.md](ARCHITECTURE_INVENTORY.md) and rejected before any weight allocation.\n\n";

    o << "## Quantization types\n\n";
    o << "| GGML type | Id | Block (elems / bytes) | hydroxl_cpu | hydroxl_vulkan | hydroxl_metal | llama.cpp |\n";
    o << "|---|---:|---|---|---|---|---|\n";
    for (const auto& q : quants_) {
        o << "| `" << q.name << "` | " << q.ggml_id << " | " << q.block_size << " / " << q.block_bytes
          << " | " << evCell(q.hydroxl_cpu) << " | " << evCell(q.hydroxl_vulkan) << " | "
          << evCell(q.hydroxl_metal) << " | " << evCell(q.llamacpp) << " |\n";
    }
    o << "\nGGUF presets such as `Q4_K_M` mix several tensor types; each tensor is classified by its own type.\n\n";

    o << "## Architecture x tensor type (hydroxl_cpu)\n\n";
    o << "| Family |";
    for (const auto& q : quants_) o << " " << q.name << " |";
    o << "\n|---|";
    for (size_t i = 0; i < quants_.size(); ++i) o << "---|";
    o << "\n";
    for (const auto& a : archs_) {
        o << "| " << a.name << " |";
        for (const auto& q : quants_) {
            for (const auto& p : pairs_) {
                if (p.arch == a.name && p.ggml_id == q.ggml_id) {
                    o << " " << toString(p.level) << " |";
                    break;
                }
            }
        }
        o << "\n";
    }

    o << "\n## Evidence index\n\n";
    for (const auto& e : allEvidence()) o << "- `" << e << "`\n";
    return o.str();
}

std::string CapabilityRegistry::renderJson() const {
    std::ostringstream o;
    o << "{\n  \"schema\": \"heteroaccel.compat.matrix.v1\",\n  \"architectures\": [\n";
    for (size_t i = 0; i < archs_.size(); ++i) {
        const auto& a = archs_[i];
        o << "    {\"name\": \"" << jsonEscape(a.name) << "\", \"aliases\": " << jsonStrArray(a.aliases)
          << ", \"chat_family\": \"" << a.chat_family << "\", \"tokenizers\": " << jsonStrArray(a.tokenizers)
          << ", \"hydroxl_cpu\": " << jsonEngine(a.hydroxl_cpu)
          << ", \"hydroxl_vulkan\": " << jsonEngine(a.hydroxl_vulkan)
          << ", \"hydroxl_metal\": " << jsonEngine(a.hydroxl_metal)
          << ", \"llamacpp\": " << jsonEngine(a.llamacpp) << "}" << (i + 1 < archs_.size() ? "," : "") << "\n";
    }
    o << "  ],\n  \"quantizations\": [\n";
    for (size_t i = 0; i < quants_.size(); ++i) {
        const auto& q = quants_[i];
        o << "    {\"name\": \"" << q.name << "\", \"ggml_id\": " << q.ggml_id
          << ", \"block_size\": " << q.block_size << ", \"block_bytes\": " << q.block_bytes
          << ", \"hydroxl_cpu\": " << jsonEngine(q.hydroxl_cpu)
          << ", \"hydroxl_vulkan\": " << jsonEngine(q.hydroxl_vulkan)
          << ", \"hydroxl_metal\": " << jsonEngine(q.hydroxl_metal)
          << ", \"llamacpp\": " << jsonEngine(q.llamacpp) << "}" << (i + 1 < quants_.size() ? "," : "") << "\n";
    }
    o << "  ],\n  \"pairs\": [\n";
    for (size_t i = 0; i < pairs_.size(); ++i) {
        const auto& p = pairs_[i];
        o << "    {\"arch\": \"" << p.arch << "\", \"quant\": \"" << p.quant << "\", \"level\": \""
          << toString(p.level) << "\", \"evidence\": " << jsonStrArray(p.evidence) << "}"
          << (i + 1 < pairs_.size() ? "," : "") << "\n";
    }
    o << "  ]\n}\n";
    return o.str();
}

} // namespace compat
} // namespace agr
