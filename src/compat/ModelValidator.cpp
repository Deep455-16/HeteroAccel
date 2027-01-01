// src/compat/ModelValidator.cpp
#include "compat/ModelValidator.h"

#include "hydroxl/ArchRegistry.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLTypes.h"

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <set>
#include <sstream>
#include <unordered_map>

namespace agr {
namespace compat {

namespace {

namespace fs = std::filesystem;
using hydroxl::GGMLType;
using hydroxl::GGUFLoader;
using hydroxl::GGUFTensorDesc;

constexpr int kMaxIssuesPerCode = 6;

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

std::string humanBytes(uint64_t b) {
    char buf[64];
    if (b >= (1ull << 30)) std::snprintf(buf, sizeof(buf), "%.2f GiB", b / double(1ull << 30));
    else                   std::snprintf(buf, sizeof(buf), "%.1f MiB", b / double(1ull << 20));
    return buf;
}

std::string typeName(uint32_t raw) {
    const std::string n = hydroxl::toString(static_cast<GGMLType>(raw));
    return n == "Other" ? "TYPE_" + std::to_string(raw) : n;
}

uint64_t elemCount(const GGUFTensorDesc& t) {
    uint64_t n = 1;
    for (uint64_t d : t.shape) n *= d;
    return n;
}

class Collector {
public:
    explicit Collector(ValidationReport& r) : r_(r) {}

    void add(const char* code, Severity sev, const char* scope,
             const std::string& message, const std::string& remediation) {
        int& n = counts_[code];
        ++n;
        if (n > kMaxIssuesPerCode) { ++suppressed_[code]; return; }
        Issue i;
        i.code = code;
        i.severity = sev;
        i.scope = scope;
        i.message = message;
        i.remediation = remediation;
        r_.issues.push_back(std::move(i));
    }

    void flush() {
        for (const auto& kv : suppressed_) {
            Issue i;
            i.code = kv.first;
            i.severity = Severity::INFO;
            i.scope = "file";
            i.message = std::to_string(kv.second) + " additional '" + kv.first + "' issue(s) suppressed";
            r_.issues.push_back(std::move(i));
        }
    }

private:
    ValidationReport& r_;
    std::unordered_map<std::string, int> counts_;
    std::map<std::string, int> suppressed_;
};

void classifyOpenFailure(const std::string& err, Collector& c) {
    const std::string remedy_regen =
        "Re-download or re-convert the model (for example with llama.cpp's convert_hf_to_gguf.py) and verify its checksum.";
    if (err.find("bad magic") != std::string::npos) {
        c.add("GGUF_BAD_MAGIC", Severity::ERR, "file", err,
              "The file is not GGUF. Pass a .gguf model; other formats (safetensors, ggml v1, .bin) are not supported.");
    } else if (err.find("Missing GGUF shard") != std::string::npos) {
        c.add("GGUF_SHARD_MISSING", Severity::ERR, "file", err,
              "Put every shard of the split model in one directory with its original file name, then pass any of them.");
    } else if (err.find("GGUF shard") != std::string::npos) {
        c.add("GGUF_SHARD_MISMATCH", Severity::ERR, "file", err,
              "The shards do not belong together. Re-download the complete set, or merge it with llama.cpp's llama-gguf-split.");
    } else if (err.find("Unsupported GGUF version") != std::string::npos) {
        c.add("GGUF_BAD_VERSION", Severity::ERR, "file", err,
              "Only GGUF versions 2 and 3 are supported. Re-export the model with a current llama.cpp.");
    } else if (err.find("too small") != std::string::npos) {
        c.add("GGUF_TOO_SMALL", Severity::ERR, "file", err, remedy_regen);
    } else if (err.find("Cannot open") != std::string::npos) {
        c.add("FILE_UNREADABLE", Severity::ERR, "file", err,
              "Check that the path exists and the process has read permission.");
    } else if (err.find("Data section offset") != std::string::npos) {
        c.add("GGUF_TRUNCATED_DATA", Severity::ERR, "file", err,
              "The file ends before its tensor data. The download is probably incomplete; " + remedy_regen);
    } else if (err.find("EOF") != std::string::npos) {
        c.add("GGUF_TRUNCATED_HEADER", Severity::ERR, "file", err,
              "The GGUF header is cut off. The download is probably incomplete; " + remedy_regen);
    } else {
        c.add("GGUF_PARSE_ERROR", Severity::ERR, "file", err, remedy_regen);
    }
}

void finalizeVerdicts(ValidationReport& r, const ArchEntry* arch, bool probe_ok, bool probed,
                      const std::set<uint32_t>& weight_types, const std::string& metal_gap,
                      const std::string& vulkan_gap) {
    const auto& reg = CapabilityRegistry::instance();
    auto blocked = [&](const char* scope) -> const Issue* {
        for (const auto& i : r.issues) {
            if (i.severity == Severity::ERR && (i.scope == "file" || i.scope == scope)) return &i;
        }
        return nullptr;
    };

    // hydroxl_cpu
    EngineVerdict cpu;
    cpu.engine = "hydroxl_cpu";
    if (const Issue* b = blocked("hydroxl")) {
        cpu.usable = false;
        cpu.level = arch ? SupportLevel::RECOGNIZED : SupportLevel::UNSUPPORTED;
        cpu.reason = "[" + b->code + "] " + b->message;
    } else {
        cpu.usable = true;
        SupportLevel lvl = arch ? arch->hydroxl_cpu.level : SupportLevel::RECOGNIZED;
        for (uint32_t id : weight_types) {
            if (const PairEntry* p = reg.findPair(r.info.architecture, id)) lvl = std::min(lvl, p->level);
        }
        cpu.level = lvl;
        cpu.reason = "all header checks passed";
    }
    r.engines.push_back(cpu);

    // hydroxl_vulkan
    EngineVerdict vk;
    vk.engine = "hydroxl_vulkan";
    if (!cpu.usable) {
        vk.usable = false;
        vk.level = cpu.level;
        vk.reason = cpu.reason;
    } else {
        vk.level = arch ? arch->hydroxl_vulkan.level : SupportLevel::RECOGNIZED;
        vk.usable = true;
        for (uint32_t id : weight_types) {
            const QuantEntry* q = reg.findQuant(id);
            if (!q || q->hydroxl_vulkan.level < SupportLevel::RECOGNIZED) {
                vk.usable = false;
                vk.reason = std::string("tensor type ") + typeName(id) +
                            " is not in the hydroxl_vulkan gate; the orchestrator routes it to hydroxl_cpu or llamacpp_vulkan";
                break;
            }
        }
        if (vk.usable && !vulkan_gap.empty()) {
            vk.usable = false;
            vk.reason = "the hydroxl_vulkan graph does not implement " + vulkan_gap;
        }
        if (vk.usable) vk.reason = "quant types pass the hydroxl_vulkan gate (a physical Vulkan GPU is still required at run time)";
        if (!vk.usable) vk.level = SupportLevel::UNSUPPORTED;
    }
    r.engines.push_back(vk);

    // hydroxl_metal
    EngineVerdict mtl;
    mtl.engine = "hydroxl_metal";
    if (!cpu.usable) {
        mtl.usable = false;
        mtl.level = cpu.level;
        mtl.reason = cpu.reason;
    } else {
        mtl.level = arch ? arch->hydroxl_metal.level : SupportLevel::RECOGNIZED;
        mtl.usable = true;
        for (uint32_t id : weight_types) {
            const QuantEntry* q = reg.findQuant(id);
            if (!q || q->hydroxl_metal.level < SupportLevel::RECOGNIZED) {
                mtl.usable = false;
                mtl.reason = std::string("tensor type ") + typeName(id) +
                             " is not in the hydroxl_metal gate; the orchestrator routes it to hydroxl_cpu or metal (llama.cpp)";
                break;
            }
        }
        if (mtl.usable && !metal_gap.empty()) {
            mtl.usable = false;
            mtl.reason = "the hydroxl_metal graph does not implement " + metal_gap;
        }
        if (mtl.usable) mtl.reason = "quant types pass the hydroxl_metal gate (an Apple Metal GPU is still required at run time)";
        if (!mtl.usable) mtl.level = SupportLevel::UNSUPPORTED;
    }
    r.engines.push_back(mtl);

    // llamacpp
    EngineVerdict lc;
    lc.engine = "llamacpp";
    if (const Issue* b = blocked("llamacpp")) {
        lc.usable = false;
        lc.level = SupportLevel::UNSUPPORTED;
        lc.reason = "[" + b->code + "] " + b->message;
    } else {
        lc.usable = true;
        if (!arch) {
            lc.level = probed && probe_ok ? SupportLevel::LOADABLE : SupportLevel::RECOGNIZED;
            lc.reason = "architecture '" + r.info.architecture +
                        "' is not in the registry; llama.cpp may still support it" +
                        std::string(probed ? (probe_ok ? " (vocab-only probe succeeded)" : "") : " (use --probe-llamacpp)");
        } else {
            SupportLevel lvl = arch->llamacpp.level;
            for (uint32_t id : weight_types) {
                if (const QuantEntry* q = reg.findQuant(id)) lvl = std::min(lvl, q->llamacpp.level);
            }
            lc.level = lvl;
            lc.reason = "all header checks passed";
        }
    }
    r.engines.push_back(lc);
}

} // namespace

const char* toString(Severity s) noexcept {
    switch (s) {
        case Severity::INFO:    return "info";
        case Severity::WARNING: return "warning";
        case Severity::ERR:     return "error";
    }
    return "info";
}

bool ValidationReport::hasErrors() const {
    for (const auto& i : issues) if (i.severity == Severity::ERR) return true;
    return false;
}

const Issue* ValidationReport::firstError(const std::string& scope) const {
    for (const auto& i : issues) {
        if (i.severity != Severity::ERR) continue;
        if (scope.empty() || i.scope == "file" || i.scope == scope) return &i;
    }
    return nullptr;
}

const EngineVerdict* ValidationReport::verdict(const std::string& engine) const {
    for (const auto& e : engines) if (e.engine == engine) return &e;
    return nullptr;
}

bool ValidationReport::usableBy(const std::string& engine) const {
    const EngineVerdict* v = verdict(engine);
    return v && v->usable;
}

ValidationReport validateModelFile(const std::string& path, const ValidateOptions& opt) {
    ValidationReport r;
    r.path = path;
    Collector c(r);
    const auto& reg = CapabilityRegistry::instance();
    std::set<uint32_t> weight_types;
    const ArchEntry* arch_entry = nullptr;
    bool probed = false, probe_ok = false;
    std::string metal_gap, vulkan_gap;

    auto finish = [&]() -> ValidationReport {
        c.flush();
        finalizeVerdicts(r, arch_entry, probe_ok, probed, weight_types, metal_gap, vulkan_gap);
        return r;
    };

    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        c.add("FILE_NOT_FOUND", Severity::ERR, "file", "Model file not found: " + path,
              "Check the --model path (quote it if it contains spaces).");
        return finish();
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        c.add("FILE_UNREADABLE", Severity::ERR, "file", "Not a regular file: " + path,
              "Pass the path to a single .gguf file, not a directory.");
        return finish();
    }
    r.info.file_size_bytes = fs::file_size(path, ec);
    if (ec || r.info.file_size_bytes < 24) {
        c.add("GGUF_TOO_SMALL", Severity::ERR, "file",
              "File is only " + std::to_string(r.info.file_size_bytes) + " bytes; a GGUF header needs at least 24.",
              "The file is empty or truncated. Re-download or re-convert the model and verify its checksum.");
        return finish();
    }

    GGUFLoader g;
    if (!g.open(path)) {
        classifyOpenFailure(g.lastError(), c);
        return finish();
    }

    r.info.file_size_bytes = g.fileSize();  // all shards
    r.info.n_tensors = g.tensors().size();

    // ---- Tensor-level structure common to all engines -------------------
    std::unordered_map<std::string, const GGUFTensorDesc*> tmap;
    tmap.reserve(g.tensors().size() * 2);
    for (const auto& t : g.tensors()) {
        tmap[t.name] = &t;
        r.info.quant_histogram[typeName(static_cast<uint32_t>(t.type))]++;
        if (t.n_bytes > 0) {
            const uint64_t base = g.tensorFileOffset(t);
            const uint64_t file_size = g.shardFileSize(t.shard);
            if (base > file_size || t.n_bytes > file_size - base) {
                c.add("TENSOR_TRUNCATED", Severity::ERR, "file",
                      "Tensor '" + t.name + "' needs bytes [" + std::to_string(base) + ", " +
                          std::to_string(base + t.n_bytes) + ") but the file is only " +
                          std::to_string(file_size) + " bytes.",
                      "The file is truncated or corrupt. Re-download or re-convert the model and verify its checksum.");
            }
        }
    }

    // ---- Architecture ----------------------------------------------------
    std::string arch = g.kvString("general.architecture", "");
    if (arch.empty()) {
        c.add("ARCH_MISSING", Severity::WARNING, "hydroxl",
              "general.architecture is absent; HydroXL assumes 'qwen2'.",
              "Re-export the model with a converter that writes general.architecture.");
        arch = "qwen2";
    }
    r.info.architecture = arch;
    arch_entry = reg.findArch(arch);
    if (arch_entry) {
        r.info.chat_family = arch_entry->chat_family;
    } else {
        r.info.chat_family = "plain";
        const auto& known = hydroxl::ArchRegistry::instance();
        const auto* rec = known.recognized(arch);
        c.add("ARCH_UNSUPPORTED", Severity::ERR, "hydroxl",
              rec ? "Architecture '" + arch + "' is recognized (" + rec->kind + ") but HydroXL has no execution graph for it."
                  : "Architecture '" + arch + "' is not supported by HydroXL.",
              "Use the llama.cpp engine (llamacpp_cpu / llamacpp_vulkan / metal), or choose a model from: " +
                  known.executableList() + ". See docs/COMPATIBILITY_MATRIX.md.");
    }

    // ---- Tokenizer -------------------------------------------------------
    r.info.tokenizer_model = g.kvString("tokenizer.ggml.model", "");
    const auto tokens = g.kvStringArray("tokenizer.ggml.tokens");
    if (r.info.tokenizer_model != "gpt2" && r.info.tokenizer_model != "llama") {
        c.add("TOKENIZER_UNSUPPORTED", Severity::ERR, "hydroxl",
              "Tokenizer model '" + r.info.tokenizer_model + "' is not supported (supported: gpt2, llama).",
              "Use the llama.cpp engine for this model, or pick a model with a gpt2 (byte-level BPE) or llama (SentencePiece) tokenizer.");
    } else if (tokens.empty()) {
        c.add("TOKENIZER_MISSING", Severity::ERR, "hydroxl",
              "tokenizer.ggml.tokens is missing or empty.",
              "Re-export the model with its tokenizer embedded.");
    } else if (r.info.tokenizer_model == "gpt2" && g.kvStringArray("tokenizer.ggml.merges").empty()) {
        c.add("TOKENIZER_MERGES_MISSING", Severity::ERR, "hydroxl",
              "gpt2 tokenizer requires tokenizer.ggml.merges, which is missing or empty.",
              "Re-export the model with its BPE merges embedded.");
    }

    // ---- Hyper-parameters --------------------------------------------------
    // Parsed by the same code the loader uses, so preflight cannot disagree with it.
    const hydroxl::ArchDescriptor* desc = hydroxl::ArchRegistry::instance().find(arch);
    hydroxl::ModelHParams hp;
    std::string hp_error;
    bool hparams_ok = desc && hydroxl::parseModelHParams(g, hp, hp_error);

    if (desc) {
        std::vector<std::string> prefixes{arch};
        prefixes.insert(prefixes.end(), desc->kv_prefixes.begin(), desc->kv_prefixes.end());
        auto present = [&](const std::string& suffix) {
            return std::any_of(prefixes.begin(), prefixes.end(),
                               [&](const std::string& p) { return g.kv(p + "." + suffix) != nullptr; });
        };
        auto required = [&](const char* suffix, uint32_t used) {
            if (present(suffix)) return;
            if (desc->legacy_qwen_defaults) {
                c.add("HPARAM_DEFAULTED", Severity::WARNING, "hydroxl",
                      std::string("Metadata key '") + arch + "." + suffix + "' is missing; HydroXL falls back to Qwen2.5-0.5B defaults (" +
                          std::to_string(used) + ").",
                      "Re-export the model so the real hyper-parameters are stored.");
            } else {
                hparams_ok = false;
                c.add("HPARAM_MISSING", Severity::ERR, "hydroxl",
                      std::string("Required metadata key '") + arch + "." + suffix + "' is missing.",
                      "Re-export the model with a current converter that writes complete hyper-parameters.");
            }
        };
        required("embedding_length", hp.n_embd);
        required("attention.head_count", hp.n_heads);
        required("block_count", hp.n_layers);
        if (!hp.is_moe) required("feed_forward_length", hp.n_ff);
    }

    auto& info = r.info;
    info.n_embd = hp.n_embd;
    info.n_heads = hp.n_heads;
    info.n_kv_heads = hp.n_kv_heads;
    info.n_layers = hp.n_layers;
    info.n_ff = hp.n_ff;
    info.context_length = desc ? hp.n_ctx_max : g.kvUInt32(arch + ".context_length", 0);
    info.vocab_size = hp.vocab_size;
    const uint32_t head_dim = hp.n_head_dim;
    const uint32_t vocab = hp.vocab_size;

    if (desc && !hp_error.empty() && !r.firstError("hydroxl")) {
        if (hp_error.find("RoPE scaling") != std::string::npos) {
            c.add("ROPE_SCALING_UNSUPPORTED", Severity::ERR, "hydroxl", hp_error + ".",
                  "Use the llama.cpp engine for this model.");
        } else if (hp_error.rfind("Unsupported", 0) == 0) {
            c.add("HPARAM_UNSUPPORTED", Severity::ERR, "hydroxl", hp_error + ".",
                  "Use the llama.cpp engine for this model.");
        } else {
            c.add("HPARAM_INVALID", Severity::ERR, "hydroxl",
                  hp_error + " (embd=" + std::to_string(hp.n_embd) + ", heads=" + std::to_string(hp.n_heads) + "/" +
                      std::to_string(hp.n_kv_heads) + ", head_dim=" + std::to_string(head_dim) + ", rope_dim=" +
                      std::to_string(hp.n_rope_dim) + ", layers=" + std::to_string(hp.n_layers) + ", ff=" +
                      std::to_string(hp.n_ff) + ", experts=" + std::to_string(hp.n_experts_used) + "/" +
                      std::to_string(hp.n_experts) + ", vocab=" + std::to_string(vocab) + ").",
                  "The model metadata is incomplete or inconsistent. Re-export the model.");
        }
    }
    if (hparams_ok) {
        const uint32_t ctx = opt.requested_ctx ? opt.requested_ctx : std::min(hp.n_ctx_max, 2048u);
        metal_gap  = hydroxl::gpuGraphGap(hp, /*vulkan=*/false, ctx);
        vulkan_gap = hydroxl::gpuGraphGap(hp, /*vulkan=*/true, ctx);
        if (hp.hasRecurrentState() && metal_gap.empty()) {
            for (const auto& t : g.tensors()) {
                if (t.name.rfind("token_embd", 0) != 0 && t.shape.size() >= 2 && !hydroxl::gatedDeltaGpuType(t.type)) {
                    metal_gap = std::string(hydroxl::toString(t.type)) + " weights in this architecture";
                    break;
                }
            }
        }
        if (g.shardCount() > 1) {
            if (metal_gap.empty() && !hp.hasRecurrentState()) metal_gap = "split GGUF files";
            if (vulkan_gap.empty()) vulkan_gap = "split GGUF files";
        }
        if (const std::string extra = hydroxl::firstUnhandledTensor(g, hp); !extra.empty()) {
            c.add("TENSOR_UNHANDLED", Severity::ERR, "hydroxl",
                  "Tensor '" + extra + "' is not used by HydroXL's '" + arch +
                      "' graph; running without it would give wrong output.",
                  "Use the llama.cpp engine for this model.");
        }
    }

    // ---- Required tensors (HydroXL loader contract) ------------------------
    std::set<std::string> required_names;
    if (hparams_ok) {
        auto need = [&](const std::string& name, uint64_t expected, bool must) -> const GGUFTensorDesc* {
            auto it = tmap.find(name);
            if (it == tmap.end()) {
                if (must) {
                    c.add("TENSOR_MISSING", Severity::ERR, "hydroxl",
                          "Required tensor '" + name + "' is missing for architecture '" + arch + "'.",
                          "The model is incomplete or uses an unsupported tensor layout. Re-export it, or use the llama.cpp engine.");
                }
                return nullptr;
            }
            required_names.insert(name);
            const GGUFTensorDesc& t = *it->second;
            const uint64_t n = elemCount(t);
            if (expected && n != expected) {
                c.add("TENSOR_SHAPE_MISMATCH", Severity::ERR, "hydroxl",
                      "Tensor '" + name + "' has " + std::to_string(n) + " elements, expected " + std::to_string(expected) + ".",
                      "The tensor shape does not match the model's hyper-parameters. The file is corrupt or mislabeled.");
            }
            if (!hydroxl::is_quant_type_supported(t.type)) {
                c.add("QUANT_UNSUPPORTED", Severity::ERR, "hydroxl",
                      "Tensor '" + name + "' uses unsupported type " + typeName(static_cast<uint32_t>(t.type)) + ".",
                      "HydroXL decodes F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q8_K, IQ4_NL and IQ4_XS. Re-quantize the model or use llama.cpp.");
            } else {
                const uint32_t bs = hydroxl::ggml_type_block_size(t.type);
                if (bs && n % bs != 0) {
                    c.add("TENSOR_BLOCK_MISALIGNED", Severity::ERR, "hydroxl",
                          "Tensor '" + name + "' has " + std::to_string(n) + " elements, not a multiple of the " +
                              typeName(static_cast<uint32_t>(t.type)) + " block size " + std::to_string(bs) + ".",
                          "The tensor is corrupt or mislabeled. Re-export the model.");
                }
                if (t.shape.size() >= 2) weight_types.insert(static_cast<uint32_t>(t.type));
            }
            return &t;
        };

        const uint64_t E = info.n_embd;
        const uint64_t q_rows = static_cast<uint64_t>(info.n_heads) * head_dim;
        const uint64_t kv_rows = static_cast<uint64_t>(info.n_kv_heads) * head_dim;
        const uint64_t ff_in = static_cast<uint64_t>(info.n_ff) * E;

        need("token_embd.weight", static_cast<uint64_t>(vocab) * E, true);
        need("output_norm.weight", E, true);
        need("output.weight", static_cast<uint64_t>(vocab) * E, false);  // tied when absent

        if (!tokens.empty() && tokens.size() > vocab) {
            c.add("TOKENIZER_VOCAB_MISMATCH", Severity::ERR, "hydroxl",
                  "Tokenizer has " + std::to_string(tokens.size()) + " tokens but the embedding table has only " +
                      std::to_string(vocab) + " rows.",
                  "The tokenizer does not belong to this model's weights. Re-export the model.");
        }

        for (uint32_t l = 0; l < info.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            need(b + "attn_norm.weight", E, true);
            need(b + desc->ffn_norm_tensor, E, true);
            if (hp.isRecurrentLayer(l)) {
                const uint64_t kd = static_cast<uint64_t>(hp.gdn_k_heads) * hp.gdn_head_dim;
                const uint64_t vd = static_cast<uint64_t>(hp.gdn_v_heads) * hp.gdn_head_dim;
                need(b + "attn_qkv.weight", (2 * kd + vd) * E, true);
                need(b + "attn_gate.weight", vd * E, true);
                need(b + "ssm_ba.weight", 2ull * hp.gdn_v_heads * E, true);
                need(b + "ssm_out.weight", vd * E, true);
                need(b + "ssm_conv1d.weight", (2 * kd + vd) * hp.gdn_conv, true);
                need(b + "ssm_a", hp.gdn_v_heads, true);
                need(b + "ssm_dt.bias", hp.gdn_v_heads, true);
                need(b + "ssm_norm.weight", hp.gdn_head_dim, true);
            } else {
            if (desc->qk_norm) {
                need(b + "attn_q_norm.weight", head_dim, true);
                need(b + "attn_k_norm.weight", head_dim, true);
            }
            if (tmap.count(b + "attn_q.weight")) {
                need(b + "attn_q.weight", (hp.graph == hydroxl::GraphKind::GATED_DELTA_HYBRID ? 2 : 1) * q_rows * E, true);
                need(b + "attn_k.weight", kv_rows * E, true);
                need(b + "attn_v.weight", kv_rows * E, true);
            } else if (tmap.count(b + "attn_qkv.weight")) {
                need(b + "attn_qkv.weight", (q_rows + 2 * kv_rows) * E, true);
            } else {
                c.add("TENSOR_MISSING", Severity::ERR, "hydroxl",
                      "Layer " + std::to_string(l) + " has neither attn_q/k/v nor a fused attn_qkv tensor.",
                      "The model uses an unsupported attention tensor layout. Re-export it, or use llama.cpp.");
            }
            need(b + "attn_output.weight", q_rows * E, true);
            } // attention layer
            if (hp.is_moe) {
                const uint64_t exp_in  = static_cast<uint64_t>(hp.n_ff_exp) * E * hp.n_experts;
                const uint64_t exp_out = exp_in;
                if (hp.n_ff_shexp > 0) {
                    const uint64_t sh = static_cast<uint64_t>(hp.n_ff_shexp) * E;
                    need(b + "ffn_gate_shexp.weight", sh, true);
                    need(b + "ffn_up_shexp.weight", sh, true);
                    need(b + "ffn_down_shexp.weight", sh, true);
                    if (hp.shexp_gated) need(b + "ffn_gate_inp_shexp.weight", E, true);
                }
                need(b + "ffn_gate_inp.weight", static_cast<uint64_t>(hp.n_experts) * E, true);
                need(b + "ffn_gate_exps.weight", exp_in, true);
                need(b + "ffn_up_exps.weight", exp_in, true);
                need(b + "ffn_down_exps.weight", exp_out, true);
            } else {
                if (tmap.count(b + "ffn_gate.weight")) {
                    need(b + "ffn_gate.weight", ff_in, true);
                    need(b + "ffn_up.weight", ff_in, true);
                } else if (tmap.count(b + "ffn_up.weight")) {
                    need(b + "ffn_up.weight", 2 * ff_in, true);
                } else {
                    c.add("TENSOR_MISSING", Severity::ERR, "hydroxl",
                          "Layer " + std::to_string(l) + " has neither ffn_gate+ffn_up nor a fused ffn_up tensor.",
                          "The model uses an unsupported FFN tensor layout. Re-export it, or use llama.cpp.");
                }
                need(b + "ffn_down.weight", ff_in, true);
            }
        }
    }

    // Unsupported tensor types that HydroXL never reads are only a warning.
    for (const auto& t : g.tensors()) {
        if (!hydroxl::is_quant_type_supported(t.type) && !required_names.count(t.name)) {
            c.add("TENSOR_TYPE_UNUSED_UNSUPPORTED", Severity::WARNING, "hydroxl",
                  "Tensor '" + t.name + "' uses type " + typeName(static_cast<uint32_t>(t.type)) +
                      ", which HydroXL cannot decode (it is not read by the supported architectures).",
                  "");
        }
    }

    // ---- Context ------------------------------------------------------------
    if (opt.requested_ctx > 0 && info.context_length > 0 && opt.requested_ctx > info.context_length) {
        c.add("CONTEXT_EXCEEDS_MODEL", Severity::ERR, "file",
              "Requested context " + std::to_string(opt.requested_ctx) + " exceeds the model's trained context " +
                  std::to_string(info.context_length) + ".",
              "Lower --n-ctx to at most " + std::to_string(info.context_length) + ".");
    }

    // ---- Memory estimates ---------------------------------------------------
    {
        uint64_t f32_bytes = 0, max_raw = 0;
        for (const auto& t : g.tensors()) {
            f32_bytes += elemCount(t) * 4;
            max_raw = std::max<uint64_t>(max_raw, t.n_bytes);
        }
        const uint32_t ctx_eff = opt.requested_ctx ? opt.requested_ctx
                                                   : std::min<uint32_t>(info.context_length ? info.context_length : 2048, 2048);
        r.kv_values_per_token = 2ull * (hparams_ok ? hp.kvLayers() : info.n_layers) * info.n_kv_heads * head_dim;
        const uint64_t kv_elems = r.kv_values_per_token * ctx_eff;
        const bool quant_mmap = hp.is_moe || (r.info.file_size_bytes >= (128ull << 20));
        if (quant_mmap) {
            const uint64_t f32_aux = static_cast<uint64_t>(info.n_layers) *
                                     (info.n_embd * 2ull + head_dim * 2ull + hp.n_experts * info.n_embd) * 4ull;
            uint64_t state = 0;
            for (uint32_t l = 0; hparams_ok && l < hp.n_layers; ++l) {
                if (hp.isRecurrentLayer(l)) {
                    state += 4ull * hp.gdn_head_dim *
                             (static_cast<uint64_t>(hp.gdn_v_heads) * hp.gdn_head_dim +
                              (hp.gdn_conv - 1ull) * (2ull * hp.gdn_k_heads + hp.gdn_v_heads));
                }
            }
            r.estimated_hydroxl_bytes = r.info.file_size_bytes + f32_aux + state + kv_elems * 2 + (128ull << 20);
            if (hparams_ok && hp.is_moe) {
                // Expert tensors are mapped read-only and paged on demand: each token touches only
                // n_experts_used of n_experts. Everything else has to stay resident.
                uint64_t experts = 0;
                for (const auto& t : g.tensors()) {
                    if (t.name.find("_exps.") != std::string::npos) experts += t.n_bytes;
                }
                r.estimated_hydroxl_min_bytes = r.estimated_hydroxl_bytes - experts +
                                                experts / hp.n_experts * std::min(hp.n_experts_used, hp.n_experts);
            }
        } else {
            r.estimated_hydroxl_bytes = f32_bytes + max_raw + kv_elems * 4;
        }
        r.estimated_llamacpp_bytes = r.info.file_size_bytes + kv_elems * 2 + (256ull << 20);

        if (opt.available_ram_bytes > 0) {
            const std::string avail = humanBytes(opt.available_ram_bytes);
            if (r.estimated_hydroxl_bytes > opt.available_ram_bytes && r.estimated_hydroxl_min_bytes > 0 &&
                r.estimated_hydroxl_min_bytes <= opt.available_ram_bytes / 10 * 8) {
                c.add("MEMORY_PAGED", Severity::WARNING, "hydroxl",
                      "The model needs about " + humanBytes(r.estimated_hydroxl_bytes) + " but only " + avail +
                          " is available; at least " + humanBytes(r.estimated_hydroxl_min_bytes) +
                          " must stay resident and the remaining expert weights will be paged from disk on every token.",
                      "Expect very low speed. Use a smaller quantization or a machine with more memory for interactive use.");
                if (metal_gap.empty() && !hp.hasRecurrentState()) metal_gap = "paging expert weights that exceed available memory";
            } else if (r.estimated_hydroxl_bytes > opt.available_ram_bytes) {
                c.add("MEMORY_INSUFFICIENT", Severity::ERR, "hydroxl",
                      "HydroXL needs about " + humanBytes(r.estimated_hydroxl_bytes) +
                          (quant_mmap ? " (quantized mmap + KV cache)" : " (weights expand to F32)") +
                          " but only " + avail + " is available.",
                      "Pick a smaller or more compressed model, reduce --n-ctx, or free memory.");
            } else if (r.estimated_hydroxl_bytes > opt.available_ram_bytes / 10 * 8) {
                c.add("MEMORY_TIGHT", Severity::WARNING, "hydroxl",
                      "HydroXL needs about " + humanBytes(r.estimated_hydroxl_bytes) + " of " + avail + " available.", "");
            }
            if (r.estimated_llamacpp_bytes > opt.available_ram_bytes) {
                c.add("MEMORY_INSUFFICIENT", Severity::ERR, "llamacpp",
                      "llama.cpp needs about " + humanBytes(r.estimated_llamacpp_bytes) + " but only " + avail + " is available.",
                      "Pick a smaller or more compressed model, reduce --n-ctx, or free memory.");
            }
        }
    }

    // ---- Optional llama.cpp probe (vocab only: no tensor allocation) ---------
    if (opt.probe_llamacpp && !r.firstError("llamacpp")) {
        probed = true;
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* m = llama_model_load_from_file(path.c_str(), mp);
        if (m) {
            probe_ok = true;
            llama_model_free(m);
        } else {
            c.add("LLAMACPP_REJECTED", Severity::ERR, "llamacpp",
                  "llama.cpp could not load the model header (vocab-only probe).",
                  "The file may be corrupt or use an architecture newer than the bundled llama.cpp.");
        }
    }

    return finish();
}

std::string preflightError(const std::string& path, bool hydroxl) {
    const ValidationReport r = validateModelFile(path);
    const std::string scope = hydroxl ? "hydroxl" : "llamacpp";
    for (const auto& e : r.issues) {
        if (e.severity != Severity::ERR) continue;
        if (e.scope != "file" && e.scope != scope) continue;
        // Adapters accept token-id prompts without a text tokenizer, so tokenizer
        // problems stay validation errors (CLI) but do not block engine start-up.
        if (e.code.rfind("TOKENIZER_", 0) == 0) continue;
        std::string out = "Model preflight failed [" + e.code + "]: " + e.message;
        if (!e.remediation.empty()) out += " Remediation: " + e.remediation;
        return out;
    }
    return std::string();
}

std::string ValidationReport::toJson() const {
    std::ostringstream o;
    bool any_usable = false;
    for (const auto& e : engines) any_usable = any_usable || e.usable;
    o << "{\n  \"schema\": \"heteroaccel.compat.validation.v1\",\n";
    o << "  \"path\": \"" << jsonEscape(path) << "\",\n";
    o << "  \"valid\": " << (any_usable ? "true" : "false") << ",\n";
    o << "  \"info\": {\"architecture\": \"" << jsonEscape(info.architecture) << "\", \"tokenizer_model\": \""
      << jsonEscape(info.tokenizer_model) << "\", \"chat_family\": \"" << jsonEscape(info.chat_family)
      << "\", \"file_size_bytes\": " << info.file_size_bytes << ", \"n_layers\": " << info.n_layers
      << ", \"n_embd\": " << info.n_embd << ", \"n_heads\": " << info.n_heads << ", \"n_kv_heads\": " << info.n_kv_heads
      << ", \"n_ff\": " << info.n_ff << ", \"context_length\": " << info.context_length
      << ", \"vocab_size\": " << info.vocab_size << ", \"n_tensors\": " << info.n_tensors
      << ", \"quant_histogram\": {";
    bool first = true;
    for (const auto& kv : info.quant_histogram) {
        if (!first) o << ", ";
        first = false;
        o << "\"" << jsonEscape(kv.first) << "\": " << kv.second;
    }
    o << "}},\n";
    o << "  \"estimated_bytes\": {\"hydroxl\": " << estimated_hydroxl_bytes << ", \"llamacpp\": "
      << estimated_llamacpp_bytes << "},\n";
    o << "  \"issues\": [";
    for (size_t i = 0; i < issues.size(); ++i) {
        const auto& s = issues[i];
        o << (i ? ",\n    " : "\n    ") << "{\"code\": \"" << s.code << "\", \"severity\": \"" << toString(s.severity)
          << "\", \"scope\": \"" << s.scope << "\", \"message\": \"" << jsonEscape(s.message)
          << "\", \"remediation\": \"" << jsonEscape(s.remediation) << "\"}";
    }
    o << (issues.empty() ? "" : "\n  ") << "],\n  \"engines\": [";
    for (size_t i = 0; i < engines.size(); ++i) {
        const auto& e = engines[i];
        o << (i ? ",\n    " : "\n    ") << "{\"engine\": \"" << e.engine << "\", \"usable\": "
          << (e.usable ? "true" : "false") << ", \"level\": \"" << toString(e.level) << "\", \"reason\": \""
          << jsonEscape(e.reason) << "\"}";
    }
    o << "\n  ]\n}\n";
    return o.str();
}

std::string ValidationReport::toText() const {
    std::ostringstream o;
    o << "Model: " << path << "\n";
    o << "  Architecture : " << (info.architecture.empty() ? "(unknown)" : info.architecture)
      << " (chat template: " << (info.chat_family.empty() ? "n/a" : info.chat_family) << ")\n";
    o << "  Tokenizer    : " << (info.tokenizer_model.empty() ? "(none)" : info.tokenizer_model)
      << ", vocab " << info.vocab_size << "\n";
    o << "  Size         : " << humanBytes(info.file_size_bytes) << ", " << info.n_tensors << " tensors\n";
    o << "  Shape        : " << info.n_layers << " layers, embd " << info.n_embd << ", heads " << info.n_heads
      << "/" << info.n_kv_heads << " (kv), ff " << info.n_ff << ", ctx " << info.context_length << "\n";
    o << "  Tensor types :";
    for (const auto& kv : info.quant_histogram) o << " " << kv.first << "x" << kv.second;
    o << "\n";
    if (estimated_hydroxl_bytes) {
        o << "  Est. memory  : hydroxl ~" << humanBytes(estimated_hydroxl_bytes) << ", llama.cpp ~"
          << humanBytes(estimated_llamacpp_bytes) << "\n";
    }
    o << "\nEngines:\n";
    for (const auto& e : engines) {
        o << "  " << e.engine << ": " << (e.usable ? "usable" : "NOT usable") << " [" << toString(e.level)
          << "] - " << e.reason << "\n";
    }
    if (!issues.empty()) {
        o << "\nIssues:\n";
        for (const auto& s : issues) {
            o << "  [" << toString(s.severity) << "] " << s.code << " (" << s.scope << "): " << s.message << "\n";
            if (!s.remediation.empty()) o << "      -> " << s.remediation << "\n";
        }
    }
    return o.str();
}

} // namespace compat
} // namespace agr
