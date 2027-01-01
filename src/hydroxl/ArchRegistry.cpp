// src/hydroxl/ArchRegistry.cpp
#include "hydroxl/ArchRegistry.h"

#include "hydroxl/GGUFLoader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <utility>

namespace agr {
namespace hydroxl {

namespace {

const RecognizedArch kCatalog[] = {
#include "hydroxl/ArchCatalog.inc"
};

ArchDescriptor base(ModelArch id, const char* name, const char* display, RoPEType rope,
                    float eps, float rope_base) {
    ArchDescriptor d;
    d.id = id;
    d.name = name;
    d.aliases = {name};
    d.display = display;
    d.chat_family = "plain";
    d.rope = rope;
    d.default_rms_eps = eps;
    d.default_rope_base = rope_base;
    return d;
}

bool startsWith(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

} // namespace

ArchRegistry::ArchRegistry() {
    constexpr auto NORM = RoPEType::NORM;
    constexpr auto NEOX = RoPEType::NEOX;
    auto add = [this](ArchDescriptor d) { executable_.push_back(std::move(d)); };

    {
        auto d = base(ModelArch::LLAMA, "llama", "Llama / Llama 2 / Llama 3 / Mixtral", NORM, 1e-5f, 10000.0f);
        d.moe = MoeMode::OPTIONAL;
        add(d);
    }
    {
        auto d = base(ModelArch::MISTRAL, "mistral", "Mistral / Ministral", NORM, 1e-5f, 10000.0f);
        d.aliases = {"mistral", "mistral3"};
        d.kv_prefixes = {"mistral", "mistral3", "llama"};
        d.sliding_window = true;
        add(d);
    }
    {
        auto d = base(ModelArch::QWEN2, "qwen2", "Qwen2 / Qwen2.5", NEOX, 1e-6f, 1000000.0f);
        d.aliases = {"qwen2", "qwen2_vl"};
        d.kv_prefixes = {"qwen2"};
        d.chat_family = "chatml";
        d.legacy_qwen_defaults = true;
        add(d);
    }
    {
        auto d = base(ModelArch::QWEN3, "qwen3", "Qwen3", NEOX, 1e-6f, 1000000.0f);
        d.chat_family = "chatml";
        d.qk_norm = true;
        add(d);
    }
    {
        auto d = base(ModelArch::QWEN3MOE, "qwen3moe", "Qwen3 MoE", NEOX, 1e-6f, 1000000.0f);
        d.chat_family = "chatml";
        d.qk_norm = true;
        d.moe = MoeMode::REQUIRED;
        add(d);
    }
    {
        // phi2 is deliberately not an alias: it uses LayerNorm, a parallel
        // residual and an ungated GELU FFN, none of which this graph has.
        auto d = base(ModelArch::PHI3, "phi3", "Phi-3 / Phi-4", NEOX, 1e-5f, 10000.0f);
        d.sliding_window = true;
        add(d);
    }
    {
        auto d = base(ModelArch::GEMMA, "gemma", "Gemma", NEOX, 1e-6f, 10000.0f);
        d.activation = FFNActivation::GEGLU;
        d.sqrt_embd_scale = true;
        add(d);
    }
    {
        auto d = base(ModelArch::GEMMA2, "gemma2", "Gemma 2", NEOX, 1e-6f, 10000.0f);
        d.activation = FFNActivation::GEGLU;
        d.sqrt_embd_scale = true;
        d.logit_softcap = true;
        d.attn_softcap = 50.0f;
        d.final_softcap = 30.0f;
        d.post_norms = true;
        d.sliding_window = true;
        d.swa_period = 2;
        d.swa_default = 4096;
        d.attn_scale_embd_layers = 46;  // 27B
        add(d);
    }
    {
        auto d = base(ModelArch::GEMMA3, "gemma3", "Gemma 3 (text)", NEOX, 1e-6f, 1000000.0f);
        d.activation = FFNActivation::GEGLU;
        d.sqrt_embd_scale = true;
        d.logit_softcap = true;
        d.post_norms = true;
        d.qk_norm = true;
        d.sliding_window = true;
        d.swa_period = 6;
        d.swa_own_rope = true;
        d.attn_scale_embd_layers = 62;  // 27B
        add(d);
    }
    {
        auto d = base(ModelArch::QWEN2MOE, "qwen2moe", "Qwen1.5 / Qwen2 MoE", NEOX, 1e-6f, 1000000.0f);
        d.chat_family = "chatml";
        d.moe = MoeMode::REQUIRED;
        d.norm_expert_weights = false;
        d.shared_expert = true;
        d.shared_expert_gated = true;
        add(d);
    }
    {
        auto d = base(ModelArch::GRANITE, "granite", "Granite 3", NORM, 1e-5f, 10000.0f);
        d.scale_metadata = true;
        add(d);
    }
    {
        auto d = base(ModelArch::GRANITEMOE, "granitemoe", "Granite 3 MoE", NORM, 1e-5f, 10000.0f);
        d.scale_metadata = true;
        d.moe = MoeMode::REQUIRED;
        d.shared_expert = true;
        add(d);
    }
    add(base(ModelArch::INTERNLM2, "internlm2", "InternLM2 / InternLM2.5", NORM, 1e-5f, 10000.0f));
    add(base(ModelArch::XVERSE, "xverse", "XVERSE", NORM, 1e-6f, 10000.0f));
    add(base(ModelArch::ERNIE4_5, "ernie4_5", "ERNIE 4.5 (dense)", NORM, 1e-5f, 500000.0f));
    {
        auto d = base(ModelArch::SEED_OSS, "seed_oss", "Seed-OSS", NEOX, 1e-6f, 10000000.0f);
        d.ffn_norm_tensor = "post_attention_norm.weight";
        add(d);
    }
    {
        auto d = base(ModelArch::SMOLLM3, "smollm3", "SmolLM3", NORM, 1e-6f, 10000.0f);
        d.chat_family = "chatml";
        d.no_rope_interval = 4;
        add(d);
    }
    {
        auto d = base(ModelArch::QWEN3NEXT, "qwen3next", "Qwen3-Next / Qwen3-Coder-Next", NEOX, 1e-6f, 10000000.0f);
        d.chat_family = "chatml";
        d.graph = GraphKind::GATED_DELTA_HYBRID;
        d.moe = MoeMode::REQUIRED;
        d.qk_norm = true;
        d.shared_expert = true;
        d.shared_expert_gated = true;
        d.ffn_norm_tensor = "post_attention_norm.weight";
        add(d);
    }
}

const ArchRegistry& ArchRegistry::instance() {
    static const ArchRegistry r;
    return r;
}

const ArchDescriptor* ArchRegistry::find(const std::string& gguf_arch) const {
    for (const auto& d : executable_) {
        if (std::find(d.aliases.begin(), d.aliases.end(), gguf_arch) != d.aliases.end()) return &d;
    }
    return nullptr;
}

std::vector<std::string> ArchRegistry::executableNames() const {
    std::vector<std::string> out;
    for (const auto& d : executable_) out.insert(out.end(), d.aliases.begin(), d.aliases.end());
    return out;
}

bool archHasGpuGraph(const ArchDescriptor& d, bool vulkan) {
    if (d.graph == GraphKind::GATED_DELTA_HYBRID) return !vulkan;  // GatedDeltaMetal
    return d.graph == GraphKind::TRANSFORMER && !(vulkan && d.moe == MoeMode::REQUIRED) &&
           !d.shared_expert && !d.scale_metadata && !(vulkan && d.swa_own_rope) && d.no_rope_interval == 0;
}

std::vector<std::string> ArchRegistry::gpuExecutableNames(bool vulkan) const {
    std::vector<std::string> out;
    for (const auto& d : executable_) {
        if (archHasGpuGraph(d, vulkan)) out.insert(out.end(), d.aliases.begin(), d.aliases.end());
    }
    return out;
}

std::vector<std::string> ArchRegistry::expertPagingNames(bool metal) const {
    std::vector<std::string> out;
    for (const auto& d : executable_) {
        if (d.moe == MoeMode::NONE || (metal && d.graph != GraphKind::GATED_DELTA_HYBRID)) continue;
        out.insert(out.end(), d.aliases.begin(), d.aliases.end());
    }
    return out;
}

std::string ArchRegistry::executableList() const {
    std::string out;
    for (const auto& n : executableNames()) out += (out.empty() ? "" : ", ") + n;
    return out;
}

const RecognizedArch* ArchRegistry::recognized(const std::string& gguf_arch) const {
    for (const auto& r : kCatalog) {
        if (gguf_arch == r.gguf_name) return &r;
    }
    return nullptr;
}

std::vector<RecognizedArch> ArchRegistry::catalog() const {
    return std::vector<RecognizedArch>(std::begin(kCatalog), std::end(kCatalog));
}

ModelArch parse_model_arch(const std::string& arch) noexcept {
    const ArchDescriptor* d = ArchRegistry::instance().find(arch);
    return d ? d->id : ModelArch::UNKNOWN;
}

// ---------------------------------------------------------------------------
// Hyper-parameters
// ---------------------------------------------------------------------------
bool parseModelHParams(const GGUFLoader& gguf, ModelHParams& hp, std::string& error) {
    hp = ModelHParams{};

    std::string arch = gguf.kvString("general.architecture", "");
    if (arch.empty()) arch = "qwen2";
    const ArchDescriptor* d = ArchRegistry::instance().find(arch);
    if (!d) {
        error = "Unsupported architecture '" + arch + "' (supported: " +
                ArchRegistry::instance().executableList() + ")";
        return false;
    }

    std::vector<std::string> prefixes{arch};
    prefixes.insert(prefixes.end(), d->kv_prefixes.begin(), d->kv_prefixes.end());
    auto key = [&](const std::string& suffix) -> std::string {
        for (const auto& p : prefixes) {
            if (gguf.kv(p + "." + suffix)) return p + "." + suffix;
        }
        return std::string();
    };
    auto u32 = [&](const std::string& s, uint32_t def) {
        const std::string k = key(s);
        return k.empty() ? def : gguf.kvUInt32(k, def);
    };
    auto f32 = [&](const std::string& s, float def) {
        const std::string k = key(s);
        return k.empty() ? def : gguf.kvFloat(k, def);
    };

    hp.arch           = d->id;
    hp.arch_name      = arch;
    hp.graph          = d->graph;
    hp.rope_type      = d->rope;
    hp.ffn_activation = d->activation;
    hp.has_qk_norm    = d->qk_norm;

    // Vocabulary: explicit metadata, embedding table shape, then tokenizer.
    hp.vocab_size = gguf.kvUInt32("llm.vocab_size", 0);
    if (hp.vocab_size == 0) hp.vocab_size = u32("vocab_size", 0);
    if (hp.vocab_size == 0) {
        const auto* t = gguf.findTensor("token_embd.weight");
        if (t && t->shape.size() >= 2) hp.vocab_size = static_cast<uint32_t>(t->shape[1]);
    }
    if (hp.vocab_size == 0) {
        hp.vocab_size = static_cast<uint32_t>(gguf.kvStringArray("tokenizer.ggml.tokens").size());
    }

    const bool q = d->legacy_qwen_defaults;
    if (hp.vocab_size == 0 && q) hp.vocab_size = 151936;
    hp.n_embd     = u32("embedding_length",        q ? 896u   : 0u);
    hp.n_heads    = u32("attention.head_count",    q ? 14u    : 0u);
    hp.n_kv_heads = u32("attention.head_count_kv", q ? 2u     : hp.n_heads);
    hp.n_layers   = u32("block_count",             q ? 24u    : 0u);
    hp.n_ff       = u32("feed_forward_length",     q ? 4864u  : 0u);
    hp.n_ctx_max  = u32("context_length",          q ? 32768u : 4096u);
    if (hp.n_layers > 4096) {
        error = "Invalid hyperparameters for architecture '" + arch + "': block_count " +
                std::to_string(hp.n_layers);
        return false;
    }

    hp.rms_norm_eps   = f32("attention.layer_norm_rms_epsilon", d->default_rms_eps);
    hp.rope_freq_base = f32("rope.freq_base", d->default_rope_base);

    // --- Mixture of experts ---
    const uint32_t experts = u32("expert_count", 0);
    hp.is_moe = d->moe == MoeMode::REQUIRED || (d->moe == MoeMode::OPTIONAL && experts > 0);
    if (hp.is_moe) {
        hp.n_experts            = experts;
        hp.n_experts_used       = u32("expert_used_count", 0);
        hp.norm_expert_weights  = d->norm_expert_weights;
        hp.expert_weights_scale = f32("expert_weights_scale", 1.0f);
        if (hp.expert_weights_scale == 0.0f) hp.expert_weights_scale = 1.0f;
        hp.n_ff_exp = u32("expert_feed_forward_length", 0);
        if (hp.n_ff_exp == 0 && d->id == ModelArch::QWEN2MOE && hp.n_experts_used > 0) {
            hp.n_ff_exp = hp.n_ff / hp.n_experts_used;
        } else if (hp.n_ff_exp == 0 && d->id != ModelArch::QWEN3MOE) {
            hp.n_ff_exp = hp.n_ff;
        }
        if (d->shared_expert) {
            hp.n_ff_shexp = u32("expert_shared_feed_forward_length", 0);
            hp.shexp_gated = d->shared_expert_gated;
            if (hp.n_ff_shexp == 0 && hp.shexp_gated) hp.n_ff_shexp = hp.n_ff;
        }
        if (hp.n_ff == 0) hp.n_ff = hp.n_ff_exp;
    }

    // --- Scales ---
    if (d->sqrt_embd_scale) hp.embedding_scale = std::sqrt(static_cast<float>(hp.n_embd));
    if (d->scale_metadata) {
        auto orOne = [](float v) { return v == 0.0f ? 1.0f : v; };
        hp.embedding_scale = orOne(f32("embedding_scale", 1.0f));
        hp.residual_scale  = orOne(f32("residual_scale", 1.0f));
        hp.logit_scale     = 1.0f / orOne(f32("logit_scale", 1.0f));
        hp.attn_scale      = f32("attention.scale", 0.0f);
    }
    if (d->logit_softcap) {
        hp.attn_logit_softcap  = f32("attn_logit_softcapping", d->attn_softcap);
        hp.final_logit_softcap = f32("final_logit_softcapping", d->final_softcap);
    }
    if (d->attn_scale_embd_layers != 0 && hp.n_layers == d->attn_scale_embd_layers && hp.n_heads > 0) {
        hp.attn_scale = 1.0f / std::sqrt(static_cast<float>(hp.n_embd / hp.n_heads));
    }

    // --- Head geometry ---
    hp.n_head_dim = u32("attention.key_length", hp.n_heads > 0 ? hp.n_embd / hp.n_heads : 0);
    hp.n_rope_dim = u32("rope.dimension_count", hp.n_head_dim);
    if (hp.n_rope_dim == 0 || hp.n_rope_dim > hp.n_head_dim) hp.n_rope_dim = hp.n_head_dim;
    const uint32_t value_dim = u32("attention.value_length", hp.n_head_dim);

    if (!hp.isValid() || hp.n_head_dim == 0 || hp.n_rope_dim % 2 != 0) {
        error = "Invalid hyperparameters for architecture '" + arch + "'";
        return false;
    }
    if (value_dim != hp.n_head_dim) {
        error = "Unsupported attention geometry for '" + arch + "': value_length " +
                std::to_string(value_dim) + " differs from key_length " + std::to_string(hp.n_head_dim);
        return false;
    }

    // --- Sliding window ---
    if (d->sliding_window) {
        hp.sliding_window = u32("attention.sliding_window", d->swa_default);
        hp.swa_period = d->swa_period;
        if (hp.sliding_window > 0 && d->swa_period > 0) {
            const std::string k = key("attention.sliding_window_pattern");
            if (!k.empty()) {
                hp.swa_period = gguf.kvUInt32(k, 0);
                if (hp.swa_period == 0) {
                    error = "Unsupported per-layer sliding_window_pattern for architecture '" + arch + "'";
                    return false;
                }
            }
            hp.swa_own_rope = d->swa_own_rope;
            hp.rope_freq_base_swa = f32("rope.freq_base_swa", 10000.0f);
        }
    }

    // --- RoPE variations ---
    hp.no_rope_interval = d->no_rope_interval;
    if (d->scale_metadata) {
        const std::string k = key("rope.scaling.finetuned");
        const GGUFValue* v = k.empty() ? nullptr : gguf.kv(k);
        const bool* on = v ? std::get_if<bool>(v) : nullptr;
        if (on && !*on) hp.no_rope_interval = 1;  // Granite uses this flag as "RoPE enabled"
    }
    float factor = f32("rope.scaling.factor", 0.0f);
    if (factor <= 0.0f) factor = f32("rope.scale_linear", 0.0f);
    const std::string type_key = key("rope.scaling.type");
    const std::string type = type_key.empty() ? "linear" : gguf.kvString(type_key, "linear");
    if (type == "linear") {
        hp.rope_freq_scale = factor > 0.0f ? 1.0f / factor : 1.0f;
    } else if (type != "none") {
        error = "Unsupported RoPE scaling type '" + type + "' for architecture '" + arch +
                "' (HydroXL implements none, linear and rope_freqs.weight)";
        return false;
    }
    if (gguf.findTensor("rope_factors_long.weight") || gguf.findTensor("rope_factors_short.weight")) {
        error = "Unsupported RoPE scaling 'longrope' (rope_factors_long/short tensors) for architecture '" +
                arch + "'";
        return false;
    }
    if (const auto* t = gguf.findTensor("rope_freqs.weight")) {
        // Llama 3.1+: per-frequency divisors.
        const uint32_t n = hp.n_rope_dim / 2;
        if (t->type != GGMLType::F32 || t->n_bytes != static_cast<uint64_t>(n) * 4) {
            error = "rope_freqs.weight must hold " + std::to_string(n) + " F32 values";
            return false;
        }
        hp.rope_factors.resize(n);
        if (!gguf.readTensorData(*t, hp.rope_factors.data(), t->n_bytes)) {
            error = "IO error reading rope_freqs.weight";
            return false;
        }
        for (float v : hp.rope_factors) {
            if (!(v > 0.0f) || !std::isfinite(v)) {
                error = "rope_freqs.weight contains a non-positive or non-finite value";
                return false;
            }
        }
    }

    // --- Gated DeltaNet hybrid ---
    if (hp.graph == GraphKind::GATED_DELTA_HYBRID) {
        hp.gdn_conv      = u32("ssm.conv_kernel", 0);
        hp.gdn_head_dim  = u32("ssm.state_size", 0);
        hp.gdn_k_heads   = u32("ssm.group_count", 0);
        hp.gdn_v_heads   = u32("ssm.time_step_rank", 0);
        hp.full_attn_interval = u32("full_attention_interval", 4);
        const uint32_t inner = u32("ssm.inner_size", 0);
        if (hp.gdn_conv < 2 || hp.gdn_conv > 64 || hp.gdn_head_dim == 0 || hp.gdn_head_dim > 4096 ||
            hp.gdn_k_heads == 0 || hp.gdn_v_heads == 0 || hp.gdn_v_heads > 4096 ||
            hp.gdn_v_heads % hp.gdn_k_heads != 0 || hp.full_attn_interval == 0 ||
            inner != static_cast<uint64_t>(hp.gdn_v_heads) * hp.gdn_head_dim) {
            error = "Invalid Gated DeltaNet hyperparameters for architecture '" + arch + "'";
            return false;
        }
        if (!key("attention.recurrent_layers").empty()) {
            error = "Unsupported explicit recurrent_layers list for architecture '" + arch + "'";
            return false;
        }
    }
    return true;
}

std::string firstUnhandledTensor(const GGUFLoader& gguf, const ModelHParams& hp) {
    const ArchDescriptor* d = ArchRegistry::instance().find(hp.arch_name);
    if (!d) return std::string();
    std::set<std::string> ok = {
        "attn_norm.weight", d->ffn_norm_tensor, "attn_output.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias",
        "attn_qkv.weight", "attn_qkv.bias", "attn_rot_embd.weight", "attn_rot_embd",
    };
    // The loader applies these wherever they appear.
    for (const char* s : {"attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight",
                          "post_ffw_norm.weight"}) ok.insert(s);
    if (hp.is_moe) {
        for (const char* s : {"ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                              "ffn_down_exps.weight"}) ok.insert(s);
        if (hp.n_ff_shexp > 0) {
            for (const char* s : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) ok.insert(s);
            if (hp.shexp_gated) ok.insert("ffn_gate_inp_shexp.weight");
        }
    } else {
        for (const char* s : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) ok.insert(s);
    }
    if (hp.graph == GraphKind::GATED_DELTA_HYBRID) {
        for (const char* s : {"attn_gate.weight", "ssm_a", "ssm_ba.weight", "ssm_conv1d.weight",
                              "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"}) ok.insert(s);
    }
    for (const auto& t : gguf.tensors()) {
        if (!startsWith(t.name, "blk.")) continue;
        const size_t dot = t.name.find('.', 4);
        if (dot == std::string::npos) continue;
        // Trailing blocks beyond block_count (e.g. MTP heads) are not part of the graph.
        if (std::strtoul(t.name.c_str() + 4, nullptr, 10) >= hp.n_layers) continue;
        if (!ok.count(t.name.substr(dot + 1))) return t.name;
    }
    return std::string();
}

bool gatedDeltaGpuType(GGMLType type) {
    switch (type) {
        case GGMLType::F32: case GGMLType::F16: case GGMLType::Q4_0: case GGMLType::Q4_1: case GGMLType::Q5_0:
        case GGMLType::Q5_1: case GGMLType::Q8_0: case GGMLType::Q6_K: return true;
        default: return false;
    }
}

std::string gpuGraphGap(const ModelHParams& hp, bool vulkan, uint32_t max_seq) {
    if (hp.graph == GraphKind::GATED_DELTA_HYBRID && !vulkan) {
        if (hp.n_embd % 4 || hp.gdn_head_dim % 4 || hp.n_head_dim % 4 || hp.gdn_conv > 8) return "these Gated DeltaNet dimensions";
        return hp.rope_factors.empty() ? std::string() : "per-frequency RoPE factors (rope_freqs.weight)";
    }
    if (hp.graph != GraphKind::TRANSFORMER) return "Gated DeltaNet recurrent layers";
    if (vulkan && hp.is_moe)                return "mixture-of-experts layers";
    if (hp.n_ff_shexp > 0)                  return "shared experts";
    if (vulkan && !hp.rope_factors.empty()) return "per-frequency RoPE factors (rope_freqs.weight)";
    if (hp.no_rope_interval > 0)            return "layers without RoPE";
    if (hp.residual_scale != 1.0f || hp.logit_scale != 1.0f) return "residual/logit scaling";
    if (vulkan && hp.attn_scale != 0.0f)    return "a custom attention scale";
    if (vulkan && hp.sliding_window > 0 && hp.swa_period > 0) {
        if (hp.swa_own_rope) return "per-layer RoPE bases";
        // Windowed and global layers only differ once the context outgrows the window.
        if (max_seq > hp.sliding_window) return "alternating sliding-window layers";
    }
    return std::string();
}

} // namespace hydroxl
} // namespace agr
