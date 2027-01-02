// tests/hydroxl/test_arch_parity.cpp
// Every architecture graph in hydroxl::ArchRegistry against llama.cpp.
//
// Each case writes a tiny random-weight GGUF and compares last-token logits from
// HydroXL (one token at a time, and batched) with the bundled llama.cpp loading
// the very same file. Also covers split files, refusal of files the graphs would
// get wrong, recurrent-state safety, and Metal vs CPU when a Metal GPU exists.

#include "gguf_fixture.h"
#include "mini_test.h"

#include "llama.h"

#include "compat/ModelValidator.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/ArchRegistry.h"
#include "hydroxl/ExpertCache.h"
#include "hydroxl/GatedDeltaMetal.h"
#include "hydroxl/SpeculativeDecoder.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLMoE.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "orchestration/HydroXLEngineAdapter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::hydroxl;

namespace {

constexpr uint32_t E = 64, HEADS = 4, KV_HEADS = 2, HD = 16, FF = 96, CTX = 128;

struct Case {
    std::string label, arch;
    uint32_t    layers = 2;
    float       rope_base = 10000.0f;
    bool        qkv_bias = false, qk_norm = false, post_norms = false, tied = false;
    uint32_t    experts = 0, experts_used = 0, ff_exp = 0, ff_shexp = 0;
    bool        shexp_gate = false;
    bool        hybrid = false;  ///< Gated DeltaNet layers, attention on every 4th
    std::string ffn_norm = "ffn_norm.weight";
    std::vector<float> rope_freqs;
    uint32_t    type = fixture::GGML_F32;
    std::function<void(fixture::GgufWriter&, const std::string&)> extra;  ///< more metadata
    std::function<uint32_t(const std::string&)> mixed;  ///< the format of a tensor, where it is not `type`
    uint32_t    embd = E, heads = HEADS, kv_heads = KV_HEADS, head_dim = HD, delta_dim = 32, ctx = CTX;
};

/// Row-wise encoding; ggml encodes the types the fixture generator does not know.
std::vector<uint8_t> encodeWeights(const std::vector<float>& v, uint32_t type, uint64_t cols) {
    if (type == fixture::GGML_F16 || type == fixture::GGML_Q4_0 || type == fixture::GGML_Q8_0) return fixture::encodeTensorData(v, type);
    const auto t = static_cast<ggml_type>(type);
    const int64_t rows = static_cast<int64_t>(v.size() / cols);
    std::vector<uint8_t> raw(static_cast<size_t>(rows) * ggml_row_size(t, static_cast<int64_t>(cols)));
    ggml_quantize_chunk(t, v.data(), raw.data(), 0, rows, static_cast<int64_t>(cols), nullptr);
    return raw;
}

// Values a quantized file really holds, so an F32 file can carry identical weights.
std::vector<float> roundTrip(const std::vector<float>& v, uint32_t type, uint64_t cols) {
    const auto raw = encodeWeights(v, type, cols);
    std::vector<float> out(v.size());
    if (type == fixture::GGML_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), out.data(), static_cast<int64_t>(out.size()));
    } else if (type == fixture::GGML_Q4_0) {
        dequant_q4_0(raw.data(), out.data(), out.size());
    } else if (type == fixture::GGML_Q8_0) {
        dequant_q8_0(raw.data(), out.data(), out.size());
    } else {
        ggml_get_type_traits(static_cast<ggml_type>(type))->to_float(raw.data(), out.data(), static_cast<int64_t>(out.size()));
    }
    return out;
}

/// `expand` writes a quantized case's exact weight values as F32, or rounded to F16.
fixture::GgufWriter build(const Case& c, bool expand = false, uint32_t expanded = fixture::GGML_F32) {
    const uint32_t E = c.embd, HEADS = c.heads, KV_HEADS = c.kv_heads, HD = c.head_dim, CTX = c.ctx;
    fixture::GgufWriter w;
    const auto vocab = fixture::makeSpmVocab();
    const uint64_t V = vocab.tokens.size();
    const std::string a = c.arch + ".";
    w.kvStr("general.architecture", c.arch);
    w.kvStr("tokenizer.ggml.model", "llama");
    w.kvStrArr("tokenizer.ggml.tokens", vocab.tokens);
    w.kvF32Arr("tokenizer.ggml.scores", vocab.scores);
    w.kvI32Arr("tokenizer.ggml.token_type", vocab.types);
    w.kvU32("tokenizer.ggml.bos_token_id", 1);
    w.kvU32("tokenizer.ggml.eos_token_id", 2);
    w.kvU32("tokenizer.ggml.unknown_token_id", 0);
    w.kvU32(a + "vocab_size", static_cast<uint32_t>(V));
    w.kvU32(a + "context_length", CTX);
    w.kvU32(a + "embedding_length", E);
    w.kvU32(a + "block_count", c.layers);
    w.kvU32(a + "feed_forward_length", FF);
    w.kvU32(a + "attention.head_count", HEADS);
    w.kvU32(a + "attention.head_count_kv", KV_HEADS);
    w.kvU32(a + "attention.key_length", HD);
    w.kvU32(a + "attention.value_length", HD);
    w.kvF32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kvU32(a + "rope.dimension_count", c.hybrid ? HD / 2 : HD);
    w.kvF32(a + "rope.freq_base", c.rope_base);
    if (c.experts) {
        w.kvU32(a + "expert_count", c.experts);
        w.kvU32(a + "expert_used_count", c.experts_used);
        if (c.ff_exp) w.kvU32(a + "expert_feed_forward_length", c.ff_exp);
        if (c.ff_shexp) w.kvU32(a + "expert_shared_feed_forward_length", c.ff_shexp);
    }
    const uint32_t GK = 2, GV = 4, GD = c.delta_dim, CONV = 4;  // Gated DeltaNet shape
    if (c.hybrid) {
        w.kvU32(a + "ssm.conv_kernel", CONV);
        w.kvU32(a + "ssm.state_size", GD);
        w.kvU32(a + "ssm.group_count", GK);
        w.kvU32(a + "ssm.time_step_rank", GV);
        w.kvU32(a + "ssm.inner_size", GV * GD);
        w.kvU32(a + "full_attention_interval", 4);
    }
    if (c.extra) c.extra(w, a);

    uint64_t seed = 99;
    for (char ch : c.label) seed = seed * 131 + static_cast<unsigned char>(ch);
    fixture::Rng rng(seed);
    auto mat = [&](const std::string& n, std::vector<uint64_t> dims, float scale = 0.12f) {
        size_t count = 1;
        for (uint64_t d : dims) count *= static_cast<size_t>(d);
        const auto v = fixture::randomMatrix(rng, count, scale);
        // Routers stay F32, as in real files.
        const uint32_t t = n.find("gate_inp") != std::string::npos ? static_cast<uint32_t>(fixture::GGML_F32) : c.mixed ? c.mixed(n) : c.type;
        if (expand && t != fixture::GGML_F32) {
            w.tensor(n, dims, expanded, encodeWeights(roundTrip(v, t, dims[0]), expanded, dims[0]));
        } else {
            w.tensor(n, dims, t, encodeWeights(v, t, dims[0]));
        }
    };
    auto vec = [&](const std::string& n, std::vector<uint64_t> dims, float mean, float spread) {
        size_t count = 1;
        for (uint64_t d : dims) count *= static_cast<size_t>(d);
        std::vector<float> v(count);
        for (auto& x : v) x = mean + spread * (rng.uniform() - 0.5f);
        w.tensorF32(n, dims, v);
    };

    mat("token_embd.weight", {E, V}, 0.5f);
    vec("output_norm.weight", {E}, 1.0f, 0.3f);
    if (!c.tied) mat("output.weight", {E, V});
    if (!c.rope_freqs.empty()) w.tensorF32("rope_freqs.weight", {c.rope_freqs.size()}, c.rope_freqs);

    const uint64_t qd = HEADS * HD, kvd = KV_HEADS * HD, fe = c.ff_exp ? c.ff_exp : FF;
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        vec(b + "attn_norm.weight", {E}, 1.0f, 0.3f);
        vec(b + c.ffn_norm, {E}, 1.0f, 0.3f);
        if (c.hybrid && (l + 1) % 4 != 0) {
            const uint64_t ch = 2 * GK * GD + GV * GD;
            mat(b + "attn_qkv.weight", {E, ch});
            mat(b + "attn_gate.weight", {E, GV * GD});
            mat(b + "ssm_ba.weight", {E, 2 * GV}, 0.3f);
            mat(b + "ssm_out.weight", {GV * GD, E});
            vec(b + "ssm_conv1d.weight", {CONV, ch}, 0.2f, 1.0f);
            vec(b + "ssm_a", {GV}, -1.0f, 1.0f);
            vec(b + "ssm_dt.bias", {GV}, -1.0f, 1.0f);
            vec(b + "ssm_norm.weight", {GD}, 1.0f, 0.3f);
        } else {
            mat(b + "attn_q.weight", {E, c.hybrid ? 2 * qd : qd});
            mat(b + "attn_k.weight", {E, kvd});
            mat(b + "attn_v.weight", {E, kvd});
            mat(b + "attn_output.weight", {qd, E});
            if (c.qkv_bias) {
                vec(b + "attn_q.bias", {qd}, 0.0f, 0.1f);
                vec(b + "attn_k.bias", {kvd}, 0.0f, 0.1f);
                vec(b + "attn_v.bias", {kvd}, 0.0f, 0.1f);
            }
            if (c.qk_norm) {
                vec(b + "attn_q_norm.weight", {HD}, 1.0f, 0.3f);
                vec(b + "attn_k_norm.weight", {HD}, 1.0f, 0.3f);
            }
        }
        if (c.post_norms) {
            vec(b + "post_attention_norm.weight", {E}, 1.0f, 0.3f);
            vec(b + "post_ffw_norm.weight", {E}, 1.0f, 0.3f);
        }
        if (c.experts) {
            mat(b + "ffn_gate_inp.weight", {E, c.experts}, 0.4f);
            mat(b + "ffn_gate_exps.weight", {E, fe, c.experts});
            mat(b + "ffn_up_exps.weight", {E, fe, c.experts});
            mat(b + "ffn_down_exps.weight", {fe, E, c.experts});
            if (c.ff_shexp) {
                mat(b + "ffn_gate_shexp.weight", {E, c.ff_shexp});
                mat(b + "ffn_up_shexp.weight", {E, c.ff_shexp});
                mat(b + "ffn_down_shexp.weight", {c.ff_shexp, E});
                if (c.shexp_gate) mat(b + "ffn_gate_inp_shexp.weight", {E, 1});
            }
        } else {
            mat(b + "ffn_gate.weight", {E, FF});
            mat(b + "ffn_up.weight", {E, FF});
            mat(b + "ffn_down.weight", {FF, E});
        }
    }
    return w;
}

// 40 tokens: longer than the small sliding windows and the batched prefill chunk.
std::vector<uint32_t> prompt() {
    std::vector<uint32_t> p{1};
    for (uint32_t i = 1; i < 40; ++i) p.push_back(259 + (i * 7 + i * i) % 36);
    return p;
}

bool reference(const std::string& path, const std::vector<uint32_t>& toks, std::vector<float>& out) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t none[] = {nullptr};
    mp.devices = none;
    llama_model* m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) return false;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = CTX;
    cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context* ctx = llama_init_from_model(m, cp);
    bool ok = false;
    if (ctx) {
        std::vector<llama_token> t(toks.begin(), toks.end());
        if (llama_decode(ctx, llama_batch_get_one(t.data(), static_cast<int32_t>(t.size()))) == 0) {
            const float* l = llama_get_logits_ith(ctx, -1);
            if (l) out.assign(l, l + llama_vocab_n_tokens(llama_model_get_vocab(m)));
            ok = l != nullptr;
        }
        llama_free(ctx);
    }
    llama_model_free(m);
    return ok;
}

/// cached_experts > 0: read experts through a cache that holds only so many.
bool hydroxlLogits(const std::string& path, const std::vector<uint32_t>& toks, uint32_t chunk, std::vector<float>& out,
                   uint32_t cached_experts = 0) {
    HydroXLModel m;
    if (!m.load(path)) {
        std::cerr << "  load failed: " << m.lastError() << "\n";
        return false;
    }
    const auto& hp = m.hparams();
    if (cached_experts > 0) {
        std::string err;
        if (!m.enableExpertPaging(1ull << 30, err)) return false;
        const uint64_t slot = m.expertCache()->slotBytes();
        if (!m.enableExpertPaging(cached_experts * slot, err)) return false;
    }
    HydroXLKVCache kv;
    if (!kv.allocate(hp.kvLayers(), hp.n_kv_heads, CTX, hp.n_head_dim)) return false;
    HydroXLForwardPass fp;
    fp.attach(&m, &kv);
    const uint32_t n = static_cast<uint32_t>(toks.size());
    for (uint32_t p = 0; p < n; p += chunk) {
        const uint32_t cnt = std::min(chunk, n - p);
        const bool last = p + cnt == n;
        const bool ok = chunk == 1 ? fp.forward(toks[p], p, out, last)
                                   : fp.forwardBatch(toks.data() + p, cnt, p, out, last);
        if (!ok) {
            std::cerr << "  forward failed: " << fp.lastError() << "\n";
            return false;
        }
    }
    return true;
}

double maxDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1e9;
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return 1e9;
        d = std::max(d, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return d;
}

double spread(const std::vector<float>& v) {
    const auto mm = std::minmax_element(v.begin(), v.end());
    return static_cast<double>(*mm.second) - *mm.first;
}

size_t argmax(const std::vector<float>& v) {
    return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

std::vector<Case> cases() {
    std::vector<Case> all;
    auto add = [&](Case c) { all.push_back(std::move(c)); };
    Case c;

    c = {}; c.label = "llama"; c.arch = "llama"; add(c);
    c = {}; c.label = "llama_rope_freqs"; c.arch = "llama"; c.rope_base = 500000.0f;
    c.rope_freqs = {1, 1, 1.5f, 3, 6, 8, 8, 8}; add(c);
    c = {}; c.label = "llama_linear_rope"; c.arch = "llama";
    c.extra = [](fixture::GgufWriter& w, const std::string& a) {
        w.kvStr(a + "rope.scaling.type", "linear"); w.kvF32(a + "rope.scaling.factor", 4.0f); };
    add(c);
    c = {}; c.label = "mixtral"; c.arch = "llama"; c.experts = 4; c.experts_used = 2; add(c);
    c = {}; c.label = "internlm2"; c.arch = "internlm2"; add(c);
    c = {}; c.label = "xverse"; c.arch = "xverse"; add(c);
    c = {}; c.label = "ernie4_5"; c.arch = "ernie4_5"; c.tied = true; add(c);
    c = {}; c.label = "seed_oss"; c.arch = "seed_oss"; c.qkv_bias = true;
    c.ffn_norm = "post_attention_norm.weight"; add(c);
    c = {}; c.label = "smollm3"; c.arch = "smollm3"; c.layers = 5; add(c);

    auto granite = [](fixture::GgufWriter& w, const std::string& a) {
        w.kvF32(a + "embedding_scale", 3.0f); w.kvF32(a + "residual_scale", 0.6f);
        w.kvF32(a + "logit_scale", 2.0f); w.kvF32(a + "attention.scale", 0.15f); };
    c = {}; c.label = "granite"; c.arch = "granite"; c.extra = granite; add(c);
    c = {}; c.label = "granitemoe"; c.arch = "granitemoe"; c.experts = 4; c.experts_used = 2; c.extra = granite; add(c);
    c.label = "granitemoe_shared"; c.ff_shexp = 64; add(c);

    c = {}; c.label = "gemma2_window"; c.arch = "gemma2"; c.layers = 3; c.post_norms = c.tied = true;
    c.extra = [](fixture::GgufWriter& w, const std::string& a) {
        w.kvU32(a + "attention.sliding_window", 8);
        w.kvF32(a + "attn_logit_softcapping", 50.0f); w.kvF32(a + "final_logit_softcapping", 30.0f); };
    add(c);
    // Scores far above the cap, where Metal's own tanh is not a number
    c = {}; c.label = "gemma2_low_cap"; c.arch = "gemma2"; c.layers = 3; c.post_norms = c.tied = true;
    c.extra = [](fixture::GgufWriter& w, const std::string& a) {
        w.kvU32(a + "attention.sliding_window", 8); w.kvF32(a + "attn_logit_softcapping", 0.0005f); };
    add(c);
    c = {}; c.label = "gemma3_window"; c.arch = "gemma3"; c.layers = 7; c.post_norms = c.tied = c.qk_norm = true;
    c.rope_base = 1000000.0f;
    c.extra = [](fixture::GgufWriter& w, const std::string& a) {
        w.kvU32(a + "attention.sliding_window", 8);
        w.kvStr(a + "rope.scaling.type", "linear"); w.kvF32(a + "rope.scaling.factor", 8.0f); };
    add(c);

    c = {}; c.label = "qwen2moe"; c.arch = "qwen2moe"; c.qkv_bias = true; c.experts = 6; c.experts_used = 2;
    c.ff_exp = 32; c.ff_shexp = 64; c.shexp_gate = true; add(c);
    c = {}; c.label = "qwen3next"; c.arch = "qwen3next"; c.layers = 8; c.hybrid = c.qk_norm = true;
    c.experts = 6; c.experts_used = 3; c.ff_exp = 32; c.ff_shexp = 64; c.shexp_gate = true;
    c.ffn_norm = "post_attention_norm.weight"; add(c);

    // The same graphs through the quantized memory-mapped path.
    for (const char* base : {"internlm2", "xverse", "ernie4_5", "seed_oss", "smollm3", "granite", "granitemoe_shared",
                             "gemma3_window", "qwen2moe", "qwen3next", "mixtral"}) {
        for (size_t i = 0, n = all.size(); i < n; ++i) {
            if (all[i].label != base) continue;
            Case q = all[i];
            q.label = std::string(base) + "_f16";
            q.type = fixture::GGML_F16;
            add(q);
            q.label = std::string(base) + "_q4_0";
            q.type = fixture::GGML_Q4_0;
            add(q);
            q.label = std::string(base) + "_q8_0";
            q.type = fixture::GGML_Q8_0;
            add(q);
            if (q.hybrid) {  // the formats Qwen3-Coder-Next files use besides these
                for (const auto& [name, type] : {std::pair{"_q4_1", GGML_TYPE_Q4_1}, {"_q5_0", GGML_TYPE_Q5_0}, {"_q5_1", GGML_TYPE_Q5_1}}) {
                    q.label = std::string(base) + name;
                    q.type = type;
                    add(q);
                }
            }
        }
    }
    return all;
}

void testParity() {
    const auto toks = prompt();
    std::set<std::string> covered;
    for (const auto& c : cases()) {
        const std::string path = "test_arch_parity_" + c.label + ".gguf";
        AGR_CHECK(build(c).write(path));
        std::vector<float> ref, step, batch;
        // The reference gets the same weights as F32, so it computes the unrounded answer. (Given
        // non-F32 weights llama.cpp rounds activations to F16 or 8 bits.)
        const std::string ref_path = c.type == fixture::GGML_F32 ? path : "test_arch_parity_expanded.gguf";
        if (ref_path != path) AGR_CHECK(build(c, /*expand=*/true).write(ref_path));
        const bool ok = reference(ref_path, toks, ref) && hydroxlLogits(path, toks, 1, step) &&
                        hydroxlLogits(path, toks, 32, batch);
        AGR_CHECK(ok);
        if (ok) {
            const double ds = maxDiff(step, ref) / spread(ref), db = maxDiff(batch, ref) / spread(ref);
            std::cout << "  [" << c.label << "] relative max diff: step=" << ds << " batch=" << db
                      << " (logit range " << spread(ref) << ")\n";
            // llama.cpp keeps its KV cache in F16; that rounding is the remaining difference.
            double tol = 1e-3;
            if (c.type != fixture::GGML_F32 && c.type != fixture::GGML_F16) {
                // HydroXL's Q8_0/Q4_0 kernels round activations to 8 bits, as llama.cpp's do. Allow an
                // error of the same size as llama.cpp's own on this very model.
                std::vector<float> rounded;
                AGR_CHECK(reference(path, toks, rounded));
                tol = std::max(tol, 3.0 * maxDiff(rounded, ref) / spread(ref));
            } else {
                AGR_CHECK(argmax(step) == argmax(ref) && argmax(batch) == argmax(ref));
            }
            AGR_CHECK(ds < tol);
            AGR_CHECK(db < tol);
            covered.insert(c.arch);
        }
        const auto rep = compat::validateModelFile(path);
        if (!rep.usableBy("hydroxl_cpu")) std::cerr << rep.toText();
        AGR_CHECK(rep.usableBy("hydroxl_cpu"));
        std::remove(path.c_str());
        std::remove(ref_path.c_str());
    }
    // No architecture may be declared executable without a parity case here or in the older suites.
    const std::set<std::string> elsewhere = {"mistral", "qwen2", "phi3", "gemma", "qwen3", "qwen3moe"};
    for (const auto& d : ArchRegistry::instance().executable()) {
        AGR_CHECK(covered.count(d.name) || elsewhere.count(d.name));
    }
}

Case findCase(const std::string& label) {
    for (const auto& c : cases()) if (c.label == label) return c;
    return {};
}

void testSplitFiles() {
    const auto toks = prompt();
    const Case c = findCase("qwen3next");
    const std::string whole = "test_arch_parity_whole.gguf";
    build(c).write(whole);
    const auto parts = build(c).writeSplit("test_arch_parity_split", 3);
    std::vector<float> a, b, ref;
    AGR_CHECK(hydroxlLogits(whole, toks, 32, a));
    AGR_CHECK(hydroxlLogits(parts[0], toks, 32, b));
    AGR_CHECK(a == b);
    AGR_CHECK(hydroxlLogits(parts[2], toks, 32, b) && a == b);  // any shard may be named
    AGR_CHECK(reference(parts[0], toks, ref) && maxDiff(b, ref) / spread(ref) < 1e-3);
    AGR_CHECK(compat::validateModelFile(parts[0]).usableBy("hydroxl_cpu"));

    // Swapped shard: contents disagree with the file name.
    std::rename(parts[1].c_str(), "test_arch_parity_tmp.gguf");
    std::rename(parts[2].c_str(), parts[1].c_str());
    std::rename("test_arch_parity_tmp.gguf", parts[2].c_str());
    auto rep = compat::validateModelFile(parts[0]);
    AGR_CHECK(!rep.usableBy("hydroxl_cpu") && rep.firstError("file") && rep.firstError("file")->code == "GGUF_SHARD_MISMATCH");
    // Missing shard.
    std::remove(parts[1].c_str());
    rep = compat::validateModelFile(parts[0]);
    AGR_CHECK(!rep.usableBy("hydroxl_cpu") && rep.firstError("file") && rep.firstError("file")->code == "GGUF_SHARD_MISSING");
    HydroXLModel m;
    AGR_CHECK(!m.load(parts[0]) && !m.isLoaded());
    for (const auto& p : parts) std::remove(p.c_str());
    std::remove(whole.c_str());
}

void expectRefused(const Case& c, const std::string& code, const std::function<void(fixture::GgufWriter&)>& tweak) {
    const std::string path = "test_arch_parity_bad.gguf";
    auto w = build(c);
    tweak(w);
    w.write(path);
    const auto rep = compat::validateModelFile(path);
    const auto* e = rep.firstError("hydroxl");
    AGR_CHECK(!rep.usableBy("hydroxl_cpu") && e && e->code == code && !e->remediation.empty());
    if (!e || e->code != code) std::cerr << "  expected " << code << ", got " << (e ? e->code : "no error") << "\n";
    HydroXLModel m;
    AGR_CHECK(!m.load(path) && !m.isLoaded() && !m.lastError().empty());
    std::remove(path.c_str());
}

void testRefusals() {
    const Case c = findCase("llama");
    expectRefused(c, "ROPE_SCALING_UNSUPPORTED", [](fixture::GgufWriter& w) {
        w.kvStr("llama.rope.scaling.type", "yarn"); w.kvF32("llama.rope.scaling.factor", 4.0f); });
    expectRefused(c, "ROPE_SCALING_UNSUPPORTED", [](fixture::GgufWriter& w) {
        w.tensorF32("rope_factors_long.weight", {8}, std::vector<float>(8, 1.0f)); });
    expectRefused(c, "TENSOR_UNHANDLED", [](fixture::GgufWriter& w) {
        w.tensorF32("blk.1.ffn_down.bias", {E}, std::vector<float>(E, 0.5f)); });
    Case no_experts = findCase("qwen2moe");
    no_experts.experts = 0;
    expectRefused(no_experts, "HPARAM_INVALID", [](fixture::GgufWriter&) {});
    Case known = c;
    known.arch = "mamba2";  // in the catalog, but never executable
    expectRefused(known, "ARCH_UNSUPPORTED", [](fixture::GgufWriter&) {});
    AGR_CHECK(ArchRegistry::instance().recognized("mamba2") && !ArchRegistry::instance().find("mamba2"));
    AGR_CHECK(!ArchRegistry::instance().find("phi2"));
}

orchestration::InferenceRequest request(std::vector<int> ids, int n) {
    orchestration::InferenceRequest r;
    r.prompt_token_ids = std::move(ids);
    r.max_new_tokens = n;
    r.temperature = 0.0f;
    return r;
}

void testRecurrentState() {
    const std::string path = "test_arch_parity_state.gguf";
    build(findCase("qwen3next")).write(path);
    {
        HydroXLModel m;
        AGR_CHECK(m.load(path));
        const auto& hp = m.hparams();
        HydroXLKVCache kv;
        AGR_CHECK(kv.allocate(hp.kvLayers(), hp.n_kv_heads, CTX, hp.n_head_dim));
        HydroXLForwardPass fp;
        fp.attach(&m, &kv);
        std::vector<float> first, again, l;
        AGR_CHECK(fp.forward(5, 0, first) && fp.forward(6, 1, l));
        AGR_CHECK(!fp.forward(6, 1, l));  // a rewind must fail, not reuse advanced state
        AGR_CHECK(fp.forward(5, 0, again) && first == again);  // position 0 starts clean
    }
    // KV prefix reuse gives the same tokens as a cold start, whether or not the prefix extends.
    std::string err;
    orchestration::HydroXLCpuEngineAdapter warm;
    AGR_CHECK(warm.initialize(path, err));
    auto turn = [&](std::vector<int> ids) {
        auto r = request(ids, 6);
        r.reuse_kv_prefix = true;
        const auto w = warm.run(r);
        orchestration::HydroXLCpuEngineAdapter cold;
        AGR_CHECK(cold.initialize(path, err));
        const auto c = cold.run(request(ids, 6));
        AGR_CHECK(w.success && c.success && w.output_token_ids == c.output_token_ids);
        ids.insert(ids.end(), w.output_token_ids.begin(), w.output_token_ids.end());
        return ids;
    };
    auto ids = turn({1, 260, 261, 262, 263});
    ids.push_back(264);
    turn(ids);                       // extends
    turn({1, 260, 261, 270, 271});   // diverges: must restart
    std::remove(path.c_str());
}

// A cache far smaller than the model changes where weights come from, never a single logit.
void testPagedExperts() {
    size_t ran = 0;
    for (const auto& c : cases()) {
        if (!c.experts) continue;
        const std::string path = "test_arch_parity_paged.gguf";
        build(c).write(path);
        for (uint32_t chunk : {1u, 17u}) {
            std::vector<float> plain, paged;
            AGR_CHECK(hydroxlLogits(path, prompt(), chunk, plain));
            AGR_CHECK(hydroxlLogits(path, prompt(), chunk, paged, std::max(2u, c.experts_used)));
            const bool same = plain == paged;
            AGR_CHECK(same);
            if (!same) std::cerr << "  [" << c.label << "] paging changed the logits by " << maxDiff(plain, paged) << "\n";
            ++ran;
        }
        std::remove(path.c_str());
    }
    AGR_CHECK(ran >= 10);
    std::cout << "  " << ran << " runs with paged experts are bit-identical\n";

    // The compact router used for predictions ranks experts like the real one.
    Case c = findCase("qwen3next");
    c.experts = 32;
    const std::string path = "test_arch_parity_paged.gguf";
    build(c).write(path);
    HydroXLModel m;
    std::string err;
    AGR_CHECK(m.load(path) && m.enableExpertPaging(64u << 20, err));
    const auto& hp = m.hparams();
    std::vector<float> x(hp.n_embd), normed(hp.n_embd), router(hp.n_experts);
    uint32_t right = 0, asked = 0;
    for (uint32_t i = 0; i < 200; ++i) {
        for (uint32_t j = 0; j < hp.n_embd; ++j) x[j] = std::sin(static_cast<float>(i * 131 + j * j * 7));
        const auto& w = m.layer(i % hp.n_layers);
        rms_norm(x.data(), w.ffn_norm.data(), normed.data(), hp.n_embd, hp.rms_norm_eps);
        matvec(w.ffn_gate_inp.data(), normed.data(), router.data(), hp.n_experts, hp.n_embd);
        const uint32_t best = static_cast<uint32_t>(argmax(router));
        moe_prefetch(hp, w, x.data(), 1);
        m.expertCache()->resetStats();
        ExpertWeights e;
        AGR_CHECK(m.expertCache()->acquire(w.index, &best, 1, &e, err));
        m.expertCache()->release(w.index, &best, 1);
        right += static_cast<uint32_t>(m.expertCache()->stats().predicted_right);
        ++asked;
    }
    AGR_CHECK(right == asked);
    std::remove(path.c_str());
}

/// Long prompts of the same graph on the GPU's matrix units: passes of up to 1,024 tokens, which need a model large
/// enough to fill their tiles. The units compute in half precision, and random weights amplify any rounding. How much
/// is measured: rounding nothing but the weights on the CPU is the yardstick for what the units may differ.
void testGatedDeltaWide() {
    if (GatedDeltaMetal::workingSetLimit() == 0) return;
    const std::string path = "test_arch_parity_wide.gguf", other = "test_arch_parity_wide_cpu.gguf";
    Case c = findCase("qwen3next_q4_1");
    c.layers = 5;
    c.experts = 32;
    c.experts_used = 4;
    c.ff_exp = c.ff_shexp = c.embd = c.head_dim = 256;
    c.heads = 2;
    c.kv_heads = 1;
    c.delta_dim = 64;
    c.ctx = 1280;
    // Real files mix formats from layer to layer. Q5_0 is one the units do not know: only that tensor may leave them.
    c.mixed = [](const std::string& name) -> uint32_t {
        const auto has = [&](const char* s) { return name.find(s) != std::string::npos; };
        if (!has("shexp") && !has("attn_k") && !has("attn_v") && !has("ssm")) return GGML_TYPE_Q4_1;
        return has("blk.0.") || has("blk.3.") ? GGML_TYPE_Q8_0 : has("blk.2.") ? GGML_TYPE_Q5_0 : GGML_TYPE_Q5_1;
    };
    build(c).write(path);
    const uint32_t longest = 1130, total = longest + 3;
    std::vector<uint32_t> toks{1};
    for (uint32_t i = 1; i < total; ++i) toks.push_back(259 + (i * 7 + i * i + i / 36 * 5) % 36);

    const auto onCpu = [&](uint32_t weights) {
        std::vector<std::vector<float>> out(total);
        build(c, /*expand=*/true, weights).write(other);
        HydroXLModel m;
        HydroXLKVCache kv;
        HydroXLForwardPass fp;
        bool ok = m.load(other) && kv.allocate(m.hparams().kvLayers(), m.hparams().n_kv_heads, c.ctx, m.hparams().n_head_dim);
        fp.attach(&m, &kv);
        for (uint32_t p = 0; ok && p < total; ++p) ok = fp.forward(toks[p], p, out[p], true);
        AGR_CHECK(ok);
        return out;
    };
    const auto want = onCpu(fixture::GGML_F32), rounded = onCpu(fixture::GGML_F16);
    const auto typical = [](std::vector<double> v) {  // median and 90th percentile
        std::sort(v.begin(), v.end());
        return std::pair{v[v.size() / 2], v[v.size() * 9 / 10]};
    };
    std::vector<double> yard;
    for (uint32_t p = 15; p < total; ++p) yard.push_back(maxDiff(rounded[p], want[p]) / spread(want[p]));
    const auto [y50, y90] = typical(yard);

    for (const uint32_t cached : {3 * c.experts, c.layers * c.experts}) {
        HydroXLModel m;
        GatedDeltaMetal gpu;
        std::string err;
        bool ok = m.load(path) && gpu.init(m, c.ctx, 1ull << 30, err);
        if (!ok) std::cerr << "  " << err << "\n";
        AGR_CHECK(ok);
        if (!ok) break;
        if (gpu.maxBatch() <= 32) {
            std::cout << "  long passes NOT tested here: " << gpu.unitsReason() << "\n";
            AGR_CHECK(!gpu.unitsReason().empty() && gpu.unitsReason().find("do not compile") == std::string::npos);
            break;
        }
        m.expertCache()->limit(cached);
        // Prompts of many lengths, also over one pass, each followed by single tokens that depend on all its state.
        std::vector<double> after_prompt, after_singles;
        for (uint32_t n = 16; ok && n <= longest; n = n < 1000 ? n + 29 : n + 8) {
            std::vector<float> got;
            ok = gpu.run(toks.data(), n, 0, got, true, err);
            if (ok) after_prompt.push_back(maxDiff(got, want[n - 1]) / spread(want[n - 1]));
            for (uint32_t p = n; ok && p < n + 3; ++p) {
                ok = gpu.run(&toks[p], 1, p, got, true, err);
                if (ok) after_singles.push_back(maxDiff(got, want[p]) / spread(want[p]));
            }
        }
        // A conversation: passes that begin in the middle of a context short enough for every position to matter.
        // They round as one long pass does, so the two have to agree far better than either does with the CPU.
        double apart = 0;
        for (uint32_t part = 16; ok && part < 40; ++part) {
            std::vector<float> whole, parts;
            ok = gpu.run(toks.data(), 4 * part, 0, whole, true, err);
            for (uint32_t p = 0; ok && p < 4 * part; p += part) ok = gpu.run(toks.data() + p, part, p, parts, true, err);
            if (ok) apart = std::max(apart, maxDiff(parts, whole) / spread(whole));
        }
        if (!ok) std::cerr << "  " << err << "\n";
        AGR_CHECK(ok);
        if (!ok) break;
        const auto [p50, p90] = typical(after_prompt);
        const auto [s50, s90] = typical(after_singles);
        std::cout << "  long passes, " << cached << " experts cached: median and 90th percentile of the largest difference " << p50 << ", "
                  << p90 << "; single tokens after them " << s50 << ", " << s90 << "; one pass against several at most " << apart << "; weights rounded on the CPU " << y50 << ", " << y90 << "\n";
        AGR_CHECK(p50 < 3 * y50 && p90 < 3 * y90);
        AGR_CHECK(s50 < 3 * y50 && s90 < 3 * y90);
        AGR_CHECK(apart < y50 / 3);
        AGR_CHECK(m.expertCache()->stats().evictions > 0 || cached > 3 * c.experts);
    }
    std::remove(path.c_str());
    std::remove(other.c_str());
}

/// The Gated DeltaNet graph on the GPU computes with unrounded activations, so its logits must match the
/// F32 CPU graph on the same weight values, however the prompt is split and however it signals.
void testGatedDeltaMetal() {
    if (GatedDeltaMetal::workingSetLimit() == 0) {
        std::cout << "  no usable Metal device\n";
        return;
    }
    const std::string path = "test_arch_parity_gpu.gguf", exact = "test_arch_parity_gpu_f32.gguf";
    const auto toks = prompt();
    const uint32_t n = static_cast<uint32_t>(toks.size());
    for (const auto& c : cases()) {
        if (!c.hybrid) continue;
        build(c).write(path);
        build(c, /*expand=*/true).write(exact);
        std::vector<float> ref, got;
        AGR_CHECK(hydroxlLogits(exact, toks, 1, ref));
        double worst = 0;
        bool ok = true;
        for (const bool signal : {false, true}) {
            for (const uint32_t cached : {0u, 2 * c.experts_used}) {
                HydroXLModel m;
                std::string err;
                GatedDeltaMetal gpu;
                ok = ok && m.load(path) && m.enableExpertPaging(64u << 20, err);
                const uint64_t slot = ok ? m.expertCache()->slotBytes() : 0;
                ok = ok && gpu.init(m, CTX, cached ? cached * slot : 64u << 20, err);
                if (ok) gpu.setSharedSignalling(signal);
                for (const uint32_t chunk : {1u, 5u, 32u}) {
                    for (uint32_t p = 0; ok && p < n; p += chunk) {
                        const uint32_t k = std::min(chunk, n - p);
                        ok = gpu.run(toks.data() + p, k, p, got, p + k == n, err);
                    }
                    if (ok) {
                        const double diff = maxDiff(got, ref) / spread(ref);
                        if (diff >= 1e-3) {
                            std::cerr << "  [" << c.label << "] signal=" << signal << " cached=" << cached << " chunk=" << chunk
                                      << ": relative max diff " << diff << "\n";
                        }
                        worst = std::max(worst, diff);
                    }
                }
                if (!ok) std::cerr << "  [" << c.label << "] " << err << "\n";
            }
        }
        std::cout << "  [" << c.label << "] GPU against F32 CPU: relative max diff " << worst << "\n";
        AGR_CHECK(ok && worst < 1e-3);
    }

    // Single tokens after a batch, as in every conversation: positions must not come from before the batch.
    {
        build(findCase("qwen3next")).write(path);
        HydroXLModel m;
        std::string err;
        GatedDeltaMetal gpu;
        AGR_CHECK(m.load(path) && gpu.init(m, CTX, 64u << 20, err));
        std::vector<std::vector<float>> ref(n);
        bool ok = true;
        for (uint32_t p = 0; p < n; ++p) ok = ok && gpu.run(&toks[p], 1, p, ref[p], true, err);
        double worst = 0;
        std::vector<float> got;
        for (uint32_t single = 1; single < 5; ++single) {
            for (uint32_t p = 0; ok && p < n;) {
                for (uint32_t i = 0; ok && i < single && p < n; ++i, ++p) {
                    ok = gpu.run(&toks[p], 1, p, got, true, err);
                    worst = std::max(worst, maxDiff(got, ref[p]) / spread(ref[p]));
                }
                const uint32_t k = std::min(3u, n - p);
                if (k > 0) ok = ok && gpu.run(&toks[p], k, p, got, true, err);
                p += k;
            }
        }
        std::cout << "  single tokens and batches in turn: relative max diff " << worst << "\n";
        AGR_CHECK(ok && worst < 1e-4);
    }

    // If the GPU gives up waiting in the middle of a sequence, the state is rebuilt and the answer is the same. Short of
    // memory, a token's experts cannot all stay pinned, so the GPU gets a command buffer per layer and never waits. The
    // test sets the state of the memory itself, so that it does not depend on what else is open on this machine.
    for (const auto pressure : {SystemMemoryPressure::NORMAL, SystemMemoryPressure::WARNING}) {
        const bool waits = pressure == SystemMemoryPressure::NORMAL;
        MemoryTelemetry::setSimulatedAvailableBytesForTesting(8ull << 30, pressure);
        const Case c = findCase("qwen3next");
        build(c).write(path);
        std::vector<float> ref, got;
        HydroXLModel m;
        std::string err;
        GatedDeltaMetal gpu;
        AGR_CHECK(hydroxlLogits(path, toks, 1, ref) && m.load(path) && gpu.init(m, CTX, 64u << 20, err));
        if (gpu.sharedSignalling()) {
            bool ok = true;
            for (uint32_t p = 0; p < n; ++p) {
                if (p == n / 2) gpu.setSharedSignalling(true, 0);  // the next command buffers give up at once
                ok = ok && gpu.run(&toks[p], 1, p, got, true, err);
            }
            std::cout << "  " << (waits ? "recovered from: " + gpu.fallbackReason() : "never waits with little memory") << "\n";
            AGR_CHECK(ok && gpu.sharedSignalling() == !waits && gpu.fallbackReason().empty() == !waits && gpu.nextPosition() == n);
            AGR_CHECK(ok && maxDiff(got, ref) / spread(ref) < 1e-3);
        }
    }
    MemoryTelemetry::clearSimulatedAvailableBytesForTesting();

    // A file that becomes unreadable ends the token with an error instead of hanging the GPU.
    build(findCase("qwen3next")).write(path);
    for (const bool signal : {false, true}) {
        build(findCase("qwen3next")).write(path);
        HydroXLModel m;
        std::string err;
        GatedDeltaMetal gpu;
        AGR_CHECK(m.load(path) && gpu.init(m, CTX, 64u << 20, err));
        gpu.setSharedSignalling(signal);
        std::filesystem::resize_file(path, std::filesystem::file_size(path) / 20 * 19);
        std::vector<float> got;
        AGR_CHECK(!gpu.run(toks.data(), 1, 0, got, true, err) && err.find("Reading expert weights") != std::string::npos);
        AGR_CHECK(!gpu.run(toks.data(), 1, 1, got, true, err));  // the state is unusable until a restart
    }
    std::remove(path.c_str());
    std::remove(exact.c_str());
}

/// Another program can take the GPU's memory at any time. Whatever fails then, the model gives some of its own back,
/// rebuilds its state and ends up with the same scores.
void testGpuOutOfMemory() {
    if (GatedDeltaMetal::workingSetLimit() == 0) return;
    const std::string path = "test_arch_parity_full.gguf";
    const auto toks = prompt();
    const uint32_t n = static_cast<uint32_t>(toks.size()), half = n / 2;
    build(findCase("qwen3next")).write(path);
    HydroXLModel m;
    std::string err;
    GatedDeltaMetal gpu;
    AGR_CHECK(m.load(path) && gpu.init(m, CTX, 64u << 20, err));
    // A prompt in batches, a few answers, guesses that are taken back, and more answers
    std::vector<float> guesses;
    const auto talk = [&](std::vector<float>& out) {
        bool ok = gpu.run(toks.data(), half, 0, out, true, err);
        uint32_t p = half;
        for (; ok && p < half + 3; ++p) ok = gpu.run(&toks[p], 1, p, out, true, err);
        ok = ok && gpu.save(err) && gpu.run(toks.data(), 3, p, guesses, true, err, true) && gpu.restore(err);
        ok = ok && gpu.run(&toks[p], 2, p, out, true, err);
        for (p += 2; ok && p < n; ++p) ok = gpu.run(&toks[p], 1, p, out, true, err);
        return ok && gpu.nextPosition() == n;
    };
    for (const bool signal : {false, true}) {
        gpu.setSharedSignalling(signal);
        std::vector<float> ref, got;
        AGR_CHECK(talk(ref) && gpu.stats().memory_recoveries == 0);
        const auto guessed = guesses;
        uint32_t failures = 0;
        bool ok = true;
        double worst = 0;
        for (uint32_t skip = 0; ok && skip < 400; skip += skip < 12 ? 1 : 11) {
            gpu.resetStats();
            MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(skip, 1 + skip % 2);
            ok = talk(got);
            MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 0);
            if (gpu.stats().memory_recoveries == 0) break;  // beyond the end
            ++failures;
            worst = std::max({worst, maxDiff(got, ref) / spread(ref), maxDiff(guesses, guessed) / spread(guessed)});
        }
        std::cout << "  out of GPU memory at " << failures << " places, signal=" << signal << ": relative max diff " << worst << " " << err << "\n";
        AGR_CHECK(ok && failures > 10 && worst < 1e-4);
        AGR_CHECK(gpu.fallbackReason().empty() && (!signal || gpu.sharedSignalling()));

        // No end to it: a plain message after a few tries, and the next conversation works again.
        MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(signal ? 20 : 0, 1u << 30);
        AGR_CHECK(!talk(got) && err == kGpuOutOfMemory);
        MemoryTelemetry::setSimulatedGpuMemoryFailuresForTesting(0, 0);
        AGR_CHECK(talk(got) && maxDiff(got, ref) / spread(ref) < 1e-4);
        gpu.resetStats();
    }
    std::remove(path.c_str());
}

/// Feeds a text that repeats itself, with a surprise now and then, with and without checking guesses. The
/// scores after every token must be the same. Guessing is forced even where it does not pay.
void testSpeculationOnGraphs() {
    const std::string path = "test_arch_parity_guess.gguf";
    const auto toks = prompt();
    const uint32_t n = static_cast<uint32_t>(toks.size()), count = CTX - n;
    std::vector<uint32_t> text;
    for (uint32_t i = 0; i < count; ++i) text.push_back(i % 17 == 16 ? toks[i % 5] + 1 : toks[i % 11]);
    for (const char* label : {"internlm2", "granitemoe_shared_q8_0", "mixtral_q4_0", "gemma3_window_f16", "qwen3next", "qwen3next_q4_0"}) {
        const Case c = findCase(label);
        build(c).write(path);
        for (const bool on_gpu : {false, true}) {
            if (on_gpu && (!c.hybrid || GatedDeltaMetal::workingSetLimit() == 0)) continue;
            std::vector<std::vector<float>> answers[2];
            SpeculativeDecoder::Stats stats;
            for (const bool guess : {false, true}) {
                HydroXLModel m;
                HydroXLKVCache kv;
                HydroXLForwardPass cpu;
                GatedDeltaMetal gpu;
                std::string err;
                AGR_CHECK(m.load(path));
                const auto& hp = m.hparams();
                SpeculativeDecoder::Model d;
                d.vocab = hp.vocab_size;
                d.max_seq = CTX;
                d.min_gain = 0.0;
                if (on_gpu) {
                    AGR_CHECK(gpu.init(m, CTX, 64u << 20, err));
                    d.run = [&](const uint32_t* t, uint32_t k, uint32_t p, bool every, std::vector<float>& out, std::string& e) {
                        return gpu.run(t, k, p, out, true, e, every);
                    };
                    d.truncate = [](uint32_t) {};
                    d.save = [&](std::string& e) { return gpu.save(e); };
                    d.restore = [&](std::string& e) { return gpu.restore(e); };
                } else {
                    AGR_CHECK(kv.allocate(hp.kvLayers(), hp.n_kv_heads, CTX, hp.n_head_dim));
                    cpu.attach(&m, &kv);
                    d.run = [&](const uint32_t* t, uint32_t k, uint32_t p, bool every, std::vector<float>& out, std::string&) {
                        return cpu.forwardBatch(t, k, p, out, true, every);
                    };
                    d.truncate = [&](uint32_t p) { kv.truncate(p); };
                    if (hp.hasRecurrentState()) {
                        d.save = [&](std::string&) { cpu.saveState(); return true; };
                        d.restore = [&](std::string&) { return cpu.restoreState(); };
                    }
                }
                std::vector<float> scores;
                bool ok = d.run(toks.data(), n, 0, false, scores, err);
                SpeculativeDecoder decoder(d, toks);
                for (uint32_t i = 0; i + 1 < count && ok; ++i) {
                    ok = guess ? decoder.step(text[i], n + i, count - i - 2, scores, err)
                               : d.run(&text[i], 1, n + i, false, scores, err);
                    answers[guess].push_back(scores);
                }
                // The conversation goes on after the last answer.
                ok = ok && (!guess || decoder.settle(err)) && d.run(&text.back(), 1, n + count - 1, false, scores, err);
                answers[guess].push_back(scores);
                if (!ok) std::cerr << "  [" << label << "] " << err << "\n";
                AGR_CHECK(ok);
                if (guess) stats = decoder.stats();
            }
            std::cout << "  [" << label << (on_gpu ? ", GPU" : "") << "] " << stats.passes << " passes, " << stats.accepted << " of "
                      << stats.guessed << " guesses right, " << stats.rewinds << " rewinds\n";
            double worst = 0;
            for (size_t i = 0; i < answers[0].size() && answers[1].size() == answers[0].size(); ++i) {
                worst = std::max(worst, maxDiff(answers[1][i], answers[0][i]) / spread(answers[0][i]));
            }
            std::cout << "    largest relative difference " << worst << "\n";
            AGR_CHECK(answers[0].size() == count && answers[1].size() == count);
#if defined(__APPLE__) && defined(__aarch64__)
            AGR_CHECK(worst == 0.0);
#else  // other BLAS libraries and x86 kernels may round single tokens and small batches differently
            AGR_CHECK(worst < 0.05);
#endif
            AGR_CHECK(stats.passes > 0 && stats.accepted > 0 && stats.rewinds > 0);
        }
    }
    std::remove(path.c_str());
}

void testMetal() {
    size_t ran = 0;
    for (const auto& c : cases()) {
        const std::string path = "test_arch_parity_metal.gguf";
        build(c).write(path);
        const bool usable = compat::validateModelFile(path).usableBy("hydroxl_metal");
        orchestration::HydroXLMetalEngineAdapter mtl;
        std::string err;
        const bool up = mtl.initialize(path, err);
        if (!up && err.find("Metal") != std::string::npos && err.find("cannot run") == std::string::npos) {
            std::cout << "  no usable Metal device: " << err << "\n";
            std::remove(path.c_str());
            return;
        }
        // Preflight and the adapter must agree on what the Metal graph can run.
        AGR_CHECK(up == usable);
        if (up != usable) std::cerr << "  [" << c.label << "] usable=" << usable << " init=" << up << " " << err << "\n";
        if (up) {
            orchestration::HydroXLCpuEngineAdapter cpu;
            // This graph does not round activations on the GPU, so compare it with the CPU doing neither.
            const bool exact = c.hybrid && c.type != fixture::GGML_F32;
            if (exact) build(c, /*expand=*/true).write("test_arch_parity_metal_f32.gguf");
            AGR_CHECK(cpu.initialize(exact ? "test_arch_parity_metal_f32.gguf" : path, err));
            std::vector<int> ids;
            for (uint32_t t : prompt()) ids.push_back(static_cast<int>(t));
            const auto a = mtl.run(request(ids, 12)), b = cpu.run(request(ids, 12));
            const bool same = a.success && b.success && a.output_token_ids == b.output_token_ids;
            std::cout << "  [metal " << c.label << "] " << (same ? "matches CPU" : "DIFFERS from CPU: " + a.error) << "\n";
            AGR_CHECK(same);
            ++ran;
            if (exact) {
                cpu.shutdown();
                std::remove("test_arch_parity_metal_f32.gguf");
            }
        }
        std::remove(path.c_str());
    }
    std::cout << "  " << ran << " fixtures ran on Metal\n";
}

/// Manual check on a real model: test_arch_parity <model.gguf> [tokens to generate]. Teacher-forces a short text and
/// compares every position's logits. Weights stay file-backed in both engines, so a model larger
/// than RAM runs slowly instead of swapping. Then both engines continue the text greedily, twice,
/// with the same thread count: the first pass includes disk reads, the second mostly does not.
int compareRealModel(const std::string& path, int generate) {
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); };
    const auto report = [](const char* engine, int pass, size_t prompt, double pre, int made, double dec) {
        std::printf("  %-10s pass %d: prefill %.2f tok/s, decode %.2f tok/s\n", engine, pass, static_cast<double>(prompt) / pre, made / dec);
        std::fflush(stdout);
    };
    std::vector<llama_token> want, got;
    const std::string text = "Write a Python function that returns the n-th Fibonacci number.\n\n"
                             "def fibonacci(n):\n    if n < 2:\n        return n\n    return";
    std::vector<llama_token> toks(256);
    std::vector<std::vector<float>> ref;
    {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_extra_bufts = false;  // no repacked copy of the weights
        ggml_backend_dev_t none[] = {nullptr};
        mp.devices = none;
        llama_model* m = llama_model_load_from_file(path.c_str(), mp);
        if (!m) return 1;
        const llama_vocab* v = llama_model_get_vocab(m);
        const int n = llama_tokenize(v, text.c_str(), static_cast<int32_t>(text.size()), toks.data(), 256, true, false);
        if (n <= 0) return 1;
        toks.resize(static_cast<size_t>(n));
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 512;
        cp.n_threads = cp.n_threads_batch = static_cast<int32_t>(hydroxl_cpu_thread_count());
        llama_context* ctx = llama_init_from_model(m, cp);
        if (!ctx) return 1;
        for (int pass = 1; pass <= 2 && generate > 0; ++pass) {
            llama_memory_clear(llama_get_memory(ctx), true);
            want.clear();
            auto t0 = Clock::now();
            if (llama_decode(ctx, llama_batch_get_one(toks.data(), static_cast<int32_t>(toks.size()))) != 0) return 1;
            const double pre = seconds(t0);
            t0 = Clock::now();
            for (int i = 0; i < generate; ++i) {
                const float* l = llama_get_logits_ith(ctx, -1);
                llama_token t = static_cast<llama_token>(std::max_element(l, l + llama_vocab_n_tokens(v)) - l);
                want.push_back(t);
                if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) return 1;
            }
            report("llama.cpp", pass, toks.size(), pre, generate, seconds(t0));
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (llama_token t : toks) {
            if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) return 1;
            const float* l = llama_get_logits_ith(ctx, -1);
            ref.emplace_back(l, l + llama_vocab_n_tokens(v));
        }
        llama_free(ctx);
        llama_model_free(m);
    }
    std::cout << "llama.cpp done: " << toks.size() << " tokens" << std::endl;

    HydroXLModel m;
    if (!m.load(path)) { std::cerr << m.lastError() << "\n"; return 1; }
    const auto& hp = m.hparams();
    HydroXLKVCache kv;
    if (!kv.allocate(hp.kvLayers(), hp.n_kv_heads, 512, hp.n_head_dim)) return 1;
    std::string why;
    const uint64_t budget = ExpertCache::recommendedBudget(m.mappedBytes() - m.expertBytes());
    if (m.expertBytes() > budget && !m.enableExpertPaging(budget, why)) { std::cerr << why << "\n"; return 1; }
    HydroXLForwardPass fp;
    fp.attach(&m, &kv);
    for (int pass = 1; pass <= 2 && generate > 0; ++pass) {
        std::vector<float> l;
        std::vector<uint32_t> prompt(toks.begin(), toks.end());
        got.clear();
        auto t0 = Clock::now();
        if (!fp.forwardBatch(prompt.data(), static_cast<uint32_t>(prompt.size()), 0, l)) { std::cerr << fp.lastError() << "\n"; return 1; }
        const double pre = seconds(t0);
        t0 = Clock::now();
        for (int i = 0; i < generate; ++i) {
            got.push_back(static_cast<llama_token>(argmax(l)));
            if (!fp.forward(static_cast<uint32_t>(got.back()), static_cast<uint32_t>(toks.size()) + static_cast<uint32_t>(i), l)) return 1;
        }
        report("hydroxl", pass, toks.size(), pre, generate, seconds(t0));
    }
    if (generate > 0) {
        const size_t same = static_cast<size_t>(std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin());
        std::cout << "  greedy continuation: first " << same << " of " << generate << " tokens identical\n";
    }
    size_t agree = 0;
    double worst = 1.0;
    std::vector<float> l;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!fp.forward(static_cast<uint32_t>(toks[i]), static_cast<uint32_t>(i), l)) { std::cerr << fp.lastError() << "\n"; return 1; }
        double dot = 0, a = 0, b = 0;
        for (size_t j = 0; j < l.size(); ++j) { dot += double(l[j]) * ref[i][j]; a += double(l[j]) * l[j]; b += double(ref[i][j]) * ref[i][j]; }
        const double cos = dot / std::sqrt(a * b);
        worst = std::min(worst, cos);
        const bool same = argmax(l) == argmax(ref[i]);
        agree += same;
        std::cout << "  pos " << i << " cosine=" << cos << " top1 " << argmax(l) << (same ? " ==" : " != ") << (same ? "" : std::to_string(argmax(ref[i]))) << std::endl;
    }
    std::cout << "top-1 agreement " << agree << "/" << toks.size() << ", worst cosine " << worst << "\n";
    return 0;
}

} // namespace

/// Writes a small model for other tests: --write qwen3moe|qwen3next <file>, or <prefix> <parts> for a split one.
int writeModel(const std::string& arch, const std::string& target, int parts) {
    Case c = findCase("qwen3next");
    if (arch == "qwen3moe") {
        c = {};
        c.label = c.arch = arch;
        c.qk_norm = true;
        c.experts = 6;
        c.experts_used = 2;
        c.ff_exp = 64;
    } else if (arch != c.arch) {
        std::cerr << "unknown model " << arch << "\n";
        return 1;
    }
    if (parts > 1) return build(c).writeSplit(target, static_cast<uint16_t>(parts)).size() == static_cast<size_t>(parts) ? 0 : 1;
    return build(c).write(target) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 3 && std::string(argv[1]) == "--write") return writeModel(argv[2], argv[3], argc > 4 ? std::atoi(argv[4]) : 1);
    llama_backend_init();
    if (argc > 1) return compareRealModel(argv[1], argc > 2 ? std::atoi(argv[2]) : 0);
    llama_log_set([](ggml_log_level lvl, const char* t, void*) { if (lvl >= GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    std::cout << "=== Architecture parity against llama.cpp ===\n";
    testParity();
    std::cout << "=== Split GGUF ===\n";
    testSplitFiles();
    std::cout << "=== Refusals ===\n";
    testRefusals();
    std::cout << "=== Recurrent state ===\n";
    testRecurrentState();
    std::cout << "=== Paged experts ===\n";
    testPagedExperts();
    std::cout << "=== Gated DeltaNet on the GPU ===\n";
    testGatedDeltaMetal();
    testGpuOutOfMemory();
    testGatedDeltaWide();
    std::cout << "=== Checking guesses ===\n";
    testSpeculationOnGraphs();
    std::cout << "=== Metal vs CPU ===\n";
    testMetal();
    llama_backend_free();
    AGR_TEST_MAIN_END()
}
