// Decoding token by token on Metal with the default kernels, checked against the CPU computing the same model with its
// weights expanded to F32. The CPU rounds nothing there, so the reference shares neither kernels nor rounding.

#include "gguf_fixture.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/MetalTensorOps.h"

#include "ggml.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace agr::hydroxl;

namespace {

int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::cerr << "FAIL: " << what << "\n"; }
}

struct Spec {
    std::string label, arch;
    uint32_t embd, heads, kv, hd, ff;
    GGMLType attn, value, gate_up, down, head;
    bool qk_norm = false, bias = false, moe = false;
    std::vector<float> rope_freqs = {};
};

constexpr uint32_t kVocab = 96, kLayers = 2, kContext = 320, kExperts = 16, kUsed = 8;

std::vector<uint8_t> quantize(GGMLType t, const std::vector<float>& src, uint64_t rows, uint64_t cols) {
    const size_t row = cols / ggml_type_block_size(t) * ggml_type_block_bytes(t);
    std::vector<uint8_t> out(rows * row);
    for (uint64_t r = 0; r < rows; ++r) {
        const float* s = src.data() + r * cols;
        void* d = out.data() + r * row;
        const int64_t k = static_cast<int64_t>(cols);
        switch (t) {
            case GGMLType::IQ4_XS: quantize_row_iq4_xs_ref(s, static_cast<block_iq4_xs*>(d), k); break;
            case GGMLType::Q4_K:   quantize_row_q4_K_ref(s, static_cast<block_q4_K*>(d), k); break;
            case GGMLType::Q5_K:   quantize_row_q5_K_ref(s, static_cast<block_q5_K*>(d), k); break;
            case GGMLType::Q6_K:   quantize_row_q6_K_ref(s, static_cast<block_q6_K*>(d), k); break;
            case GGMLType::Q8_0:   quantize_row_q8_0_ref(s, static_cast<block_q8_0*>(d), k); break;
            default: std::cerr << "no quantizer\n"; std::exit(1);
        }
    }
    return out;
}

/// ggml's own expansion, so that an error in ours cannot hide.
std::vector<float> expand(GGMLType t, const std::vector<uint8_t>& raw, uint64_t rows, uint64_t cols) {
    std::vector<float> out(rows * cols);
    const int64_t n = static_cast<int64_t>(out.size());
    switch (t) {
        case GGMLType::IQ4_XS: dequantize_row_iq4_xs(reinterpret_cast<const block_iq4_xs*>(raw.data()), out.data(), n); break;
        case GGMLType::Q4_K:   dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(raw.data()), out.data(), n); break;
        case GGMLType::Q5_K:   dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(raw.data()), out.data(), n); break;
        case GGMLType::Q6_K:   dequantize_row_q6_K(reinterpret_cast<const block_q6_K*>(raw.data()), out.data(), n); break;
        default:               dequantize_row_q8_0(reinterpret_cast<const block_q8_0*>(raw.data()), out.data(), n); break;
    }
    return out;
}

void write(const Spec& s, const std::string& path, bool as_f32) {
    fixture::GgufWriter w;
    const std::string a = s.arch + ".";
    w.kvStr("general.architecture", s.arch);
    w.kvU32(a + "block_count", kLayers);
    w.kvU32(a + "embedding_length", s.embd);
    w.kvU32(a + "feed_forward_length", s.ff);
    w.kvU32(a + "attention.head_count", s.heads);
    w.kvU32(a + "attention.head_count_kv", s.kv);
    w.kvU32(a + "attention.key_length", s.hd);
    w.kvU32(a + "attention.value_length", s.hd);
    w.kvU32(a + "context_length", kContext);
    w.kvF32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kvF32(a + "rope.freq_base", 500000.0f);
    if (s.moe) {
        w.kvU32(a + "expert_feed_forward_length", s.ff);
        w.kvU32(a + "expert_count", kExperts);
        w.kvU32(a + "expert_used_count", kUsed);
    }
    std::vector<std::string> tokens;
    for (uint32_t i = 0; i < kVocab; ++i) tokens.push_back("t" + std::to_string(i));
    w.kvStrArr("tokenizer.ggml.tokens", tokens);
    w.kvF32Arr("tokenizer.ggml.scores", std::vector<float>(kVocab, 0.0f));
    w.kvI32Arr("tokenizer.ggml.token_type", std::vector<int32_t>(kVocab, 1));

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto random = [&](uint64_t n, float scale, float mean = 0.0f) {
        std::vector<float> v(n);
        for (auto& x : v) x = mean + scale * normal(rng);
        return v;
    };
    auto matrix = [&](const std::string& name, GGMLType t, uint64_t cols, uint64_t rows, uint64_t depth = 1) {
        const auto raw = quantize(t, random(cols * rows * depth, 1.0f / std::sqrt(static_cast<float>(cols))), rows * depth, cols);
        std::vector<uint64_t> dims = {cols, rows};
        if (depth > 1) dims.push_back(depth);
        if (as_f32) w.tensorF32(name, dims, expand(t, raw, rows * depth, cols));
        else w.tensor(name, dims, static_cast<uint32_t>(t), raw);
    };
    matrix("token_embd.weight", GGMLType::Q8_0, s.embd, kVocab);
    matrix("output.weight", s.head, s.embd, kVocab);
    w.tensorF32("output_norm.weight", {s.embd}, random(s.embd, 0.1f, 1.0f));
    if (!s.rope_freqs.empty()) w.tensorF32("rope_freqs.weight", {s.rope_freqs.size()}, s.rope_freqs);
    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        w.tensorF32(b + "attn_norm.weight", {s.embd}, random(s.embd, 0.1f, 1.0f));
        w.tensorF32(b + "ffn_norm.weight", {s.embd}, random(s.embd, 0.1f, 1.0f));
        matrix(b + "attn_q.weight", s.attn, s.embd, s.heads * s.hd);
        matrix(b + "attn_k.weight", s.attn, s.embd, s.kv * s.hd);
        matrix(b + "attn_v.weight", s.value, s.embd, s.kv * s.hd);
        matrix(b + "attn_output.weight", s.attn, s.heads * s.hd, s.embd);
        if (s.qk_norm) {
            w.tensorF32(b + "attn_q_norm.weight", {s.hd}, random(s.hd, 0.2f, 1.0f));
            w.tensorF32(b + "attn_k_norm.weight", {s.hd}, random(s.hd, 0.2f, 1.0f));
        }
        if (s.bias) {
            w.tensorF32(b + "attn_q.bias", {s.heads * s.hd}, random(s.heads * s.hd, 0.5f));
            w.tensorF32(b + "attn_k.bias", {s.kv * s.hd}, random(s.kv * s.hd, 0.5f));
            w.tensorF32(b + "attn_v.bias", {s.kv * s.hd}, random(s.kv * s.hd, 0.5f));
        }
        if (s.moe) {
            w.tensorF32(b + "ffn_gate_inp.weight", {s.embd, kExperts}, random(s.embd * kExperts, 0.3f));
            matrix(b + "ffn_gate_exps.weight", s.gate_up, s.embd, s.ff, kExperts);
            matrix(b + "ffn_up_exps.weight", s.gate_up, s.embd, s.ff, kExperts);
            matrix(b + "ffn_down_exps.weight", s.down, s.ff, s.embd, kExperts);
        } else {
            matrix(b + "ffn_gate.weight", s.gate_up, s.embd, s.ff);
            matrix(b + "ffn_up.weight", s.gate_up, s.embd, s.ff);
            matrix(b + "ffn_down.weight", s.down, s.ff, s.embd);
        }
    }
    w.write(path);
}

using Scores = std::map<uint32_t, std::vector<float>>;  // position -> scores
const std::vector<uint32_t> kPositions = {0, 1, 2, 7, 8, 9, 31, 64, 100, 129, 200, 299};

std::vector<uint32_t> text() {
    std::mt19937 rng(11);
    std::vector<uint32_t> t(300);
    for (auto& x : t) x = rng() % kVocab;
    return t;
}

bool wanted(uint32_t pos) { return std::find(kPositions.begin(), kPositions.end(), pos) != kPositions.end(); }

Scores onCpu(const std::string& path) {
    Scores out;
    HydroXLModel m;
    if (!m.load(path)) { check(false, "the CPU loads " + path); return out; }
    HydroXLKVCache kv;
    HydroXLForwardPass fp;
    if (!kv.allocate(kLayers, m.hparams().n_kv_heads, kContext, m.hparams().n_head_dim)) return out;
    fp.attach(&m, &kv);
    const auto t = text();
    for (uint32_t p = 0; p < t.size(); ++p) {
        std::vector<float> s;
        if (!fp.forward(t[p], p, s, wanted(p))) { check(false, fp.lastError()); return out; }
        if (wanted(p)) out[p] = s;
    }
    return out;
}

/// Queueing the next token's pass early must not change a single token: not when the caller follows the greedy choice,
/// and not when it feeds something else, starts over or reads a prompt in between.
void checkRunAhead(const Spec& s, const HydroXLModel& m, MetalTensorOps& ops) {
    auto generate = [&](bool ahead) {
        std::vector<uint32_t> out;
        uint32_t token = 3, best = 0;
        for (uint32_t p = 0; p < 120; ++p) {
            if (p == 50) {  // a prompt that replaces part of the context
                const std::vector<uint32_t> prompt = {5, 9, 2, 40, 41, 7};
                check(ops.forwardBatchGpu(m, prompt.data(), 6, 20, nullptr, true, &best), s.label + ": " + ops.lastError());
                out.push_back(best);
                token = best;
                p = 25;
                for (uint32_t q = 26; q < 50; ++q) {
                    check(ops.forwardTokenGpu(m, token, q, nullptr, true, true, &best, nullptr, ahead), ops.lastError());
                    out.push_back(token = best);
                }
                p = 50;
            }
            check(ops.forwardTokenGpu(m, token, p, nullptr, true, true, &best, nullptr, ahead), s.label + ": " + ops.lastError());
            out.push_back(best);
            token = p % 7 == 6 ? (best + 1) % kVocab : best;
            if (p % 31 == 30) {  // scores in between, for the token that was not expected
                std::vector<float> scores(kVocab);
                check(ops.forwardTokenGpu(m, token, ++p, scores.data(), true, true, nullptr), s.label + ": " + ops.lastError());
                token = static_cast<uint32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                out.push_back(token);
            }
        }
        ops.finishAhead();
        return out;
    };
    const auto plain = generate(false), ahead = generate(true);
    check(plain.size() > 120 && plain == ahead, s.label + ": the same tokens with and without queueing ahead");
}

/// False if there is no GPU to test on.
bool onMetal(const Spec& s, const std::string& path, Scores& out) {
    HydroXLModel m;
    if (!m.load(path, /*prefer_quantized_mmap=*/true)) { check(false, "the model loads"); return true; }
    MetalTensorOps ops;
    std::string err;
    if (!ops.initialize(err)) { std::cout << "  no usable Metal device: " << err << "\n"; return false; }
    bool ok = ops.registerMappedRegion(m.mappedData(), m.mappedSize());
    auto f32 = [&](const std::string& n, const std::vector<float>& v) {
        if (!v.empty()) ok = ops.uploadTensor(n, v.data(), static_cast<uint32_t>(v.size())) && ok;
    };
    auto quant = [&](const std::string& n, const QuantTensorView& v) { ok = ops.uploadQuantTensor(n, v) && ok; };
    f32("output_norm", m.outputNorm());
    quant("token_embd", m.tokenEmbeddingView());
    quant("output.weight", m.lmHeadView());
    for (uint32_t l = 0; l < kLayers; ++l) {
        const auto& w = m.layer(l);
        const std::string b = "blk." + std::to_string(l) + ".";
        f32(b + "attn_norm", w.attn_norm);     f32(b + "ffn_norm", w.ffn_norm);
        f32(b + "attn_q_norm", w.attn_q_norm); f32(b + "attn_k_norm", w.attn_k_norm);
        f32(b + "attn_q_bias", w.attn_q_bias); f32(b + "attn_k_bias", w.attn_k_bias); f32(b + "attn_v_bias", w.attn_v_bias);
        quant(b + "attn_q", w.attn_q_view);    quant(b + "attn_k", w.attn_k_view);
        quant(b + "attn_v", w.attn_v_view);    quant(b + "attn_output", w.attn_out_view);
        if (s.moe) {
            f32(b + "ffn_gate_inp", w.ffn_gate_inp);
            quant(b + "ffn_gate_exps", w.ffn_gate_exps_view);
            quant(b + "ffn_up_exps", w.ffn_up_exps_view);
            quant(b + "ffn_down_exps", w.ffn_down_exps_view);
        } else {
            quant(b + "ffn_gate", w.ffn_gate_view);
            quant(b + "ffn_up", w.ffn_up_view);
            quant(b + "ffn_down", w.ffn_down_view);
        }
    }
    check(ok, s.label + ": weights reach the GPU");
    check(ops.prepareTransformerState(m.hparams(), kContext, 1, false), s.label + ": " + ops.lastError());
    const auto t = text();
    for (uint32_t p = 0; p < t.size(); ++p) {
        std::vector<float> scores(kVocab);
        if (!ops.forwardTokenGpu(m, t[p], p, wanted(p) ? scores.data() : nullptr, wanted(p), true, nullptr)) {
            check(false, s.label + ": " + ops.lastError());
            break;
        }
        if (wanted(p)) out[p] = scores;
    }
    checkRunAhead(s, m, ops);
    ops.shutdown();
    return true;
}

/// Largest difference at any position, relative to the spread of the scores there.
double difference(const Scores& a, const Scores& b) {
    if (a.size() != kPositions.size() || b.size() != a.size()) return 1e9;
    double worst = 0.0;
    for (const auto& [p, x] : a) {
        const auto& y = b.at(p);
        const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
        double d = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(y[i])) return 1e9;
            d = std::max(d, std::fabs(static_cast<double>(x[i]) - y[i]));
        }
        worst = std::max(worst, d / (*hi - *lo));
    }
    return worst;
}

void setEnv(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

} // namespace

int main() {
    std::cout << "=== test_metal_decode ===\n";
#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
    const auto IQ4 = GGMLType::IQ4_XS, Q4 = GGMLType::Q4_K, Q5 = GGMLType::Q5_K, Q6 = GGMLType::Q6_K, Q8 = GGMLType::Q8_0;
    std::vector<float> factors(32);
    for (size_t i = 0; i < factors.size(); ++i) factors[i] = i < 12 ? 1.0f : i < 24 ? 1.0f + 0.5f * static_cast<float>(i - 11) : 8.0f;
    std::vector<Spec> specs = {
        {"qwen3moe, experts in IQ4_XS", "qwen3moe", 512, 8, 2, 128, 768, IQ4, Q5, IQ4, IQ4, Q6, true, false, true},
        {"qwen3, Q4_K_M", "qwen3", 512, 8, 4, 128, 1536, Q4, Q6, Q4, Q6, Q6, true},
        {"llama, Q4_K_M, frequency factors", "llama", 512, 8, 4, 64, 1536, Q4, Q6, Q4, Q6, Q6, false, false, false, factors},
        {"qwen2, Q8_0, biases, one query per key", "qwen2", 512, 8, 8, 64, 1024, Q8, Q8, Q8, Q8, Q8, false, true},
        {"llama, Q5_K, three queries per key", "llama", 768, 6, 2, 128, 1024, Q5, Q5, Q5, Q5, Q6},
        {"qwen3, IQ4_XS, sixteen queries per key", "qwen3", 512, 16, 1, 32, 1024, IQ4, Q8, IQ4, IQ4, Q6, true},
    };
    for (const auto& s : specs) {
        write(s, "test_metal_decode_f32.gguf", true);
        write(s, "test_metal_decode.gguf", false);
        const Scores cpu = onCpu("test_metal_decode_f32.gguf");
        // The whole context in one threadgroup per head, and spread over several. Products that take norms and sums along,
        // as small models use them, and separate steps, as large ones do.
        const std::pair<const char*, const char*> routes[] = {{"64", "1"}, {"4", "1"}, {"64", "0"}};
        for (const auto& [part, combined] : routes) {
            setEnv("HETEROACCEL_METAL_ATTENTION_PART", part);
            setEnv("HETEROACCEL_METAL_COMBINED_STEPS", combined);
            Scores gpu;
            if (!onMetal(s, "test_metal_decode.gguf", gpu)) return 0;
            const double d = difference(cpu, gpu);
            std::cout << "  " << s.label << ", " << part << " tokens per part, combined steps " << combined << ": largest relative difference " << d << "\n";
            check(d < 2e-3, s.label + " matches the CPU");
        }
    }
    setEnv("HETEROACCEL_METAL_ATTENTION_PART", nullptr);
    setEnv("HETEROACCEL_METAL_COMBINED_STEPS", nullptr);
    std::remove("test_metal_decode_f32.gguf");
    std::remove("test_metal_decode.gguf");
#else
    std::cout << "  built without Metal: nothing to test\n";
    (void)setEnv; (void)write; (void)onCpu; (void)onMetal; (void)difference;
#endif
    std::cout << g_checks << " checks, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
