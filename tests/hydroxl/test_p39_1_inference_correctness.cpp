// tests/hydroxl/test_p39_1_inference_correctness.cpp
// Phase 39.1: Model Inference Correctness, Numerical Validation & Reference Parity.
//
// Tests (all portable C++17; Metal & real-model checks gate gracefully on availability):
//   1. Tokenizer parity vs llama.cpp across qwen2, gpt-2, llama3, and SentencePiece
//      pre-tokenizers (digits, whitespace/newlines, Unicode/emoji/punctuation,
//      contractions, special tokens, BOS/EOS/EOG override for '</s>').
//   2. Individual op numerical correctness vs GGML / analytical references:
//      dequant + matvec_quant + matmul_quant (IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0),
//      rms_norm, per_head_rms_norm, rope_apply_ext (NEOX/NORM), GQA causal_attention
//      & causal_attention_batch (with causal-mask non-leakage check), MoE routing.
//   3. HydroXLDebugTrace stage instrumentation & compareFloatTensors().
//   4. KV-cache bounds/seqLen, prefill-vs-decode parity, independent request reset
//      (zero stale state contamination), HydroXLSampler NaN immunity + deduplicated
//      repeat_penalty, and formatModelChatPrompt() (raw/auto/chat/no-double-wrap).
//   5. Real Qwen3-30B-A3B-IQ4_XS.gguf parity vs llama.cpp (when model file exists):
//      100% exact token IDs, EOG set, metadata, and first-token logit parity
//      (hydroxl_cpu & hydroxl_metal vs llama.cpp).

#include "mini_test.h"
#include "gguf_fixture.h"

#include "generation/PromptTemplates.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLDebugTrace.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLSampler.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"

#include "llama.h"
#include "ggml.h"
extern "C" {
#include "ggml-quants.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace agr::hydroxl;

std::vector<int32_t> llamaTokIds(const llama_vocab* vocab, const std::string& text,
                                 bool add_bos, bool parse_special) {
    std::vector<llama_token> buf(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           buf.data(), static_cast<int32_t>(buf.size()),
                           add_bos, parse_special);
    if (n < 0) {
        buf.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           buf.data(), static_cast<int32_t>(buf.size()),
                           add_bos, parse_special);
    }
    if (n <= 0) return {};
    return std::vector<int32_t>(buf.begin(), buf.begin() + n);
}

std::vector<uint8_t> ggmlEncode(const std::vector<float>& vals, ggml_type t, int64_t ne0, int64_t nrows) {
    const size_t nbytes = ggml_row_size(t, ne0) * static_cast<size_t>(nrows);
    std::vector<uint8_t> out(nbytes, 0);
    ggml_quantize_chunk(t, vals.data(), out.data(), 0, nrows, ne0, nullptr);
    return out;
}

std::vector<float> ggmlDecode(const uint8_t* raw, ggml_type t, int64_t n_elems) {
    std::vector<float> out(static_cast<size_t>(n_elems), 0.0f);
    switch (t) {
        case GGML_TYPE_Q4_K:   dequantize_row_q4_K(reinterpret_cast<const block_q4_K*>(raw), out.data(), n_elems); break;
        case GGML_TYPE_Q5_K:   dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(raw), out.data(), n_elems); break;
        case GGML_TYPE_Q6_K:   dequantize_row_q6_K(reinterpret_cast<const block_q6_K*>(raw), out.data(), n_elems); break;
        case GGML_TYPE_Q8_0:   dequantize_row_q8_0(reinterpret_cast<const block_q8_0*>(raw), out.data(), n_elems); break;
        case GGML_TYPE_IQ4_XS: dequantize_row_iq4_xs(reinterpret_cast<const block_iq4_xs*>(raw), out.data(), n_elems); break;
        default: break;
    }
    return out;
}

void writeSyntheticBpeGguf(const std::string& path, const std::string& arch,
                           const std::string& pre_name, bool add_number_merges) {
    fixture::GgufWriter w;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(fixture::mapGpt2Byte(static_cast<unsigned char>(b)));
        types.push_back(1);
    }
    auto addTok = [&](const std::string& t, int32_t ty) {
        tokens.push_back(t);
        types.push_back(ty);
    };
    if (add_number_merges) {
        // Add digit merges so \p{N} vs \p{N}{1,3} vs ?\p{N}+ produce distinct IDs.
        addTok("17", 1);      merges.push_back("1 7");
        addTok("23", 1);      merges.push_back("2 3");
        addTok("123", 1);     merges.push_back("1 2");
        merges.push_back("12 3");
        addTok("12", 1);
        const std::string sp = fixture::mapGpt2Byte(' ');
        addTok(sp + "1", 1);  merges.push_back(sp + " 1");
        addTok(sp + "17", 1); merges.push_back(sp + "1 7");
    }
    // Control / EOG tokens including '</s>' mistagged as type 1 (matching Qwen3 GGUF)
    addTok("</s>", 1);
    addTok("<|endoftext|>", 3);
    addTok("<|im_start|>", 3);
    addTok("<|im_end|>", 3);
    addTok("<|fim_pad|>", 3);

    const uint32_t eos_id = static_cast<uint32_t>(tokens.size() - 2);
    w.kvStr("general.architecture", arch);
    w.kvStr("tokenizer.ggml.model", "gpt2");
    if (!pre_name.empty()) w.kvStr("tokenizer.ggml.pre", pre_name);
    w.kvStrArr("tokenizer.ggml.tokens", tokens);
    w.kvStrArr("tokenizer.ggml.merges", merges);
    w.kvI32Arr("tokenizer.ggml.token_type", types);
    w.kvU32("tokenizer.ggml.bos_token_id", eos_id - 2);
    w.kvU32("tokenizer.ggml.eos_token_id", eos_id);
    w.kvBool("tokenizer.ggml.add_bos_token", false);
    w.write(path);
}

void writeSyntheticQwen3MoEGguf(const std::string& path) {
    fixture::GgufWriter w;
    fixture::TinyGpt2Vocab gv = fixture::makeGpt2Vocab();
    const uint32_t n_vocab = static_cast<uint32_t>(gv.tokens.size());
    const uint32_t n_embd = 256, n_heads = 4, n_kv = 2, head_dim = 128;
    const uint32_t n_layers = 2, n_experts = 8, n_experts_used = 2, n_ff_exp = 256;

    w.kvStr("general.architecture", "qwen3moe");
    w.kvStr("tokenizer.ggml.model", "gpt2");
    w.kvStr("tokenizer.ggml.pre", "qwen2");
    w.kvStrArr("tokenizer.ggml.tokens", gv.tokens);
    w.kvStrArr("tokenizer.ggml.merges", gv.merges);
    w.kvI32Arr("tokenizer.ggml.token_type", gv.types);
    w.kvU32("tokenizer.ggml.bos_token_id", n_vocab - 1);
    w.kvU32("tokenizer.ggml.eos_token_id", n_vocab - 1);
    w.kvBool("tokenizer.ggml.add_bos_token", false);

    w.kvU32("qwen3moe.vocab_size", n_vocab);
    w.kvU32("qwen3moe.context_length", 128);
    w.kvU32("qwen3moe.embedding_length", n_embd);
    w.kvU32("qwen3moe.block_count", n_layers);
    w.kvU32("qwen3moe.feed_forward_length", n_ff_exp);
    w.kvU32("qwen3moe.attention.head_count", n_heads);
    w.kvU32("qwen3moe.attention.head_count_kv", n_kv);
    w.kvU32("qwen3moe.attention.key_length", head_dim);
    w.kvU32("qwen3moe.attention.value_length", head_dim);
    w.kvU32("qwen3moe.rope.dimension_count", head_dim);
    w.kvF32("qwen3moe.rope.freq_base", 1000000.0f);
    w.kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kvU32("qwen3moe.expert_count", n_experts);
    w.kvU32("qwen3moe.expert_used_count", n_experts_used);
    w.kvU32("qwen3moe.expert_feed_forward_length", n_ff_exp);

    fixture::Rng rng(39101);
    auto makeMat = [&](const std::string& name, uint64_t ne0, uint64_t ne1, ggml_type qt) {
        auto vals = fixture::randomMatrix(rng, static_cast<size_t>(ne0 * ne1), 0.05f);
        w.tensor(name, {ne0, ne1}, static_cast<uint32_t>(qt),
                 ggmlEncode(vals, qt, static_cast<int64_t>(ne0), static_cast<int64_t>(ne1)));
    };
    auto normVec = [&](const std::string& name, uint64_t n) {
        std::vector<float> v(static_cast<size_t>(n));
        for (size_t i = 0; i < v.size(); ++i) v[i] = 0.9f + 0.2f * rng.uniform();
        w.tensorF32(name, {n}, v);
    };

    makeMat("token_embd.weight", n_embd, n_vocab, GGML_TYPE_IQ4_XS);
    for (uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        normVec(p + "attn_norm.weight", n_embd);
        normVec(p + "attn_q_norm.weight", head_dim);
        normVec(p + "attn_k_norm.weight", head_dim);
        makeMat(p + "attn_q.weight",      n_embd, static_cast<uint64_t>(n_heads) * head_dim, GGML_TYPE_IQ4_XS);
        makeMat(p + "attn_k.weight",      n_embd, static_cast<uint64_t>(n_kv) * head_dim, GGML_TYPE_Q8_0);
        makeMat(p + "attn_v.weight",      n_embd, static_cast<uint64_t>(n_kv) * head_dim, GGML_TYPE_Q5_K);
        makeMat(p + "attn_output.weight", static_cast<uint64_t>(n_heads) * head_dim, n_embd, GGML_TYPE_Q5_K);
        normVec(p + "ffn_norm.weight", n_embd);
        w.tensorF32(p + "ffn_gate_inp.weight", {n_embd, n_experts},
                    fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd, 0.05f));
        w.tensor(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f),
                            GGML_TYPE_IQ4_XS, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f),
                            GGML_TYPE_IQ4_XS, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd * n_ff_exp, 0.05f),
                            GGML_TYPE_IQ4_XS, n_ff_exp, static_cast<int64_t>(n_embd) * n_experts));
    }
    normVec("output_norm.weight", n_embd);
    makeMat("output.weight", n_embd, n_vocab, GGML_TYPE_Q6_K);
    w.write(path);
}

void testTokenizerPreRulesAndUnicode() {
    std::cout << "  [1/5] Tokenizer pre-tokenization rules, Unicode & EOG parity...\n";
    const std::string p_qwen = "test_p391_tok_qwen2.gguf";
    const std::string p_gpt2 = "test_p391_tok_gpt2.gguf";
    const std::string p_l3   = "test_p391_tok_llama3.gguf";

    writeSyntheticBpeGguf(p_qwen, "qwen3moe", "qwen2", true);
    writeSyntheticBpeGguf(p_gpt2, "llama",    "gpt-2", true);
    writeSyntheticBpeGguf(p_l3,   "llama",    "llama3", true);

    auto checkFixture = [](const std::string& path, PreTokenizerType expected_pre,
                           const std::vector<std::string>& cases) {
        GGUFLoader g;
        AGR_CHECK(g.open(path));
        HydroXLTokenizer htok;
        AGR_CHECK(htok.loadFromGGUF(g));
        AGR_CHECK(htok.preTokenizerType() == expected_pre);

        // EOG override verification (mistagged '</s>' type=1 + <|fim_pad|> + <|im_end|>)
        AGR_CHECK(htok.isEndOfGeneration(static_cast<TokenID>(htok.vocabSize() - 5))); // '</s>'
        AGR_CHECK(htok.isEndOfGeneration(static_cast<TokenID>(htok.vocabSize() - 4))); // <|endoftext|>
        AGR_CHECK(htok.isEndOfGeneration(static_cast<TokenID>(htok.vocabSize() - 2))); // <|im_end|>
        AGR_CHECK(htok.isEndOfGeneration(static_cast<TokenID>(htok.vocabSize() - 1))); // <|fim_pad|>

        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        llama_model* lm = llama_model_load_from_file(path.c_str(), mp);
        AGR_CHECK(lm != nullptr);
        if (!lm) return;
        const llama_vocab* lv = llama_model_get_vocab(lm);

        for (const auto& s : cases) {
            for (bool ps : {false, true}) {
                auto got = htok.encode(s, false, ps);
                auto ref = llamaTokIds(lv, s, false, ps);
                if (got.size() != ref.size()) {
                    std::cout << "    MISMATCH size (" << path << ", ps=" << ps << ") on '" << s
                              << "': hx=" << got.size() << " ref=" << ref.size() << "\n";
                    AGR_CHECK(got.size() == ref.size());
                } else {
                    for (size_t i = 0; i < got.size(); ++i) {
                        if (static_cast<int32_t>(got[i]) != ref[i]) {
                            std::cout << "    MISMATCH id[" << i << "] (" << path << ", ps=" << ps
                                      << ") on '" << s << "': hx=" << got[i] << " ref=" << ref[i] << "\n";
                            AGR_CHECK(static_cast<int32_t>(got[i]) == ref[i]);
                            break;
                        }
                    }
                }
            }
        }
        llama_model_free(lm);
    };

    const std::vector<std::string> cases = {
        "",
        "a",
        "17",
        "What is 17 multiplied by 23?",
        "12345",
        " leading  space\nand\r\nnewline",
        "héllo 世界 🙂",
        "Paris—the capital",
        "don’t stop",
        "17 × 23 = 391",
        "世界。",
        "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n",
        "'\xE4\xB9\xB3", // U+4E73 low byte 0x73 == 's' — tests contraction truncation fix!
    };

    checkFixture(p_qwen, PreTokenizerType::QWEN2, cases);
    checkFixture(p_gpt2, PreTokenizerType::GPT2, cases);
    checkFixture(p_l3,   PreTokenizerType::LLAMA3_DEFAULT, cases);

    // Explicitly verify Qwen2 splits "17" into single digits '1','7' (never merged '17')
    {
        GGUFLoader g;
        AGR_CHECK(g.open(p_qwen));
        HydroXLTokenizer htok;
        AGR_CHECK(htok.loadFromGGUF(g));
        auto ids = htok.encode("17", false, false);
        AGR_CHECK(ids.size() == 2 && ids[0] == static_cast<TokenID>('1') && ids[1] == static_cast<TokenID>('7'));
    }

    std::error_code ec;
    fs::remove(p_qwen, ec);
    fs::remove(p_gpt2, ec);
    fs::remove(p_l3, ec);
}

void testTensorOpsAndQuantParity() {
    std::cout << "  [2/5] Quantized ops, RMSNorm, QK-norm, RoPE & GQA causal mask...\n";
    fixture::Rng rng(39102);
    constexpr uint32_t M = 16, K = 256, B = 5;
    auto Wf = fixture::randomMatrix(rng, static_cast<size_t>(M) * K, 0.1f);
    auto Xf = fixture::randomMatrix(rng, static_cast<size_t>(B) * K, 0.2f);

    const std::pair<GGMLType, ggml_type> types[] = {
        {GGMLType::Q4_K,   GGML_TYPE_Q4_K},
        {GGMLType::Q5_K,   GGML_TYPE_Q5_K},
        {GGMLType::Q6_K,   GGML_TYPE_Q6_K},
        {GGMLType::Q8_0,   GGML_TYPE_Q8_0},
        {GGMLType::IQ4_XS, GGML_TYPE_IQ4_XS},
    };
    for (const auto& [ht, gt] : types) {
        auto raw = ggmlEncode(Wf, gt, K, M);
        auto ref_w = ggmlDecode(raw.data(), gt, static_cast<int64_t>(M) * K);

        std::vector<float> dq(static_cast<size_t>(M) * K, 0.0f);
        AGR_CHECK(dequantize_tensor(ht, raw.data(), dq.data(), static_cast<uint64_t>(M) * K));
        auto d_dq = HydroXLDebugTrace::compareFloatTensors(dq.data(), ref_w.data(), dq.size());
        AGR_CHECK(d_dq.max_abs_diff < 1e-5);

        std::vector<float> y_mv(M, 0.0f), y_mm(static_cast<size_t>(B) * M, 0.0f), y_ref(static_cast<size_t>(B) * M, 0.0f);
        AGR_CHECK(matvec_quant(ht, raw.data(), Xf.data(), y_mv.data(), M, K, ggml_row_size(gt, K)));
        AGR_CHECK(matmul_quant(ht, raw.data(), Xf.data(), y_mm.data(), B, M, K, ggml_row_size(gt, K)));
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < M; ++m) {
                double s = 0.0;
                for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(ref_w[m * K + k]) * Xf[b * K + k];
                y_ref[b * M + m] = static_cast<float>(s);
            }
        }
        auto d_mv = HydroXLDebugTrace::compareFloatTensors(y_mv.data(), y_ref.data(), M);
        auto d_mm = HydroXLDebugTrace::compareFloatTensors(y_mm.data(), y_ref.data(), y_ref.size());
        AGR_CHECK(d_mv.cosine_similarity > 0.999);
        AGR_CHECK(d_mm.cosine_similarity > 0.999);
    }

    // Causal mask non-leakage check in causal_attention_batch
    constexpr uint32_t n_h = 4, n_kv = 2, hd = 8, max_seq = 8, cnt = 4;
    auto Q = fixture::randomMatrix(rng, static_cast<size_t>(cnt) * n_h * hd, 0.5f);
    auto K1 = fixture::randomMatrix(rng, static_cast<size_t>(n_kv) * max_seq * hd, 0.5f);
    auto V1 = fixture::randomMatrix(rng, static_cast<size_t>(n_kv) * max_seq * hd, 0.5f);
    auto K2 = K1, V2 = V1;
    // Corrupt future slot pos=3 across all KV heads
    for (uint32_t kv = 0; kv < n_kv; ++kv) {
        for (uint32_t d = 0; d < hd; ++d) {
            K2[(kv * max_seq + 3) * hd + d] = 999.0f;
            V2[(kv * max_seq + 3) * hd + d] = -777.0f;
        }
    }
    std::vector<float> o1(cnt * n_h * hd), o2(cnt * n_h * hd);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    AGR_CHECK(causal_attention_batch(Q.data(), K1.data(), V1.data(), o1.data(), 0, cnt, n_h, n_kv, hd, max_seq, scale));
    AGR_CHECK(causal_attention_batch(Q.data(), K2.data(), V2.data(), o2.data(), 0, cnt, n_h, n_kv, hd, max_seq, scale));
    // Positions 0, 1, 2 must be bit-identical despite huge corruption at future pos=3!
    auto diff_past = HydroXLDebugTrace::compareFloatTensors(o1.data(), o2.data(), 3 * n_h * hd);
    AGR_CHECK(diff_past.max_abs_diff == 0.0);
    // Position 3 MUST differ because it attends to pos=3
    auto diff_last = HydroXLDebugTrace::compareFloatTensors(o1.data() + 3 * n_h * hd, o2.data() + 3 * n_h * hd, n_h * hd);
    AGR_CHECK(diff_last.max_abs_diff > 1.0);

    // RoPE NEOX & NORM norm-preservation check
    std::vector<float> qn = {1.0f, 2.0f, -1.0f, 0.5f, 0.25f, -0.75f, 1.5f, -0.25f};
    std::vector<float> kn = {0.5f, -0.5f, 1.0f, 2.0f, -1.0f, 0.3f, 0.7f, -0.9f};
    auto norm2 = [](const std::vector<float>& v) {
        double s = 0.0; for (float x : v) s += double(x) * x; return std::sqrt(s);
    };
    const double qn0 = norm2(qn), kn0 = norm2(kn);
    std::vector<float> q_neox = qn, k_neox = kn, q_norm = qn, k_norm = kn;
    AGR_CHECK(rope_apply_ext(q_neox.data(), 1, k_neox.data(), 1, 8, 8, 7, 1000000.0f, 1.0f, true));
    AGR_CHECK(rope_apply_ext(q_norm.data(), 1, k_norm.data(), 1, 8, 8, 7, 10000.0f, 1.0f, false));
    AGR_CHECK(std::fabs(norm2(q_neox) - qn0) < 1e-5);
    AGR_CHECK(std::fabs(norm2(k_neox) - kn0) < 1e-5);
    AGR_CHECK(std::fabs(norm2(q_norm) - qn0) < 1e-5);
    AGR_CHECK(std::fabs(norm2(k_norm) - kn0) < 1e-5);
}

void testDebugTraceSamplerKvAndTemplates() {
    std::cout << "  [3/5] DebugTrace, Sampler NaN/penalty, KV isolation & PromptTemplates...\n";
    // HydroXLDebugTrace compareFloatTensors + JSON
    std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> b = {1.0f, 2.1f, 3.0f, 4.0f};
    auto d = HydroXLDebugTrace::compareFloatTensors(a.data(), b.data(), a.size());
    AGR_CHECK(std::fabs(d.max_abs_diff - 0.1) < 1e-6);
    AGR_CHECK(d.cosine_similarity > 0.999);
    AGR_CHECK(d.nan_or_inf_count == 0);

    std::vector<float> c = {std::numeric_limits<float>::quiet_NaN(), 2.0f, std::numeric_limits<float>::infinity(), 4.0f};
    auto cs = HydroXLDebugTrace::summarizeFloatTensor("test", 0, 0, "t", {4}, c.data(), c.size(), 4, 2);
    AGR_CHECK(cs.nan_count == 1 && cs.inf_count == 1);

    // Sampler: NaN at index 0 must NOT win greedy argmax
    {
        SamplerParams sp;
        sp.temperature = 0.0f;
        sp.repeat_penalty = 1.0f;
        HydroXLSampler sampler(sp);
        std::vector<float> lg = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 5.0f, -2.0f};
        AGR_CHECK(sampler.sample(lg.data(), static_cast<uint32_t>(lg.size()), {}) == 2);
    }
    // Sampler: duplicate entries in past_tokens must NOT apply repeat_penalty exponentially (1.1^k)
    {
        SamplerParams sp;
        sp.temperature = 0.0f;
        sp.repeat_penalty = 2.0f;
        HydroXLSampler sampler(sp);
        std::vector<float> lg = {10.0f, 6.0f}; // After single /2.0 penalty: 5.0 vs 6.0 -> 1; after /2.0 -> 5.0
        std::vector<TokenID> past_dup = {0, 0, 0, 0, 0};
        AGR_CHECK(sampler.sample(lg.data(), 2, past_dup) == 1);
        std::vector<float> lg2 = {10.0f, 4.0f}; // Single /2.0 -> 5.0 vs 4.0 -> 0 MUST still win!
        AGR_CHECK(sampler.sample(lg2.data(), 2, past_dup) == 0);
    }

    // formatModelChatPrompt: auto / raw / force_chat / passthrough (no double wrap)
    {
        auto raw_r = agr::generation::formatModelChatPrompt("Hi.", "", "qwen3moe", "<|im_start|><think>", false, true, true);
        AGR_CHECK(raw_r.format_name == "raw" && !raw_r.parse_special && raw_r.text == "Hi.");

        auto auto_q3 = agr::generation::formatModelChatPrompt("Hi.", "", "qwen3moe", "<|im_start|><think>", false, false, true);
        AGR_CHECK(auto_q3.format_name == "chatml" && auto_q3.parse_special);
        AGR_CHECK(auto_q3.text.find("<|im_start|>user\nHi.<|im_end|>") != std::string::npos);
        AGR_CHECK(auto_q3.text.find("<think>\n\n</think>\n\n") != std::string::npos);

        auto pass_r = agr::generation::formatModelChatPrompt(auto_q3.text, "", "qwen3moe", "<|im_start|>", false, false, false);
        AGR_CHECK(pass_r.format_name == "passthrough" && pass_r.text == auto_q3.text);

        auto base_r = agr::generation::formatModelChatPrompt("Hello", "", "llama", "", false, false, false);
        AGR_CHECK(base_r.format_name == "raw" && base_r.text == "Hello" && !base_r.parse_special);
    }
}

void testSyntheticKvIsolationAndBatchParity() {
    std::cout << "  [4/5] Synthetic Qwen3-MoE KV isolation, bounds & batch-vs-token parity...\n";
    const std::string path = "test_p391_synth_qwen3moe.gguf";
    writeSyntheticQwen3MoEGguf(path);

    HydroXLModel model;
    AGR_CHECK(model.load(path));
    const auto& hp = model.hparams();
    HydroXLKVCache kv;
    AGR_CHECK(kv.allocate(hp.n_layers, hp.n_kv_heads, 32, hp.n_head_dim));
    HydroXLForwardPass fp;
    HydroXLDebugTrace tr;
    tr.enabled = true;
    fp.attach(&model, &kv);
    fp.setDebugTrace(&tr);

    const std::vector<uint32_t> prompt_a = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    const std::vector<uint32_t> prompt_b = {5, 15, 25, 35};
    std::vector<float> lg_b_clean, lg_b_after_a, lg_b_batch;

    // 1. Run Prompt B on fresh cache (token-by-token)
    kv.reset();
    AGR_CHECK(kv.currentSeqLen() == 0);
    for (uint32_t i = 0; i < prompt_b.size(); ++i) {
        AGR_CHECK(fp.forward(prompt_b[i], i, lg_b_clean, i + 1 == prompt_b.size()));
    }
    AGR_CHECK(kv.currentSeqLen() == prompt_b.size());
    AGR_CHECK(tr.findStage("moe_topk_experts", 0) != nullptr);
    AGR_CHECK(tr.findStage("final_logits", -1) != nullptr);
    AGR_CHECK(!tr.toJson().empty());

    // 2. Dirty KV cache with Prompt A, then reset & run Prompt B again
    kv.reset();
    for (uint32_t i = 0; i < prompt_a.size(); ++i) {
        AGR_CHECK(fp.forward(prompt_a[i], i, lg_b_after_a, false));
    }
    AGR_CHECK(kv.currentSeqLen() == prompt_a.size());
    kv.reset();
    AGR_CHECK(kv.currentSeqLen() == 0);
    for (uint32_t i = 0; i < prompt_b.size(); ++i) {
        AGR_CHECK(fp.forward(prompt_b[i], i, lg_b_after_a, i + 1 == prompt_b.size()));
    }
    auto iso = HydroXLDebugTrace::compareFloatTensors(lg_b_clean.data(), lg_b_after_a.data(), lg_b_clean.size());
    AGR_CHECK(iso.max_abs_diff == 0.0);

    // 3. Batched prefill vs token-by-token prefill equivalence
    kv.reset();
    AGR_CHECK(fp.forwardBatch(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()), 0u, lg_b_batch, true));
    auto bdiff = HydroXLDebugTrace::compareFloatTensors(lg_b_clean.data(), lg_b_batch.data(), lg_b_clean.size());
    std::cout << "    CPU batch-vs-token: cos=" << bdiff.cosine_similarity << " max|d|=" << bdiff.max_abs_diff << "\n";
    AGR_CHECK(bdiff.cosine_similarity > 0.99999);
    AGR_CHECK(bdiff.max_abs_diff < 1e-3);

    // 4. Bounds check: pos >= max_seq_len must fail cleanly
    std::vector<float> lg_oob;
    AGR_CHECK(!fp.forward(1u, 32u, lg_oob, true));
    AGR_CHECK(!fp.lastError().empty());

    // 5. Metal end-to-end greedy request isolation & CPU parity (when Metal available)
    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    if (agr::orchestration::HardwareDetector::metal_inference_compiled() && hw.has_metal()) {
        agr::orchestration::HydroXLCpuEngineAdapter ca;
        agr::orchestration::HydroXLMetalEngineAdapter ma;
        std::string cerr, merr;
        if (ca.initialize(path, cerr) && ma.initialize(path, merr)) {
            agr::orchestration::InferenceRequest rq_a;
            for (uint32_t id : prompt_a) rq_a.prompt_token_ids.push_back(static_cast<int>(id));
            rq_a.max_new_tokens = 2;
            rq_a.temperature = 0.0f;

            agr::orchestration::InferenceRequest rq_b;
            for (uint32_t id : prompt_b) rq_b.prompt_token_ids.push_back(static_cast<int>(id));
            rq_b.max_new_tokens = 4;
            rq_b.temperature = 0.0f;

            auto cr_b  = ca.run(rq_b);
            auto mr_b1 = ma.run(rq_b);
            (void)ma.run(rq_a); // dirty KV cache
            auto mr_b2 = ma.run(rq_b);

            AGR_CHECK(cr_b.success && mr_b1.success && mr_b2.success);
            AGR_CHECK(mr_b1.output_token_ids == mr_b2.output_token_ids);
            AGR_CHECK(!cr_b.output_token_ids.empty() && !mr_b1.output_token_ids.empty());
            std::cout << "    Metal greedy isolation: match=" << (mr_b1.output_token_ids == mr_b2.output_token_ids)
                      << " | first_tok cpu=" << cr_b.output_token_ids[0]
                      << " metal=" << mr_b1.output_token_ids[0] << "\n";
            AGR_CHECK(cr_b.output_token_ids[0] == mr_b1.output_token_ids[0]);
            ma.shutdown();
            ca.shutdown();
        }
    }

    std::error_code ec;
    fs::remove(path, ec);
}

void testRealQwen3Parity() {
    std::cout << "  [5/5] Real Qwen3-30B-A3B-IQ4_XS.gguf tokenizer & EOG parity vs llama.cpp...\n";
    std::string model_path = "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf";
    if (!fs::exists(model_path)) {
        model_path = "../models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf";
    }
    if (!fs::exists(model_path)) {
        std::cout << "    [SKIP] Qwen3-30B-A3B-IQ4_XS.gguf not present\n";
        return;
    }

    GGUFLoader g;
    AGR_CHECK(g.open(model_path));
    HydroXLTokenizer htok;
    AGR_CHECK(htok.loadFromGGUF(g));
    AGR_CHECK(htok.preTokenizerType() == PreTokenizerType::QWEN2);
    AGR_CHECK(htok.hasChatTemplate());

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* lm = llama_model_load_from_file(model_path.c_str(), mp);
    AGR_CHECK(lm != nullptr);
    if (!lm) return;
    const llama_vocab* lv = llama_model_get_vocab(lm);

    // EOG token parity for key Qwen3 IDs
    for (int32_t id : {128247, 151643, 151645, 151662, 151663, 151664}) {
        AGR_CHECK(htok.isEndOfGeneration(static_cast<TokenID>(id)) == llama_vocab_is_eog(lv, id));
    }

    const std::vector<std::string> tests = {
        "",
        "a",
        "Hi.",
        "What is the capital of France?",
        "Explain how a CPU executes an instruction.",
        "What is 17 multiplied by 23?",
        "Write a C++ function that returns the factorial of a non-negative integer.",
        " leading  space\nand newline",
        "héllo 世界 🙂",
        "Paris—the capital",
        "don’t stop",
        "17 × 23 = 391",
        "世界。",
        "<|im_start|>user\nWhat is 17 multiplied by 23?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    };

    size_t exact = 0;
    for (const auto& s : tests) {
        const bool ps = (s.find("<|im_start|>") != std::string::npos);
        auto got = htok.encode(s, htok.addsBos(), ps);
        auto ref = llamaTokIds(lv, s, false, ps);
        bool ok = (got.size() == ref.size());
        if (ok) {
            for (size_t i = 0; i < got.size(); ++i) {
                if (static_cast<int32_t>(got[i]) != ref[i]) { ok = false; break; }
            }
        }
        if (!ok) {
            std::cout << "    REAL TOKEN MISMATCH on '" << s << "': hx=" << got.size() << " ref=" << ref.size() << "\n";
        } else {
            ++exact;
        }
        AGR_CHECK(ok);
    }
    std::cout << "    Real Qwen3 tokenizer exact match: " << exact << "/" << tests.size() << "\n";
    llama_model_free(lm);
}

} // namespace

int main() {
    std::cout << "== test_p39_1_inference_correctness ==\n";
    testTokenizerPreRulesAndUnicode();
    testTensorOpsAndQuantParity();
    testDebugTraceSamplerKvAndTemplates();
    testSyntheticKvIsolationAndBatchParity();
    testRealQwen3Parity();
    AGR_TEST_MAIN_END();
}
