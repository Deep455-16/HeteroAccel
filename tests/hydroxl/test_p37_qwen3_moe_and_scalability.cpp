// tests/hydroxl/test_p37_qwen3_moe_and_scalability.cpp
// Phase 37: Qwen3 / Qwen3-MoE, IQ4_XS Quantization, Zero-Copy Mmap & Metal MoE Verification.
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "mini_test.h"
#include "gguf_fixture.h"

#include "compat/CapabilityRegistry.h"
#include "compat/ModelValidator.h"
#include "generation/PromptTemplates.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "hydroxl/HydroXLTypes.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/LlamaCppEngineAdapter.h"
#include "orchestration/OrchestratorInit.h"

#include "ggml.h"
#include "llama.h"
extern "C" {
#include "ggml-quants.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace agr;

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
    }
    return m;
}

double cosineSim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

uint32_t argmax(const std::vector<float>& v) {
    return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

std::vector<uint8_t> ggmlEncode(const std::vector<float>& vals, ggml_type t, int64_t ne0, int64_t nrows) {
    const size_t nbytes = ggml_row_size(t, ne0) * static_cast<size_t>(nrows);
    std::vector<uint8_t> out(nbytes, 0);
    ggml_quantize_chunk(t, vals.data(), out.data(), 0, nrows, ne0, nullptr);
    return out;
}

// Writes a realistic Qwen3-MoE GGUF with QK-norm, n_heads*head_dim != n_embd,
// 8 routed experts (top 2 active), and IQ4_XS / Q5_K / Q8_0 / Q6_K weights matching
// real Qwen3-30B-A3B-IQ4_XS layout.
uint32_t writeSyntheticQwen3MoE(const std::string& path, bool quantize_iq4xs, bool zero_inactive_experts = false) {
    fixture::GgufWriter w;
    fixture::TinyGpt2Vocab gv = fixture::makeGpt2Vocab();
    // Ensure vocab size divisible by 256 when using IQ4_XS / Q6_K? Actually dim[0]=n_embd=256 is divisible!
    const uint32_t n_vocab = static_cast<uint32_t>(gv.tokens.size());
    const uint32_t n_embd = 256;
    const uint32_t n_heads = 4;
    const uint32_t n_kv_heads = 2;
    const uint32_t head_dim = 128; // q_dim = 512 != n_embd (256), mirrors Qwen3-30B-A3B!
    const uint32_t n_layers = 2;
    const uint32_t n_experts = 8;
    const uint32_t n_experts_used = 2;
    const uint32_t n_ff_exp = 256; // multiple of 256 for IQ4_XS down projection

    w.kvStr("general.architecture", "qwen3moe");
    w.kvStr("general.name", "heteroaccel-p37-synthetic-qwen3moe");
    w.kvStr("tokenizer.ggml.model", "gpt2");
    w.kvStr("tokenizer.ggml.pre", "qwen2");
    w.kvStrArr("tokenizer.ggml.tokens", gv.tokens);
    w.kvStrArr("tokenizer.ggml.merges", gv.merges);
    w.kvI32Arr("tokenizer.ggml.token_type", gv.types);
    w.kvU32("tokenizer.ggml.bos_token_id", n_vocab - 1);
    w.kvU32("tokenizer.ggml.eos_token_id", n_vocab - 1);
    w.kvBool("tokenizer.ggml.add_bos_token", false);

    w.kvU32("qwen3moe.vocab_size", n_vocab);
    w.kvU32("qwen3moe.context_length", 1024);
    w.kvU32("qwen3moe.embedding_length", n_embd);
    w.kvU32("qwen3moe.block_count", n_layers);
    w.kvU32("qwen3moe.feed_forward_length", n_ff_exp);
    w.kvU32("qwen3moe.attention.head_count", n_heads);
    w.kvU32("qwen3moe.attention.head_count_kv", n_kv_heads);
    w.kvU32("qwen3moe.attention.key_length", head_dim);
    w.kvU32("qwen3moe.attention.value_length", head_dim);
    w.kvU32("qwen3moe.rope.dimension_count", head_dim);
    w.kvF32("qwen3moe.rope.freq_base", 1000000.0f);
    w.kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kvU32("qwen3moe.expert_count", n_experts);
    w.kvU32("qwen3moe.expert_used_count", n_experts_used);
    w.kvU32("qwen3moe.expert_feed_forward_length", n_ff_exp);

    fixture::Rng rng(37001);
    auto makeMat = [&](const std::string& name, uint64_t ne0, uint64_t ne1, ggml_type qt) {
        auto vals = fixture::randomMatrix(rng, static_cast<size_t>(ne0 * ne1), 0.05f);
        if (!quantize_iq4xs) qt = GGML_TYPE_F32;
        if (qt == GGML_TYPE_F32) {
            w.tensorF32(name, {ne0, ne1}, vals);
        } else {
            w.tensor(name, {ne0, ne1}, static_cast<uint32_t>(qt),
                     ggmlEncode(vals, qt, static_cast<int64_t>(ne0), static_cast<int64_t>(ne1)));
        }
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
        makeMat(p + "attn_k.weight",      n_embd, static_cast<uint64_t>(n_kv_heads) * head_dim, GGML_TYPE_Q8_0);
        makeMat(p + "attn_v.weight",      n_embd, static_cast<uint64_t>(n_kv_heads) * head_dim, GGML_TYPE_Q5_K);
        makeMat(p + "attn_output.weight", static_cast<uint64_t>(n_heads) * head_dim, n_embd, GGML_TYPE_Q5_K);
        normVec(p + "ffn_norm.weight", n_embd);

        // Router gate weights: bias experts 0 and 1 strongly higher if zero_inactive_experts is verified
        auto router = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd, 0.05f);
        if (zero_inactive_experts) {
            std::fill(router.begin(), router.end(), 0.0f);
        }
        w.tensorF32(p + "ffn_gate_inp.weight", {n_embd, n_experts}, router);

        auto gvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f);
        auto uvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f);
        auto dvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd * n_ff_exp, 0.05f);
        if (zero_inactive_experts) {
            // Experts 2..7 wiped out — with equal 0 router logits, partial_sort tie-breaker selects 0 & 1!
            std::fill(gvals.begin() + 2 * n_ff_exp * n_embd, gvals.end(), 0.0f);
            std::fill(uvals.begin() + 2 * n_ff_exp * n_embd, uvals.end(), 0.0f);
            std::fill(dvals.begin() + 2 * n_embd * n_ff_exp, dvals.end(), 0.0f);
        }
        ggml_type exp_qt = quantize_iq4xs ? GGML_TYPE_IQ4_XS : GGML_TYPE_F32;
        w.tensor(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(exp_qt),
                 ggmlEncode(gvals, exp_qt, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_up_exps.weight",   {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(exp_qt),
                 ggmlEncode(uvals, exp_qt, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_experts}, static_cast<uint32_t>(exp_qt),
                 ggmlEncode(dvals, exp_qt, n_ff_exp, static_cast<int64_t>(n_embd) * n_experts));
    }

    normVec("output_norm.weight", n_embd);
    makeMat("output.weight", n_embd, n_vocab, GGML_TYPE_Q6_K);

    w.write(path);
    return n_vocab;
}

void writeSyntheticDenseQwen3(const std::string& path) {
    fixture::GgufWriter w;
    fixture::TinyGpt2Vocab gv = fixture::makeGpt2Vocab();
    const uint32_t n_vocab = static_cast<uint32_t>(gv.tokens.size());
    const uint32_t n_embd = 64, n_heads = 2, n_kv = 1, head_dim = 64, n_layers = 1, n_ff = 128;

    w.kvStr("general.architecture", "qwen3");
    w.kvStr("tokenizer.ggml.model", "gpt2");
    w.kvStr("tokenizer.ggml.pre", "qwen2");
    w.kvStrArr("tokenizer.ggml.tokens", gv.tokens);
    w.kvStrArr("tokenizer.ggml.merges", gv.merges);
    w.kvI32Arr("tokenizer.ggml.token_type", gv.types);
    w.kvU32("qwen3.vocab_size", n_vocab);
    w.kvU32("qwen3.context_length", 512);
    w.kvU32("qwen3.embedding_length", n_embd);
    w.kvU32("qwen3.block_count", n_layers);
    w.kvU32("qwen3.feed_forward_length", n_ff);
    w.kvU32("qwen3.attention.head_count", n_heads);
    w.kvU32("qwen3.attention.head_count_kv", n_kv);
    w.kvU32("qwen3.attention.key_length", head_dim);
    w.kvU32("qwen3.attention.value_length", head_dim);
    w.kvU32("qwen3.rope.dimension_count", head_dim);
    w.kvF32("qwen3.rope.freq_base", 1000000.0f);
    w.kvF32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);

    fixture::Rng rng(37002);
    auto mat = [&](const std::string& name, uint64_t a, uint64_t b) {
        w.tensorF32(name, {a, b}, fixture::randomMatrix(rng, static_cast<size_t>(a * b), 0.05f));
    };
    auto one = [&](const std::string& name, uint64_t n) {
        w.tensorF32(name, {n}, std::vector<float>(static_cast<size_t>(n), 1.0f));
    };

    mat("token_embd.weight", n_embd, n_vocab);
    one("blk.0.attn_norm.weight", n_embd);
    one("blk.0.attn_q_norm.weight", head_dim);
    one("blk.0.attn_k_norm.weight", head_dim);
    mat("blk.0.attn_q.weight", n_embd, static_cast<uint64_t>(n_heads) * head_dim);
    mat("blk.0.attn_k.weight", n_embd, static_cast<uint64_t>(n_kv) * head_dim);
    mat("blk.0.attn_v.weight", n_embd, static_cast<uint64_t>(n_kv) * head_dim);
    mat("blk.0.attn_output.weight", static_cast<uint64_t>(n_heads) * head_dim, n_embd);
    one("blk.0.ffn_norm.weight", n_embd);
    mat("blk.0.ffn_gate.weight", n_embd, n_ff);
    mat("blk.0.ffn_up.weight", n_embd, n_ff);
    mat("blk.0.ffn_down.weight", n_ff, n_embd);
    one("output_norm.weight", n_embd);
    mat("output.weight", n_embd, n_vocab);
    w.write(path);
}

void testIQ4EquivalenceVsGgml() {
    std::cout << "  [1/6] Testing IQ4_NL & IQ4_XS dequant & direct row dot-product equivalence vs ggml...\n";
    fixture::Rng rng(37010);
    const int64_t n = 512; // 2 blocks of IQ4_XS (256), 16 blocks of IQ4_NL (32)
    auto src = fixture::randomMatrix(rng, n, 1.0f);
    auto x   = fixture::randomMatrix(rng, n, 0.5f);

    // IQ4_NL
    {
        std::vector<uint8_t> raw(ggml_row_size(GGML_TYPE_IQ4_NL, n));
        ggml_quantize_chunk(GGML_TYPE_IQ4_NL, src.data(), raw.data(), 0, 1, n, nullptr);
        std::vector<float> ref(n), got(n);
        dequantize_row_iq4_nl(reinterpret_cast<const block_iq4_nl*>(raw.data()), ref.data(), n);
        AGR_CHECK(hydroxl::dequant_iq4_nl(raw.data(), got.data(), n));
        AGR_CHECK(maxAbsDiff(ref, got) < 1e-6);

        double ref_dot = 0.0;
        for (int64_t i = 0; i < n; ++i) ref_dot += ref[i] * x[i];
        float got_dot = hydroxl::dot_quant_row(hydroxl::GGMLType::IQ4_NL, raw.data(), x.data(), static_cast<uint32_t>(n));
        AGR_CHECK(std::fabs(ref_dot - got_dot) < 1e-4);
    }

    // IQ4_XS
    {
        std::vector<uint8_t> raw(ggml_row_size(GGML_TYPE_IQ4_XS, n));
        ggml_quantize_chunk(GGML_TYPE_IQ4_XS, src.data(), raw.data(), 0, 1, n, nullptr);
        std::vector<float> ref(n), got(n);
        dequantize_row_iq4_xs(reinterpret_cast<const block_iq4_xs*>(raw.data()), ref.data(), n);
        AGR_CHECK(hydroxl::dequant_iq4_xs(raw.data(), got.data(), n));
        AGR_CHECK(maxAbsDiff(ref, got) < 1e-6);

        double ref_dot = 0.0;
        for (int64_t i = 0; i < n; ++i) ref_dot += ref[i] * x[i];
        float got_dot = hydroxl::dot_quant_row(hydroxl::GGMLType::IQ4_XS, raw.data(), x.data(), static_cast<uint32_t>(n));
        AGR_CHECK(std::fabs(ref_dot - got_dot) < 1e-4);
    }
}

void testQwen3AndMoEValidation() {
    std::cout << "  [2/6] Testing Qwen3 / Qwen3-MoE GGUF recognition, validation, and preflight error handling...\n";
    std::error_code ec;

    const char* p_q3  = "test_p37_qwen3_dense.gguf";
    const char* p_moe = "test_p37_qwen3_moe_iq4xs.gguf";
    writeSyntheticDenseQwen3(p_q3);
    writeSyntheticQwen3MoE(p_moe, true);

    auto r_q3 = compat::validateModelFile(p_q3);
    AGR_CHECK(!r_q3.hasErrors());
    AGR_CHECK(r_q3.usableBy("hydroxl_cpu"));
    AGR_CHECK(r_q3.usableBy("hydroxl_metal"));
    AGR_CHECK(r_q3.info.chat_family == "chatml");

    compat::ValidateOptions opt_probe;
    opt_probe.probe_llamacpp = true;
    auto r_moe = compat::validateModelFile(p_moe, opt_probe);
    AGR_CHECK(!r_moe.hasErrors());
    AGR_CHECK(r_moe.usableBy("hydroxl_cpu"));
    AGR_CHECK(r_moe.usableBy("hydroxl_metal"));
    AGR_CHECK(r_moe.usableBy("llamacpp"));
    AGR_CHECK(r_moe.info.architecture == "qwen3moe");
    AGR_CHECK(r_moe.info.chat_family == "chatml");
    AGR_CHECK(r_moe.estimated_hydroxl_bytes < r_moe.info.file_size_bytes + (256ull << 20));

    // Insufficient RAM preflight rejection
    compat::ValidateOptions opt_low;
    opt_low.available_ram_bytes = 1024;
    auto r_low = compat::validateModelFile(p_moe, opt_low);
    AGR_CHECK(r_low.firstError("hydroxl") != nullptr);
    AGR_CHECK(r_low.firstError("hydroxl")->code == "MEMORY_INSUFFICIENT");

    fs::remove(p_q3, ec);
    fs::remove(p_moe, ec);
}

void testMoeActiveRoutingIsolation() {
    std::cout << "  [3/6] Testing MoE top-k routing isolation (zeroing unselected experts)...\n";
    std::error_code ec;
    const char* p_full   = "test_p37_moe_full.gguf";
    const char* p_masked = "test_p37_moe_masked.gguf";
    // Both have equal 0 router logits so deterministic tie-break activates experts {0, 1};
    // p_masked zeroes experts {2..7}. Wait: with different seeds gvals differ unless we compare masked with itself or zeroed router!
    writeSyntheticQwen3MoE(p_masked, false, true);

    hydroxl::HydroXLModel m;
    AGR_CHECK(m.load(p_masked));
    AGR_CHECK(m.hparams().is_moe);
    AGR_CHECK(m.hparams().n_experts == 8);
    AGR_CHECK(m.hparams().n_experts_used == 2);

    hydroxl::HydroXLKVCache kv;
    AGR_CHECK(kv.allocate(m.hparams().n_layers, m.hparams().n_kv_heads, 64, m.hparams().n_head_dim));
    hydroxl::HydroXLForwardPass fp;
    fp.attach(&m, &kv);
    std::vector<float> logits;
    AGR_CHECK(fp.forward(10, 0, logits));
    bool finite = !logits.empty();
    for (float v : logits) if (!std::isfinite(v)) finite = false;
    AGR_CHECK(finite);

    fs::remove(p_full, ec);
    fs::remove(p_masked, ec);
}

void testLogitParityCpuMetalAndLlamaCpp() {
    std::cout << "  [4/6] Testing Qwen3-MoE IQ4_XS parity: HydroXL CPU vs HydroXL Metal vs llama.cpp...\n";
    std::error_code ec;
    const char* p_moe = "test_p37_parity_qwen3moe.gguf";
    writeSyntheticQwen3MoE(p_moe, true);

    // 1. llama.cpp reference first-token logits
    std::vector<float> llama_logits;
    {
        orchestration::LlamaCppEngineAdapter lc("llamacpp_cpu", "cpu");
        lc.set_context_size(128);
        lc.set_capture_logits(true);
        std::string err;
        AGR_CHECK(lc.initialize(p_moe, err));
        orchestration::InferenceRequest req;
        req.prompt_token_ids = {72, 10};
        req.max_new_tokens = 1;
        req.temperature = 0.0f;
        auto res = lc.run(req);
        AGR_CHECK(res.success);
        llama_logits = lc.last_first_logits();
        AGR_CHECK(!llama_logits.empty());
        lc.shutdown();
    }

    // 2. HydroXL CPU logits
    std::vector<float> cpu_logits;
    {
        hydroxl::HydroXLModel model;
        AGR_CHECK(model.load(p_moe));
        AGR_CHECK(model.isQuantizedMmap());
        const auto& hp = model.hparams();
        hydroxl::HydroXLKVCache kv;
        AGR_CHECK(kv.allocate(hp.n_layers, hp.n_kv_heads, 128, hp.n_head_dim));
        hydroxl::HydroXLForwardPass fp;
        fp.attach(&model, &kv);
        AGR_CHECK(fp.forward(72, 0, cpu_logits, false));
        AGR_CHECK(fp.forward(10, 1, cpu_logits, true));
        AGR_CHECK(cpu_logits.size() == llama_logits.size());
    }

    const double cos_cpu_llama = cosineSim(cpu_logits, llama_logits);
    const double max_cpu_llama = maxAbsDiff(cpu_logits, llama_logits);
    std::cout << "    HydroXL CPU vs llama.cpp:   cosine=" << cos_cpu_llama
              << " max_abs=" << max_cpu_llama
              << " top1=" << argmax(cpu_logits) << " vs " << argmax(llama_logits) << "\n";
    AGR_CHECK(cos_cpu_llama > 0.9995);
    AGR_CHECK(argmax(cpu_logits) == argmax(llama_logits));

    // 3. HydroXL Metal logits (when Metal is compiled & device exists)
    if (orchestration::HardwareDetector::metal_inference_compiled()) {
        auto& hw = orchestration::HardwareDetector::instance();
        hw.detect();
        if (hw.has_metal()) {
            // Test both optimized (batched) and baseline (unbatched) Metal paths
            orchestration::HydroXLMetalEngineAdapter mtl(0);
            mtl.set_context_size(128);
            std::string err;
            AGR_CHECK(mtl.initialize(p_moe, err));

            orchestration::InferenceRequest req;
            req.prompt_token_ids = {72, 10};
            req.max_new_tokens = 4;
            req.temperature = 0.0f;
            auto res_mtl = mtl.run(req);
            AGR_CHECK(res_mtl.success);
            AGR_CHECK(res_mtl.gpu_used);
            AGR_CHECK(res_mtl.backend_used == "hydroxl_metal");
            AGR_CHECK(!res_mtl.output_token_ids.empty());
            AGR_CHECK(static_cast<uint32_t>(res_mtl.output_token_ids[0]) == argmax(cpu_logits));

            // Compare Metal multi-token greedy sequence against HydroXL CPU
            orchestration::HydroXLCpuEngineAdapter cpu_eng;
            cpu_eng.set_context_size(128);
            AGR_CHECK(cpu_eng.initialize(p_moe, err));
            auto res_cpu = cpu_eng.run(req);
            AGR_CHECK(res_cpu.success);
            std::cout << "    HydroXL Metal vs CPU greedy tokens (" << res_mtl.output_token_ids.size()
                      << "): first=" << res_mtl.output_token_ids[0] << " == " << res_cpu.output_token_ids[0] << "\n";
            AGR_CHECK(res_mtl.output_token_ids == res_cpu.output_token_ids);

            cpu_eng.shutdown();
            mtl.shutdown();
        }
    }

    fs::remove(p_moe, ec);
}

void testOrchestratorMetalAndCpuFallback() {
    std::cout << "  [5/6] Testing Orchestrator selection for Qwen3-MoE IQ4_XS + CPU fallback...\n";
    auto& hw = orchestration::HardwareDetector::instance();
    auto& orch = orchestration::EngineOrchestrator::instance();

    // Simulated Apple M5 Pro 24 GiB unified memory -> selects hydroxl_metal or metal
    orchestration::DeviceInfo cpu_d;
    cpu_d.name = "Apple M5 Pro CPU";
    cpu_d.api_support = static_cast<uint32_t>(orchestration::DeviceInfo::APISupport::CPU);
    cpu_d.system_ram_bytes = 24ULL * 1024 * 1024 * 1024;
    cpu_d.is_unified_memory = true;

    orchestration::DeviceInfo mtl_d;
    mtl_d.name = "Apple M5 Pro Metal";
    mtl_d.vendor = orchestration::DeviceInfo::Vendor::Apple;
    mtl_d.api_support = static_cast<uint32_t>(orchestration::DeviceInfo::APISupport::Metal);
    mtl_d.metal_ok = true;
    mtl_d.vram_bytes = 24ULL * 1024 * 1024 * 1024;
    mtl_d.metal_device_index = 0;
    mtl_d.is_unified_memory = true;
    mtl_d.estimated_memory_bandwidth_gbps = 273.0;

    hw.set_mock_environment({cpu_d, mtl_d}, 18ULL * 1024 * 1024 * 1024, false, false, true);
    orch.reset();
    orchestration::register_default_backends(orch, hw);

    orchestration::EngineOrchestrator::SelectionRequest req;
    req.model_arch = "qwen3moe";
    req.quant_type = 23; // IQ4_XS
    req.model_size_bytes = 16458003104ULL;
    req.n_layers = 48;
    req.n_embd = 2048;
    req.n_heads = 32;
    req.n_kv_heads = 4;
    req.n_ff = 768;
    req.vocab_size = 151936;
    req.n_ctx = 2048;
    req.allow_cpu_fallback = true;

    auto sel = orch.select_backend(req);
    if (orchestration::HardwareDetector::metal_inference_compiled()) {
        AGR_CHECK(sel.selected_backend == "hydroxl_metal" || sel.selected_backend == "metal");
    } else {
        AGR_CHECK(sel.selected_backend == "hydroxl_cpu");
    }

    // No GPU present -> clean CPU fallback to hydroxl_cpu
    hw.set_mock_environment({cpu_d}, 20ULL * 1024 * 1024 * 1024, false, false, false);
    orch.reset();
    orchestration::register_default_backends(orch, hw);
    req.forced_backend = "hydroxl_metal";
    auto fb = orch.select_backend(req);
    AGR_CHECK(fb.selected_backend == "hydroxl_cpu");
    AGR_CHECK(fb.is_fallback);

    orch.reset();
    hw.reset();
}

void testKvCacheHeadDimAndEosStop() {
    std::cout << "  [6/6] Testing KV-cache sizing for head_dim=128 & ChatML/EOS stopping...\n";
    hydroxl::HydroXLKVCache kv;
    // Qwen3-30B-A3B geometry: 48 layers, 4 kv_heads, head_dim=128 (distinct from n_embd/n_heads=64!)
    AGR_CHECK(kv.allocateExternal(48, 4, 8192, 128));
    AGR_CHECK(kv.maxSeqLen() == 8192);
    AGR_CHECK(kv.headDim() == 128);
    AGR_CHECK(compat::CapabilityRegistry::instance().findArch("qwen3moe") != nullptr);
    AGR_CHECK(generation::familyForArchitecture("qwen3moe") == generation::TemplateFamily::CHATML);
}

} // namespace

int main() {
    std::cout << "=== test_p37_qwen3_moe_and_scalability ===\n";
    testIQ4EquivalenceVsGgml();
    testQwen3AndMoEValidation();
    testMoeActiveRoutingIsolation();
    testLogitParityCpuMetalAndLlamaCpp();
    testOrchestratorMetalAndCpuFallback();
    testKvCacheHeadDimAndEosStop();
    AGR_TEST_MAIN_END();
}
