// tests/hydroxl/test_p39_perf_intelligence.cpp
// Phase 39: Performance Intelligence, CPU SIMD Q8 Dot/Batch, KernelSelector,
// Metal NR0=2/4 + simdgroup_matrix 64x32 MMA + Warp-32 MoE + Online-Softmax GQA,
// Vulkan Software-ICD Detection, and Stability / Memory-Growth Verification.

#include "gguf_fixture.h"
#include "core/HardwareInfo.h"
#include "hardware/CPUDetector.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/KernelSelector.h"
#include "hydroxl/MetalTensorOps.h"
#include "hydroxl/VulkanTensorOps.h"
#include "orchestration/HydroXLEngineAdapter.h"

#include "ggml.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::hydroxl;

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_passed;                                                        \
        } else {                                                               \
            ++g_failed;                                                        \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        }                                                                      \
    } while (0)

double cosineSim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return (den > 0.0) ? (dot / den) : 0.0;
}

std::vector<uint8_t> quantizeMatrix(GGMLType t, const std::vector<float>& src, uint32_t m_rows, uint32_t k_cols) {
    const uint32_t bs = ggml_type_block_size(t);
    const uint32_t bb = ggml_type_block_bytes(t);
    const size_t row_bytes = (static_cast<size_t>(k_cols) / bs) * bb;
    std::vector<uint8_t> out(static_cast<size_t>(m_rows) * row_bytes);
    for (uint32_t r = 0; r < m_rows; ++r) {
        const float* row_f = src.data() + static_cast<size_t>(r) * k_cols;
        uint8_t* dst = out.data() + static_cast<size_t>(r) * row_bytes;
        switch (t) {
            case GGMLType::Q4_0:   quantize_row_q4_0_ref(row_f, reinterpret_cast<block_q4_0*>(dst), k_cols); break;
            case GGMLType::Q8_0:   quantize_row_q8_0_ref(row_f, reinterpret_cast<block_q8_0*>(dst), k_cols); break;
            case GGMLType::IQ4_NL: quantize_row_iq4_nl_ref(row_f, reinterpret_cast<block_iq4_nl*>(dst), k_cols); break;
            case GGMLType::IQ4_XS: quantize_row_iq4_xs_ref(row_f, reinterpret_cast<block_iq4_xs*>(dst), k_cols); break;
            case GGMLType::Q4_K:   quantize_row_q4_K_ref(row_f, reinterpret_cast<block_q4_K*>(dst), k_cols); break;
            case GGMLType::Q5_K:   quantize_row_q5_K_ref(row_f, reinterpret_cast<block_q5_K*>(dst), k_cols); break;
            case GGMLType::Q6_K:   quantize_row_q6_K_ref(row_f, reinterpret_cast<block_q6_K*>(dst), k_cols); break;
            default: break;
        }
    }
    return out;
}

void writeSyntheticQwen3MoE(const std::string& path, GGMLType quant_type, uint32_t n_layers = 2) {
    fixture::GgufWriter b;
    const uint32_t n_embd = 256;
    const uint32_t n_heads = 4;
    const uint32_t n_kv = 2;
    const uint32_t hd = 64;
    const uint32_t q_dim = n_heads * hd;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t n_ff_exp = 256;
    const uint32_t n_exp = 8;
    const uint32_t n_used = 2;
    const uint32_t vocab = 128;

    b.kvStr("general.architecture", "qwen3moe");
    b.kvStr("general.name", "p39-qwen3moe-synth");
    b.kvU32("qwen3moe.block_count", n_layers);
    b.kvU32("qwen3moe.embedding_length", n_embd);
    b.kvU32("qwen3moe.attention.head_count", n_heads);
    b.kvU32("qwen3moe.attention.head_count_kv", n_kv);
    b.kvU32("qwen3moe.attention.key_length", hd);
    b.kvU32("qwen3moe.attention.value_length", hd);
    b.kvU32("qwen3moe.expert_feed_forward_length", n_ff_exp);
    b.kvU32("qwen3moe.expert_count", n_exp);
    b.kvU32("qwen3moe.expert_used_count", n_used);
    b.kvU32("qwen3moe.context_length", 512);
    b.kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kvF32("qwen3moe.rope.freq_base", 1000000.0f);
    b.kvU32("llm.vocab_size", vocab);

    std::vector<std::string> toks(vocab);
    std::vector<float> scores(vocab, 0.0f);
    std::vector<int32_t> types(vocab, 1);
    toks[0] = "<unk>"; types[0] = 2;
    toks[1] = "<s>";   types[1] = 3;
    toks[2] = "</s>";  types[2] = 3;
    for (uint32_t i = 3; i < vocab; ++i) toks[i] = "t" + std::to_string(i);
    b.kvStrArr("tokenizer.ggml.tokens", toks);
    b.kvF32Arr("tokenizer.ggml.scores", scores);
    b.kvI32Arr("tokenizer.ggml.token_type", types);
    b.kvU32("tokenizer.ggml.bos_token_id", 1);
    b.kvU32("tokenizer.ggml.eos_token_id", 2);

    std::mt19937 rng(3901);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    auto genF = [&](size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
        return v;
    };
    auto addQuant = [&](const std::string& name, uint32_t rows, uint32_t cols, uint32_t slices = 1) {
        std::vector<float> f = genF(static_cast<size_t>(slices) * rows * cols);
        std::vector<uint8_t> raw = quantizeMatrix(quant_type, f, slices * rows, cols);
        if (slices == 1) {
            b.tensor(name, {cols, rows}, static_cast<uint32_t>(quant_type), raw);
        } else {
            b.tensor(name, {cols, rows, slices}, static_cast<uint32_t>(quant_type), raw);
        }
    };

    addQuant("token_embd.weight", vocab, n_embd);
    b.tensorF32("output_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
    addQuant("output.weight", vocab, n_embd);

    for (uint32_t l = 0; l < n_layers; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        b.tensorF32(p + "attn_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
        b.tensorF32(p + "ffn_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
        b.tensorF32(p + "attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        b.tensorF32(p + "attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
        addQuant(p + "attn_q.weight", q_dim, n_embd);
        addQuant(p + "attn_k.weight", kv_dim, n_embd);
        addQuant(p + "attn_v.weight", kv_dim, n_embd);
        addQuant(p + "attn_output.weight", n_embd, q_dim);
        b.tensorF32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, genF(static_cast<size_t>(n_exp) * n_embd));
        addQuant(p + "ffn_gate_exps.weight", n_ff_exp, n_embd, n_exp);
        addQuant(p + "ffn_up_exps.weight",   n_ff_exp, n_embd, n_exp);
        addQuant(p + "ffn_down_exps.weight", n_embd, n_ff_exp, n_exp);
    }
    b.write(path);
}

void testCpuDetectorAndIsa() {
    std::cout << "[Test 1] CPUDetector ISA & Performance Core Topology...\n";
    CPUInfo c = CPUDetector::detect();
    CHECK(c.logical_processors >= 1, "logical_processors >= 1");
    CHECK(c.physical_cores >= 1, "physical_cores >= 1");
    CHECK(c.performance_cores >= 1, "performance_cores >= 1");
    CHECK(c.cache_line_bytes >= 32, "cache_line_bytes >= 32");
#if defined(__APPLE__) && (defined(__arm64__) || defined(__aarch64__))
    CHECK(c.has_neon, "Apple Silicon detects NEON");
    CHECK(c.has_apple_accelerate, "Apple platform detects Accelerate");
    CHECK(c.has_arm_dotprod, "Apple Silicon detects FEAT_DotProd");
    CHECK(c.has_fp16, "Apple Silicon detects FP16");
    CHECK(c.cache_line_bytes == 128, "Apple Silicon reports 128-byte cache line");
    CHECK(c.performance_cores <= c.physical_cores, "performance_cores <= physical_cores");
    std::cout << "  Detected: " << c.model_name
              << " | perf_cores=" << c.performance_cores
              << " | cache_line=" << c.cache_line_bytes
              << " | dotprod=" << c.has_arm_dotprod
              << " | i8mm=" << c.has_arm_i8mm
              << " | fp16=" << c.has_fp16 << "\n";
#endif
}

void testKernelSelector() {
    std::cout << "[Test 2] KernelSelector Determinism, Explainability & Bandwidth Hook...\n";
    KernelSelector::clearMeasuredBandwidths();

    KernelContext mctx;
    mctx.backend = KernelBackend::METAL;
    mctx.op = KernelOpKind::MATMUL_QUANT;
    mctx.m_rows = 2048;
    mctx.k_cols = 2048;
    mctx.batch = 32;
    mctx.quant_type = 23; // IQ4_XS
    mctx.has_metal_simdgroup_matrix = true;
    auto d1 = KernelSelector::select(mctx);
    auto d2 = KernelSelector::select(mctx);
    CHECK(d1.kernel_name == "hydroxl_qmatmul_mma_64x32", "Metal batch=32 selects 64x32 MMA");
    CHECK(d1.uses_simdgroup_mma, "MMA flag set");
    CHECK(d1.kernel_name == d2.kernel_name && d1.reason == d2.reason, "Deterministic decision");
    CHECK(!d1.reason.empty(), "Non-empty selection reason");

    mctx.batch = 4;
    mctx.quant_type = 8; // Q8_0
    auto dq8 = KernelSelector::select(mctx);
    CHECK(dq8.kernel_name == "hydroxl_qmatmul_q8_0_simd", "Metal batch=4 Q8_0 selects dedicated TILE_T=8 kernel");

    mctx.op = KernelOpKind::MATVEC_QUANT;
    mctx.batch = 1;
    mctx.quant_type = 23;
    auto dnr4 = KernelSelector::select(mctx);
    CHECK(dnr4.kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd" && dnr4.nr0 == 4, "IQ4_XS m>=2048 selects NR0=4");

    mctx.op = KernelOpKind::MOE_ROUTER_TOPK;
    auto dmoe = KernelSelector::select(mctx);
    CHECK(dmoe.kernel_name == "hydroxl_moe_route_topk_warp32", "MoE router selects warp32");

    mctx.backend = KernelBackend::VULKAN;
    mctx.op = KernelOpKind::MATVEC_QUANT;
    mctx.is_vulkan_software_icd = true;
    auto dvk = KernelSelector::select(mctx);
    CHECK(dvk.reason.find("SOFTWARE_ICD") != std::string::npos, "Vulkan software ICD tagged in reason");

    KernelSelector::recordMeasuredBandwidth(KernelBackend::METAL, KernelOpKind::MATVEC_QUANT, 23, "ktest", 250.0);
    KernelSelector::recordMeasuredBandwidth(KernelBackend::METAL, KernelOpKind::MATVEC_QUANT, 23, "ktest", 350.0);
    double bw = KernelSelector::getMeasuredBandwidth(KernelBackend::METAL, KernelOpKind::MATVEC_QUANT, 23, "ktest");
    CHECK(bw > 270.0 && bw < 290.0, "EMA measured bandwidth recorded accurately");
    KernelSelector::clearMeasuredBandwidths();
}

void testCpuQ8SimdAndMatmulQuant() {
    std::cout << "[Test 3] CPU Q8_0/Q8_K SIMD Dot & Batched matmul_quant Parity...\n";
    constexpr uint32_t M = 32, K = 512, B = 7;
    std::mt19937 rng(3902);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> Wf(static_cast<size_t>(M) * K);
    std::vector<float> X(static_cast<size_t>(B) * K);
    for (auto& v : Wf) v = dist(rng);
    for (auto& v : X) v = dist(rng);

    const GGMLType types[] = {
        GGMLType::IQ4_XS, GGMLType::Q8_0, GGMLType::Q4_0,
        GGMLType::IQ4_NL, GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K
    };
    for (GGMLType t : types) {
        auto raw = quantizeMatrix(t, Wf, M, K);
        const size_t rb = (static_cast<size_t>(K) / ggml_type_block_size(t)) * ggml_type_block_bytes(t);
        std::vector<float> ref(static_cast<size_t>(B) * M, 0.0f);
        std::vector<float> got(static_cast<size_t>(B) * M, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t m = 0; m < M; ++m) {
                ref[b * M + m] = dot_quant_row(t, raw.data() + m * rb, X.data() + b * K, K);
            }
        }
        CHECK(matmul_quant(t, raw.data(), X.data(), got.data(), B, M, K, rb),
              std::string("matmul_quant succeeded for ") + toString(t));
        const double cs = cosineSim(ref, got);
        CHECK(cs > 0.9995, std::string("matmul_quant cosine > 0.9995 for ") + toString(t) + " (got " + std::to_string(cs) + ")");
    }
    CHECK(hydroxl_cpu_thread_count() >= 1u, "CPU pool thread count >= 1");
}

void testCpuForwardBatchParity(const std::string& moe_path) {
    std::cout << "[Test 4] CPU forwardBatch vs Token-by-Token Parity (Qwen3-MoE IQ4_XS)...\n";
    HydroXLModel model;
    CHECK(model.load(moe_path, /*prefer_quantized_mmap=*/true), "Loaded synthetic Qwen3-MoE IQ4_XS");
    const auto& hp = model.hparams();
    HydroXLKVCache kv1, kv2;
    CHECK(kv1.allocate(hp.n_layers, hp.n_kv_heads, 64, hp.n_head_dim), "kv1 allocated");
    CHECK(kv2.allocate(hp.n_layers, hp.n_kv_heads, 64, hp.n_head_dim), "kv2 allocated");
    HydroXLForwardPass fp1, fp2;
    fp1.attach(&model, &kv1);
    fp2.attach(&model, &kv2);

    const std::vector<uint32_t> toks = {1, 5, 11, 23, 37, 41, 59, 71, 83, 97};
    std::vector<float> l_single, l_batch;
    for (size_t i = 0; i < toks.size(); ++i) {
        CHECK(fp1.forward(toks[i], static_cast<uint32_t>(i), l_single, i + 1 == toks.size()), "single forward");
    }
    CHECK(fp2.forwardBatch(toks.data(), static_cast<uint32_t>(toks.size()), 0, l_batch, true), "forwardBatch");
    const double cs = cosineSim(l_single, l_batch);
    CHECK(cs > 0.9995, "CPU forwardBatch matches single-token forward (cos=" + std::to_string(cs) + ")");

    // Large passes have kernels, attention and an expert layer of their own. The scores after every token must still agree.
    std::vector<uint32_t> many;
    for (uint32_t i = 0; i < 53; ++i) many.push_back((i * 37u + 11u) % 100u);
    kv1.reset();
    kv2.reset();
    std::vector<float> every, one;
    CHECK(fp2.forwardBatch(many.data(), 32, 0, every, true, true), "pass of 32 tokens");
    std::vector<float> rest;
    CHECK(fp2.forwardBatch(many.data() + 32, 21, 32, rest, true, true), "pass of 21 tokens behind it");
    every.insert(every.end(), rest.begin(), rest.end());
    double worst = 1.0;
    for (uint32_t i = 0; i < 53; ++i) {
        CHECK(fp1.forward(many[i], i, one, true), "single forward");
        const auto at = every.begin() + static_cast<std::ptrdiff_t>(i * one.size());
        worst = std::min(worst, cosineSim(one, std::vector<float>(at, at + static_cast<std::ptrdiff_t>(one.size()))));
    }
    CHECK(worst > 0.9995, "large passes match single tokens after every token (worst cos=" + std::to_string(worst) + ")");

    int layers = 0;
    fp2.setStop([&] { return ++layers > 1; });
    CHECK(!fp2.forwardBatch(many.data(), 32, 0, every, true) && fp2.lastError() == "Stopped" && layers == 2, "a pass stops between layers");
    fp2.setStop(nullptr);
}

void testVulkanSoftwareClassifier() {
    std::cout << "[Test 5] Vulkan Software-ICD Classification...\n";
    CHECK(isSoftwareVulkanDevice("CPU", "llvmpipe (LLVM 18.1.3, 256 bits)"), "llvmpipe classified as software");
    CHECK(isSoftwareVulkanDevice("Other", "Lavapipe"), "lavapipe classified as software");
    CHECK(isSoftwareVulkanDevice("CPU", "SwiftShader Device"), "SwiftShader classified as software");
    CHECK(!isSoftwareVulkanDevice("Discrete GPU", "NVIDIA GeForce RTX 4090"), "RTX 4090 classified as physical GPU");
    CHECK(!isSoftwareVulkanDevice("Integrated GPU", "Intel(R) Iris(R) Xe Graphics"), "Iris Xe classified as physical GPU");
}

#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
/// Runs twice: with the GPU's matrix units switched off (the kernels every Apple GPU has), and with them where present.
void testMetalPhase39ParityAndStability(const std::string& moe_path, const std::string& q8_path, bool allow_units) {
    if (allow_units) unsetenv("HYDROXL_MATRIX_UNITS");
    else setenv("HYDROXL_MATRIX_UNITS", "0", 1);
    std::cout << "[Test 6, matrix units " << (allow_units ? "allowed" : "off") << "] Metal Phase 39 (MMA 64x32, Q8_0, NR0=2/4, Warp32, Online GQA, Residual+RMS) Parity & Stability...\n";

    // 6A. Qwen3-MoE IQ4_XS: CPU vs Metal (batch=32 MMA + tail=3 + decode)
    for (const std::string& path : {moe_path, q8_path}) {
        HydroXLModel model;
        CHECK(model.load(path, /*prefer_quantized_mmap=*/true), "Loaded model for Metal parity: " + path);
        const auto& hp = model.hparams();
        HydroXLKVCache kv_cpu;
        CHECK(kv_cpu.allocate(hp.n_layers, hp.n_kv_heads, 256, hp.n_head_dim), "CPU KV alloc");
        HydroXLForwardPass fp_cpu;
        fp_cpu.attach(&model, &kv_cpu);

        MetalTensorOps mtl;
        std::string err;
        if (!mtl.initialize(err)) {
            if (err.find("No Metal GPU device available") != std::string::npos) {
                std::cerr << "  [WARN] Metal unavailable in sandbox: " << err << "\n";
                return;
            }
            CHECK(false, "Metal initialize failed: " + err);
            return;
        }
        CHECK(mtl.registerMappedRegion(model.mappedData(), model.mappedSize()), "Mapped region registered");
        CHECK(mtl.uploadTensor("output_norm", model.outputNorm().data(), hp.n_embd), "output_norm uploaded");
        CHECK(mtl.uploadQuantTensor("token_embd", model.tokenEmbeddingView()), "token_embd bound");
        CHECK(mtl.uploadQuantTensor("output.weight", model.lmHeadView()), "output.weight bound");
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = model.layer(l);
            const std::string p = "blk." + std::to_string(l) + ".";
            CHECK(mtl.uploadTensor(p + "attn_norm", w.attn_norm.data(), hp.n_embd), "attn_norm");
            CHECK(mtl.uploadTensor(p + "ffn_norm",  w.ffn_norm.data(),  hp.n_embd), "ffn_norm");
            CHECK(mtl.uploadTensor(p + "attn_q_norm", w.attn_q_norm.data(), hp.n_head_dim), "q_norm");
            CHECK(mtl.uploadTensor(p + "attn_k_norm", w.attn_k_norm.data(), hp.n_head_dim), "k_norm");
            CHECK(mtl.uploadQuantTensor(p + "attn_q", w.attn_q_view), "attn_q");
            CHECK(mtl.uploadQuantTensor(p + "attn_k", w.attn_k_view), "attn_k");
            CHECK(mtl.uploadQuantTensor(p + "attn_v", w.attn_v_view), "attn_v");
            CHECK(mtl.uploadQuantTensor(p + "attn_output", w.attn_out_view), "attn_output");
            CHECK(mtl.uploadTensor(p + "ffn_gate_inp", w.ffn_gate_inp.data(), hp.n_experts * hp.n_embd), "gate_inp");
            CHECK(mtl.uploadQuantTensor(p + "ffn_gate_exps", w.ffn_gate_exps_view), "gate_exps");
            CHECK(mtl.uploadQuantTensor(p + "ffn_up_exps",   w.ffn_up_exps_view), "up_exps");
            CHECK(mtl.uploadQuantTensor(p + "ffn_down_exps", w.ffn_down_exps_view), "down_exps");
        }
        CHECK(mtl.prepareTransformerState(hp, 256, 64, false), "prepareTransformerState(batch_cap=64)");

        // 35 tokens exercises BOTH batch=32 (MMA 64x32) AND tail=3 (Q8_0 TILE_T=8 / IQ4_XS SIMD)!
        std::vector<uint32_t> prompt(35);
        for (uint32_t i = 0; i < 35; ++i) prompt[i] = 1u + (i * 7u) % 120u;

        std::vector<float> cpu_logits, mtl_batch_logits(hp.vocab_size), mtl_dec_logits(hp.vocab_size);
        CHECK(fp_cpu.forwardBatch(prompt.data(), 35, 0, cpu_logits, true), "CPU batch 35");
        mtl.resetTelemetry();
        CHECK(mtl.forwardBatchGpu(model, prompt.data(), 35, 0, mtl_batch_logits.data(), true), "Metal batch 35");
        const double cs_prefill = cosineSim(cpu_logits, mtl_batch_logits);
        CHECK(cs_prefill > 0.999, "Metal MMA+tail prefill matches CPU (cos=" + std::to_string(cs_prefill) + ")");

        // Decode 1 step and compare
        const uint32_t next_tok = 42;
        CHECK(fp_cpu.forward(next_tok, 35, cpu_logits, true), "CPU decode step");
        CHECK(mtl.forwardTokenGpu(model, next_tok, 35, mtl_dec_logits.data(), true, true), "Metal decode step");
        const double cs_dec = cosineSim(cpu_logits, mtl_dec_logits);
        CHECK(cs_dec > 0.999, "Metal Phase 39 decode matches CPU (cos=" + std::to_string(cs_dec) + ")");

        ExecutionTransparencyReport rep;
        mtl.consumeTelemetry(rep);
        CHECK(rep.fallback_count == 0, "Metal Phase 39 zero fallbacks");
        bool saw_kernel_name = false, saw_mma = false, saw_warp32 = false, saw_attention = false, saw_units = false;
        std::string other_attention;
        for (const auto& r : rep.op_records) {
            if (!r.selected_kernel.empty() && !r.kernel_reason.empty()) saw_kernel_name = true;
            if (r.selected_kernel == "hydroxl_qmatmul_mma_64x32") saw_mma = true;
            if (r.selected_kernel == "matrix_units_multiply") saw_units = true;
            if (r.selected_kernel == "hydroxl_moe_route_topk_warp32") saw_warp32 = true;
            if (r.op_name == "gqa_attention_f16kv" && r.stage == "decode") {
                if (r.selected_kernel == "hydroxl_attention_decode") saw_attention = true;
                else other_attention = r.selected_kernel;
            }
        }
        CHECK(saw_kernel_name, "Telemetry records selected_kernel and kernel_reason");
        const bool on_units = mtl.matrixUnits() == "in use";
        CHECK(allow_units || !on_units, "matrix units can be switched off");
        CHECK(!mtl.matrixUnits().empty(), "the reason for (not) using the matrix units is reported");
        if (on_units) CHECK(saw_units, "Telemetry confirms the matrix units were used for batch=35");
        else CHECK(saw_mma, "Telemetry confirms hydroxl_qmatmul_mma_64x32 dispatched for batch=32");
        CHECK(saw_warp32, "Telemetry confirms hydroxl_moe_route_topk_warp32 dispatched");
        CHECK(saw_attention && other_attention.empty(), "Telemetry names the attention kernel that decoding used " + other_attention);

        // 6A-bis. Phase 39 Finalization: batch=20 exercises moe_grouped_*_mma + double-buffered MMA + fused cross-layer reduce+RMSNorm
        {
            std::vector<uint32_t> p20(20);
            for (uint32_t i = 0; i < 20; ++i) p20[i] = 3u + (i * 5u) % 120u;
            std::vector<float> c20, m20(hp.vocab_size);
            CHECK(fp_cpu.forwardBatch(p20.data(), 20, 0, c20, true), "CPU batch 20");
            mtl.resetTelemetry();
            CHECK(mtl.forwardBatchGpu(model, p20.data(), 20, 0, m20.data(), true), "Metal batch 20");
            const double cs20 = cosineSim(c20, m20);
            std::vector<float> s20;
            for (uint32_t i = 0; i < 20; ++i) CHECK(fp_cpu.forward(p20[i], i, s20, i == 19), "CPU single 20");
            const double cs_c_s = cosineSim(c20, s20);
            std::vector<float> ms20(hp.vocab_size);
            for (uint32_t i = 0; i < 20; ++i) {
                CHECK(mtl.forwardTokenGpu(model, p20[i], i, (i == 19) ? ms20.data() : nullptr, i == 19, true), "Metal single 20");
            }
            const double cs_ms_mb = cosineSim(ms20, m20);
            const uint32_t arg_ms = static_cast<uint32_t>(std::max_element(ms20.begin(), ms20.end()) - ms20.begin());
            const uint32_t arg_mb = static_cast<uint32_t>(std::max_element(m20.begin(), m20.end()) - m20.begin());
            std::cout << "    batch=20: cs(metal_single,metal_batch)=" << cs_ms_mb
                      << " cs(cpu_single,cpu_batch)=" << cs_c_s
                      << " cs(cpu_batch,metal_batch)=" << cs20
                      << " greedy=" << arg_mb << " vs " << arg_ms << "\n";
            CHECK(cs_ms_mb > 0.9999, "Metal batch=20 MMA MoE matches Metal single-token (cos=" + std::to_string(cs_ms_mb) + ")");
            CHECK(cs_c_s > 0.9995, "CPU batch=20 matches CPU single-token (cos=" + std::to_string(cs_c_s) + ")");
            CHECK(arg_mb == arg_ms, "Metal batch=20 greedy token matches Metal single-token");
            ExecutionTransparencyReport r20;
            mtl.consumeTelemetry(r20);
            bool saw_moe_gu_tc8 = false, saw_moe_d_tc8 = false, saw_res_rms_b = false;
            for (const auto& r : r20.op_records) {
                if (r.selected_kernel == "hydroxl_moe_grouped_gate_up_swiglu_tc8") saw_moe_gu_tc8 = true;
                if (r.selected_kernel == "hydroxl_moe_grouped_down_tc8") saw_moe_d_tc8 = true;
                if (r.selected_kernel == "hydroxl_residual_rmsnorm_simd_batch") saw_res_rms_b = true;
            }
            CHECK(saw_moe_gu_tc8, "Telemetry confirms hydroxl_moe_grouped_gate_up_swiglu_tc8 dispatched at batch=20");
            CHECK(saw_moe_d_tc8, "Telemetry confirms hydroxl_moe_grouped_down_tc8 dispatched at batch=20");
            CHECK(saw_res_rms_b, "Telemetry confirms hydroxl_residual_rmsnorm_simd_batch dispatched at batch=20");
        }

        // 6B. 128-token stability + 5-iteration memory-leak check (only on IQ4_XS model)
        if (path == moe_path) {
            uint64_t footprint_base = 0;
            for (int iter = 0; iter < 5; ++iter) {
                uint32_t tok = 5;
                for (uint32_t pos = 0; pos < 128; ++pos) {
                    uint32_t next = 0;
                    CHECK(mtl.forwardTokenGpu(model, tok, pos, nullptr, true, true, &next), "128-tok step");
                    tok = next % hp.vocab_size;
                }
                const auto pm = MemoryTelemetry::captureProcess();
                if (iter == 1) footprint_base = pm.phys_footprint_bytes;
                if (iter == 4 && footprint_base > 0) {
                    const int64_t delta = static_cast<int64_t>(pm.phys_footprint_bytes) -
                                          static_cast<int64_t>(footprint_base);
                    CHECK(delta < static_cast<int64_t>(16ULL * 1024ULL * 1024ULL),
                          "No uncontrolled memory growth across 5x128-token iterations (delta=" +
                          std::to_string(delta / 1024) + " KiB)");
                }
            }
        }
        mtl.shutdown();
    }
}
#endif

void testCrossPlatformKernelSelectorMatrix() {
    std::cout << "[Test 7] Cross-Platform KernelSelector Matrix (x86/ARM/Metal/Vulkan)...\n";
    KernelContext ctx;

    // x86-64 Intel/AMD AVX-512F+BW
    ctx.backend = KernelBackend::CPU;
    ctx.op = KernelOpKind::MATMUL_QUANT;
    ctx.quant_type = 23; // IQ4_XS
    ctx.batch = 16;
    ctx.m_rows = 2048;
    ctx.k_cols = 2048;
    ctx.cpu_info = {};
    ctx.cpu_info.has_avx512f = true;
    ctx.cpu_info.has_avx512bw = true;
    ctx.cpu_info.has_avx2 = true;
    ctx.cpu_info.has_fma = true;
    auto d512 = KernelSelector::select(ctx);
    CHECK(d512.kernel_name == "cpu_q8_avx512bw_dotprod", "AVX-512F+BW selects cpu_q8_avx512bw_dotprod");

    // x86-64 Intel/AMD AVX2+FMA (no AVX-512)
    ctx.cpu_info.has_avx512f = false;
    ctx.cpu_info.has_avx512bw = false;
    auto d256 = KernelSelector::select(ctx);
    CHECK(d256.kernel_name == "cpu_q8_avx2_maddubs", "AVX2+FMA selects cpu_q8_avx2_maddubs");

    // Baseline x86-64 SSE-only (no AVX2)
    ctx.cpu_info = {};
    auto dsse = KernelSelector::select(ctx);
    CHECK(dsse.kernel_name == "cpu_q8_scalar_portable" && dsse.is_generic_fallback, "Baseline x86 falls back to portable scalar Q8");

    // System CBLAS (Linux/Windows OpenBLAS/MKL)
    ctx.op = KernelOpKind::MATMUL_F32;
    ctx.quant_type = 0;
    ctx.cpu_info = {};
    ctx.cpu_info.has_cblas = true;
    auto dcblas = KernelSelector::select(ctx);
    CHECK(dcblas.kernel_name == "cpu_cblas_sgemm", "Non-Apple CBLAS selects cpu_cblas_sgemm");

    // Apple Silicon ARM64 NEON+DotProd
    ctx.op = KernelOpKind::MATMUL_QUANT;
    ctx.quant_type = 23;
    ctx.cpu_info = {};
    ctx.cpu_info.has_neon = true;
    ctx.cpu_info.has_arm_dotprod = true;
    ctx.cpu_info.performance_cores = 15;
    auto darmdp = KernelSelector::select(ctx);
    CHECK(darmdp.kernel_name == "cpu_neon_dotprod_q8_batch4", "ARM64 NEON+DotProd batch>=4 selects cpu_neon_dotprod_q8_batch4");

    // Baseline ARM64 without DotProd
    ctx.cpu_info.has_arm_dotprod = false;
    auto darm = KernelSelector::select(ctx);
    CHECK(darm.kernel_name == "cpu_neon_q8", "ARM64 without DotProd selects cpu_neon_q8");

    // Metal occupancy-optimal NR0=2/4 decode & roofline MoE prefill rules
    ctx.backend = KernelBackend::METAL;
    ctx.has_metal_simdgroup_matrix = true;
    ctx.op = KernelOpKind::MATVEC_QUANT;
    ctx.batch = 1;
    ctx.m_rows = 4096;
    ctx.quant_type = 23; // IQ4_XS
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd", "Metal IQ4_XS m>=2048 selects NR0=4");
    ctx.m_rows = 2048;
    ctx.quant_type = 13; // Q5_K
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_q5k_nr2_simd", "Metal Q5_K selects NR0=2");
    ctx.quant_type = 8; // Q8_0
    ctx.m_rows = 512;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_q8_0_nr2_simd", "Metal Q8_0 selects NR0=2");
    ctx.op = KernelOpKind::MOE_GATE_UP_SWIGLU;
    ctx.quant_type = 23;
    ctx.batch = 1;
    ctx.m_rows = 768;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_moe_decode_gate_up_swiglu_nr2", "Metal MoE gate/up decode selects NR0=2");
    ctx.batch = 20;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_moe_grouped_gate_up_swiglu_tc8", "Metal MoE gate/up batch=20 selects tc8");
    ctx.batch = 256;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_moe_grouped_gate_up_swiglu_mma", "Metal MoE gate/up batch=256 selects MMA");
    ctx.has_metal_simdgroup_matrix = false;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_moe_grouped_gate_up_swiglu_tc8", "Metal without MMA falls back to tc8");

    // Vulkan hardware vs software ICD
    ctx.backend = KernelBackend::VULKAN;
    ctx.op = KernelOpKind::MATVEC_QUANT;
    ctx.is_vulkan_software_icd = false;
    auto dvk_hw = KernelSelector::select(ctx);
    CHECK(dvk_hw.kernel_name == "hydroxl_qmatvec.comp" && dvk_hw.reason.find("SOFTWARE_ICD") == std::string::npos,
          "Vulkan hardware GPU omits SOFTWARE_ICD tag");
    ctx.is_vulkan_software_icd = true;
    auto dvk_sw = KernelSelector::select(ctx);
    CHECK(dvk_sw.reason.find("SOFTWARE_ICD") != std::string::npos, "Vulkan software ICD tagged in reason");
}

void testVulkanShaderContracts() {
    std::cout << "[Test 8] Vulkan GLSL Shader Portability & Binding Contracts...\n";
    // Locate shaders/ directory relative to source dir or cwd
    std::filesystem::path shader_dir;
    for (const auto& cand : {
             std::filesystem::path(AGR_SOURCE_DIR) / "shaders",
             std::filesystem::path("shaders"),
             std::filesystem::path("../shaders")}) {
        if (std::filesystem::is_directory(cand)) { shader_dir = cand; break; }
    }
    CHECK(!shader_dir.empty(), "Located shaders/ directory");
    if (shader_dir.empty()) return;

    struct Contract { const char* file; int bindings; bool check_q51; bool check_parallel_red; };
    const Contract contracts[] = {
        {"vector_add.comp",            -1, false, false},
        {"hydroxl_matvec.comp",        -1, false, false},
        {"hydroxl_rmsnorm.comp",       -1, false, false},
        {"hydroxl_elemwise.comp",      -1, false, false},
        {"hydroxl_softmax.comp",       -1, false, false},
        {"hydroxl_qmatvec.comp",        3, true,  false},
        {"hydroxl_qmatmul.comp",        3, true,  false},
        {"hydroxl_qknorm_rope_kv.comp", 7, false, false},
        {"hydroxl_gqa_attention.comp",  4, false, true},
        {"hydroxl_moe_topk.comp",       3, false, false},
        {"hydroxl_argmax.comp",         2, false, false},
    };
    for (const auto& c : contracts) {
        const auto p = shader_dir / c.file;
        std::ifstream f(p);
        CHECK(f.is_open(), std::string("Shader exists: ") + c.file);
        if (!f.is_open()) continue;
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string src = ss.str();
        CHECK(src.rfind("#version 450", 0) == 0, std::string(c.file) + " starts with #version 450");
        CHECK(src.find("local_size_x") != std::string::npos, std::string(c.file) + " declares local_size_x");
        CHECK(src.find("GL_NV_") == std::string::npos && src.find("GL_AMD_") == std::string::npos,
              std::string(c.file) + " has no vendor-only GLSL extensions");
        if (c.bindings > 0) {
            for (int b = 0; b < c.bindings; ++b) {
                CHECK(src.find("binding = " + std::to_string(b)) != std::string::npos,
                      std::string(c.file) + " defines binding " + std::to_string(b));
            }
            CHECK(src.find("binding = " + std::to_string(c.bindings)) == std::string::npos,
                  std::string(c.file) + " has exact binding count " + std::to_string(c.bindings));
        }
        if (c.check_q51) {
            CHECK(src.find("pc.qtype == 7u") != std::string::npos, std::string(c.file) + " implements Q5_1 (qtype 7)");
        }
        if (c.check_parallel_red) {
            CHECK(src.find("shared float red[128]") != std::string::npos, std::string(c.file) + " uses parallel 128-thread reduction");
        }
    }
    CHECK(VulkanTensorOps::supportsQuantType(0u) && VulkanTensorOps::supportsQuantType(1u) &&
          VulkanTensorOps::supportsQuantType(7u) && VulkanTensorOps::supportsQuantType(8u) &&
          VulkanTensorOps::supportsQuantType(23u),
          "VulkanTensorOps supports F32/F16/Q5_1/Q8_0/IQ4_XS");
}

} // namespace

int main() {
    std::cout << "=== Phase 39 Performance Intelligence & Optimization Tests ===\n";
    testCpuDetectorAndIsa();
    testKernelSelector();
    testCpuQ8SimdAndMatmulQuant();

    const auto tmp = std::filesystem::temp_directory_path();
    const std::string moe_path = (tmp / "p39_qwen3moe_iq4xs.gguf").string();
    const std::string q8_path  = (tmp / "p39_qwen3moe_q8_0.gguf").string();
    writeSyntheticQwen3MoE(moe_path, GGMLType::IQ4_XS, 2);
    writeSyntheticQwen3MoE(q8_path,  GGMLType::Q8_0,   1);

    testCpuForwardBatchParity(moe_path);
    testVulkanSoftwareClassifier();
    testCrossPlatformKernelSelectorMatrix();
    testVulkanShaderContracts();
#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
    for (bool allow_units : {false, true}) testMetalPhase39ParityAndStability(moe_path, q8_path, allow_units);
#endif

    { std::error_code ec; std::filesystem::remove(moe_path, ec); }
    { std::error_code ec; std::filesystem::remove(q8_path, ec); }

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? 0 : 1;
}
