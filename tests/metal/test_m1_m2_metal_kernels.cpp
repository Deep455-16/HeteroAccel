// tests/metal/test_m1_m2_metal_kernels.cpp
// Verifies M1/M2 KernelSelector portability matrix and M2 quantized Metal kernels
// (IQ4_XS 2-blk, MoE IQ4_XS 2-blk, Q5_K 4-blk, Q6_K 2-blk, Q8_0 vec, F32 router hiocc,
//  and fused QKV) against CPU reference within 1e-3 tolerance.
// On non-Metal builds (AGR_HAVE_METAL=0), runs portable KernelSelector assertions cleanly.

#include "gguf_fixture.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLSampler.h"
#include "hydroxl/KernelSelector.h"
#include "hydroxl/MetalTensorOps.h"
#include "orchestration/HydroXLEngineAdapter.h"

#include "ggml.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::hydroxl;
namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                 \
    do {                                                                 \
        if (cond) {                                                      \
            ++g_pass;                                                    \
        } else {                                                         \
            ++g_fail;                                                    \
            std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        }                                                                \
    } while (0)

void setEnvVar(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

std::vector<uint8_t> quantizeMatrix(GGMLType t, const std::vector<float>& src, uint32_t m, uint32_t k) {
    const uint32_t bs = ggml_type_block_size(t);
    const uint32_t bb = ggml_type_block_bytes(t);
    const size_t rb = (static_cast<size_t>(k) / bs) * bb;
    std::vector<uint8_t> out(static_cast<size_t>(m) * rb);
    for (uint32_t r = 0; r < m; ++r) {
        const float* rf = src.data() + static_cast<size_t>(r) * k;
        uint8_t* dst = out.data() + static_cast<size_t>(r) * rb;
        switch (t) {
            case GGMLType::IQ4_XS: quantize_row_iq4_xs_ref(rf, reinterpret_cast<block_iq4_xs*>(dst), k); break;
            case GGMLType::Q5_K:   quantize_row_q5_K_ref(rf, reinterpret_cast<block_q5_K*>(dst), k); break;
            case GGMLType::Q6_K:   quantize_row_q6_K_ref(rf, reinterpret_cast<block_q6_K*>(dst), k); break;
            case GGMLType::Q8_0:   quantize_row_q8_0_ref(rf, reinterpret_cast<block_q8_0*>(dst), k); break;
            case GGMLType::Q4_0:   quantize_row_q4_0_ref(rf, reinterpret_cast<block_q4_0*>(dst), k); break;
            case GGMLType::Q4_1:   quantize_row_q4_1_ref(rf, reinterpret_cast<block_q4_1*>(dst), k); break;
            case GGMLType::Q5_0:   quantize_row_q5_0_ref(rf, reinterpret_cast<block_q5_0*>(dst), k); break;
            case GGMLType::Q5_1:   quantize_row_q5_1_ref(rf, reinterpret_cast<block_q5_1*>(dst), k); break;
            case GGMLType::Q2_K:   quantize_row_q2_K_ref(rf, reinterpret_cast<block_q2_K*>(dst), k); break;
            case GGMLType::Q3_K:   quantize_row_q3_K_ref(rf, reinterpret_cast<block_q3_K*>(dst), k); break;
            case GGMLType::Q4_K:   quantize_row_q4_K_ref(rf, reinterpret_cast<block_q4_K*>(dst), k); break;
            default: break;
        }
    }
    return out;
}

/// `all`: every matrix in this format, the embedding included. F32: the mixture that the M2 kernels are made for.
/// `decoded`: the same weights after their loss of precision, but stored as F32.
void writeSynthQwen3MoE(const std::string& path, GGMLType all = GGMLType::F32, bool decoded = false) {
    fixture::GgufWriter b;
    const uint32_t n_embd = 256, n_heads = 4, n_kv = 2, hd = 64;
    const uint32_t q_dim = n_heads * hd, kv_dim = n_kv * hd;
    const uint32_t n_ff_exp = 256, n_exp = 8, n_used = 2, vocab = 64;
    b.kvStr("general.architecture", "qwen3moe");
    b.kvU32("qwen3moe.block_count", 2);
    b.kvU32("qwen3moe.embedding_length", n_embd);
    b.kvU32("qwen3moe.attention.head_count", n_heads);
    b.kvU32("qwen3moe.attention.head_count_kv", n_kv);
    b.kvU32("qwen3moe.attention.key_length", hd);
    b.kvU32("qwen3moe.attention.value_length", hd);
    b.kvU32("qwen3moe.expert_feed_forward_length", n_ff_exp);
    b.kvU32("qwen3moe.expert_count", n_exp);
    b.kvU32("qwen3moe.expert_used_count", n_used);
    b.kvU32("qwen3moe.context_length", 128);
    b.kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    b.kvF32("qwen3moe.rope.freq_base", 1000000.0f);
    b.kvU32("llm.vocab_size", vocab);

    std::vector<std::string> toks(vocab);
    std::vector<float> scores(vocab, 0.0f);
    std::vector<int32_t> types(vocab, 1);
    for (uint32_t i = 0; i < vocab; ++i) toks[i] = "t" + std::to_string(i);
    toks[0] = "<unk>"; types[0] = 2;
    toks[1] = "<s>";   types[1] = 3;
    toks[2] = "</s>";  types[2] = 3;
    b.kvStrArr("tokenizer.ggml.tokens", toks);
    b.kvF32Arr("tokenizer.ggml.scores", scores);
    b.kvI32Arr("tokenizer.ggml.token_type", types);
    b.kvU32("tokenizer.ggml.bos_token_id", 1);
    b.kvU32("tokenizer.ggml.eos_token_id", 2);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto rf32 = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = nd(rng); return v; };
    auto ones = [&](size_t n) { return std::vector<float>(n, 1.0f); };
    const auto decode = [](GGMLType& t, std::vector<uint8_t>& q, size_t n) {
        std::vector<float> plain(n);
        CHECK(dequantize_tensor(t, q.data(), plain.data(), n), "reference weights");
        q.assign(reinterpret_cast<const uint8_t*>(plain.data()), reinterpret_cast<const uint8_t*>(plain.data() + n));
        t = GGMLType::F32;
    };
    auto addQ = [&](const std::string& name, GGMLType t, uint32_t m, uint32_t k) {
        auto f = rf32(static_cast<size_t>(m) * k);
        if (all != GGMLType::F32) t = all;
        auto q = quantizeMatrix(t, f, m, k);
        if (decoded) decode(t, q, f.size());
        b.tensor(name, {k, m}, static_cast<uint32_t>(t), q);
    };
    auto addMoe = [&](const std::string& name, uint32_t m, uint32_t k, uint32_t e) {
        auto f = rf32(static_cast<size_t>(e) * m * k);
        GGMLType t = all != GGMLType::F32 ? all : GGMLType::IQ4_XS;
        auto q = quantizeMatrix(t, f, e * m, k);
        if (decoded) decode(t, q, f.size());
        b.tensor(name, {k, m, e}, static_cast<uint32_t>(t), q);
    };

    addQ("token_embd.weight", GGMLType::IQ4_XS, vocab, n_embd);
    addQ("output.weight", GGMLType::Q6_K, vocab, n_embd);
    b.tensorF32("output_norm.weight", {n_embd}, ones(n_embd));
    for (uint32_t l = 0; l < 2; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        b.tensorF32(p + "attn_norm.weight", {n_embd}, ones(n_embd));
        b.tensorF32(p + "attn_q_norm.weight", {hd}, ones(hd));
        b.tensorF32(p + "attn_k_norm.weight", {hd}, ones(hd));
        addQ(p + "attn_q.weight", GGMLType::IQ4_XS, q_dim, n_embd);
        addQ(p + "attn_k.weight", GGMLType::Q8_0, kv_dim, n_embd);
        addQ(p + "attn_v.weight", GGMLType::Q5_K, kv_dim, n_embd);
        addQ(p + "attn_output.weight", GGMLType::Q5_K, n_embd, q_dim);
        b.tensorF32(p + "ffn_norm.weight", {n_embd}, ones(n_embd));
        b.tensorF32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, rf32(static_cast<size_t>(n_exp) * n_embd));
        addMoe(p + "ffn_gate_exps.weight", n_ff_exp, n_embd, n_exp);
        addMoe(p + "ffn_up_exps.weight", n_ff_exp, n_embd, n_exp);
        addMoe(p + "ffn_down_exps.weight", n_embd, n_ff_exp, n_exp);
    }
    b.write(path);
}

void testM2KernelSelector() {
    KernelContext ctx;
    ctx.backend = KernelBackend::METAL;
    ctx.has_metal_simdgroup_matrix = true;
    ctx.prefer_multiblock_ilp = true;

    ctx.op = KernelOpKind::MATVEC_QUANT;
    ctx.quant_type = 23; ctx.m_rows = 4096;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_iq4xs_2blk_nr4_simd",
          "M2 IQ4_XS 2-blk NR0=4 selected when prefer_multiblock_ilp=true");
    ctx.m_rows = 768;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_iq4xs_2blk_nr2_simd",
          "M2 IQ4_XS 2-blk NR0=2 selected for m<2048");
    ctx.quant_type = 13; ctx.m_rows = 2048;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_q5k_4blk_nr1_simd",
          "M2 Q5_K 4-blk NR0=1 selected");
    ctx.quant_type = 14;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_q6k_2blk_nr2_simd",
          "M2 Q6_K 2-blk NR0=2 selected");
    ctx.quant_type = 8; ctx.m_rows = 512;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_q8_0_vec_nr1_simd",
          "M2 Q8_0 vec NR0=1 selected");
    ctx.op = KernelOpKind::MATVEC_F32; ctx.m_rows = 128;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_matvec_f32_router_hiocc",
          "M2 F32 router hiocc selected");

    // Default flag stays false -> preserves Phase 39 contract
    ctx.prefer_multiblock_ilp = false;
    ctx.op = KernelOpKind::MATVEC_QUANT;
    ctx.quant_type = 23; ctx.m_rows = 4096;
    CHECK(KernelSelector::select(ctx).kernel_name == "hydroxl_qmatvec_iq4xs_nr4_simd",
          "Default prefer_multiblock_ilp=false preserves Phase 39 contract");
}

#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
/// Models mix formats freely: a Q3_K_M file, for one, has its embedding in Q3_K. Whatever the GPU accepts has to give the
/// scores that the CPU computes from the same weights in F32, token by token and as a batch.
void testEveryWeightFormat() {
    std::string err;
    MetalTensorOps probe;
    if (!probe.initialize(err)) return;  // reported by testM2MetalParity()
    probe.shutdown();
    const std::string path = (fs::temp_directory_path() / "hydroxl_formats_qwen3moe.gguf").string(), plain = path + ".f32";
    for (GGMLType t : {GGMLType::Q4_0, GGMLType::Q4_1, GGMLType::Q5_0, GGMLType::Q5_1, GGMLType::Q8_0, GGMLType::Q2_K, GGMLType::Q3_K,
                       GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K, GGMLType::IQ4_XS}) {
        writeSynthQwen3MoE(path, t);
        writeSynthQwen3MoE(plain, t, true);
        HydroXLModel model, reference;
        HydroXLKVCache kv;
        HydroXLForwardPass cpu;
        MetalTensorOps gpu;
        const std::string name = toString(t);
        if (!model.load(path) || !reference.load(plain) || !gpu.initialize(err)) {
            CHECK(false, name + " loads: " + model.lastError() + err);
            continue;
        }
        const auto& hp = model.hparams();
        CHECK(kv.allocate(hp.n_layers, hp.n_kv_heads, 64, hp.n_head_dim), "KV cache");
        cpu.attach(&reference, &kv);
        bool ok = gpu.registerMappedRegion(model.mappedData(), model.mappedSize());
        const auto upF32 = [&](const std::string& n, const std::vector<float>& v) { ok = ok && gpu.uploadTensor(n, v.data(), static_cast<uint32_t>(v.size())); };
        const auto upQ = [&](const std::string& n, const QuantTensorView& v) { ok = ok && gpu.uploadQuantTensor(n, v); };
        upF32("output_norm", model.outputNorm());
        upQ("token_embd", model.tokenEmbeddingView());
        upQ("output.weight", model.lmHeadView());
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = model.layer(l);
            const std::string b = "blk." + std::to_string(l) + ".";
            upF32(b + "attn_norm", w.attn_norm);
            upF32(b + "ffn_norm", w.ffn_norm);
            upF32(b + "attn_q_norm", w.attn_q_norm);
            upF32(b + "attn_k_norm", w.attn_k_norm);
            upF32(b + "ffn_gate_inp", w.ffn_gate_inp);
            upQ(b + "attn_q", w.attn_q_view);
            upQ(b + "attn_k", w.attn_k_view);
            upQ(b + "attn_v", w.attn_v_view);
            upQ(b + "attn_output", w.attn_out_view);
            upQ(b + "ffn_gate_exps", w.ffn_gate_exps_view);
            upQ(b + "ffn_up_exps", w.ffn_up_exps_view);
            upQ(b + "ffn_down_exps", w.ffn_down_exps_view);
        }
        CHECK(ok && gpu.prepareTransformerState(hp, 64, 8, false), name + " is accepted by the GPU: " + gpu.lastError());
        // A batch of eight, then single tokens
        const std::vector<uint32_t> ids = {1, 7, 23, 42, 11, 60, 5, 33, 9, 17, 50, 3};
        std::vector<std::vector<float>> scores[2];
        for (uint32_t pos = 0; pos < ids.size(); ++pos) {
            std::vector<float> c, g(hp.vocab_size, 0.0f);
            CHECK(cpu.forward(ids[pos], pos, c, true), name + " on the CPU: " + cpu.lastError());
            if (pos < 7) continue;
            CHECK(pos == 7 ? gpu.forwardBatchGpu(model, ids.data(), 8, 0, g.data(), true) : gpu.forwardTokenGpu(model, ids[pos], pos, g.data(), true, true, nullptr),
                  name + " on the GPU: " + gpu.lastError());
            scores[0].push_back(c);
            scores[1].push_back(g);
        }
        gpu.shutdown();
        double size = 0, error = 0;
        for (size_t i = 0; i < std::min(scores[0].size(), scores[1].size()); ++i) {
            for (size_t k = 0; k < scores[0][i].size(); ++k) {
                size += double(scores[0][i][k]) * scores[0][i][k];
                error += std::pow(double(scores[0][i][k]) - scores[1][i][k], 2);
            }
        }
        const double typical = std::sqrt(error / (size + 1e-30));
        std::cout << "  " << name << ": typical difference " << typical << "\n";
        CHECK(scores[0].size() == 5 && size > 0 && typical < 0.003, name + " gives the same scores on the GPU");
    }
    fs::remove(path);
    fs::remove(plain);
}

/// Metal's tanh is not a number beyond about 88, and the GELU gate of a real Gemma 3 gets there.
void testLargeActivations() {
    MetalTensorOps ops;
    std::string err;
    if (!ops.initialize(err)) {
        std::cout << "  [SKIP] No usable Metal GPU in this environment: " << err << "\n";
        return;
    }
    std::vector<float> gate, up;
    for (float x : {0.0f, 0.01f, 0.5f, 1.0f, 2.5f, 5.0f, 9.0f, 14.9f, 20.0f, 88.0f, 120.0f, 1000.0f, 10000.0f}) {
        for (float sign : {1.0f, -1.0f}) {
            gate.push_back(sign * x);
            up.push_back(1.5f - 0.25f * static_cast<float>(up.size() % 7));
        }
    }
    const uint32_t n = static_cast<uint32_t>(gate.size());
    std::vector<float> got(n), want(n);
    geglu(gate.data(), up.data(), want.data(), n);
    CHECK(ops.elemwise(gate.data(), up.data(), got.data(), n, 3), "GELU gate runs on the GPU");
    bool same = true;
    for (uint32_t i = 0; i < n; ++i) {
        const bool ok = std::fabs(got[i] - want[i]) <= 1e-4f * std::max(1.0f, std::fabs(want[i]));  // false if not a number
        if (!ok) std::cerr << "  gate " << gate[i] << ": " << got[i] << " instead of " << want[i] << "\n";
        same &= ok;
    }
    CHECK(same, "GELU gate is right for large values as well");
}

void testM2MetalParity() {
    MetalTensorOps probe;
    std::string err;
    if (!probe.initialize(err)) {
        std::cout << "  [SKIP] No usable Metal GPU in this environment: " << err << "\n";
        return;
    }
    probe.shutdown();

    fs::path tmp = fs::temp_directory_path() / "hydroxl_m2_synth_qwen3moe.gguf";
    writeSynthQwen3MoE(tmp.string());

    auto runLogits = [&](int mode) -> std::vector<float> {
        // mode: 0 = serial ref, 1 = M1 (conc+priv), 2 = M2 (all M2 kernels), 3 = M2.5 (all new kernels)
        const bool conc = (mode >= 1);
        const bool priv = (mode >= 1);
        const bool enable_m2  = (mode == 2);
        const bool enable_m25 = (mode == 3);
        setEnvVar("HETEROACCEL_METAL_CONCURRENT",       conc ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_PRIVATE",          priv ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_IQ4XS",         enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_MOE",           (enable_m2 || enable_m25) ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_Q5K",           enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_Q6K",           enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_Q8",            enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_ROUTER",        enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M2_FQKV",          enable_m2 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_UNRETAINED",       enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_SPLIT_CB",         enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_SPLIT_LAYER",      "1");
        setEnvVar("HETEROACCEL_METAL_FUSE_MOE_RMS",     "0");
        setEnvVar("HETEROACCEL_METAL_PAR_ARGMAX",       enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_ROUTER",       enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_Q8",           enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_Q5K",          enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_Q6K",          enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_IQ4XS",        enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_MOE_SG2",      enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_MOE_DOWN_NB3", enable_m25 ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_M25_MOE_DOWN_RED", "0");

        HydroXLModel model;
        std::string aerr;
        if (!model.load(tmp.string())) {
            std::cerr << "[FAIL] HydroXLModel load failed\n";
            ++g_fail;
            return {};
        }
        MetalTensorOps ops;
        if (!ops.initialize(aerr)) {
            std::cerr << "[FAIL] MetalTensorOps init failed: " << aerr << "\n";
            ++g_fail;
            return {};
        }
        if (model.mappedData() && model.mappedSize() > 0) {
            CHECK(ops.registerMappedRegion(model.mappedData(), model.mappedSize()),
                  "registerMappedRegion succeeded");
        }
        const auto& hp = model.hparams();
        auto upF32 = [&](const std::string& name, const std::vector<float>& vec) {
            if (!vec.empty()) CHECK(ops.uploadTensor(name, vec.data(), static_cast<uint32_t>(vec.size())),
                                    "uploadTensor " + name);
        };
        auto upQ = [&](const std::string& name, const QuantTensorView& v) {
            CHECK(ops.uploadQuantTensor(name, v), "uploadQuantTensor " + name);
        };
        upF32("output_norm", model.outputNorm());
        upQ("token_embd", model.tokenEmbeddingView());
        upQ("output.weight", model.lmHeadView());
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = model.layer(l);
            const std::string pfx = "blk." + std::to_string(l) + ".";
            upF32(pfx + "attn_norm", w.attn_norm);
            upF32(pfx + "ffn_norm", w.ffn_norm);
            upF32(pfx + "attn_q_norm", w.attn_q_norm);
            upF32(pfx + "attn_k_norm", w.attn_k_norm);
            upQ(pfx + "attn_q", w.attn_q_view);
            upQ(pfx + "attn_k", w.attn_k_view);
            upQ(pfx + "attn_v", w.attn_v_view);
            upQ(pfx + "attn_output", w.attn_out_view);
            upF32(pfx + "ffn_gate_inp", w.ffn_gate_inp);
            upQ(pfx + "ffn_gate_exps", w.ffn_gate_exps_view);
            upQ(pfx + "ffn_up_exps", w.ffn_up_exps_view);
            upQ(pfx + "ffn_down_exps", w.ffn_down_exps_view);
        }
        CHECK(ops.prepareTransformerState(hp, 64, 1, false), "prepareTransformerState succeeded");
        std::vector<float> logits(hp.vocab_size, 0.0f);
        bool ok = ops.forwardTokenGpu(model, 5, 0, logits.data(), true, true, nullptr);
        ops.shutdown();
        CHECK(ok && !logits.empty(), "forwardTokenGpu succeeded");
        return logits;
    };

    auto ref = runLogits(0);
    auto m1  = runLogits(1);
    auto m2  = runLogits(2);
    auto m25 = runLogits(3);

    // Clear overrides
    setEnvVar("HETEROACCEL_METAL_CONCURRENT",       nullptr);
    setEnvVar("HETEROACCEL_METAL_PRIVATE",          nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_IQ4XS",         nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_MOE",           nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_Q5K",           nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_Q6K",           nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_Q8",            nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_ROUTER",        nullptr);
    setEnvVar("HETEROACCEL_METAL_M2_FQKV",          nullptr);
    setEnvVar("HETEROACCEL_METAL_UNRETAINED",       nullptr);
    setEnvVar("HETEROACCEL_METAL_SPLIT_CB",         nullptr);
    setEnvVar("HETEROACCEL_METAL_SPLIT_LAYER",      nullptr);
    setEnvVar("HETEROACCEL_METAL_FUSE_MOE_RMS",     nullptr);
    setEnvVar("HETEROACCEL_METAL_PAR_ARGMAX",       nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_ROUTER",       nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_Q8",           nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_Q5K",          nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_Q6K",          nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_IQ4XS",        nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_MOE_SG2",      nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_MOE_DOWN_NB3", nullptr);
    setEnvVar("HETEROACCEL_METAL_M25_MOE_DOWN_RED", nullptr);

    auto maxDiff = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) return 1e9f;
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
        return md;
    };
    float d_m1  = maxDiff(ref, m1);
    float d_m2  = maxDiff(ref, m2);
    float d_m25 = maxDiff(ref, m25);
    std::cout << "  M1   vs Serial max|d| = " << d_m1 << "\n";
    std::cout << "  M2   vs Serial max|d| = " << d_m2 << "\n";
    std::cout << "  M2.5 vs Serial max|d| = " << d_m25 << "\n";
    CHECK(d_m1  < 1e-3f, "M1 concurrent+private max logit diff < 1e-3");
    CHECK(d_m2  < 1e-3f, "M2 all multi-block+fused QKV kernels max logit diff < 1e-3");
    CHECK(d_m25 < 1e-3f, "M2.5 split-K + NSG=2 + 2-CB + par-argmax max logit diff < 1e-3");

    // Multi-step FlashDecoding GQA parity (pos=0..70, covers both n_splits==1 and n_splits>1)
    // and GPU repeat-penalty + candidate pre-filter bit-identical parity against CPU HydroXLSampler.
    auto runFlashAndFilter = [&](bool use_flash) -> std::pair<std::vector<float>, std::vector<float>> {
        setEnvVar("HETEROACCEL_METAL_FLASH_GQA", use_flash ? "1" : "0");
        setEnvVar("HETEROACCEL_METAL_GPU_SAMPLE_FILTER", "1");
        HydroXLModel model;
        std::string aerr;
        if (!model.load(tmp.string())) { ++g_fail; return {}; }
        MetalTensorOps ops;
        if (!ops.initialize(aerr)) { ++g_fail; return {}; }
        const auto& hp = model.hparams();
        ops.registerMappedRegion(model.mappedData(), model.mappedSize());
        auto upF32 = [&](const std::string& n, const std::vector<float>& v) {
            if (!v.empty()) ops.uploadTensor(n, v.data(), static_cast<uint32_t>(v.size()));
        };
        auto upQ = [&](const std::string& n, const QuantTensorView& v) {
            ops.uploadQuantTensor(n, v);
        };
        upF32("output_norm", model.outputNorm());
        upQ("token_embd", model.tokenEmbeddingView());
        upQ("output.weight", model.lmHeadView());
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = model.layer(l);
            const std::string pfx = "blk." + std::to_string(l) + ".";
            upF32(pfx + "attn_norm", w.attn_norm);
            upF32(pfx + "ffn_norm", w.ffn_norm);
            upF32(pfx + "attn_q_norm", w.attn_q_norm);
            upF32(pfx + "attn_k_norm", w.attn_k_norm);
            upQ(pfx + "attn_q", w.attn_q_view);
            upQ(pfx + "attn_k", w.attn_k_view);
            upQ(pfx + "attn_v", w.attn_v_view);
            upQ(pfx + "attn_output", w.attn_out_view);
            upF32(pfx + "ffn_gate_inp", w.ffn_gate_inp);
            upQ(pfx + "ffn_gate_exps", w.ffn_gate_exps_view);
            upQ(pfx + "ffn_up_exps", w.ffn_up_exps_view);
            upQ(pfx + "ffn_down_exps", w.ffn_down_exps_view);
        }
        CHECK(ops.prepareTransformerState(hp, 128, 1, false), "prepareTransformerState(128) succeeded");
        std::vector<float> l_short(hp.vocab_size, 0.0f);
        std::vector<float> l_long(hp.vocab_size, 0.0f);
        for (uint32_t p = 0; p < 71; ++p) {
            const bool want_s = (p == 15);
            const bool want_l = (p == 70);
            float* out_p = want_s ? l_short.data() : (want_l ? l_long.data() : nullptr);
            CHECK(ops.forwardTokenGpu(model, (p % 13) + 1, p, out_p, want_s || want_l, true, nullptr),
                  "multi-step forwardTokenGpu succeeded");
        }
        if (use_flash) {
            // Verify GPU repeat-penalty + candidate filter matches full-vocab CPU HydroXLSampler
            const uint32_t recent[] = {0, 1, 2, 5, 10, 15, 20};
            std::vector<TokenID> past_vec = {0, 1, 2, 5, 10, 15, 20};
            std::vector<float> raw_logits(hp.vocab_size, 0.0f);
            CHECK(ops.forwardTokenGpu(model, 7, 71, raw_logits.data(), true, true, nullptr, nullptr),
                  "baseline raw logits for filter check");
            GpuSampleFilter sf;
            sf.enabled = true;
            sf.temperature = 0.6f;
            sf.repeat_penalty = 1.05f;
            sf.top_k = 20;
            sf.recent_tokens = recent;
            sf.n_recent = 7;
            std::vector<float> fb_logits(hp.vocab_size, 0.0f);
            CHECK(ops.forwardTokenGpu(model, 7, 71, fb_logits.data(), true, true, nullptr, &sf),
                  "GpuSampleFilter forwardTokenGpu succeeded");
            SamplerParams sp;
            sp.temperature = 0.6f; sp.top_k = 20; sp.top_p = 0.9f;
            sp.repeat_penalty = 1.05f; sp.seed = 777;
            HydroXLSampler s_cpu(sp), s_gpu(sp);
            TokenID tok_cpu = s_cpu.sample(raw_logits.data(), hp.vocab_size, past_vec);
            TokenID tok_gpu = sf.used_gpu_candidates
                                  ? s_gpu.sampleCandidates(sf.cand_vals, sf.cand_idxs, sf.cand_count)
                                  : s_gpu.sample(fb_logits.data(), hp.vocab_size,
                                                 sf.repeat_penalty_applied_on_gpu ? std::vector<TokenID>{} : past_vec);
            CHECK(tok_cpu == tok_gpu, "GpuSampleFilter matches CPU HydroXLSampler bit-identically (temp=0.6)");

            // Penalized greedy (temp=0.0, repeat_penalty=1.05)
            GpuSampleFilter sfg;
            sfg.enabled = true; sfg.temperature = 0.0f; sfg.repeat_penalty = 1.05f;
            sfg.top_k = 0; sfg.recent_tokens = recent; sfg.n_recent = 7;
            CHECK(ops.forwardTokenGpu(model, 7, 71, nullptr, true, true, nullptr, &sfg),
                  "GpuSampleFilter penalized greedy succeeded");
            CHECK(sfg.used_gpu_greedy, "Penalized greedy stays on GPU (no 607KB copy)");
            SamplerParams spg;
            spg.temperature = 0.0f; spg.repeat_penalty = 1.05f; spg.seed = 42;
            HydroXLSampler sg_cpu(spg);
            TokenID g_cpu = sg_cpu.sample(raw_logits.data(), hp.vocab_size, past_vec);
            CHECK(static_cast<uint32_t>(g_cpu) == sfg.greedy_token,
                  "GpuSampleFilter penalized greedy matches CPU bit-identically");
        }
        ops.shutdown();
        return {l_short, l_long};
    };

    auto online_res = runFlashAndFilter(false);
    auto flash_res  = runFlashAndFilter(true);
    setEnvVar("HETEROACCEL_METAL_FLASH_GQA", nullptr);
    setEnvVar("HETEROACCEL_METAL_GPU_SAMPLE_FILTER", nullptr);
    float d_flash_short = maxDiff(online_res.first, flash_res.first);
    float d_flash_long  = maxDiff(online_res.second, flash_res.second);
    std::cout << "  FlashGQA (pos=15, n_splits=1) max|d| = " << d_flash_short << "\n";
    std::cout << "  FlashGQA (pos=70, n_splits>1) max|d| = " << d_flash_long << "\n";
    CHECK(d_flash_short < 1e-3f, "FlashDecoding GQA n_splits=1 max logit diff < 1e-3");
    CHECK(d_flash_long  < 1e-3f, "FlashDecoding GQA n_splits>1 max logit diff < 1e-3");

    std::error_code ec;
    fs::remove(tmp, ec);
}
#endif

} // namespace

int main() {
    std::cout << "=== test_m1_m2_metal_kernels ===\n";
    testM2KernelSelector();
#if defined(AGR_HAVE_METAL) && AGR_HAVE_METAL
    testLargeActivations();
    testM2MetalParity();
    testEveryWeightFormat();
#else
    std::cout << "  [SKIP] AGR_HAVE_METAL=0: portable KernelSelector checks only\n";
#endif
    std::cout << "Passed: " << g_pass << ", Failed: " << g_fail << "\n";
    return g_fail == 0 ? 0 : 1;
}
