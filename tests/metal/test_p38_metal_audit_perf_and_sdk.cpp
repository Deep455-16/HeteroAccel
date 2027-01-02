// tests/metal/test_p38_metal_audit_perf_and_sdk.cpp
// Phase 38: Metal Execution Transparency Audit, Unified Memory Telemetry + mincore(),
// Simulated Memory Pressure Degradation, Batched Prefill & Parallel MoE Parity,
// Synced llama.cpp Timing, and C99/C++17 Developer SDK Verification.
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "mini_test.h"
#include "gguf_fixture.h"

#include "compat/ModelValidator.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLTypes.h"
#include "hydroxl/MetalExecutionTelemetry.h"
#include "hydroxl/MetalTensorOps.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/LlamaCppEngineAdapter.h"
#include "orchestration/OrchestratorInit.h"

#include <heteroaccel/heteroaccel.h>
#include <heteroaccel/HeteroAccel.hpp>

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
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
using namespace agr;

std::vector<uint8_t> ggmlEncode(const std::vector<float>& vals, ggml_type t, int64_t ne0, int64_t nrows) {
    const size_t nbytes = ggml_row_size(t, ne0) * static_cast<size_t>(nrows);
    std::vector<uint8_t> out(nbytes, 0);
    ggml_quantize_chunk(t, vals.data(), out.data(), 0, nrows, ne0, nullptr);
    return out;
}

uint32_t writeSyntheticQwen3MoE(const std::string& path) {
    fixture::GgufWriter w;
    fixture::TinyGpt2Vocab gv = fixture::makeGpt2Vocab();
    const uint32_t n_vocab = static_cast<uint32_t>(gv.tokens.size());
    const uint32_t n_embd = 256;
    const uint32_t n_heads = 4;
    const uint32_t n_kv_heads = 2;
    const uint32_t head_dim = 128;
    const uint32_t n_layers = 2;
    const uint32_t n_experts = 8;
    const uint32_t n_experts_used = 2;
    const uint32_t n_ff_exp = 256;

    w.kvStr("general.architecture", "qwen3moe");
    w.kvStr("general.name", "heteroaccel-p38-synthetic-qwen3moe");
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

    fixture::Rng rng(38001);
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
        makeMat(p + "attn_k.weight",      n_embd, static_cast<uint64_t>(n_kv_heads) * head_dim, GGML_TYPE_Q8_0);
        makeMat(p + "attn_v.weight",      n_embd, static_cast<uint64_t>(n_kv_heads) * head_dim, GGML_TYPE_Q5_K);
        makeMat(p + "attn_output.weight", static_cast<uint64_t>(n_heads) * head_dim, n_embd, GGML_TYPE_Q5_K);
        normVec(p + "ffn_norm.weight", n_embd);

        auto router = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd, 0.05f);
        w.tensorF32(p + "ffn_gate_inp.weight", {n_embd, n_experts}, router);

        auto gvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f);
        auto uvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_ff_exp * n_embd, 0.05f);
        auto dvals = fixture::randomMatrix(rng, static_cast<size_t>(n_experts) * n_embd * n_ff_exp, 0.05f);
        w.tensor(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(gvals, GGML_TYPE_IQ4_XS, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_up_exps.weight",   {n_embd, n_ff_exp, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(uvals, GGML_TYPE_IQ4_XS, n_embd, static_cast<int64_t>(n_ff_exp) * n_experts));
        w.tensor(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_experts}, static_cast<uint32_t>(GGML_TYPE_IQ4_XS),
                 ggmlEncode(dvals, GGML_TYPE_IQ4_XS, n_ff_exp, static_cast<int64_t>(n_embd) * n_experts));
    }

    normVec("output_norm.weight", n_embd);
    makeMat("output.weight", n_embd, n_vocab, GGML_TYPE_Q6_K);
    w.write(path);
    return n_vocab;
}

void writeSyntheticDenseQwen3F32(const std::string& path) {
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
    w.kvU32("tokenizer.ggml.bos_token_id", n_vocab - 1);
    w.kvU32("tokenizer.ggml.eos_token_id", n_vocab - 1);
    w.kvBool("tokenizer.ggml.add_bos_token", false);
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

    fixture::Rng rng(38002);
    auto norm = [&](const std::string& n, uint64_t sz) {
        std::vector<float> v(static_cast<size_t>(sz), 1.0f);
        w.tensorF32(n, {sz}, v);
    };
    auto mat = [&](const std::string& n, uint64_t ne0, uint64_t ne1) {
        w.tensorF32(n, {ne0, ne1}, fixture::randomMatrix(rng, static_cast<size_t>(ne0 * ne1), 0.05f));
    };

    mat("token_embd.weight", n_embd, n_vocab);
    norm("blk.0.attn_norm.weight", n_embd);
    norm("blk.0.attn_q_norm.weight", head_dim);
    norm("blk.0.attn_k_norm.weight", head_dim);
    mat("blk.0.attn_q.weight", n_embd, n_heads * head_dim);
    mat("blk.0.attn_k.weight", n_embd, n_kv * head_dim);
    mat("blk.0.attn_v.weight", n_embd, n_kv * head_dim);
    mat("blk.0.attn_output.weight", n_heads * head_dim, n_embd);
    norm("blk.0.ffn_norm.weight", n_embd);
    mat("blk.0.ffn_gate.weight", n_embd, n_ff);
    mat("blk.0.ffn_up.weight", n_embd, n_ff);
    mat("blk.0.ffn_down.weight", n_ff, n_embd);
    norm("output_norm.weight", n_embd);
    mat("output.weight", n_embd, n_vocab);
    w.write(path);
}

void testSystemMemoryAndMincore(const fs::path& dir) {
    std::cout << "  [1/6] Testing unified memory telemetry and mincore() residency...\n";
    const auto sys = MemoryTelemetry::captureSystem();
    const auto proc = MemoryTelemetry::captureProcess();
    AGR_CHECK(sys.total_physical_bytes > 0);
    AGR_CHECK(sys.available_reclaimable_bytes <= sys.total_physical_bytes);
    AGR_CHECK(proc.resident_rss_bytes > 0 || proc.phys_footprint_bytes > 0);

#if !defined(_WIN32)
    const fs::path bin_path = dir / "mincore_probe.bin";
    constexpr size_t kSize = 2ULL * 1024ULL * 1024ULL;
    {
        std::ofstream f(bin_path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> zeros(kSize, 0x2A);
        f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    }
    int fd = ::open(bin_path.c_str(), O_RDONLY);
    AGR_CHECK(fd >= 0);
    void* addr = ::mmap(nullptr, kSize, PROT_READ, MAP_SHARED, fd, 0);
    AGR_CHECK(addr != MAP_FAILED);

    volatile uint8_t sink = 0;
    const uint8_t* ptr = static_cast<const uint8_t*>(addr);
    for (size_t off = 0; off < kSize; off += 4096) {
        sink ^= ptr[off];
    }
    (void)sink;

    const auto res = MemoryTelemetry::inspectMappedRegion(addr, kSize);
    AGR_CHECK(res.measured);
    AGR_CHECK(res.virtual_mapped_bytes == kSize);
    AGR_CHECK(res.total_pages > 0);
    AGR_CHECK(res.resident_incore_bytes == kSize);

    ::munmap(addr, kSize);
    ::close(fd);
#else
    (void)dir;
#endif
}

void testSimulatedMemoryPressureDegradation(const std::string& moe_path) {
    std::cout << "  [2/6] Testing simulated memory pressure graceful degradation...\n";
    ModelMemoryInputs in;
    in.file_size_bytes = 15ULL << 30;
    in.quantized_mmap_virtual_bytes = 15ULL << 30;
    in.uploaded_f32_bytes = 64ULL << 20;
    in.kv_cache_bytes = 192ULL << 20;
    in.scratch_bytes = 96ULL << 20;
    in.active_weights_per_token_bytes = 2ULL << 30;
    in.gpu_recommended_working_set_bytes = 18ULL << 30;
    in.unified_memory = true;

    MemoryTelemetry::setSimulatedAvailableBytesForTesting(24ULL << 30, SystemMemoryPressure::NORMAL);
    auto f_ok = MemoryTelemetry::assessFeasibility(in);
    AGR_CHECK(f_ok.loadable);
    AGR_CHECK(f_ok.execution_feasible);
    AGR_CHECK(f_ok.full_residency_feasible);
    AGR_CHECK(f_ok.performance_feasible);
    AGR_CHECK(f_ok.recommended_prefill_batch == 32);

    MemoryTelemetry::setSimulatedAvailableBytesForTesting(3ULL << 30, SystemMemoryPressure::WARNING);
    auto f_warn = MemoryTelemetry::assessFeasibility(in);
    AGR_CHECK(f_warn.loadable);
    AGR_CHECK(f_warn.execution_feasible);
    AGR_CHECK(!f_warn.full_residency_feasible);
    AGR_CHECK(f_warn.recommended_prefill_batch == 8);
    AGR_CHECK(!f_warn.warning_message.empty());

    MemoryTelemetry::setSimulatedAvailableBytesForTesting(64ULL << 20, SystemMemoryPressure::CRITICAL);
    auto f_crit = MemoryTelemetry::assessFeasibility(in);
    AGR_CHECK(f_crit.loadable);
    AGR_CHECK(!f_crit.execution_feasible);
    AGR_CHECK(f_crit.recommended_prefill_batch == 0);

    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    if (orchestration::HardwareDetector::metal_inference_compiled() && hw.has_metal()) {
        orchestration::HydroXLMetalEngineAdapter mtl(0);
        std::string err;
        AGR_CHECK(!mtl.initialize(moe_path, err));
        AGR_CHECK(!mtl.is_ready());
        AGR_CHECK(!err.empty());
    }

    MemoryTelemetry::clearSimulatedAvailableBytesForTesting();
}

void testTransparencyAuditBatchedPrefillAndParity(const std::string& dense_path,
                                                  const std::string& moe_path) {
    std::cout << "  [3/6] Testing transparency audit, batched prefill (>8), parallel MoE & GPU argmax parity...\n";
    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    if (!orchestration::HardwareDetector::metal_inference_compiled() || !hw.has_metal()) {
        std::cout << "    (Metal unavailable in this build configuration — skipping physical Metal execution audit)\n";
        return;
    }

    // A) Hybrid <128 MiB F32 path MUST report CPU fallbacks honestly
    {
        orchestration::HydroXLMetalEngineAdapter mtl(0);
        std::string err;
        AGR_CHECK(mtl.initialize(dense_path, err));
        orchestration::InferenceRequest req;
        req.prompt_token_ids = {72, 10, 11};
        req.max_new_tokens = 2;
        req.temperature = 0.0f;
        req.collect_op_trace = true;
        auto res = mtl.run(req);
        AGR_CHECK(res.success);
        AGR_CHECK(res.transparency.fallback_count > 0);
        AGR_CHECK(res.transparency.cpu_op_calls > 0);
        AGR_CHECK(res.transparency.gpu_op_calls > 0);
        AGR_CHECK(!res.transparency.fallback_reasons.empty());
    }

    // B) Quantized mmap Qwen3-MoE path: batched prefill (> TILE_T=8), parallel MoE decode, GPU argmax, zero fallback.
    // Short of memory, prompts run in smaller batches with the same result. The test sets the state of the memory itself,
    // so that it does not depend on what else is open on this machine.
    for (const auto pressure : {SystemMemoryPressure::NORMAL, SystemMemoryPressure::WARNING}) {
        MemoryTelemetry::setSimulatedAvailableBytesForTesting(8ull << 30, pressure);
        const uint32_t batch = pressure == SystemMemoryPressure::NORMAL ? 12 : 8;
        orchestration::HydroXLCpuEngineAdapter cpu;
        orchestration::HydroXLMetalEngineAdapter mtl(0);
        std::string err;
        AGR_CHECK(cpu.initialize(moe_path, err));
        AGR_CHECK(mtl.initialize(moe_path, err));

        orchestration::InferenceRequest req;
        // 12 tokens crosses TILE_T=8 tile boundary (tests tile 0 = 8 tokens, tile 1 = 4 tokens)
        req.prompt_token_ids = {72, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        req.max_new_tokens = 4;
        req.temperature = 0.0f;
        req.repeat_penalty = 1.0f;
        req.collect_op_trace = true;

        auto r_cpu = cpu.run(req);
        auto r_mtl = mtl.run(req);
        AGR_CHECK(r_cpu.success);
        AGR_CHECK(r_mtl.success);
        AGR_CHECK(r_mtl.gpu_used);
        AGR_CHECK(r_mtl.output_token_ids == r_cpu.output_token_ids);

        const auto& tr = r_mtl.transparency;
        AGR_CHECK(tr.prefill_batched);
        AGR_CHECK(tr.prefill_batch_size_used == batch);
        AGR_CHECK(tr.fallback_count == 0);
        AGR_CHECK(tr.gpu_op_calls > 0);
        AGR_CHECK(tr.gpu_hardware_ms > 0.0);
        AGR_CHECK(tr.prefill_gpu_hardware_ms > 0.0);
        AGR_CHECK(tr.decode_gpu_hardware_ms > 0.0);
        AGR_CHECK(tr.metal_memory.zero_copy_mmap);
        AGR_CHECK(tr.metal_memory.mapped_model_virtual_bytes > 0);
        AGR_CHECK(!tr.toJson().empty());
        AGR_CHECK(!tr.toTextReport().empty());

        std::cout << "    Metal vs CPU 12-tok prefill + 4-tok decode parity matched ("
                  << r_mtl.output_token_ids.size() << " tokens, gpu_hw="
                  << tr.gpu_hardware_ms << " ms, batch=" << batch << ", fallbacks=" << tr.fallback_count << ")\n";
    }
    MemoryTelemetry::clearSimulatedAvailableBytesForTesting();
}

void testDirectBatchVsSingleTokenMetal(const std::string& moe_path) {
    std::cout << "  [4/6] Testing direct forwardBatchGpu vs single-token forwardTokenGpu logits parity...\n";
    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    if (!orchestration::HardwareDetector::metal_inference_compiled() || !hw.has_metal()) {
        std::cout << "    (Metal unavailable — skipping direct Metal kernel check)\n";
        return;
    }

    hydroxl::HydroXLModel m;
    AGR_CHECK(m.load(moe_path, /*prefer_quantized_mmap=*/true));
    AGR_CHECK(m.isQuantizedMmap());
    const auto& hp = m.hparams();

    auto loadWeightsToMetal = [&](hydroxl::MetalTensorOps& ops) {
        std::string err;
        AGR_CHECK(ops.initialize(err));
        AGR_CHECK(ops.registerMappedRegion(m.mappedData(), m.mappedSize()));
        AGR_CHECK(ops.uploadTensor("output_norm", m.outputNorm().data(),
                                   static_cast<uint32_t>(m.outputNorm().size())));
        AGR_CHECK(ops.uploadQuantTensor("token_embd", m.tokenEmbeddingView()));
        AGR_CHECK(ops.uploadQuantTensor("output.weight", m.lmHeadView()));
        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = m.layer(l);
            const std::string p = "blk." + std::to_string(l) + ".";
            AGR_CHECK(ops.uploadTensor(p + "attn_norm", w.attn_norm.data(), static_cast<uint32_t>(w.attn_norm.size())));
            AGR_CHECK(ops.uploadTensor(p + "ffn_norm", w.ffn_norm.data(), static_cast<uint32_t>(w.ffn_norm.size())));
            AGR_CHECK(ops.uploadTensor(p + "attn_q_norm", w.attn_q_norm.data(), static_cast<uint32_t>(w.attn_q_norm.size())));
            AGR_CHECK(ops.uploadTensor(p + "attn_k_norm", w.attn_k_norm.data(), static_cast<uint32_t>(w.attn_k_norm.size())));
            AGR_CHECK(ops.uploadQuantTensor(p + "attn_q", w.attn_q_view));
            AGR_CHECK(ops.uploadQuantTensor(p + "attn_k", w.attn_k_view));
            AGR_CHECK(ops.uploadQuantTensor(p + "attn_v", w.attn_v_view));
            AGR_CHECK(ops.uploadQuantTensor(p + "attn_output", w.attn_out_view));
            AGR_CHECK(ops.uploadTensor(p + "ffn_gate_inp", w.ffn_gate_inp.data(),
                                       static_cast<uint32_t>(w.ffn_gate_inp.size())));
            AGR_CHECK(ops.uploadQuantTensor(p + "ffn_gate_exps", w.ffn_gate_exps_view));
            AGR_CHECK(ops.uploadQuantTensor(p + "ffn_up_exps", w.ffn_up_exps_view));
            AGR_CHECK(ops.uploadQuantTensor(p + "ffn_down_exps", w.ffn_down_exps_view));
        }
        AGR_CHECK(ops.prepareTransformerState(hp, 256, 32, false));
    };

    hydroxl::MetalTensorOps single_ops(0), batch_ops(0);
    loadWeightsToMetal(single_ops);
    loadWeightsToMetal(batch_ops);

    const std::vector<uint32_t> toks = {72, 10, 11, 12, 13, 14, 15, 16, 17}; // 9 tokens
    std::vector<float> single_logits(hp.vocab_size, 0.0f);
    for (size_t i = 0; i < toks.size(); ++i) {
        AGR_CHECK(single_ops.forwardTokenGpu(m, toks[i], static_cast<uint32_t>(i),
                                             (i + 1 == toks.size()) ? single_logits.data() : nullptr,
                                             i + 1 == toks.size(), true));
    }

    std::vector<float> batch_logits(hp.vocab_size, 0.0f);
    uint32_t batch_greedy = 999999u;
    AGR_CHECK(batch_ops.forwardBatchGpu(m, toks.data(), static_cast<uint32_t>(toks.size()), 0,
                                        batch_logits.data(), true, &batch_greedy));

    double max_diff = 0.0;
    for (size_t i = 0; i < hp.vocab_size; ++i) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(single_logits[i] - batch_logits[i])));
    }
    const uint32_t expected_greedy = static_cast<uint32_t>(
        std::max_element(single_logits.begin(), single_logits.end()) - single_logits.begin());
    const uint32_t batch_argmax_host = static_cast<uint32_t>(
        std::max_element(batch_logits.begin(), batch_logits.end()) - batch_logits.begin());
    std::cout << "    forwardBatchGpu vs forwardTokenGpu max_logit_diff=" << max_diff
              << " greedy=" << batch_greedy << " vs " << expected_greedy << "\n";
    AGR_CHECK(max_diff < 1e-3);
    AGR_CHECK(batch_greedy == batch_argmax_host);
    AGR_CHECK(batch_greedy == expected_greedy);
}

void testLlamaCppSyncedTimingAndTransparency(const std::string& moe_path) {
    std::cout << "  [5/6] Testing LlamaCppEngineAdapter synchronized timing & transparency...\n";
    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    if (!orchestration::HardwareDetector::metal_inference_compiled() || !hw.has_metal()) {
        std::cout << "    (Metal unavailable — testing CPU llama adapter fallback instead)\n";
    }
    const std::string backend_name =
        (orchestration::HardwareDetector::metal_inference_compiled() && hw.has_metal())
            ? "metal" : "cpu";
    orchestration::LlamaCppEngineAdapter adapter("llamacpp_" + backend_name, backend_name, 0);
    std::string err;
    AGR_CHECK(adapter.initialize(moe_path, err));
    orchestration::InferenceRequest req;
    req.prompt_token_ids = {72, 10, 11};
    req.max_new_tokens = 3;
    req.temperature = 0.0f;
    req.collect_op_trace = true;
    auto res = adapter.run(req);
    AGR_CHECK(res.success);
    AGR_CHECK(res.prompt_eval_ms > 0.0);
    AGR_CHECK(res.generation_ms > 0.0);
    AGR_CHECK(!res.transparency.pipeline_mode.empty());
    AGR_CHECK(res.transparency.op_timing_mode == "llama_synchronize_wall");
}

void testPhase38DeveloperSdkAPIs(const std::string& moe_path) {
    std::cout << "  [6/6] Testing Phase 38 C99 and C++17 additive Developer SDK APIs...\n";
    AGR_CHECK(HETEROACCEL_VERSION_MAJOR == AGR_PROJECT_VERSION_MAJOR);
    AGR_CHECK(HETEROACCEL_VERSION_MINOR == AGR_PROJECT_VERSION_MINOR);
    AGR_CHECK(HETEROACCEL_VERSION_PATCH == AGR_PROJECT_VERSION_PATCH);

    // Negative / error handling
    HaSystemMemoryInfo smem{};
    AGR_CHECK(ha_system_memory_query(nullptr) == HA_ERR_INVALID_ARG);
    AGR_CHECK(ha_system_memory_query(&smem) == HA_OK);
    AGR_CHECK(smem.total_physical_bytes > 0);

    HaValidationInfo vinfo{};
    AGR_CHECK(ha_model_validate_path("", 1, &vinfo) == HA_ERR_INVALID_ARG);
    AGR_CHECK(ha_model_validate_path(moe_path.c_str(), 1, &vinfo) == HA_OK);
    AGR_CHECK(vinfo.valid == 1);
    AGR_CHECK(std::string(vinfo.architecture) == "qwen3moe");

    // C99 flow
    HaRuntime rt = ha_runtime_create();
    AGR_CHECK(rt != nullptr);
    HaBackendCapabilities cap{};
    AGR_CHECK(ha_backend_get_capabilities(rt, -1, &cap) == HA_ERR_INVALID_ARG);
    AGR_CHECK(ha_backend_get_capabilities(rt, 0, &cap) == HA_OK);

    HaMemoryAssessment mass{};
    AGR_CHECK(ha_model_assess_memory(rt, "/nonexistent_p38_missing.gguf", 512, &mass) == HA_ERR_MODEL_LOAD);
    AGR_CHECK(ha_model_assess_memory(rt, moe_path.c_str(), 512, &mass) == HA_OK);
    AGR_CHECK(mass.loadable == 1);
    AGR_CHECK(mass.execution_feasible == 1);

    HaError err = HA_OK;
    HaModel m = ha_model_load(rt, moe_path.c_str(), &err);
    AGR_CHECK(m != nullptr && err == HA_OK);
    HaSessionOptions sopts{};
    sopts.n_ctx = 512;
    sopts.allow_cpu_fallback = 1;
    HaSession s = ha_session_create_ex(m, &sopts, &err);
    AGR_CHECK(s != nullptr && err == HA_OK);

    HaInferParamsEx pinf{};
    pinf.prompt = "hello";
    pinf.max_tokens = 3;
    pinf.temperature = 0.0f;
    pinf.use_chat_template = 0;
    pinf.collect_op_trace = 1;
    HaResult r{};
    AGR_CHECK(ha_infer_stream_ex(s, &pinf, nullptr, nullptr, &r) == HA_OK);
    AGR_CHECK(r.n_output_tokens == 3);
    AGR_CHECK(std::string(ha_session_last_finish_reason(s)) == "max_tokens");

    // Without a limit: until the model is done or the context is full, which a small model reaches soon.
    pinf.max_tokens = -1;
    HaResult whole{};
    AGR_CHECK(ha_infer_stream_ex(s, &pinf, nullptr, nullptr, &whole) == HA_OK);
    const std::string why = ha_session_last_finish_reason(s);
    AGR_CHECK(whole.n_output_tokens > 3 && (why == "eos" || why == "context_limit"));
    pinf.max_tokens = 3;

    HaExecutionTelemetry tel{};
    std::vector<char> jbuf(65536, '\0');
    AGR_CHECK(ha_session_last_telemetry(s, &tel, jbuf.data(), jbuf.size()) == HA_OK);
    AGR_CHECK(std::strlen(jbuf.data()) > 10);

    ha_session_destroy(s);
    ha_model_unload(m);
    ha_runtime_destroy(rt);

    // C++17 RAII flow
    ha::Runtime cpp_rt;
    const auto cpp_mem = cpp_rt.system_memory();
    AGR_CHECK(cpp_mem.total_physical_bytes > 0);
    const auto cpp_cap = cpp_rt.backend_capabilities(0);
    AGR_CHECK(!cpp_cap.id.empty());
    const auto cpp_val = cpp_rt.validate_model(moe_path, true);
    AGR_CHECK(cpp_val.valid);
    const auto cpp_ass = cpp_rt.assess_memory(moe_path, 512);
    AGR_CHECK(cpp_ass.execution_feasible);

    ha::Runtime::SessionOptions csopts;
    csopts.n_ctx = 512;
    csopts.allow_cpu_fallback = true;
    auto es = cpp_rt.open_session(moe_path, csopts);
    ha::Runtime::InferParamsEx cp;
    cp.prompt = "hello";
    cp.max_tokens = 3;
    cp.temperature = 0.0f;
    cp.use_chat_template = false;
    cp.collect_op_trace = true;
    size_t streamed = 0;
    auto cres = es.infer_stream(cp, [&](const std::string&, int) { ++streamed; return true; });
    AGR_CHECK(cres.ok());
    AGR_CHECK(cres.n_output_tokens == 3);
    AGR_CHECK(streamed > 0);
    const auto ctel = es.last_telemetry(true);
    AGR_CHECK(!ctel.json.empty());
}

} // namespace

int main() {
    std::cout << "=== test_p38_metal_audit_perf_and_sdk ===\n";
    orchestration::HardwareDetector::instance().detect();
    orchestration::register_default_backends(
        orchestration::EngineOrchestrator::instance(),
        orchestration::HardwareDetector::instance());

    const fs::path tmp_dir = fs::temp_directory_path() / "heteroaccel_p38_tests";
    fs::create_directories(tmp_dir);
    const std::string moe_path = (tmp_dir / "p38_qwen3moe_iq4xs.gguf").string();
    const std::string dense_path = (tmp_dir / "p38_qwen3_dense_f32.gguf").string();

    writeSyntheticQwen3MoE(moe_path);
    writeSyntheticDenseQwen3F32(dense_path);

    testSystemMemoryAndMincore(tmp_dir);
    testSimulatedMemoryPressureDegradation(moe_path);
    testTransparencyAuditBatchedPrefillAndParity(dense_path, moe_path);
    testDirectBatchVsSingleTokenMetal(moe_path);
    testLlamaCppSyncedTimingAndTransparency(moe_path);
    testPhase38DeveloperSdkAPIs(moe_path);

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    AGR_TEST_MAIN_END();
}
