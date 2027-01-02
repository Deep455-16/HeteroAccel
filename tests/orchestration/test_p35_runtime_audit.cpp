// ============================================================================
// test_p35_runtime_audit.cpp -- Phase 35 & 35A Runtime Correctness, Memory
// Budget Enforcement, Response Relevance & HydroXL Performance Regression Suite
// ============================================================================

#include "gguf_fixture.h"
#include "collaboration/CollaborativeExecutionOrchestrator.h"
#include "collaboration/CollaborativeResourceManager.h"
#include "collaboration/ColibriVerifier.h"
#include "collaboration/ResultFusionEngine.h"
#include "collaboration/WorkloadPartitioner.h"
#include "colibri/ColibriEngine.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/OrchestratorInit.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace agr;
using namespace agr::collaboration;

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_passed;                                                        \
        } else {                                                               \
            ++g_failed;                                                        \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
        }                                                                      \
    } while (0)

namespace {

// Helper to build a tiny valid Qwen2 GGUF with GQA 7:1 (14 heads / 2 kv heads)
// or smaller synthetic dimensions, with optional tied embeddings.
std::string buildSyntheticQwen2Gguf(const std::string& filename,
                                    bool tied_embeddings = false,
                                    uint32_t n_heads = 4,
                                    uint32_t n_kv_heads = 2) {
    fixture::GgufWriter b;
    const uint32_t n_layers = 1;
    const uint32_t n_embd   = 16;
    const uint32_t head_dim = n_embd / n_heads;
    const uint32_t kv_dim   = n_kv_heads * head_dim;
    const uint32_t n_ff     = 32;
    const uint32_t vocab    = 64;

    b.kvStr("general.architecture", "qwen2");
    b.kvStr("general.name", "p35-qwen2-synth");
    b.kvU32("qwen2.block_count", n_layers);
    b.kvU32("qwen2.embedding_length", n_embd);
    b.kvU32("qwen2.attention.head_count", n_heads);
    b.kvU32("qwen2.attention.head_count_kv", n_kv_heads);
    b.kvU32("qwen2.feed_forward_length", n_ff);
    b.kvU32("qwen2.context_length", 128);
    b.kvF32("qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
    b.kvF32("qwen2.rope.freq_base", 10000.0f);
    b.kvU32("llm.vocab_size", vocab);

    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    tokens.push_back("<unk>"); scores.push_back(0.0f); types.push_back(2);
    tokens.push_back("<s>");   scores.push_back(0.0f); types.push_back(3);
    tokens.push_back("</s>");  scores.push_back(0.0f); types.push_back(3);
    const char* words[] = {
        "O", "(", "N", "log", ")", "binary", "search", "complexity", "time", "space",
        "iterative", "sort", "Paris", "France", "capital", "is", "loop", "matrix", "1", "2"
    };
    for (size_t i = 3; i < vocab; ++i) {
        if (i - 3 < sizeof(words) / sizeof(words[0])) {
            tokens.push_back(words[i - 3]);
        } else {
            tokens.push_back("tok" + std::to_string(i));
        }
        scores.push_back(-static_cast<float>(i));
        types.push_back(1);
    }
    b.kvStrArr("tokenizer.ggml.tokens", tokens);
    b.kvF32Arr("tokenizer.ggml.scores", scores);
    b.kvI32Arr("tokenizer.ggml.token_type", types);
    b.kvU32("tokenizer.ggml.bos_token_id", 1);
    b.kvU32("tokenizer.ggml.eos_token_id", 2);

    auto makeVec = [](size_t count, float base) {
        std::vector<float> v(count);
        for (size_t i = 0; i < count; ++i) {
            v[i] = base + 0.005f * static_cast<float>((i % 13) - 6);
        }
        return v;
    };

    b.tensorF32("token_embd.weight", {n_embd, vocab}, makeVec(static_cast<size_t>(n_embd) * vocab, 0.02f));
    b.tensorF32("output_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
    if (!tied_embeddings) {
        b.tensorF32("output.weight", {n_embd, vocab}, makeVec(static_cast<size_t>(n_embd) * vocab, 0.03f));
    }

    b.tensorF32("blk.0.attn_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
    b.tensorF32("blk.0.attn_q.weight", {n_embd, n_embd}, makeVec(static_cast<size_t>(n_embd) * n_embd, 0.01f));
    b.tensorF32("blk.0.attn_k.weight", {n_embd, kv_dim}, makeVec(static_cast<size_t>(n_embd) * kv_dim, 0.01f));
    b.tensorF32("blk.0.attn_v.weight", {n_embd, kv_dim}, makeVec(static_cast<size_t>(n_embd) * kv_dim, 0.01f));
    b.tensorF32("blk.0.attn_output.weight", {n_embd, n_embd}, makeVec(static_cast<size_t>(n_embd) * n_embd, 0.01f));
    b.tensorF32("blk.0.ffn_norm.weight", {n_embd}, std::vector<float>(n_embd, 1.0f));
    b.tensorF32("blk.0.ffn_gate.weight", {n_embd, n_ff}, makeVec(static_cast<size_t>(n_embd) * n_ff, 0.01f));
    b.tensorF32("blk.0.ffn_up.weight", {n_embd, n_ff}, makeVec(static_cast<size_t>(n_embd) * n_ff, 0.01f));
    b.tensorF32("blk.0.ffn_down.weight", {n_ff, n_embd}, makeVec(static_cast<size_t>(n_ff) * n_embd, 0.01f));

    auto path = (std::filesystem::temp_directory_path() / filename).string();
    b.write(path);
    return path;
}

class CountingMockEngine final : public orchestration::IInferenceEngine {
public:
    CountingMockEngine(std::string id, std::string text,
                       std::atomic<int>* active, std::atomic<int>* peak)
        : id_(std::move(id)), text_(std::move(text)), active_(active), peak_(peak) {}

    bool initialize(const std::string&, std::string&) override {
        if (active_ && peak_) {
            int cur = ++(*active_);
            int prev = peak_->load();
            while (cur > prev && !peak_->compare_exchange_weak(prev, cur)) {}
        }
        loaded_ = true;
        return true;
    }

    orchestration::InferenceResult run(const orchestration::InferenceRequest& req) override {
        orchestration::InferenceResult r;
        run_stream(req, nullptr, r);
        return r;
    }

    bool run_stream(const orchestration::InferenceRequest&,
                    orchestration::StreamCallback cb,
                    orchestration::InferenceResult& r) override {
        r.success = true;
        r.backend_used = id_;
        r.output_text = text_;
        r.prompt_tokens = 8;
        r.output_tokens = 12;
        r.prompt_eval_ms = 2.5;
        r.generation_ms = 5.0;
        r.ttft_ms = 2.9;
        r.tokens_per_second = 2200.0f;
        r.prompt_tokens_per_second = 3200.0f;
        if (cb) cb(r.output_text, 1);
        return true;
    }

    void shutdown() override {
        if (loaded_) {
            loaded_ = false;
            if (active_) --(*active_);
        }
    }

    std::string backend_id() const override { return id_; }
    bool is_ready() const override { return loaded_; }

private:
    std::string id_;
    std::string text_;
    std::atomic<int>* active_ = nullptr;
    std::atomic<int>* peak_ = nullptr;
    bool loaded_ = false;
};

void installMockBackends(std::atomic<int>* active = nullptr, std::atomic<int>* peak = nullptr) {
    auto& orch = orchestration::EngineOrchestrator::instance();
    orch.reset();
    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    orchestration::register_default_backends(orch, hw);

    orch.register_engine_factory("hydroxl_cpu", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "hydroxl_cpu",
            "Binary search partitions the sorted range in half each step: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("hydroxl_vulkan", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "hydroxl_vulkan",
            "Binary search divides the interval in half per comparison: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("llamacpp_cpu", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "llamacpp_cpu",
            "Use mid = lo + (hi - lo) / 2 to avoid integer overflow; O(log N) time and O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("llamacpp_vulkan", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "llamacpp_vulkan",
            "Guard empty array and mid = lo + (hi - lo) / 2 boundary cases; O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("llamacpp_cuda", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "llamacpp_cuda",
            "CUDA implementation: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("cuda", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "cuda",
            "CUDA implementation: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("hydroxl_metal", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "hydroxl_metal",
            "Binary search divides the sorted range in half per step: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("metal", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "metal",
            "Metal implementation: O(log N) time, O(1) space.",
            active, peak);
    });
    orch.register_engine_factory("llamacpp_metal", [active, peak]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CountingMockEngine>(
            "llamacpp_metal",
            "Metal implementation: O(log N) time, O(1) space.",
            active, peak);
    });
}

// 1. Memory Budget Exhaustion & Controlled Fallback
void testMemoryBudgetExhaustion() {
    std::cout << "[Test 1] Memory Budget Exhaustion & Controlled Fallback...\n";
    installMockBackends();

    CollaborativeExecutionOrchestrator collab;

    // Case 1A: Budget (400 MB) is smaller than BOTH HydroXL (2657 MB) and llama.cpp (748 MB).
    // Must fail fast with an explainable "Memory budget exceeded" error and never hang or mask with Colibri.
    CollaborativeRequest req_oom;
    req_oom.model_path = "nonexistent_default_profile.gguf";
    req_oom.prompt = "What is the capital of France?";
    req_oom.max_ram_budget_bytes = 400ULL * 1024ULL * 1024ULL;

    auto t0 = std::chrono::steady_clock::now();
    CollaborativeResult res_oom = collab.execute(req_oom);
    double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(!res_oom.success, "400 MB budget fails when both neural engines exceed budget");
    CHECK(res_oom.error.find("Memory budget exceeded") != std::string::npos,
          "Failure error explicitly states 'Memory budget exceeded': " + res_oom.error);
    CHECK(elapsed_ms < 500.0, "Controlled memory budget failure completes fast without hanging");

    // Case 1B: Budget (2500 MB) is smaller than HydroXL F32 (2657 MB) but fits quantized llama.cpp (748 MB).
    // Factual query must route to llama.cpp and succeed without hanging.
    CollaborativeRequest req_2500;
    req_2500.model_path = "nonexistent_default_profile.gguf";
    req_2500.prompt = "What is the capital of France?";
    req_2500.max_ram_budget_bytes = 2500ULL * 1024ULL * 1024ULL;

    CollaborativeResult res_2500 = collab.execute(req_2500);
    CHECK(res_2500.success, "2500 MB budget succeeds by routing factual QA to quantized llama.cpp");
    CHECK(!res_2500.tasks.empty() && res_2500.tasks[0].assigned_engine == EngineId::LLAMA_CPP,
          "2500 MB factual QA routed to LLAMA_CPP when HydroXL F32 exceeds budget");
    CHECK(res_2500.resource_telemetry.peak_resident_bytes <= req_2500.max_ram_budget_bytes,
          "Peak resident bytes stay within 2500 MB budget");
}

// 2. Engine Eviction, Reload & Session Reset
void testEngineEvictionAndReload() {
    std::cout << "[Test 2] Engine Eviction, Reload & Session Reset...\n";
    std::atomic<int> active{0};
    std::atomic<int> peak{0};
    installMockBackends(&active, &peak);

    CollaborativeExecutionOrchestrator collab;
    CollaborativeRequest req;
    req.model_path = "nonexistent_default_profile.gguf"; // HydroXL=2657MB, llama.cpp=748MB
    req.prompt = "Analyze and optimize this C++ matrix loop: for(int i=0;i<n;++i){for(int j=0;j<n;++j){c[i]+=a[i][j];}}";
    req.max_ram_budget_bytes = 2800ULL * 1024ULL * 1024ULL; // Fits one heavy engine at a time, not both (3405 MB)

    CollaborativeResult res1 = collab.execute(req);
    CHECK(res1.success, "First constrained collaborative execution succeeded");
    CHECK(peak.load() == 1, "At most 1 heavy neural engine resident at any moment");
    CHECK(res1.resource_telemetry.models_evicted_count >= 1, "Heavy engine was evicted before loading second engine");

    // Second collaborative execution with tightened 2500 MB budget (reproducing Phase 35A Section 2 scenario)
    req.max_ram_budget_bytes = 2500ULL * 1024ULL * 1024ULL;
    auto t0 = std::chrono::steady_clock::now();
    CollaborativeResult res2 = collab.execute(req);
    double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(res2.success, "Second collaborative execution with --memory-budget-mb 2500 succeeded via fallback");
    CHECK(elapsed_ms < 1000.0, "Second execution with 2500 MB budget completed without hanging");
    CHECK(res2.resource_telemetry.peak_resident_bytes <= req.max_ram_budget_bytes,
          "Session reset kept peak_resident_bytes within new 2500 MB budget");
}

// 3. Cancellation During Memory-Constrained Execution & During Prefill
void testCancellationPropagation() {
    std::cout << "[Test 3] Cancellation During Constrained Execution & Prefill...\n";
    std::string gguf_path = buildSyntheticQwen2Gguf("p35_cancel_synth.gguf", false, 4, 2);

    // 3A. Cancellation during HydroXLCpuEngineAdapter prefill
    orchestration::HydroXLCpuEngineAdapter adapter;
    std::string init_err;
    CHECK(adapter.initialize(gguf_path, init_err), "HydroXLCpuEngineAdapter initialized: " + init_err);

    std::atomic<bool> cancel_flag{true};
    orchestration::InferenceRequest ireq;
    ireq.prompt = "Analyze binary search complexity time space loop matrix";
    ireq.max_new_tokens = 16;
    ireq.cancel_flag = &cancel_flag;

    orchestration::InferenceResult ires;
    bool ok = adapter.run_stream(ireq, nullptr, ires);
    CHECK(!ok && !ires.success, "Cancelled prefill returns false");
    CHECK(ires.finish_reason == "cancelled", "Prefill cancellation sets finish_reason='cancelled'");
    CHECK(ires.output_tokens == 0, "No tokens generated when cancelled during prefill");
    adapter.shutdown();

    // 3B. Cancellation during memory-constrained multi-engine wave
    class CancellingEngine final : public orchestration::IInferenceEngine {
    public:
        explicit CancellingEngine(std::atomic<bool>* cf) : cf_(cf) {}
        bool initialize(const std::string&, std::string&) override { return true; }
        orchestration::InferenceResult run(const orchestration::InferenceRequest& r) override {
            orchestration::InferenceResult res;
            run_stream(r, nullptr, res);
            return res;
        }
        bool run_stream(const orchestration::InferenceRequest&,
                        orchestration::StreamCallback,
                        orchestration::InferenceResult& res) override {
            res.success = true;
            res.output_text = "Task 1 completed then triggered cancel.";
            res.output_tokens = 6;
            if (cf_) cf_->store(true, std::memory_order_release);
            return true;
        }
        void shutdown() override {}
        std::string backend_id() const override { return "hydroxl_cpu"; }
        bool is_ready() const override { return true; }
    private:
        std::atomic<bool>* cf_;
    };

    installMockBackends();
    auto& orch = orchestration::EngineOrchestrator::instance();
    orch.register_engine_factory("hydroxl_cpu", [&cancel_flag]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CancellingEngine>(&cancel_flag);
    });
    orch.register_engine_factory("hydroxl_vulkan", [&cancel_flag]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CancellingEngine>(&cancel_flag);
    });
    orch.register_engine_factory("hydroxl_metal", [&cancel_flag]() -> std::shared_ptr<orchestration::IInferenceEngine> {
        return std::make_shared<CancellingEngine>(&cancel_flag);
    });

    cancel_flag.store(false);
    CollaborativeExecutionOrchestrator collab;
    CollaborativeRequest creq;
    creq.model_path = "nonexistent_default_profile.gguf";
    creq.prompt = "Analyze and optimize this loop: for(int i=0;i<n;++i){sum+=i;}";
    creq.max_ram_budget_bytes = 2800ULL * 1024ULL * 1024ULL;
    creq.allow_parallel_waves = false;
    creq.cancel_flag = &cancel_flag;

    CollaborativeResult cres = collab.execute(creq);
    bool saw_cancelled = false;
    for (const auto& t : cres.tasks) {
        if (t.state == TaskState::CANCELLED) {
            saw_cancelled = true;
        }
    }
    CHECK(saw_cancelled, "Downstream tasks in constrained wave cancelled immediately upon cancel_flag");
    { std::error_code ec; std::filesystem::remove(gguf_path, ec); }
}

// 4. Single-Engine Memory Estimation & Tied Embeddings Accounting
void testSingleEngineMemoryEstimation() {
    std::cout << "[Test 4] Single-Engine Memory Estimation & Tied Embeddings...\n";
    installMockBackends();

    std::string untied_path = buildSyntheticQwen2Gguf("p35_untied.gguf", false, 4, 2);
    std::string tied_path   = buildSyntheticQwen2Gguf("p35_tied.gguf", true, 4, 2);

    ModelMemoryProfile prof_untied = CollaborativeResourceManager::estimateModelMemory(untied_path, 128);
    ModelMemoryProfile prof_tied   = CollaborativeResourceManager::estimateModelMemory(tied_path, 128);

    CHECK(prof_tied.hydroxl_estimated_bytes < prof_untied.hydroxl_estimated_bytes,
          "Tied-embedding GGUF does not double-count output.weight in HydroXL F32 estimate");

    // Verify single-engine metadata query reports Colibri's 32 MB footprint, not 2657 MB
    CollaborativeExecutionOrchestrator collab;
    CollaborativeRequest meta_req;
    meta_req.model_path = untied_path;
    meta_req.prompt = "Inspect GGUF model metadata and architecture header tensors";
    CollaborativeResult meta_res = collab.execute(meta_req);
    CHECK(meta_res.success, "Metadata inspection query succeeded");
    CHECK(meta_res.tasks.size() == 1, "Single-engine metadata plan has 1 task");
    CHECK(meta_res.resource_telemetry.peak_resident_bytes == prof_untied.colibri_estimated_bytes,
          "Single-engine Colibri metadata query reports Colibri peak resident bytes (32 MB), not HydroXL");

    // Verify single-engine factual query under 2500 MB budget reports llama.cpp footprint, not 2657 MB
    CollaborativeRequest qa_req;
    qa_req.model_path = "nonexistent_default_profile.gguf";
    qa_req.prompt = "What is the capital of France?";
    qa_req.max_ram_budget_bytes = 2500ULL * 1024ULL * 1024ULL;
    CollaborativeResult qa_res = collab.execute(qa_req);
    CHECK(qa_res.success, "Single-engine factual query succeeded under 2500 MB budget");
    CHECK(qa_res.resource_telemetry.peak_resident_bytes < 1000ULL * 1024ULL * 1024ULL,
          "Single-engine factual query under 2500 MB reports llama.cpp peak resident (~748 MB), not 2657 MB");

    { std::error_code ec; std::filesystem::remove(untied_path, ec); }
    { std::error_code ec; std::filesystem::remove(tied_path, ec); }
}

// 5. Collaborative Response Relevance (No GQA 7:1 Leak in Algorithm Queries)
void testCollaborativeResponseRelevance() {
    std::cout << "[Test 5] Collaborative Response Relevance (No GQA 7:1 Leak)...\n";
    installMockBackends();

    // Build a synthetic Qwen2 GGUF with 14 heads and 2 KV heads (7:1 GQA ratio)
    // Wait: 14 * head_dim must equal n_embd. Let's test ColibriEngine directly and via Orchestrator!
    fixture::GgufWriter b;
    b.kvStr("general.architecture", "qwen2");
    b.kvU32("qwen2.block_count", 24);
    b.kvU32("qwen2.embedding_length", 896);
    b.kvU32("qwen2.attention.head_count", 14);
    b.kvU32("qwen2.attention.head_count_kv", 2);
    b.kvU32("qwen2.feed_forward_length", 4864);
    b.kvU32("llm.vocab_size", 151936);
    b.tensorF32("output_norm.weight", {896}, std::vector<float>(896, 1.0f));
    auto gqa_gguf = (std::filesystem::temp_directory_path() / "p35_qwen2_gqa71.gguf").string();
    b.write(gqa_gguf);

    CollaborativeExecutionOrchestrator collab;
    CollaborativeRequest algo_req;
    algo_req.model_path = gqa_gguf;
    algo_req.prompt = "Analyze the time and space complexity of binary search and nested loop: "
                      "for(int i=0;i<n;++i){for(int j=0;j<n;++j){sum+=a[i][j];}}";
    algo_req.max_ram_budget_bytes = 8000ULL * 1024ULL * 1024ULL;

    CollaborativeResult algo_res = collab.execute(algo_req);
    CHECK(algo_res.success, "Algorithm complexity collaborative analysis succeeded");
    CHECK(algo_res.unified_response.find("GQA") == std::string::npos &&
          algo_res.unified_response.find("Grouped-Query Attention") == std::string::npos,
          "Algorithm complexity response NEVER mentions GQA 7:1 or Grouped-Query Attention");
    for (const auto& f : algo_res.fusion.deduplicated_findings) {
        CHECK(f.find("GQA") == std::string::npos && f.find("Grouped-Query Attention") == std::string::npos,
              "Deduplicated findings contain no GQA metadata on algorithm query: " + f);
    }

    // Conversely, a GGUF/model metadata query MUST include the GQA 7:1 finding
    CollaborativeRequest model_req;
    model_req.model_path = gqa_gguf;
    model_req.prompt = "Inspect GGUF model metadata and GQA attention architecture";
    CollaborativeResult model_res = collab.execute(model_req);
    CHECK(model_res.success, "Model metadata query succeeded");
    CHECK(model_res.unified_response.find("Grouped-Query Attention (GQA 7:1)") != std::string::npos,
          "Model metadata query explicitly includes Grouped-Query Attention (GQA 7:1)");

    { std::error_code ec; std::filesystem::remove(gqa_gguf, ec); }
}

// 6. Unsupported Claim Rejection
void testUnsupportedClaimRejection() {
    std::cout << "[Test 6] Unsupported Claim Rejection...\n";

    CollaborativeTask t1;
    t1.task_id = "task_1_hydroxl";
    t1.assigned_engine = EngineId::HYDROXL;
    t1.state = TaskState::COMPLETED;
    t1.output.engine_id = "hydroxl";
    t1.output.success = true;
    t1.output.validated = true;
    t1.output.confidence_score = 0.85f;
    t1.output.benchmark_verified = false;
    t1.output.structured_result = "Binary search runs in O(log N) time and O(1) space.";
    t1.output.key_findings = {
        "Binary search runs in O(log N) time and O(1) iterative space.",
        "Model uses Grouped-Query Attention (GQA 7:1), reducing KV-cache bandwidth by 7x.",
        "SIMD AVX2 optimization achieves a benchmark-verified 10x measured speedup."
    };

    std::vector<CollaborativeTask> tasks = {t1};
    FusionReport rep = ResultFusionEngine::fuse(
        QueryCategory::CODE_ANALYSIS_AND_OPTIMIZATION,
        "Analyze binary search time and space complexity",
        tasks);

    CHECK(rep.deduplicated_findings.size() == 1,
          "Only the relevant supported claim survives into deduplicated_findings");
    CHECK(rep.rejected_claims.size() == 2,
          "Both off-topic GQA claim and unverified benchmark-verified speedup claim are rejected");
    CHECK(rep.synthesized_response.find("GQA 7:1") == std::string::npos,
          "Rejected GQA claim excluded from synthesized_response");
    CHECK(rep.synthesized_response.find("benchmark-verified 10x") == std::string::npos,
          "Rejected benchmark claim excluded from synthesized_response");
}

// 7. Verification-Level Correctness & Confidence Calibration
void testVerificationLevelCorrectness() {
    std::cout << "[Test 7] Verification-Level Semantics & Confidence Calibration...\n";

    auto makeTask = [](const std::string& id, EngineId eng, const std::string& eid,
                       const std::string& finding) {
        CollaborativeTask t;
        t.task_id = id;
        t.assigned_engine = eng;
        t.state = TaskState::COMPLETED;
        t.output.engine_id = eid;
        t.output.success = true;
        t.output.validated = true;
        t.output.confidence_score = 0.88f;
        t.output.structured_result = finding;
        t.output.key_findings = {finding};
        return t;
    };

    // 7A. Single-engine -> ANALYZED
    {
        std::vector<CollaborativeTask> tasks = {
            makeTask("t1", EngineId::HYDROXL, "hydroxl", "Binary search takes O(log N) time.")
        };
        FusionReport rep = ResultFusionEngine::fuse(
            QueryCategory::SIMPLE_FACTUAL_QA, "What is binary search complexity?", tasks);
        CHECK(rep.verification_level == VerificationLevel::ANALYZED,
              "Single-engine execution has verification_level == ANALYZED");
    }

    // 7B. Two agreeing engines -> CROSS_ENGINE_VALIDATED
    {
        std::vector<CollaborativeTask> tasks = {
            makeTask("t1", EngineId::HYDROXL, "hydroxl", "Binary search takes O(log N) time and O(1) space."),
            makeTask("t2", EngineId::LLAMA_CPP, "llama.cpp", "Binary search takes O(log N) time and O(1) space.")
        };
        FusionReport rep = ResultFusionEngine::fuse(
            QueryCategory::CODE_ANALYSIS_AND_OPTIMIZATION, "Analyze binary search complexity", tasks);
        CHECK(rep.verification_level == VerificationLevel::CROSS_ENGINE_VALIDATED,
              "Corroborated multi-engine execution has verification_level == CROSS_ENGINE_VALIDATED");
        CHECK(rep.synthesized_response.find("Verification Level: CROSS_ENGINE_VALIDATED") != std::string::npos,
              "Synthesized response reports Verification Level: CROSS_ENGINE_VALIDATED");
    }

    // 7C. Unresolved disagreement between two engines -> ANALYZED + confidence capped <= 0.65
    {
        std::vector<CollaborativeTask> tasks = {
            makeTask("t1", EngineId::HYDROXL, "hydroxl", "The algorithm runs in O(N) time."),
            makeTask("t2", EngineId::LLAMA_CPP, "llama.cpp", "The algorithm runs in O(N^2) time.")
        };
        FusionReport rep = ResultFusionEngine::fuse(
            QueryCategory::CODE_ANALYSIS_AND_OPTIMIZATION, "Analyze algorithm complexity", tasks);
        CHECK(rep.verification_level == VerificationLevel::ANALYZED,
              "Unresolved cross-engine disagreement downgrades verification_level to ANALYZED");
        CHECK(rep.overall_confidence <= 0.65f,
              "Unresolved disagreement caps overall_confidence <= 0.65");
    }

    // 7D. Test-verified task -> TEST_VERIFIED
    {
        auto t = makeTask("t1", EngineId::COLIBRI, "colibri", "Verified loop invariant holds across unit tests.");
        t.output.test_verified = true;
        std::vector<CollaborativeTask> tasks = {t};
        FusionReport rep = ResultFusionEngine::fuse(
            QueryCategory::DEBUGGING_AND_VERIFICATION, "Verify loop invariant", tasks);
        CHECK(rep.verification_level == VerificationLevel::TEST_VERIFIED,
              "Task with test_verified=true yields VerificationLevel::TEST_VERIFIED");
    }

    // 7E. Benchmark-verified task -> BENCHMARK_VERIFIED
    {
        auto t = makeTask("t1", EngineId::HYDROXL, "hydroxl", "Measured 38.5 tok/s prefill throughput.");
        t.output.benchmark_verified = true;
        std::vector<CollaborativeTask> tasks = {t};
        FusionReport rep = ResultFusionEngine::fuse(
            QueryCategory::CODE_ANALYSIS_AND_OPTIMIZATION, "Benchmark prefill throughput", tasks);
        CHECK(rep.verification_level == VerificationLevel::BENCHMARK_VERIFIED,
              "Task with benchmark_verified=true yields VerificationLevel::BENCHMARK_VERIFIED");
    }
}

// 8. Concurrent versus Sequential Scheduling (ConcurrentWave=YES vs NO)
void testConcurrentVsSequentialScheduling() {
    std::cout << "[Test 8] Concurrent vs. Sequential Scheduling...\n";
    installMockBackends();

    CollaborativeExecutionOrchestrator collab;

    // 8A. Ample memory budget (8000 MB >= 2657 + 748 MB) -> ConcurrentWave=YES
    CollaborativeRequest req_par;
    req_par.model_path = "nonexistent_default_profile.gguf";
    req_par.prompt = "Explain and provide examples of RAII memory management in modern C++";
    req_par.max_ram_budget_bytes = 8000ULL * 1024ULL * 1024ULL;
    req_par.allow_parallel_waves = true;

    CollaborativeResult res_par = collab.execute(req_par);
    CHECK(res_par.success, "Parallel wave execution succeeded under 8000 MB budget");
    CHECK(!res_par.resource_telemetry.memory_constrained_mode,
          "8000 MB budget sets memory_constrained_mode=false");
    CHECK(res_par.resource_telemetry.concurrent_wave_executed,
          "8000 MB budget executes Wave 0 in parallel (ConcurrentWave=YES)");
    CHECK(res_par.formatTelemetryReport().find("ConcurrentWave=YES") != std::string::npos,
          "Telemetry report prints ConcurrentWave=YES when memory budget permits");

    // 8B. Tight memory budget (2800 MB < 2657 + 748 MB) -> ConcurrentWave=NO, MemoryConstrainedSwap=YES
    CollaborativeRequest req_seq = req_par;
    req_seq.max_ram_budget_bytes = 2800ULL * 1024ULL * 1024ULL;

    CollaborativeResult res_seq = collab.execute(req_seq);
    CHECK(res_seq.success, "Sequential wave execution succeeded under 2800 MB budget");
    CHECK(res_seq.resource_telemetry.memory_constrained_mode,
          "2800 MB budget sets memory_constrained_mode=true");
    CHECK(!res_seq.resource_telemetry.concurrent_wave_executed,
          "2800 MB budget enforces sequential execution (ConcurrentWave=NO)");
    CHECK(!res_seq.budget_warnings.empty(),
          "Constrained execution records an explicit budget warning explaining ConcurrentWave=NO");
    CHECK(res_seq.formatTelemetryReport().find("ConcurrentWave=NO, MemoryConstrainedSwap=YES") != std::string::npos,
          "Telemetry report prints ConcurrentWave=NO, MemoryConstrainedSwap=YES");
}

// 9. HydroXL Generation Performance & Zero-Duplicate-Copy Regression
void testHydroXLGenerationPerformance() {
    std::cout << "[Test 9] HydroXL Generation Performance & Memory Release Regression...\n";
    std::string gguf_path = buildSyntheticQwen2Gguf("p35_perf_synth.gguf", false, 4, 2);

    // 9A. Verify compute_logits=false during prefill produces identical final-token logits
    // to compute_logits=true on every token, while skipping non-final LM-head matvecs.
    hydroxl::HydroXLModel model;
    CHECK(model.load(gguf_path), "Loaded synthetic GGUF into HydroXLModel");

    hydroxl::HydroXLKVCache kv_fast, kv_full;
    const auto& hp = model.hparams();
    CHECK(kv_fast.allocate(hp.n_layers, hp.n_kv_heads, 64, hp.n_head_dim), "Allocated kv_fast");
    CHECK(kv_full.allocate(hp.n_layers, hp.n_kv_heads, 64, hp.n_head_dim), "Allocated kv_full");

    hydroxl::HydroXLForwardPass fp_fast, fp_full;
    fp_fast.attach(&model, &kv_fast);
    fp_full.attach(&model, &kv_full);

    std::vector<uint32_t> prompt_ids = {1, 4, 7, 10, 13, 16, 19, 22};
    std::vector<float> logits_fast, logits_full;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const bool is_last = (i + 1 == prompt_ids.size());
        CHECK(fp_fast.forward(prompt_ids[i], static_cast<uint32_t>(i), logits_fast, is_last),
              "fp_fast.forward succeeded");
        CHECK(fp_full.forward(prompt_ids[i], static_cast<uint32_t>(i), logits_full, true),
              "fp_full.forward succeeded");
    }
    CHECK(logits_fast.size() == logits_full.size() && !logits_fast.empty(),
          "Final prefill logits have identical vocabulary dimension");
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_fast.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits_fast[i] - logits_full[i]));
    }
    CHECK(max_diff < 1e-6f, "Prefill compute_logits=false optimization preserves exact final logits");

    // 9B. Verify releaseUploadedGpuWeights() frees layer F32 weights while preserving tokenEmbedding()
    CHECK(!model.layer(0).attn_q.empty(), "Layer 0 attn_q populated before releaseUploadedGpuWeights()");
    model.releaseUploadedGpuWeights();
    CHECK(model.layer(0).attn_q.empty() && model.layer(0).ffn_gate.empty() && model.layer(0).ffn_down.empty(),
          "releaseUploadedGpuWeights() frees duplicate CPU F32 layer weights");
    CHECK(!model.tokenEmbedding().empty(),
          "releaseUploadedGpuWeights() keeps tokenEmbedding() resident for embedding lookup");

    // 9C. Verify HydroXLCpuEngineAdapter records prompt_eval_ms, ttft_ms, prompt_tokens_per_second, tokens_per_second
    orchestration::HydroXLCpuEngineAdapter adapter;
    std::string err;
    CHECK(adapter.initialize(gguf_path, err), "HydroXLCpuEngineAdapter initialized");
    orchestration::InferenceRequest ireq;
    ireq.prompt = "Binary search complexity time space";
    ireq.max_new_tokens = 8;
    ireq.temperature = 0.0f;
    orchestration::InferenceResult ires = adapter.run(ireq);
    CHECK(ires.success, "HydroXLCpuEngineAdapter generation succeeded");
    CHECK(ires.prompt_eval_ms > 0.0, "prompt_eval_ms > 0 recorded");
    CHECK(ires.ttft_ms >= ires.prompt_eval_ms, "ttft_ms >= prompt_eval_ms recorded");
    CHECK(ires.prompt_tokens_per_second > 0.0f, "prompt_tokens_per_second > 0 recorded");
    CHECK(ires.tokens_per_second > 0.0f, "tokens_per_second > 0 recorded");
    adapter.shutdown();

    { std::error_code ec; std::filesystem::remove(gguf_path, ec); }
}

} // namespace

int main() {
    std::cout << "=== Phase 35 & 35A Runtime Correctness & Performance Audit Tests ===\n";
    testMemoryBudgetExhaustion();
    testEngineEvictionAndReload();
    testCancellationPropagation();
    testSingleEngineMemoryEstimation();
    testCollaborativeResponseRelevance();
    testUnsupportedClaimRejection();
    testVerificationLevelCorrectness();
    testConcurrentVsSequentialScheduling();
    testHydroXLGenerationPerformance();

    auto& orch = orchestration::EngineOrchestrator::instance();
    orch.reset();
    auto& hw = orchestration::HardwareDetector::instance();
    hw.detect();
    orchestration::register_default_backends(orch, hw);

    std::cout << "\nSummary: " << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? 0 : 1;
}
