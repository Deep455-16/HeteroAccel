// src/hydroxl/HydroXLEngine.cpp
// Phase 17: HydroXL IExecutionEngine implementation.

#include "hydroxl/HydroXLEngine.h"
#include "engine/ExecutionEngineRegistry.h"
#include "generation/GenerationBudget.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLOps.h"

#include <algorithm>
#include <chrono>
#include <iostream>

namespace agr {

// ---------------------------------------------------------------------------
// Static registration
// ---------------------------------------------------------------------------
void HydroXLEngine::registerInRegistry() {
    ExecutionEngineRegistry::instance().registerFactory(
        "hydroxl",
        "HydroXL native inference engine (Phase 17)",
        []() { return std::make_shared<HydroXLEngine>(); }
    );
}

// ---------------------------------------------------------------------------
// Construction / destruction
// ---------------------------------------------------------------------------
HydroXLEngine::HydroXLEngine() {
    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();
}

HydroXLEngine::~HydroXLEngine() {
    shutdown();
}

// ---------------------------------------------------------------------------
// Identity & capabilities
// ---------------------------------------------------------------------------
EngineIdentity HydroXLEngine::identity() const {
    return {
        /* name         */ "HydroXL",
        /* version      */ "0.1.0-phase17",
        /* type         */ "LLM",
        /* author       */ "HeteroAccel / Phase 17",
        /* registry_key */ "hydroxl"
    };
}

EngineCapabilitySet HydroXLEngine::capabilities() const {
    return EngineCapabilitySet{
        EngineCapability::TEXT_GENERATION,
        EngineCapability::BACKEND_CPU,       // CPU only in Phase 17
        EngineCapability::STREAMING,
        EngineCapability::CANCELLATION,
        EngineCapability::DYNAMIC_LOADING,
    };
    // NOT advertised: BACKEND_VULKAN, BACKEND_CUDA, BACKEND_NPU.
    // We only claim CPU because that is what Phase 17 executes on.
}

// ---------------------------------------------------------------------------
// Engine lifecycle
// ---------------------------------------------------------------------------
bool HydroXLEngine::initialize() {
    std::lock_guard<std::mutex> lk(mutex_);
    if (initialized_) return true;
    last_error_ = EngineError::success();
    initialized_ = true;
    return true;
}

void HydroXLEngine::shutdown() {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!initialized_) return;
    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();
    model_loaded_ = false;
    initialized_  = false;
}

bool HydroXLEngine::isInitialized() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return initialized_;
}

// ---------------------------------------------------------------------------
// Model lifecycle
// ---------------------------------------------------------------------------
bool HydroXLEngine::loadModel(const ModelDescriptor& descriptor) {
    std::lock_guard<std::mutex> lk(mutex_);

    if (!initialized_) {
        last_error_ = EngineError::make(EngineErrorKind::ENGINE_UNAVAILABLE,
                                        "HydroXL not initialized");
        return false;
    }

    if (!descriptor.isValid()) {
        last_error_ = EngineError::make(EngineErrorKind::INVALID_REQUEST,
                                        "ModelDescriptor is invalid (empty id or path)");
        return false;
    }

    // Unload any previously loaded model
    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();
    model_loaded_ = false;

    auto t0 = std::chrono::steady_clock::now();

    // --- Load model weights ---
    if (!model_->load(descriptor.source_path)) {
        last_error_ = EngineError::make(EngineErrorKind::MODEL_LOAD_FAILED,
                                        model_->lastError());
        return false;
    }

    // --- Load tokenizer from same GGUF ---
    hydroxl::GGUFLoader tok_gguf;
    if (tok_gguf.open(descriptor.source_path)) {
        if (!tokenizer_->loadFromGGUF(tok_gguf)) {
            last_error_ = EngineError::make(EngineErrorKind::MODEL_LOAD_FAILED,
                                            tokenizer_->lastError());
            return false;
        }
    } else {
        // Tokenizer load is non-fatal: we still have a placeholder
        tokenizer_->loadFromGGUF(tok_gguf); // safe with invalid gguf
    }

    // --- Allocate KV cache ---
    const auto& hp = model_->hparams();
    // Limit max_seq_len to 2048 for memory: the full 32768 would require
    // 24 * 2 * 2 * 2048 * 64 * 4 bytes ≈ 50 MB which is fine.
    uint32_t max_seq = std::min(hp.n_ctx_max, 2048u);

    if (!kv_cache_->allocate(hp.kvLayers(), hp.n_kv_heads,
                             max_seq, hp.n_head_dim)) {
        last_error_ = EngineError::make(EngineErrorKind::RESOURCE_UNAVAILABLE,
                                        "Failed to allocate KV cache");
        return false;
    }

    // --- Attach forward pass ---
    forward_pass_->attach(model_.get(), kv_cache_.get());

    auto t1 = std::chrono::steady_clock::now();
    static_cast<void>(t1); // load timing reserved for telemetry

    current_descriptor_ = descriptor;
    model_loaded_       = true;
    last_error_         = EngineError::success();

    return true;
}

void HydroXLEngine::unloadModel() {
    std::lock_guard<std::mutex> lk(mutex_);
    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();
    model_loaded_ = false;
    current_descriptor_ = {};
}

bool HydroXLEngine::isModelLoaded() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return model_loaded_;
}

ModelDescriptor HydroXLEngine::currentModel() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return current_descriptor_;
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------
ExecutionResult HydroXLEngine::execute(const ExecutionContext& ctx) {
    std::lock_guard<std::mutex> lk(mutex_);
    return doGenerate(ctx, nullptr);
}

ExecutionResult HydroXLEngine::executeStreaming(const ExecutionContext& ctx,
                                                TokenCallback cb) {
    std::lock_guard<std::mutex> lk(mutex_);
    return doGenerate(ctx, std::move(cb));
}

ExecutionResult HydroXLEngine::doGenerate(const ExecutionContext& ctx,
                                           TokenCallback cb) {
    ExecutionResult result;
    result.telemetry.backend_type = ExecutionBackendType::CPU;
    result.telemetry.backend_name = "HydroXL";
    result.telemetry.device_name  = "CPU (HydroXL native)";
    result.telemetry.gpu_used     = false;

    if (!model_loaded_) {
        result.success = false;
        result.error   = "No model loaded in HydroXLEngine";
        return result;
    }

    auto t_start = std::chrono::steady_clock::now();

    // ---- Tokenize prompt ----
    auto t_tok0 = std::chrono::steady_clock::now();
    // BOS behaviour follows the tokenizer metadata: Qwen2/Qwen3 gpt2-style
    // tokenizers do not prepend BOS, matching llama.cpp for this arch.
    std::vector<hydroxl::TokenID> prompt_tokens =
        tokenizer_->encode(ctx.prompt, tokenizer_->addsBos(), ctx.parse_special);
    result.telemetry.prompt_tokens = static_cast<int>(prompt_tokens.size());

    auto t_tok1 = std::chrono::steady_clock::now();

    // ---- Determine context window limit ----
    uint32_t effective_limit = kv_cache_->maxSeqLen();
    if (ctx.n_ctx > 0 && static_cast<uint32_t>(ctx.n_ctx) < effective_limit) {
        effective_limit = static_cast<uint32_t>(ctx.n_ctx);
    }

    if (prompt_tokens.size() >= effective_limit) {
        result.success = false;
        result.error   = "Prompt exceeds max_seq_len";
        last_error_    = EngineError::make(EngineErrorKind::INVALID_REQUEST, result.error);
        return result;
    }

    // ---- Reset KV cache for new conversation ----
    kv_cache_->reset();

    // ---- Prefill (batched prompt tokens) ----
    std::vector<float> logits;
    uint32_t pos = 0;

    auto t_prefill0 = std::chrono::steady_clock::now();
    constexpr size_t kPrefillChunk = hydroxl::kCpuPromptBatch;
    std::vector<uint32_t> chunk_ids;
    hydroxl::StopScope stop_scope(*forward_pass_, [&ctx] { return ctx.cancel_flag && ctx.cancel_flag->load(); });
    for (size_t pi = 0; pi < prompt_tokens.size(); ) {
        if (ctx.cancel_flag && ctx.cancel_flag->load()) {
            result.success = false;
            result.error   = "Cancelled during prefill";
            last_error_    = EngineError::make(EngineErrorKind::CANCELLED, result.error);
            return result;
        }
        const size_t cnt = std::min(kPrefillChunk, prompt_tokens.size() - pi);
        if (pos + cnt > effective_limit) {
            result.success = false;
            result.error   = "Prompt exceeds max_seq_len";
            return result;
        }
        const bool is_last_chunk = (pi + cnt == prompt_tokens.size());
        chunk_ids.resize(cnt);
        for (size_t k = 0; k < cnt; ++k) chunk_ids[k] = static_cast<uint32_t>(prompt_tokens[pi + k]);
        if (!forward_pass_->forwardBatch(chunk_ids.data(), static_cast<uint32_t>(cnt), pos, logits, is_last_chunk)) {
            if (ctx.cancel_flag && ctx.cancel_flag->load()) continue;  // reported above
            result.success = false;
            result.error   = "Forward pass failed: " + forward_pass_->lastError();
            return result;
        }
        pos += static_cast<uint32_t>(cnt);
        pi += cnt;
    }
    stop_scope.end();
    auto t_prefill1 = std::chrono::steady_clock::now();
    result.telemetry.prompt_eval_ms =
        std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    // Guard: with no prompt tokens there are no logits to sample from.
    if (prompt_tokens.empty() || logits.empty()) {
        result.success = false;
        result.error   = "Prompt encoded to zero tokens — nothing to condition on";
        return result;
    }

    // ---- Autoregressive generation ----
    hydroxl::SamplerParams sp;
    sp.temperature    = ctx.temperature;
    sp.top_k          = 40;
    sp.top_p          = 0.95f;
    sp.repeat_penalty = (ctx.temperature <= 0.0f) ? 1.0f : 1.1f;
    sp.seed           = ctx.seed;
    hydroxl::HydroXLSampler sampler(sp);

    generation::StopSequenceFilter stop_filter(ctx.stop_sequences);
    bool stop_hit = false;

    std::vector<hydroxl::TokenID> generated_tokens;
    const int max_new = generation::replyRoom(ctx.max_tokens != 0 ? ctx.max_tokens : 256, static_cast<int>(prompt_tokens.size()),
                                              static_cast<int>(effective_limit)).tokens;

    std::string output_text;
    std::string utf8_pending;

    auto t_gen0 = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new; ++i) {
        if (ctx.cancel_flag && ctx.cancel_flag->load()) {
            result.success = false;
            result.error   = "Cancelled during generation";
            last_error_    = EngineError::make(EngineErrorKind::CANCELLED, result.error);
            return result;
        }
        // Sample next token
        hydroxl::TokenID next_tok = sampler.sample(
            logits.data(),
            static_cast<uint32_t>(logits.size()),
            generated_tokens);

        if (next_tok == hydroxl::TOKEN_INVALID) {
            result.success = false;
            result.error   = "Forward pass failed: the model returned no valid scores";
            return result;
        }
        if (tokenizer_->isEndOfGeneration(next_tok)) break;

        generated_tokens.push_back(next_tok);

        // Decode token to text with streaming UTF-8 multibyte boundary protection
        std::string raw_piece = tokenizer_->decodeTokenStreaming(next_tok, utf8_pending, true);
        std::string piece = stop_filter.feed(raw_piece, stop_hit);
        output_text += piece;

        // Streaming callback
        if (cb && !piece.empty()) cb(piece);
        if (stop_hit) break;

        // Forward pass for the new token (only needed if another token will be sampled)
        if (i + 1 < max_new) {
            if (!forward_pass_->forward(static_cast<uint32_t>(next_tok), pos, logits, true)) {
                result.success = false;
                result.error   = "Forward pass failed at token " + std::to_string(i)
                               + ": " + forward_pass_->lastError();
                return result;
            }
            ++pos;
        }
    }
    if (!stop_hit) {
        const std::string tail = stop_filter.flush();
        if (!tail.empty()) {
            output_text += tail;
            if (cb) cb(tail);
        }
    }
    utf8_pending.clear();
    auto t_gen1 = std::chrono::steady_clock::now();

    // ---- Fill result ----
    result.success           = true;
    result.output            = output_text;
    result.telemetry.output_tokens = static_cast<int>(generated_tokens.size());
    result.telemetry.generation_ms =
        std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();
    result.telemetry.total_ms =
        result.telemetry.prompt_eval_ms + result.telemetry.generation_ms;
    result.telemetry.ttft_ms = result.telemetry.prompt_eval_ms;
    if (result.telemetry.generation_ms > 0.0 && result.telemetry.output_tokens > 0) {
        result.telemetry.tokens_per_sec =
            result.telemetry.output_tokens / (result.telemetry.generation_ms / 1000.0);
    }
    result.telemetry.scheduler_reason = "HydroXL native CPU engine";

    return result;
}

EngineError HydroXLEngine::lastEngineError() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return last_error_;
}

} // namespace agr
