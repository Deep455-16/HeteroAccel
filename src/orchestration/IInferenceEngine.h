// src/orchestration/IInferenceEngine.h
// Phase 21: Inference Engine Abstraction

#pragma once

#include "hydroxl/MetalExecutionTelemetry.h"

#include <atomic>
#include <vector>
#include <string>
#include <memory>
#include <functional>

namespace agr {
namespace orchestration {

// Token callback: return false to cancel generation
using StreamCallback = std::function<bool(const std::string& token_text, int token_id)>;

struct InferenceRequest {
    std::string prompt;
    std::vector<int> prompt_token_ids;
    int max_new_tokens = 16;                   ///< Negative (generation::kUntilDone): until the model is done or the context is full
    float temperature = 0.0f;
    float top_p = 0.95f;
    bool stream = false;

    // Phase 33 generation controls (all optional; defaults preserve old behaviour)
    std::atomic<bool>* cancel_flag = nullptr;  ///< Polled between tokens
    int  time_budget_ms = 0;                   ///< 0 = no wall-clock limit
    std::vector<std::string> stop_sequences;   ///< Generation stops before these
    bool parse_special = false;                ///< Treat <|...|> control markers in prompt as tokens
    float repeat_penalty = 1.0f;               ///< 1.0 = disabled (preserves pure greedy equivalence)
    int  top_k = 0;                            ///< 0 = engine default (40)
    uint32_t seed = 42;                        ///< RNG seed for stochastic sampling
    bool reuse_kv_prefix = false;              ///< Opt-in multi-turn KV prefix reuse (default OFF)
    /// Check guessed tokens several at a time when that is expected to be faster (SpeculativeDecoder).
    /// Every token is still sampled from the model's own scores.
    bool speculate = false;
    /// Benchmarks only: the tokens to continue with, whatever the model would have chosen and even if one ends the text.
    std::vector<int> feed_token_ids;

    // Phase 38 telemetry & tracing controls
    bool collect_op_trace = false;             ///< Record per-op hardware GPU timestamps (diagnostic mode)
};

struct InferenceResult {
    std::vector<int> output_token_ids;
    std::string output_text;
    int prompt_tokens = 0;
    int output_tokens = 0;
    double prompt_eval_ms = 0.0;
    double generation_ms = 0.0;
    double ttft_ms = 0.0;
    float tokens_per_second = 0.0f;
    float prompt_tokens_per_second = 0.0f;
    size_t peak_memory_bytes = 0;
    bool gpu_used = false;
    std::string backend_used;
    bool success = false;
    std::string error;
    /// Why generation ended: "eos", "max_tokens", "stop_sequence",
    /// "time_budget", "cancelled", "context_limit" or "error" (empty if unknown). See generation::completionOf().
    std::string finish_reason;

    // Phase 38 trustworthy execution & memory audit report
    hydroxl::ExecutionTransparencyReport transparency;
};


class IInferenceEngine {
public:
    virtual ~IInferenceEngine() = default;
    virtual bool initialize(const std::string& model_path, std::string& error) = 0;
    virtual InferenceResult run(const InferenceRequest& req) = 0;
    virtual bool run_stream(const InferenceRequest& req,
                            StreamCallback cb,
                            InferenceResult& result_out) {
        (void)req;
        (void)cb;
        (void)result_out;
        return false;
    }
    virtual bool supports_streaming() const { return false; }
    virtual void set_context_size(int /*n_ctx*/) {}
    virtual void reset_kv_cache() {}
    /// Tokens the prompt and the reply can have together, which may be less than what was asked for. 0: unknown.
    virtual int context_size() const { return 0; }
    /// How many tokens this model makes of a prompt, or -1 if the engine cannot tell.
    virtual int count_tokens(const std::string& /*text*/, bool /*parse_special*/) const { return -1; }
    virtual void shutdown() = 0;
    virtual std::string backend_id() const = 0;
    virtual bool is_ready() const = 0;
    /// The model file this engine has loaded, as its loader opened it: the first part of a split model.
    /// "" if nothing is loaded or the engine cannot tell.
    virtual std::string loaded_model_path() const { return {}; }
};

} // namespace orchestration
} // namespace agr
