// src/orchestration/HydroXLEngineAdapter.cpp
// Phase 21: Native HydroXL adapters implementing IInferenceEngine

#include "orchestration/HydroXLEngineAdapter.h"
#include "compat/ModelValidator.h"
#include "generation/GenerationBudget.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLOps.h"

#include <chrono>
#include <algorithm>
#include <cmath>

namespace agr {
namespace orchestration {

namespace {

/// Collects up to the last 64 unique generated token IDs so HydroXLSampler
/// penalises each recent token at most once (matching llama_sampler_init_penalties).
void collectRecentUniqueTokens(const std::vector<int>& generated,
                               std::vector<hydroxl::TokenID>& recent_out) {
    recent_out.clear();
    const size_t n = generated.size();
    const size_t start = n > 64 ? n - 64 : 0;
    for (size_t i = start; i < n; ++i) {
        auto tok = static_cast<hydroxl::TokenID>(generated[i]);
        if (std::find(recent_out.begin(), recent_out.end(), tok) == recent_out.end()) {
            recent_out.push_back(tok);
        }
    }
}

} // namespace

HydroXLCpuEngineAdapter::HydroXLCpuEngineAdapter() {
    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();
}

HydroXLCpuEngineAdapter::~HydroXLCpuEngineAdapter() {
    shutdown();
}

bool HydroXLCpuEngineAdapter::initialize(const std::string& model_path, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);

    if (model_path.empty()) {
        error = "Model path is empty";
        return false;
    }

    model_        = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_    = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_     = std::make_unique<hydroxl::HydroXLKVCache>();
    forward_pass_ = std::make_unique<hydroxl::HydroXLForwardPass>();

    // Phase 34: header-only validation before any weight allocation.
    if (std::string pre = compat::preflightError(model_path, /*hydroxl=*/true); !pre.empty()) {
        error = pre;
        return false;
    }

    if (!model_->load(model_path)) {
        error = "Failed to load GGUF model: " + model_->lastError();
        return false;
    }

    hydroxl::GGUFLoader tok_gguf;
    if (tok_gguf.open(model_path)) {
        tokenizer_->loadFromGGUF(tok_gguf);
    }

    const auto& hp = model_->hparams();
    uint32_t max_seq = std::min(hp.n_ctx_max, 2048u);
    if (max_seq == 0) max_seq = 512;

    if (!kv_cache_->allocate(hp.n_layers, hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to allocate KV cache";
        return false;
    }

    forward_pass_->attach(model_.get(), kv_cache_.get());
    model_path_ = model_path;
    is_ready_ = true;
    return true;
}

InferenceResult HydroXLCpuEngineAdapter::run(const InferenceRequest& req) {
    InferenceResult res;
    run_stream(req, nullptr, res);
    return res;
}

bool HydroXLCpuEngineAdapter::run_stream(const InferenceRequest& req,
                                         StreamCallback cb,
                                         InferenceResult& res) {
    std::lock_guard<std::mutex> lk(mu_);

    res = InferenceResult();
    res.backend_used = "hydroxl_cpu";
    res.gpu_used = false;

    if (!is_ready_ || !forward_pass_ || !forward_pass_->isReady()) {
        res.success = false;
        res.error = "Engine not ready or not initialized";
        return false;
    }

    std::vector<hydroxl::TokenID> prompt_tokens;
    if (!req.prompt_token_ids.empty()) {
        for (int tid : req.prompt_token_ids) {
            prompt_tokens.push_back(static_cast<hydroxl::TokenID>(tid));
        }
    } else if (!req.prompt.empty()) {
        prompt_tokens = tokenizer_->encode(req.prompt, tokenizer_->addsBos(), req.parse_special);
    } else {
        prompt_tokens = tokenizer_->encode("The capital of France is", tokenizer_->addsBos());
    }

    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(1); // minimal token fallback
    }

    int max_new_cap = req.max_new_tokens > 0 ? req.max_new_tokens : 16;
    uint32_t max_seq = kv_cache_->maxSeqLen();
    uint32_t max_prompt = (max_seq > static_cast<uint32_t>(max_new_cap + 2))
                              ? (max_seq - static_cast<uint32_t>(max_new_cap + 2))
                              : (max_seq > 1 ? max_seq - 1 : 1);
    if (prompt_tokens.size() > max_prompt) {
        prompt_tokens.erase(prompt_tokens.begin(),
                            prompt_tokens.end() - static_cast<std::ptrdiff_t>(max_prompt));
    }

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    kv_cache_->reset();

    generation::Deadline deadline(req.time_budget_ms);

    std::vector<float> logits;
    uint32_t pos = 0;

    auto t_prefill_start = std::chrono::steady_clock::now();
    for (size_t pi = 0; pi < prompt_tokens.size(); ++pi) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            res.success = false;
            res.error = "Cancelled";
            res.finish_reason = generation::finish::kCancelled;
            return false;
        }
        if (deadline.expired()) {
            res.success = true;
            res.finish_reason = generation::finish::kTimeBudget;
            return true;
        }
        const bool compute_logits = (pi + 1 == prompt_tokens.size());
        if (!forward_pass_->forward(static_cast<uint32_t>(prompt_tokens[pi]), pos, logits, compute_logits)) {
            res.success = false;
            res.error = "Prefill failed: " + forward_pass_->lastError();
            return false;
        }
        ++pos;
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    res.prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    if (res.prompt_eval_ms > 0.0 && res.prompt_tokens > 0) {
        res.prompt_tokens_per_second = static_cast<float>(
            static_cast<double>(res.prompt_tokens) / (res.prompt_eval_ms / 1000.0));
    }

    hydroxl::SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_k = 40;
    sp.top_p = req.top_p;
    sp.seed = 42;
    // Greedy decoding (temperature 0) uses repeat_penalty=1.0 unless caller explicitly
    // requests repetition control (preserving pure greedy reference equivalence).
    sp.repeat_penalty = (req.repeat_penalty > 1.0f)
                            ? req.repeat_penalty
                            : ((req.temperature <= 0.0f) ? 1.0f : 1.1f);
    hydroxl::HydroXLSampler sampler(sp);

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    int max_new = req.max_new_tokens > 0 ? req.max_new_tokens : 16;

    generation::StopSequenceFilter stop_filter(req.stop_sequences);
    std::string finish_reason = generation::finish::kMaxTokens;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    for (int i = 0; i < max_new; ++i) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            finish_reason = generation::finish::kCancelled;
            break;
        }
        if (deadline.expired()) {
            finish_reason = generation::finish::kTimeBudget;
            break;
        }
        if (pos >= kv_cache_->maxSeqLen()) {
            finish_reason = generation::finish::kContextLimit;
            break;
        }

        if (sp.repeat_penalty != 1.0f) {
            collectRecentUniqueTokens(out_ids, recent_tokens);
        }
        hydroxl::TokenID next_tok = sampler.sample(
            logits.data(),
            static_cast<uint32_t>(logits.size()),
            recent_tokens
        );
        if (!recorded_first_token) {
            t_first_token = std::chrono::steady_clock::now();
            recorded_first_token = true;
        }

        if (tokenizer_->isEndOfGeneration(next_tok) || next_tok == hydroxl::TOKEN_INVALID) {
            finish_reason = generation::finish::kEos;
            break;
        }

        int tid = static_cast<int>(next_tok);
        out_ids.push_back(tid);
        std::string raw_piece = tokenizer_->decodeTokenStreaming(next_tok, utf8_pending, true);
        std::string piece = stop_filter.feed(raw_piece, stop_hit);
        out_text += piece;

        if (cb && !piece.empty()) {
            if (!cb(piece, tid)) {
                cancelled = true;
                finish_reason = generation::finish::kCancelled;
                break;
            }
        }
        if (stop_hit) {
            finish_reason = generation::finish::kStopSequence;
            break;
        }

        if (i + 1 < max_new) {
            if (!forward_pass_->forward(static_cast<uint32_t>(next_tok), pos, logits, true)) {
                res.success = false;
                res.error = "Forward pass failed during generation: " + forward_pass_->lastError();
                res.output_token_ids = out_ids;
                res.output_text = out_text;
                res.output_tokens = static_cast<int>(out_ids.size());
                return false;
            }
            ++pos;
        }
    }
    if (!stop_hit && !cancelled) {
        const std::string tail = stop_filter.flush();
        if (!tail.empty()) {
            out_text += tail;
            if (cb) cb(tail, out_ids.empty() ? 0 : out_ids.back());
        }
    }
    utf8_pending.clear();
    auto t_gen_end = std::chrono::steady_clock::now();

    res.output_token_ids = out_ids;
    res.output_text = out_text;
    res.output_tokens = static_cast<int>(out_ids.size());
    res.finish_reason = finish_reason;
    res.generation_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    res.ttft_ms = recorded_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_prefill_start).count()
        : res.prompt_eval_ms;
    double gen_sec = std::chrono::duration<double>(t_gen_end - t_gen_start).count();
    if (res.output_tokens > 1 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(res.output_tokens - 1) / gen_sec);
    } else if (res.output_tokens == 1) {
        double total_sec = (res.prompt_eval_ms + res.generation_ms) / 1000.0;
        if (total_sec > 0.0) {
            res.tokens_per_second = static_cast<float>(1.0 / total_sec);
        }
    }
    res.success = !cancelled;
    if (cancelled) {
        res.error = "Cancelled";
        return false;
    }
    return true;
}

void HydroXLCpuEngineAdapter::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    model_.reset();
    tokenizer_.reset();
    kv_cache_.reset();
    forward_pass_.reset();
    is_ready_ = false;
    model_path_.clear();
}

std::string HydroXLCpuEngineAdapter::backend_id() const {
    return "hydroxl_cpu";
}

bool HydroXLCpuEngineAdapter::is_ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_;
}

// ---------------------------------------------------------------------------
// HydroXLVulkanEngineAdapter
// ---------------------------------------------------------------------------
HydroXLVulkanEngineAdapter::HydroXLVulkanEngineAdapter() = default;

HydroXLVulkanEngineAdapter::~HydroXLVulkanEngineAdapter() {
    shutdown();
}

bool HydroXLVulkanEngineAdapter::initialize(const std::string& model_path, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);

    if (model_path.empty()) {
        error = "Model path is empty";
        return false;
    }

    // Phase 34: header-only validation before Vulkan setup or any weight allocation.
    if (std::string pre = compat::preflightError(model_path, /*hydroxl=*/true); !pre.empty()) {
        error = pre;
        is_ready_ = false;
        return false;
    }

    if (!vk_ops_.initialize(error)) {
        error = "HydroXLVulkanEngineAdapter: failed to initialize Vulkan: " + error;
        is_ready_ = false;
        return false;
    }

    model_     = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_ = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_  = std::make_unique<hydroxl::HydroXLKVCache>();

    if (!model_->load(model_path)) {
        error = "Failed to load GGUF model: " + model_->lastError();
        model_.reset();
        vk_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    hydroxl::GGUFLoader tok_gguf;
    if (tok_gguf.open(model_path)) {
        tokenizer_->loadFromGGUF(tok_gguf);
    }

    const auto& hp = model_->hparams();
    uint32_t max_seq = std::min(hp.n_ctx_max, 2048u);
    if (max_seq == 0) max_seq = 512;

    if (!kv_cache_->allocate(hp.n_layers, hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to allocate KV cache";
        model_.reset();
        tokenizer_.reset();
        vk_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    // Upload output norm and LM head
    if (!model_->outputNorm().empty()) {
        if (!vk_ops_.uploadTensor("output_norm", model_->outputNorm().data(), static_cast<uint32_t>(model_->outputNorm().size()))) {
            error = "Failed to upload output_norm: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
    }
    if (!model_->lmHead().empty()) {
        if (!vk_ops_.uploadTensor("output.weight", model_->lmHead().data(), static_cast<uint32_t>(model_->lmHead().size()))) {
            error = "Failed to upload output.weight: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
    }

    // Upload layer weights
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = model_->layer(l);
        std::string pfx = "blk." + std::to_string(l) + ".";
        if (!w.attn_norm.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "attn_norm", w.attn_norm.data(), static_cast<uint32_t>(w.attn_norm.size()))) {
                error = "Failed to upload " + pfx + "attn_norm: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.attn_q.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "attn_q", w.attn_q.data(), static_cast<uint32_t>(w.attn_q.size()))) {
                error = "Failed to upload " + pfx + "attn_q: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.attn_k.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "attn_k", w.attn_k.data(), static_cast<uint32_t>(w.attn_k.size()))) {
                error = "Failed to upload " + pfx + "attn_k: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.attn_v.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "attn_v", w.attn_v.data(), static_cast<uint32_t>(w.attn_v.size()))) {
                error = "Failed to upload " + pfx + "attn_v: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.attn_out.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "attn_output", w.attn_out.data(), static_cast<uint32_t>(w.attn_out.size()))) {
                error = "Failed to upload " + pfx + "attn_output: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.ffn_norm.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "ffn_norm", w.ffn_norm.data(), static_cast<uint32_t>(w.ffn_norm.size()))) {
                error = "Failed to upload " + pfx + "ffn_norm: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.ffn_gate.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "ffn_gate", w.ffn_gate.data(), static_cast<uint32_t>(w.ffn_gate.size()))) {
                error = "Failed to upload " + pfx + "ffn_gate: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.ffn_up.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "ffn_up", w.ffn_up.data(), static_cast<uint32_t>(w.ffn_up.size()))) {
                error = "Failed to upload " + pfx + "ffn_up: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!w.ffn_down.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "ffn_down", w.ffn_down.data(), static_cast<uint32_t>(w.ffn_down.size()))) {
                error = "Failed to upload " + pfx + "ffn_down: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
    }

    uint32_t n_embd   = hp.n_embd;
    uint32_t n_heads  = hp.n_heads;
    uint32_t n_kv     = hp.n_kv_heads;
    uint32_t head_dim = hp.n_head_dim;
    uint32_t n_ff     = hp.n_ff;

    hidden_.resize(n_embd);
    normed_.resize(n_embd);
    q_buf_.resize(n_heads * head_dim);
    k_buf_.resize(n_kv * head_dim);
    v_buf_.resize(n_kv * head_dim);
    attn_out_.resize(n_heads * head_dim);
    proj_out_.resize(n_embd);
    gate_buf_.resize(n_ff);
    up_buf_.resize(n_ff);
    ffn_buf_.resize(n_ff);
    ffn_out_.resize(n_embd);
    attn_scores_.resize(max_seq);

    model_->releaseUploadedGpuWeights();

    model_path_ = model_path;
    is_ready_ = true;
    return true;
}

bool HydroXLVulkanEngineAdapter::forward_token(uint32_t token_id, uint32_t pos,
                                               std::vector<float>& logits,
                                               std::string& err,
                                               bool compute_logits) {
    if (!model_ || !kv_cache_ || !vk_ops_.isReady()) {
        err = "Model or Vulkan ops not ready";
        return false;
    }

    const auto& hp = model_->hparams();
    uint32_t n_embd     = hp.n_embd;
    uint32_t n_heads    = hp.n_heads;
    uint32_t n_kv       = hp.n_kv_heads;
    uint32_t head_dim   = hp.n_head_dim;
    uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    uint32_t n_ff       = hp.n_ff;
    uint32_t vocab      = hp.vocab_size;
    float    rope_base  = hp.rope_freq_base;
    float    rope_scale = hp.rope_freq_scale;
    bool     neox_rope  = (hp.rope_type == hydroxl::RoPEType::NEOX);
    float    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (logits.size() != vocab) {
        logits.resize(vocab);
    }

    // Step 1: Embedding lookup on CPU (+ Gemma sqrt(n_embd) scaling)
    if (!hydroxl::embed_lookup(model_->tokenEmbedding().data(), token_id,
                               vocab, n_embd, hidden_.data())) {
        err = "Invalid token_id=" + std::to_string(token_id);
        return false;
    }
    if (hp.embedding_scale != 1.0f) {
        for (uint32_t i = 0; i < n_embd; ++i) {
            hidden_[i] *= hp.embedding_scale;
        }
    }

    // Step 2: Transformer layers
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = model_->layer(l);
        std::string pfx = "blk." + std::to_string(l) + ".";

        // 2a. Attention RMSNorm on GPU
        if (!vk_ops_.rmsnorm(hidden_.data(), pfx + "attn_norm", normed_.data(), n_embd, hp.rms_norm_eps)) {
            err = "GPU rmsnorm failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }

        // 2b. QKV projections on GPU
        if (!vk_ops_.matvecHost(pfx + "attn_q", normed_.data(), q_buf_.data(), n_heads * head_dim, n_embd)) {
            err = "GPU matvec attn_q failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!vk_ops_.matvecHost(pfx + "attn_k", normed_.data(), k_buf_.data(), n_kv * head_dim, n_embd)) {
            err = "GPU matvec attn_k failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!vk_ops_.matvecHost(pfx + "attn_v", normed_.data(), v_buf_.data(), n_kv * head_dim, n_embd)) {
            err = "GPU matvec attn_v failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }

        // Add biases if present (Qwen2 / Phi-3)
        if (!w.attn_q_bias.empty()) {
            for (uint32_t i = 0; i < n_heads * head_dim; ++i)
                q_buf_[i] += w.attn_q_bias[i];
        }
        if (!w.attn_k_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i)
                k_buf_[i] += w.attn_k_bias[i];
        }
        if (!w.attn_v_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i)
                v_buf_[i] += w.attn_v_bias[i];
        }

        // 2c. RoPE on CPU (NORM or NEOX, partial rope_dim)
        hydroxl::rope_apply_ext(q_buf_.data(), n_heads,
                                k_buf_.data(), n_kv,
                                head_dim, rope_dim, pos,
                                rope_base, rope_scale, neox_rope);

        // 2d. Write K, V to cache
        if (!kv_cache_->writeKV(l, pos, k_buf_.data(), v_buf_.data())) {
            err = "KV cache write failed at layer " + std::to_string(l);
            return false;
        }

        // 2e. Causal attention (GQA) on CPU
        uint32_t seq_len = pos + 1;
        if (!hydroxl::causal_attention(q_buf_.data(),
                                      kv_cache_->kLayer(l),
                                      kv_cache_->vLayer(l),
                                      attn_out_.data(),
                                      seq_len,
                                      n_heads, n_kv, head_dim,
                                      kv_cache_->maxSeqLen(),
                                      attn_scale,
                                      attn_scores_.data(),
                                      hp.attn_logit_softcap,
                                      hp.sliding_window)) {
            err = "causal_attention failed at layer " + std::to_string(l);
            return false;
        }

        // 2f. Output projection on GPU (+ optional Gemma 2 post-attention norm)
        if (!vk_ops_.matvecHost(pfx + "attn_output", attn_out_.data(), proj_out_.data(), n_embd, n_heads * head_dim)) {
            err = "GPU matvec attn_output failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!w.post_attn_norm.empty()) {
            hydroxl::rms_norm(proj_out_.data(), w.post_attn_norm.data(), proj_out_.data(), n_embd, hp.rms_norm_eps);
        }

        // 2g. Residual add on GPU
        if (!vk_ops_.elemwise(hidden_.data(), proj_out_.data(), hidden_.data(), n_embd, 0)) {
            err = "GPU residual add failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }

        // 2h. FFN RMSNorm on GPU
        if (!vk_ops_.rmsnorm(hidden_.data(), pfx + "ffn_norm", normed_.data(), n_embd, hp.rms_norm_eps)) {
            err = "GPU ffn rmsnorm failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }

        // 2i. SwiGLU / GeGLU FFN on GPU (+ optional Gemma 2 post-FFN norm)
        if (!vk_ops_.matvecHost(pfx + "ffn_gate", normed_.data(), gate_buf_.data(), n_ff, n_embd)) {
            err = "GPU matvec ffn_gate failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!vk_ops_.matvecHost(pfx + "ffn_up", normed_.data(), up_buf_.data(), n_ff, n_embd)) {
            err = "GPU matvec ffn_up failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (hp.ffn_activation == hydroxl::FFNActivation::GEGLU) {
            hydroxl::geglu(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff);
        } else {
            if (!vk_ops_.elemwise(gate_buf_.data(), up_buf_.data(), ffn_buf_.data(), n_ff, 2)) {
                err = "GPU swiglu failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
                return false;
            }
        }
        if (!vk_ops_.matvecHost(pfx + "ffn_down", ffn_buf_.data(), ffn_out_.data(), n_embd, n_ff)) {
            err = "GPU matvec ffn_down failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!w.post_ffn_norm.empty()) {
            hydroxl::rms_norm(ffn_out_.data(), w.post_ffn_norm.data(), ffn_out_.data(), n_embd, hp.rms_norm_eps);
        }

        // 2j. Residual add on GPU
        if (!vk_ops_.elemwise(hidden_.data(), ffn_out_.data(), hidden_.data(), n_embd, 0)) {
            err = "GPU residual add ffn failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
    }

    if (!compute_logits) {
        return true;
    }

    // Step 3: Final RMSNorm on GPU
    if (!vk_ops_.rmsnorm(hidden_.data(), "output_norm", normed_.data(), n_embd, hp.rms_norm_eps)) {
        err = "GPU final rmsnorm failed: " + vk_ops_.lastError();
        return false;
    }

    // Step 4: LM head on GPU (+ optional Gemma 2 final logit softcapping)
    if (!vk_ops_.matvecHost("output.weight", normed_.data(), logits.data(), vocab, n_embd)) {
        err = "GPU LM head matvec failed: " + vk_ops_.lastError();
        return false;
    }
    if (hp.final_logit_softcap > 0.0f) {
        hydroxl::softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }

    return true;
}

InferenceResult HydroXLVulkanEngineAdapter::run(const InferenceRequest& req) {
    InferenceResult res;
    run_stream(req, nullptr, res);
    return res;
}

bool HydroXLVulkanEngineAdapter::run_stream(const InferenceRequest& req,
                                            StreamCallback cb,
                                            InferenceResult& res) {
    std::lock_guard<std::mutex> lk(mu_);

    res = InferenceResult();
    res.backend_used = "hydroxl_vulkan";
    res.gpu_used = true;

    if (!is_ready_ || !model_ || !tokenizer_ || !kv_cache_ || !vk_ops_.isReady()) {
        res.success = false;
        res.error = "Engine not ready or not initialized";
        return false;
    }

    std::vector<hydroxl::TokenID> prompt_tokens;
    if (!req.prompt_token_ids.empty()) {
        for (int tid : req.prompt_token_ids) {
            prompt_tokens.push_back(static_cast<hydroxl::TokenID>(tid));
        }
    } else if (!req.prompt.empty()) {
        prompt_tokens = tokenizer_->encode(req.prompt, tokenizer_->addsBos(), req.parse_special);
    } else {
        prompt_tokens = tokenizer_->encode("The capital of France is", tokenizer_->addsBos());
    }

    if (prompt_tokens.empty()) {
        prompt_tokens.push_back(1); // minimal token fallback
    }

    int max_new_cap = req.max_new_tokens > 0 ? req.max_new_tokens : 16;
    uint32_t max_seq = kv_cache_->maxSeqLen();
    uint32_t max_prompt = (max_seq > static_cast<uint32_t>(max_new_cap + 2))
                              ? (max_seq - static_cast<uint32_t>(max_new_cap + 2))
                              : (max_seq > 1 ? max_seq - 1 : 1);
    if (prompt_tokens.size() > max_prompt) {
        prompt_tokens.erase(prompt_tokens.begin(),
                            prompt_tokens.end() - static_cast<std::ptrdiff_t>(max_prompt));
    }

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    kv_cache_->reset();

    generation::Deadline deadline(req.time_budget_ms);

    std::vector<float> logits;
    std::string err;
    uint32_t pos = 0;

    auto t_prefill_start = std::chrono::steady_clock::now();
    for (size_t pi = 0; pi < prompt_tokens.size(); ++pi) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            res.success = false;
            res.error = "Cancelled";
            res.finish_reason = generation::finish::kCancelled;
            return false;
        }
        if (deadline.expired()) {
            res.success = true;
            res.finish_reason = generation::finish::kTimeBudget;
            return true;
        }
        const bool compute_logits = (pi + 1 == prompt_tokens.size());
        if (!forward_token(static_cast<uint32_t>(prompt_tokens[pi]), pos, logits, err, compute_logits)) {
            res.success = false;
            res.error = "Prefill failed: " + err;
            return false;
        }
        ++pos;
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    res.prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    if (res.prompt_eval_ms > 0.0 && res.prompt_tokens > 0) {
        res.prompt_tokens_per_second = static_cast<float>(
            static_cast<double>(res.prompt_tokens) / (res.prompt_eval_ms / 1000.0));
    }

    hydroxl::SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_k = 40;
    sp.top_p = req.top_p;
    sp.seed = 42;
    // Greedy decoding (temperature 0) uses repeat_penalty=1.0 unless caller explicitly
    // requests repetition control (preserving pure greedy reference equivalence).
    sp.repeat_penalty = (req.repeat_penalty > 1.0f)
                            ? req.repeat_penalty
                            : ((req.temperature <= 0.0f) ? 1.0f : 1.1f);
    hydroxl::HydroXLSampler sampler(sp);

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    int max_new = req.max_new_tokens > 0 ? req.max_new_tokens : 16;

    generation::StopSequenceFilter stop_filter(req.stop_sequences);
    std::string finish_reason = generation::finish::kMaxTokens;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    for (int i = 0; i < max_new; ++i) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            finish_reason = generation::finish::kCancelled;
            break;
        }
        if (deadline.expired()) {
            finish_reason = generation::finish::kTimeBudget;
            break;
        }
        if (pos >= kv_cache_->maxSeqLen()) {
            finish_reason = generation::finish::kContextLimit;
            break;
        }

        if (sp.repeat_penalty != 1.0f) {
            collectRecentUniqueTokens(out_ids, recent_tokens);
        }
        hydroxl::TokenID next_tok = sampler.sample(
            logits.data(),
            static_cast<uint32_t>(logits.size()),
            recent_tokens
        );
        if (!recorded_first_token) {
            t_first_token = std::chrono::steady_clock::now();
            recorded_first_token = true;
        }

        if (tokenizer_->isEndOfGeneration(next_tok) || next_tok == hydroxl::TOKEN_INVALID) {
            finish_reason = generation::finish::kEos;
            break;
        }

        int tid = static_cast<int>(next_tok);
        out_ids.push_back(tid);
        std::string raw_piece = tokenizer_->decodeTokenStreaming(next_tok, utf8_pending, true);
        std::string piece = stop_filter.feed(raw_piece, stop_hit);
        out_text += piece;

        if (cb && !piece.empty()) {
            if (!cb(piece, tid)) {
                cancelled = true;
                finish_reason = generation::finish::kCancelled;
                break;
            }
        }
        if (stop_hit) {
            finish_reason = generation::finish::kStopSequence;
            break;
        }

        if (i + 1 < max_new) {
            if (!forward_token(static_cast<uint32_t>(next_tok), pos, logits, err, true)) {
                res.success = false;
                res.error = "Forward pass failed during generation: " + err;
                res.output_token_ids = out_ids;
                res.output_text = out_text;
                res.output_tokens = static_cast<int>(out_ids.size());
                return false;
            }
            ++pos;
        }
    }
    if (!stop_hit && !cancelled) {
        const std::string tail = stop_filter.flush();
        if (!tail.empty()) {
            out_text += tail;
            if (cb) cb(tail, out_ids.empty() ? 0 : out_ids.back());
        }
    }
    utf8_pending.clear();
    auto t_gen_end = std::chrono::steady_clock::now();

    res.output_token_ids = out_ids;
    res.output_text = out_text;
    res.output_tokens = static_cast<int>(out_ids.size());
    res.finish_reason = finish_reason;
    res.generation_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    res.ttft_ms = recorded_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_prefill_start).count()
        : res.prompt_eval_ms;
    double gen_sec = std::chrono::duration<double>(t_gen_end - t_gen_start).count();
    if (res.output_tokens > 1 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(res.output_tokens - 1) / gen_sec);
    } else if (res.output_tokens == 1) {
        double total_sec = (res.prompt_eval_ms + res.generation_ms) / 1000.0;
        if (total_sec > 0.0) {
            res.tokens_per_second = static_cast<float>(1.0 / total_sec);
        }
    }
    res.success = !cancelled;
    if (cancelled) {
        res.error = "Cancelled";
        return false;
    }
    return true;
}

void HydroXLVulkanEngineAdapter::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    vk_ops_.shutdown();
    model_.reset();
    tokenizer_.reset();
    kv_cache_.reset();
    is_ready_ = false;
    model_path_.clear();
}

std::string HydroXLVulkanEngineAdapter::backend_id() const {
    return "hydroxl_vulkan";
}

bool HydroXLVulkanEngineAdapter::is_ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_;
}

namespace {

template <typename OpsT>
bool uploadModelWeightsToOps(OpsT& ops, const hydroxl::HydroXLModel& model, std::string& error) {
    auto upload = [&](const std::string& name, const std::vector<float>& vec) -> bool {
        if (vec.empty()) return true;
        if (!ops.uploadTensor(name, vec.data(), static_cast<uint32_t>(vec.size()))) {
            error = "Failed to upload " + name + ": " + ops.lastError();
            return false;
        }
        return true;
    };
    if (!upload("output_norm", model.outputNorm())) return false;
    if (!upload("output.weight", model.lmHead())) return false;
    const auto& hp = model.hparams();
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = model.layer(l);
        std::string pfx = "blk." + std::to_string(l) + ".";
        if (!upload(pfx + "attn_norm", w.attn_norm)) return false;
        if (!upload(pfx + "attn_q", w.attn_q)) return false;
        if (!upload(pfx + "attn_k", w.attn_k)) return false;
        if (!upload(pfx + "attn_v", w.attn_v)) return false;
        if (!upload(pfx + "attn_output", w.attn_out)) return false;
        if (!upload(pfx + "ffn_norm", w.ffn_norm)) return false;
        if (!upload(pfx + "ffn_gate", w.ffn_gate)) return false;
        if (!upload(pfx + "ffn_up", w.ffn_up)) return false;
        if (!upload(pfx + "ffn_down", w.ffn_down)) return false;
    }
    return true;
}

template <typename OpsT, typename ScratchOwner>
bool forwardTokenWithOps(OpsT& ops,
                         const hydroxl::HydroXLModel& model,
                         hydroxl::HydroXLKVCache& kv_cache,
                         ScratchOwner& sc,
                         uint32_t token_id,
                         uint32_t pos,
                         std::vector<float>& logits,
                         std::string& err,
                         bool compute_logits,
                         bool gpu_geglu) {
    if (!ops.isReady()) {
        err = "GPU ops not ready";
        return false;
    }

    const auto& hp = model.hparams();
    uint32_t n_embd     = hp.n_embd;
    uint32_t n_heads    = hp.n_heads;
    uint32_t n_kv       = hp.n_kv_heads;
    uint32_t head_dim   = hp.n_head_dim;
    uint32_t rope_dim   = (hp.n_rope_dim > 0) ? hp.n_rope_dim : head_dim;
    uint32_t n_ff       = hp.n_ff;
    uint32_t vocab      = hp.vocab_size;
    float    rope_base  = hp.rope_freq_base;
    float    rope_scale = hp.rope_freq_scale;
    bool     neox_rope  = (hp.rope_type == hydroxl::RoPEType::NEOX);
    float    attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    if (logits.size() != vocab) {
        logits.resize(vocab);
    }

    if (!hydroxl::embed_lookup(model.tokenEmbedding().data(), token_id,
                               vocab, n_embd, sc.hidden_.data())) {
        err = "Invalid token_id=" + std::to_string(token_id);
        return false;
    }
    if (hp.embedding_scale != 1.0f) {
        for (uint32_t i = 0; i < n_embd; ++i) {
            sc.hidden_[i] *= hp.embedding_scale;
        }
    }

    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = model.layer(l);
        std::string pfx = "blk." + std::to_string(l) + ".";

        if (!ops.rmsnorm(sc.hidden_.data(), pfx + "attn_norm", sc.normed_.data(), n_embd, hp.rms_norm_eps)) {
            err = "GPU rmsnorm failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.matvecHost(pfx + "attn_q", sc.normed_.data(), sc.q_buf_.data(), n_heads * head_dim, n_embd)) {
            err = "GPU matvec attn_q failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.matvecHost(pfx + "attn_k", sc.normed_.data(), sc.k_buf_.data(), n_kv * head_dim, n_embd)) {
            err = "GPU matvec attn_k failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.matvecHost(pfx + "attn_v", sc.normed_.data(), sc.v_buf_.data(), n_kv * head_dim, n_embd)) {
            err = "GPU matvec attn_v failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }

        if (!w.attn_q_bias.empty()) {
            for (uint32_t i = 0; i < n_heads * head_dim; ++i) sc.q_buf_[i] += w.attn_q_bias[i];
        }
        if (!w.attn_k_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i) sc.k_buf_[i] += w.attn_k_bias[i];
        }
        if (!w.attn_v_bias.empty()) {
            for (uint32_t i = 0; i < n_kv * head_dim; ++i) sc.v_buf_[i] += w.attn_v_bias[i];
        }

        hydroxl::rope_apply_ext(sc.q_buf_.data(), n_heads,
                                sc.k_buf_.data(), n_kv,
                                head_dim, rope_dim, pos,
                                rope_base, rope_scale, neox_rope);

        if (!kv_cache.writeKV(l, pos, sc.k_buf_.data(), sc.v_buf_.data())) {
            err = "KV cache write failed at layer " + std::to_string(l);
            return false;
        }

        uint32_t seq_len = pos + 1;
        if (!hydroxl::causal_attention(sc.q_buf_.data(),
                                      kv_cache.kLayer(l),
                                      kv_cache.vLayer(l),
                                      sc.attn_out_.data(),
                                      seq_len,
                                      n_heads, n_kv, head_dim,
                                      kv_cache.maxSeqLen(),
                                      attn_scale,
                                      sc.attn_scores_.data(),
                                      hp.attn_logit_softcap,
                                      hp.sliding_window)) {
            err = "causal_attention failed at layer " + std::to_string(l);
            return false;
        }

        if (!ops.matvecHost(pfx + "attn_output", sc.attn_out_.data(), sc.proj_out_.data(), n_embd, n_heads * head_dim)) {
            err = "GPU matvec attn_output failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!w.post_attn_norm.empty()) {
            hydroxl::rms_norm(sc.proj_out_.data(), w.post_attn_norm.data(), sc.proj_out_.data(), n_embd, hp.rms_norm_eps);
        }
        if (!ops.elemwise(sc.hidden_.data(), sc.proj_out_.data(), sc.hidden_.data(), n_embd, 0)) {
            err = "GPU residual add failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.rmsnorm(sc.hidden_.data(), pfx + "ffn_norm", sc.normed_.data(), n_embd, hp.rms_norm_eps)) {
            err = "GPU ffn rmsnorm failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.matvecHost(pfx + "ffn_gate", sc.normed_.data(), sc.gate_buf_.data(), n_ff, n_embd)) {
            err = "GPU matvec ffn_gate failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!ops.matvecHost(pfx + "ffn_up", sc.normed_.data(), sc.up_buf_.data(), n_ff, n_embd)) {
            err = "GPU matvec ffn_up failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (hp.ffn_activation == hydroxl::FFNActivation::GEGLU) {
            if (gpu_geglu) {
                if (!ops.elemwise(sc.gate_buf_.data(), sc.up_buf_.data(), sc.ffn_buf_.data(), n_ff, 3)) {
                    err = "GPU geglu failed at layer " + std::to_string(l) + ": " + ops.lastError();
                    return false;
                }
            } else {
                hydroxl::geglu(sc.gate_buf_.data(), sc.up_buf_.data(), sc.ffn_buf_.data(), n_ff);
            }
        } else {
            if (!ops.elemwise(sc.gate_buf_.data(), sc.up_buf_.data(), sc.ffn_buf_.data(), n_ff, 2)) {
                err = "GPU swiglu failed at layer " + std::to_string(l) + ": " + ops.lastError();
                return false;
            }
        }
        if (!ops.matvecHost(pfx + "ffn_down", sc.ffn_buf_.data(), sc.ffn_out_.data(), n_embd, n_ff)) {
            err = "GPU matvec ffn_down failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!w.post_ffn_norm.empty()) {
            hydroxl::rms_norm(sc.ffn_out_.data(), w.post_ffn_norm.data(), sc.ffn_out_.data(), n_embd, hp.rms_norm_eps);
        }
        if (!ops.elemwise(sc.hidden_.data(), sc.ffn_out_.data(), sc.hidden_.data(), n_embd, 0)) {
            err = "GPU residual add ffn failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
    }

    if (!compute_logits) return true;

    if (!ops.rmsnorm(sc.hidden_.data(), "output_norm", sc.normed_.data(), n_embd, hp.rms_norm_eps)) {
        err = "GPU final rmsnorm failed: " + ops.lastError();
        return false;
    }
    if (!ops.matvecHost("output.weight", sc.normed_.data(), logits.data(), vocab, n_embd)) {
        err = "GPU LM head matvec failed: " + ops.lastError();
        return false;
    }
    if (hp.final_logit_softcap > 0.0f) {
        hydroxl::softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
    }
    return true;
}

template <typename ForwardFn>
bool runHydroXLStreamLoop(const std::string& backend_id,
                          bool gpu_used,
                          hydroxl::HydroXLTokenizer& tokenizer,
                          hydroxl::HydroXLKVCache& kv_cache,
                          const InferenceRequest& req,
                          StreamCallback cb,
                          InferenceResult& res,
                          ForwardFn&& fwd) {
    res = InferenceResult();
    res.backend_used = backend_id;
    res.gpu_used = gpu_used;

    std::vector<hydroxl::TokenID> prompt_tokens;
    if (!req.prompt_token_ids.empty()) {
        for (int tid : req.prompt_token_ids) {
            prompt_tokens.push_back(static_cast<hydroxl::TokenID>(tid));
        }
    } else if (!req.prompt.empty()) {
        prompt_tokens = tokenizer.encode(req.prompt, tokenizer.addsBos(), req.parse_special);
    } else {
        prompt_tokens = tokenizer.encode("The capital of France is", tokenizer.addsBos());
    }
    if (prompt_tokens.empty()) prompt_tokens.push_back(1);

    int max_new_cap = req.max_new_tokens > 0 ? req.max_new_tokens : 16;
    uint32_t max_seq = kv_cache.maxSeqLen();
    uint32_t max_prompt = (max_seq > static_cast<uint32_t>(max_new_cap + 2))
                              ? (max_seq - static_cast<uint32_t>(max_new_cap + 2))
                              : (max_seq > 1 ? max_seq - 1 : 1);
    if (prompt_tokens.size() > max_prompt) {
        prompt_tokens.erase(prompt_tokens.begin(),
                            prompt_tokens.end() - static_cast<std::ptrdiff_t>(max_prompt));
    }

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    kv_cache.reset();

    generation::Deadline deadline(req.time_budget_ms);
    std::vector<float> logits;
    std::string err;
    uint32_t pos = 0;

    auto t_prefill_start = std::chrono::steady_clock::now();
    for (size_t pi = 0; pi < prompt_tokens.size(); ++pi) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            res.success = false;
            res.error = "Cancelled";
            res.finish_reason = generation::finish::kCancelled;
            return false;
        }
        if (deadline.expired()) {
            res.success = true;
            res.finish_reason = generation::finish::kTimeBudget;
            return true;
        }
        const bool compute_logits = (pi + 1 == prompt_tokens.size());
        if (!fwd(static_cast<uint32_t>(prompt_tokens[pi]), pos, logits, err, compute_logits)) {
            res.success = false;
            res.error = "Prefill failed: " + err;
            return false;
        }
        ++pos;
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    res.prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    if (res.prompt_eval_ms > 0.0 && res.prompt_tokens > 0) {
        res.prompt_tokens_per_second = static_cast<float>(
            static_cast<double>(res.prompt_tokens) / (res.prompt_eval_ms / 1000.0));
    }

    hydroxl::SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_k = 40;
    sp.top_p = req.top_p;
    sp.seed = 42;
    sp.repeat_penalty = (req.repeat_penalty > 1.0f)
                            ? req.repeat_penalty
                            : ((req.temperature <= 0.0f) ? 1.0f : 1.1f);
    hydroxl::HydroXLSampler sampler(sp);

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    int max_new = req.max_new_tokens > 0 ? req.max_new_tokens : 16;

    generation::StopSequenceFilter stop_filter(req.stop_sequences);
    std::string finish_reason = generation::finish::kMaxTokens;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    for (int i = 0; i < max_new; ++i) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            cancelled = true;
            finish_reason = generation::finish::kCancelled;
            break;
        }
        if (deadline.expired()) {
            finish_reason = generation::finish::kTimeBudget;
            break;
        }
        if (pos >= kv_cache.maxSeqLen()) {
            finish_reason = generation::finish::kContextLimit;
            break;
        }

        if (sp.repeat_penalty != 1.0f) {
            collectRecentUniqueTokens(out_ids, recent_tokens);
        }
        hydroxl::TokenID next_tok = sampler.sample(
            logits.data(),
            static_cast<uint32_t>(logits.size()),
            recent_tokens
        );
        if (!recorded_first_token) {
            t_first_token = std::chrono::steady_clock::now();
            recorded_first_token = true;
        }

        if (tokenizer.isEndOfGeneration(next_tok) || next_tok == hydroxl::TOKEN_INVALID) {
            finish_reason = generation::finish::kEos;
            break;
        }

        int tid = static_cast<int>(next_tok);
        out_ids.push_back(tid);
        std::string raw_piece = tokenizer.decodeTokenStreaming(next_tok, utf8_pending, true);
        std::string piece = stop_filter.feed(raw_piece, stop_hit);
        out_text += piece;

        if (cb && !piece.empty()) {
            if (!cb(piece, tid)) {
                cancelled = true;
                finish_reason = generation::finish::kCancelled;
                break;
            }
        }
        if (stop_hit) {
            finish_reason = generation::finish::kStopSequence;
            break;
        }

        if (i + 1 < max_new) {
            if (!fwd(static_cast<uint32_t>(next_tok), pos, logits, err, true)) {
                res.success = false;
                res.error = "Forward pass failed during generation: " + err;
                res.output_token_ids = out_ids;
                res.output_text = out_text;
                res.output_tokens = static_cast<int>(out_ids.size());
                return false;
            }
            ++pos;
        }
    }
    if (!stop_hit && !cancelled) {
        const std::string tail = stop_filter.flush();
        if (!tail.empty()) {
            out_text += tail;
            if (cb) cb(tail, out_ids.empty() ? 0 : out_ids.back());
        }
    }
    utf8_pending.clear();
    auto t_gen_end = std::chrono::steady_clock::now();

    res.output_token_ids = out_ids;
    res.output_text = out_text;
    res.output_tokens = static_cast<int>(out_ids.size());
    res.finish_reason = finish_reason;
    res.generation_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    res.ttft_ms = recorded_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_prefill_start).count()
        : res.prompt_eval_ms;
    double gen_sec = std::chrono::duration<double>(t_gen_end - t_gen_start).count();
    if (res.output_tokens > 1 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(res.output_tokens - 1) / gen_sec);
    } else if (res.output_tokens == 1) {
        double total_sec = (res.prompt_eval_ms + res.generation_ms) / 1000.0;
        if (total_sec > 0.0) {
            res.tokens_per_second = static_cast<float>(1.0 / total_sec);
        }
    }
    res.success = !cancelled;
    if (cancelled) {
        res.error = "Cancelled";
        return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// HydroXLMetalEngineAdapter (Phase 36)
// ---------------------------------------------------------------------------
HydroXLMetalEngineAdapter::HydroXLMetalEngineAdapter(int device_index)
    : device_index_(device_index), metal_ops_(device_index) {}

HydroXLMetalEngineAdapter::~HydroXLMetalEngineAdapter() {
    shutdown();
}

bool HydroXLMetalEngineAdapter::initialize(const std::string& model_path, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);

    if (model_path.empty()) {
        error = "Model path is empty";
        return false;
    }

    if (std::string pre = compat::preflightError(model_path, /*hydroxl=*/true); !pre.empty()) {
        error = pre;
        is_ready_ = false;
        return false;
    }

    if (!metal_ops_.initialize(error)) {
        error = "HydroXLMetalEngineAdapter: failed to initialize Metal: " + error;
        is_ready_ = false;
        return false;
    }

    model_     = std::make_unique<hydroxl::HydroXLModel>();
    tokenizer_ = std::make_unique<hydroxl::HydroXLTokenizer>();
    kv_cache_  = std::make_unique<hydroxl::HydroXLKVCache>();

    if (!model_->load(model_path)) {
        error = "Failed to load GGUF model: " + model_->lastError();
        model_.reset();
        metal_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    hydroxl::GGUFLoader tok_gguf;
    if (tok_gguf.open(model_path)) {
        tokenizer_->loadFromGGUF(tok_gguf);
    }

    const auto& hp = model_->hparams();
    uint32_t max_seq = std::min(hp.n_ctx_max, 2048u);
    if (max_seq == 0) max_seq = 512;

    if (!kv_cache_->allocate(hp.n_layers, hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to allocate KV cache";
        model_.reset();
        tokenizer_.reset();
        metal_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    if (!uploadModelWeightsToOps(metal_ops_, *model_, error)) {
        model_.reset();
        tokenizer_.reset();
        kv_cache_.reset();
        metal_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    scratch_.resize(hp.n_embd, hp.n_heads, hp.n_kv_heads, hp.n_head_dim, hp.n_ff, max_seq);

    // Unified memory optimization: release duplicate host-side F32 layer vectors after
    // uploading them into MTLResourceStorageModeShared buffers.
    model_->releaseUploadedGpuWeights();

    model_path_ = model_path;
    is_ready_ = true;
    return true;
}

bool HydroXLMetalEngineAdapter::forward_token(uint32_t token_id, uint32_t pos,
                                              std::vector<float>& logits,
                                              std::string& err,
                                              bool compute_logits) {
    if (!model_ || !kv_cache_) {
        err = "Model or KV cache not ready";
        return false;
    }
    return forwardTokenWithOps(metal_ops_, *model_, *kv_cache_, scratch_,
                               token_id, pos, logits, err, compute_logits, /*gpu_geglu=*/true);
}

InferenceResult HydroXLMetalEngineAdapter::run(const InferenceRequest& req) {
    InferenceResult res;
    run_stream(req, nullptr, res);
    return res;
}

bool HydroXLMetalEngineAdapter::run_stream(const InferenceRequest& req,
                                           StreamCallback cb,
                                           InferenceResult& res) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!is_ready_ || !model_ || !tokenizer_ || !kv_cache_ || !metal_ops_.isReady()) {
        res = InferenceResult();
        res.backend_used = "hydroxl_metal";
        res.gpu_used = true;
        res.success = false;
        res.error = "Engine not ready or not initialized";
        return false;
    }
    bool ok = runHydroXLStreamLoop(
        "hydroxl_metal", true, *tokenizer_, *kv_cache_, req, std::move(cb), res,
        [this](uint32_t tok, uint32_t p, std::vector<float>& lg, std::string& e, bool cl) {
            return forward_token(tok, p, lg, e, cl);
        });
    res.peak_memory_bytes = metal_ops_.memoryUsedBytes();
    return ok;
}

void HydroXLMetalEngineAdapter::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    metal_ops_.shutdown();
    model_.reset();
    tokenizer_.reset();
    kv_cache_.reset();
    is_ready_ = false;
    model_path_.clear();
}

std::string HydroXLMetalEngineAdapter::backend_id() const {
    return "hydroxl_metal";
}

bool HydroXLMetalEngineAdapter::is_ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_;
}

} // namespace orchestration
} // namespace agr
