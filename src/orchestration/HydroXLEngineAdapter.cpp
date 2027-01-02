// src/orchestration/HydroXLEngineAdapter.cpp
// Phase 21: Native HydroXL adapters implementing IInferenceEngine

#include "orchestration/HydroXLEngineAdapter.h"
#include "compat/ModelValidator.h"
#include "hydroxl/ArchRegistry.h"
#include "generation/GenerationBudget.h"
#include "hardware/CPUDetector.h"
#include "hardware/MemoryDetector.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/ExpertCache.h"
#include "hydroxl/GGUFLoader.h"
#include "hydroxl/HydroXLOps.h"
#include "hydroxl/KernelSelector.h"
#include "hydroxl/SpeculativeDecoder.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>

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

bool contains(const std::vector<hydroxl::TokenID>& ids, hydroxl::TokenID id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

/// Stop sequences that are control tokens of this model. Their text never shows up in the reply, so they have to be
/// recognized as tokens. Models that spell them out are still caught by the text, except for "</s>", which is HTML.
std::vector<hydroxl::TokenID> stopTokens(const hydroxl::HydroXLTokenizer& tok, std::vector<std::string>& texts) {
    std::vector<hydroxl::TokenID> ids;
    for (const auto& t : texts) {
        const hydroxl::TokenID id = tok.controlToken(t);
        if (id != hydroxl::TOKEN_INVALID) ids.push_back(id);
    }
    if (!ids.empty()) texts.erase(std::remove(texts.begin(), texts.end(), "</s>"), texts.end());
    return ids;
}

/// Nothing of the prompt is dropped to make room: that used to cost the system prompt without a word.
bool doesNotFit(InferenceResult& res, uint32_t context) {
    res.success = false;
    res.error = "Prompt (" + std::to_string(res.prompt_tokens) + " tokens) does not fit the context window (" + std::to_string(context) + ")";
    res.finish_reason = generation::finish::kContextLimit;
    return false;
}

bool generationFailed(InferenceResult& res, const std::string& why, const std::vector<int>& ids, const std::string& text) {
    res.success = false;
    res.error = "Forward pass failed during generation: " + why;
    res.finish_reason = generation::finish::kError;
    res.output_token_ids = ids;
    res.output_text = text;
    res.output_tokens = static_cast<int>(ids.size());
    return false;
}

void recordAuditOp(hydroxl::ExecutionTransparencyReport* trace_out,
                   const std::string& op_name,
                   const std::string& stage,
                   const std::string& selected_backend,
                   const std::string& actual_backend,
                   const std::string& in_shape,
                   const std::string& out_shape,
                   const std::string& dtype,
                   bool executed_on_gpu,
                   bool fallback_occurred,
                   const std::string& fallback_reason,
                   double exec_ms,
                   double xfer_ms = 0.0,
                   uint64_t dispatches = 1) {
    if (!trace_out) return;
    for (auto& r : trace_out->op_records) {
        if (r.op_name == op_name && r.stage == stage &&
            r.actual_backend == actual_backend && r.dtype == dtype &&
            r.input_shape == in_shape && r.output_shape == out_shape) {
            r.call_count += 1;
            r.dispatch_count += dispatches;
            r.execution_ms += exec_ms;
            r.sync_or_transfer_ms += xfer_ms;
            break;
        }
    }
    bool found = false;
    for (const auto& r : trace_out->op_records) {
        if (r.op_name == op_name && r.stage == stage &&
            r.actual_backend == actual_backend && r.dtype == dtype &&
            r.input_shape == in_shape && r.output_shape == out_shape) {
            found = true;
            break;
        }
    }
    if (!found) {
        hydroxl::OpExecutionRecord rec;
        rec.op_name = op_name;
        rec.stage = stage;
        rec.selected_backend = selected_backend;
        rec.actual_backend = actual_backend;
        rec.input_shape = in_shape;
        rec.output_shape = out_shape;
        rec.dtype = dtype;
        rec.call_count = 1;
        rec.dispatch_count = dispatches;
        rec.execution_ms = exec_ms;
        rec.sync_or_transfer_ms = xfer_ms;
        rec.executed_on_gpu = executed_on_gpu;
        rec.fallback_occurred = fallback_occurred;
        rec.fallback_reason = fallback_reason;
        trace_out->op_records.push_back(std::move(rec));
    }
    if (executed_on_gpu) {
        trace_out->gpu_op_calls += 1;
        trace_out->gpu_kernel_dispatches += dispatches;
    } else {
        trace_out->cpu_op_calls += 1;
        if (fallback_occurred) {
            trace_out->fallback_count += 1;
            if (!fallback_reason.empty() &&
                std::find(trace_out->fallback_reasons.begin(),
                          trace_out->fallback_reasons.end(),
                          fallback_reason) == trace_out->fallback_reasons.end()) {
                trace_out->fallback_reasons.push_back(fallback_reason);
            }
        }
    }
}

uint64_t estimateActivePerTokenBytes(const hydroxl::HydroXLModel& model) {
    const auto& hp = model.hparams();
    if (!model.isQuantizedMmap() || hp.n_layers == 0) {
        return static_cast<uint64_t>(model.memoryBytes());
    }
    const auto& l0 = model.layer(0);
    uint64_t per_layer_attn = l0.attn_q_view.n_bytes + l0.attn_k_view.n_bytes +
                              l0.attn_v_view.n_bytes + l0.attn_out_view.n_bytes;
    uint64_t per_layer_ffn = 0;
    if (hp.is_moe && hp.n_experts > 0) {
        uint64_t exps_slice = l0.ffn_gate_exps_view.slice_bytes +
                              l0.ffn_up_exps_view.slice_bytes +
                              l0.ffn_down_exps_view.slice_bytes;
        per_layer_ffn = exps_slice * hp.n_experts_used;
    } else {
        per_layer_ffn = l0.ffn_gate_view.n_bytes + l0.ffn_up_view.n_bytes + l0.ffn_down_view.n_bytes;
    }
    uint64_t head = model.lmHeadView().n_bytes + 64ULL * 1024ULL * 1024ULL;
    return static_cast<uint64_t>(hp.n_layers) * (per_layer_attn + per_layer_ffn) + head;
}

/// The page cache cannot hold the whole model once it approaches the installed memory.
bool needsExpertPaging(const hydroxl::HydroXLModel& model) {
    const uint64_t ram = static_cast<uint64_t>(MemoryDetector::detect().total_physical_mb) << 20;
    return model.hparams().is_moe && ram > 0 && model.mappedBytes() > ram / 10 * 7;
}

/// Memory for experts: what the machine can spare, or HYDROXL_EXPERT_CACHE_MB.
uint64_t expertBudget(uint64_t other_bytes) {
    if (const char* mb = std::getenv("HYDROXL_EXPERT_CACHE_MB")) {
        if (const unsigned long long v = std::strtoull(mb, nullptr, 10)) return static_cast<uint64_t>(v) << 20;
    }
    return hydroxl::ExpertCache::recommendedBudget(other_bytes);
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
    uint32_t max_seq = (n_ctx_ > 0)
                           ? std::min(hp.n_ctx_max, static_cast<uint32_t>(n_ctx_))
                           : std::min(hp.n_ctx_max, 2048u);
    if (max_seq == 0) max_seq = 512;

    if (!kv_cache_->allocate(hp.kvLayers(), hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to allocate KV cache";
        return false;
    }

    // The page cache cannot hold the whole model once it approaches the installed memory.
    if (needsExpertPaging(*model_)) {
        const uint64_t other = model_->mappedBytes() - model_->expertBytes() + kv_cache_->memoryBytes();
        std::string why;
        if (!model_->enableExpertPaging(expertBudget(other), why)) {
            std::cerr << "[HydroXL] " << why << ". The system pages the experts instead, which is slower.\n";
        }
    }

    forward_pass_->attach(model_.get(), kv_cache_.get());
    kv_prefix_tokens_.clear();
    model_path_ = model_path;
    is_ready_ = true;
    return true;
}

void HydroXLCpuEngineAdapter::reset_kv_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    kv_prefix_tokens_.clear();
    if (kv_cache_) kv_cache_->reset();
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

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    const generation::ReplyRoom room = generation::replyRoom(req.max_new_tokens, res.prompt_tokens, static_cast<int>(kv_cache_->maxSeqLen()));
    if (room.tokens <= 0) return doesNotFit(res, kv_cache_->maxSeqLen());
    size_t cpu_prefix_common = 0;
    if (req.reuse_kv_prefix && !kv_prefix_tokens_.empty() && prompt_tokens.size() > 1) {
        const size_t limit = std::min(kv_prefix_tokens_.size(), prompt_tokens.size() - 1);
        while (cpu_prefix_common < limit &&
               kv_prefix_tokens_[cpu_prefix_common] == prompt_tokens[cpu_prefix_common]) {
            ++cpu_prefix_common;
        }
    }
    // Recurrent state cannot be rewound: only a pure extension of what was fed is reusable.
    if (model_->hparams().hasRecurrentState() &&
        (cpu_prefix_common != kv_prefix_tokens_.size() || !forward_pass_->canResumeAt(static_cast<uint32_t>(cpu_prefix_common)))) {
        cpu_prefix_common = 0;
    }
    if (cpu_prefix_common > 0) {
        kv_cache_->truncate(static_cast<uint32_t>(cpu_prefix_common));
    } else {
        kv_cache_->reset();
        kv_prefix_tokens_.clear();
    }

    generation::Deadline deadline(req.time_budget_ms);

    std::vector<float> logits;
    uint32_t pos = static_cast<uint32_t>(cpu_prefix_common);

    hydroxl::ExpertCache* const experts = model_->expertCache();
    if (experts) experts->resetStats();
    auto t_prefill_start = std::chrono::steady_clock::now();
    constexpr size_t kCpuPrefillChunk = hydroxl::kCpuPromptBatch;
    // A pass can take seconds with a large model, so it also looks between layers whether it is still wanted.
    const auto unwanted = [&] { return (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) || deadline.expired(); };
    hydroxl::StopScope stop_scope(*forward_pass_, unwanted);
    std::vector<uint32_t> chunk_ids;
    for (size_t pi = cpu_prefix_common; pi < prompt_tokens.size(); ) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            kv_prefix_tokens_.clear();
            res.success = false;
            res.error = "Cancelled";
            res.finish_reason = generation::finish::kCancelled;
            return false;
        }
        if (deadline.expired()) {
            kv_prefix_tokens_.clear();
            res.success = true;
            res.finish_reason = generation::finish::kTimeBudget;
            return true;
        }
        const size_t cnt = std::min(kCpuPrefillChunk, prompt_tokens.size() - pi);
        const bool compute_logits = (pi + cnt == prompt_tokens.size());
        chunk_ids.resize(cnt);
        for (size_t k = 0; k < cnt; ++k) chunk_ids[k] = static_cast<uint32_t>(prompt_tokens[pi + k]);
        if (!forward_pass_->forwardBatch(chunk_ids.data(), static_cast<uint32_t>(cnt), pos, logits, compute_logits)) {
            if (unwanted()) continue;  // the checks above say why
            kv_prefix_tokens_.clear();
            res.success = false;
            res.error = "Prefill failed: " + forward_pass_->lastError();
            res.finish_reason = generation::finish::kError;
            return false;
        }
        pos += static_cast<uint32_t>(cnt);
        pi += cnt;
    }
    stop_scope.end();
    if (req.reuse_kv_prefix) {
        kv_prefix_tokens_ = prompt_tokens;
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    res.prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    if (res.prompt_eval_ms > 0.0 && res.prompt_tokens > 0) {
        res.prompt_tokens_per_second = static_cast<float>(
            static_cast<double>(res.prompt_tokens) / (res.prompt_eval_ms / 1000.0));
    }

    if (experts) {
        res.transparency.expert_prefill = experts->stats();
        experts->resetStats();
    }

    // Phase 39: Record CPU kernel selection transparency.
    if (model_ && model_->hparams().n_layers > 0) {
        const auto& hp = model_->hparams();
        const auto& l0 = model_->layer(0);
        const auto cpu_info = CPUDetector::detect();
        hydroxl::KernelContext kctx;
        kctx.backend = hydroxl::KernelBackend::CPU;
        kctx.cpu_info = cpu_info;
        kctx.batch = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillChunk, prompt_tokens.size()));
        kctx.m_rows = hp.n_heads * hp.n_head_dim;
        kctx.k_cols = hp.n_embd;
        kctx.quant_type = static_cast<uint32_t>(l0.attn_q_view.isValid() ? l0.attn_q_view.type : hydroxl::GGMLType::F32);
        kctx.op = (kctx.batch > 1) ? hydroxl::KernelOpKind::MATMUL_QUANT : hydroxl::KernelOpKind::MATVEC_QUANT;
        const auto prefill_kd = hydroxl::KernelSelector::select(kctx);

        kctx.batch = 1;
        kctx.op = hydroxl::KernelOpKind::MATVEC_QUANT;
        const auto decode_kd = hydroxl::KernelSelector::select(kctx);

        res.transparency.pipeline_mode = "cpu_batched_prefill+q8_decode";
        res.transparency.op_timing_mode = "host_wall_clock";
        res.transparency.prefill_batched = (prompt_tokens.size() > 1);
        res.transparency.prefill_batch_size_used = static_cast<uint32_t>(std::min<size_t>(kCpuPrefillChunk, prompt_tokens.size()));
        res.transparency.fallback_count = 0;

        hydroxl::OpExecutionRecord rec_p;
        rec_p.op_name = "cpu_prefill_matmul";
        rec_p.stage = "prefill";
        rec_p.selected_backend = "hydroxl_cpu";
        rec_p.actual_backend = "cpu";
        rec_p.dtype = hydroxl::KernelSelector::quantName(kctx.quant_type);
        rec_p.call_count = 1;
        rec_p.execution_ms = res.prompt_eval_ms;
        rec_p.executed_on_gpu = false;
        rec_p.selected_kernel = prefill_kd.kernel_name;
        rec_p.kernel_reason = prefill_kd.reason;
        res.transparency.op_records.push_back(std::move(rec_p));

        hydroxl::OpExecutionRecord rec_d;
        rec_d.op_name = "cpu_decode_matvec";
        rec_d.stage = "decode";
        rec_d.selected_backend = "hydroxl_cpu";
        rec_d.actual_backend = "cpu";
        rec_d.dtype = hydroxl::KernelSelector::quantName(kctx.quant_type);
        rec_d.executed_on_gpu = false;
        rec_d.selected_kernel = decode_kd.kernel_name;
        rec_d.kernel_reason = decode_kd.reason;
        res.transparency.op_records.push_back(std::move(rec_d));
    }

    hydroxl::SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_k = (req.top_k > 0) ? req.top_k : 40;
    sp.top_p = req.top_p;
    sp.seed = req.seed;
    sp.repeat_penalty = (req.repeat_penalty > 1.0f) ? req.repeat_penalty : 1.0f;
    hydroxl::HydroXLSampler sampler(sp);

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    const int max_new = room.tokens;

    std::vector<std::string> stop_texts = req.stop_sequences;
    const std::vector<hydroxl::TokenID> stop_tokens = stopTokens(*tokenizer_, stop_texts);
    generation::StopSequenceFilter stop_filter(std::move(stop_texts));
    std::string finish_reason = room.reason;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    int cpu_decode_steps = 0;
    std::unique_ptr<hydroxl::SpeculativeDecoder> speculation;
    if (req.speculate) {
        hydroxl::SpeculativeDecoder::Model m;
        m.vocab = model_->hparams().vocab_size;
        m.max_seq = kv_cache_->maxSeqLen();
        m.run = [this](const uint32_t* toks, uint32_t n, uint32_t p, bool every, std::vector<float>& out, std::string& e) {
            const bool fine = n == 1 ? forward_pass_->forward(toks[0], p, out, true)
                                     : forward_pass_->forwardBatch(toks, n, p, out, true, every);
            if (!fine) e = forward_pass_->lastError();
            return fine;
        };
        m.truncate = [this](uint32_t p) { kv_cache_->truncate(p); };
        if (model_->hparams().hasRecurrentState()) {
            m.save = [this](std::string&) { forward_pass_->saveState(); return true; };
            m.restore = [this](std::string& e) {
                if (forward_pass_->restoreState()) return true;
                e = "No recurrent state was saved";
                return false;
            };
        }
        speculation = std::make_unique<hydroxl::SpeculativeDecoder>(
            std::move(m), std::vector<uint32_t>(prompt_tokens.begin(), prompt_tokens.end()));
    }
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

        const bool fed = static_cast<size_t>(i) < req.feed_token_ids.size();
        if (fed) next_tok = static_cast<hydroxl::TokenID>(req.feed_token_ids[static_cast<size_t>(i)]);
        if (next_tok == hydroxl::TOKEN_INVALID) {
            kv_prefix_tokens_.clear();
            return generationFailed(res, "the model returned no valid scores", out_ids, out_text);
        }
        if (!fed && tokenizer_->isEndOfGeneration(next_tok)) {
            finish_reason = generation::finish::kEos;
            break;
        }
        if (!fed && contains(stop_tokens, next_tok)) {
            finish_reason = generation::finish::kStopSequence;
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
            std::string step_err;
            const bool stepped = speculation
                ? speculation->step(static_cast<uint32_t>(next_tok), pos, static_cast<uint32_t>(max_new - i - 2), logits, step_err)
                : forward_pass_->forward(static_cast<uint32_t>(next_tok), pos, logits, true);
            if (!stepped) {
                kv_prefix_tokens_.clear();
                return generationFailed(res, (speculation ? step_err : forward_pass_->lastError()), out_ids, out_text);
            }
            if (req.reuse_kv_prefix) {
                kv_prefix_tokens_.push_back(next_tok);
            }
            ++cpu_decode_steps;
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
    if (speculation) {
        std::string settle_err;
        if (!speculation->settle(settle_err)) kv_prefix_tokens_.clear();
        res.transparency.speculation = speculation->stats();
    }
    if (experts) res.transparency.expert_decode = experts->stats();

    res.output_token_ids = out_ids;
    res.output_text = out_text;
    res.output_tokens = static_cast<int>(out_ids.size());
    res.finish_reason = finish_reason;
    res.generation_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    res.ttft_ms = recorded_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_prefill_start).count()
        : res.prompt_eval_ms;
    double gen_sec = std::chrono::duration<double>(t_gen_end - t_gen_start).count();
    if (cpu_decode_steps > 0 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(cpu_decode_steps) / gen_sec);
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
    kv_prefix_tokens_.clear();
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

int HydroXLCpuEngineAdapter::context_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && kv_cache_ ? static_cast<int>(kv_cache_->maxSeqLen()) : 0;
}

int HydroXLCpuEngineAdapter::count_tokens(const std::string& text, bool parse_special) const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && tokenizer_ ? static_cast<int>(tokenizer_->encode(text, tokenizer_->addsBos(), parse_special).size()) : -1;
}

std::string HydroXLCpuEngineAdapter::loaded_model_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && model_ && !model_->files().empty() ? model_->files().front() : std::string();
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

    if (const std::string gap = hydroxl::gpuGraphGap(hp, true, max_seq); !gap.empty() || model_->shardCount() > 1) {
        error = "hydroxl_vulkan cannot run '" + hp.arch_name + "': " +
                (gap.empty() ? std::string("split GGUF files") : gap) +
                " not implemented on this backend. Use hydroxl_cpu or a llama.cpp backend.";
        model_.reset();
        tokenizer_.reset();
        vk_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    if (!kv_cache_->allocate(hp.n_layers, hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to allocate KV cache";
        model_.reset();
        tokenizer_.reset();
        vk_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    // Upload layer weights (prefer raw quantized SSBOs when quantized shaders are loaded)
    auto uploadLayerMat = [&](const std::string& name, const hydroxl::QuantTensorView& view,
                              const std::vector<float>& f32_fallback) -> bool {
        if (vk_ops_.hasQuantShaders() && view.isValid() &&
            hydroxl::VulkanTensorOps::supportsQuantType(static_cast<uint32_t>(view.type))) {
            if (vk_ops_.uploadQuantTensor(name, view.data, view.n_bytes,
                                          static_cast<uint32_t>(view.type),
                                          static_cast<uint32_t>(view.row_bytes),
                                          view.rows, view.cols)) {
                return true;
            }
        }
        if (!f32_fallback.empty()) {
            return vk_ops_.uploadTensor(name, f32_fallback.data(), static_cast<uint32_t>(f32_fallback.size()));
        }
        return true;
    };

    // Upload output norm and LM head
    if (!model_->outputNorm().empty()) {
        if (!vk_ops_.uploadTensor("output_norm", model_->outputNorm().data(), static_cast<uint32_t>(model_->outputNorm().size()))) {
            error = "Failed to upload output_norm: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
    }
    if (!uploadLayerMat("output.weight", model_->lmHeadView(), model_->lmHead())) {
        error = "Failed to upload output.weight: " + vk_ops_.lastError();
        model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
        return false;
    }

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
        if (!uploadLayerMat(pfx + "attn_q", w.attn_q_view, w.attn_q)) {
            error = "Failed to upload " + pfx + "attn_q: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!uploadLayerMat(pfx + "attn_k", w.attn_k_view, w.attn_k)) {
            error = "Failed to upload " + pfx + "attn_k: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!uploadLayerMat(pfx + "attn_v", w.attn_v_view, w.attn_v)) {
            error = "Failed to upload " + pfx + "attn_v: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!uploadLayerMat(pfx + "attn_output", w.attn_out_view, w.attn_out)) {
            error = "Failed to upload " + pfx + "attn_output: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!w.ffn_norm.empty()) {
            if (!vk_ops_.uploadTensor(pfx + "ffn_norm", w.ffn_norm.data(), static_cast<uint32_t>(w.ffn_norm.size()))) {
                error = "Failed to upload " + pfx + "ffn_norm: " + vk_ops_.lastError();
                model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
                return false;
            }
        }
        if (!uploadLayerMat(pfx + "ffn_gate", w.ffn_gate_view, w.ffn_gate)) {
            error = "Failed to upload " + pfx + "ffn_gate: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!uploadLayerMat(pfx + "ffn_up", w.ffn_up_view, w.ffn_up)) {
            error = "Failed to upload " + pfx + "ffn_up: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
        }
        if (!uploadLayerMat(pfx + "ffn_down", w.ffn_down_view, w.ffn_down)) {
            error = "Failed to upload " + pfx + "ffn_down: " + vk_ops_.lastError();
            model_.reset(); tokenizer_.reset(); kv_cache_.reset(); vk_ops_.shutdown(); is_ready_ = false;
            return false;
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

    // Step 1: Embedding lookup on CPU (supports both F32 and quantized_mmap modes)
    if (!model_->embedToken(token_id, hidden_.data())) {
        err = "Invalid token_id=" + std::to_string(token_id);
        return false;
    }
    if (hp.embedding_scale != 1.0f) {
        for (uint32_t i = 0; i < n_embd; ++i) {
            hidden_[i] *= hp.embedding_scale;
        }
    }

    auto runMatvec = [&](const std::string& name, const float* x, float* out, uint32_t m, uint32_t k) -> bool {
        if (vk_ops_.hasQuantTensor(name)) {
            return vk_ops_.qmatvecHost(name, x, out, m, k);
        }
        return vk_ops_.matvecHost(name, x, out, m, k);
    };

    // Step 2: Transformer layers
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        const auto& w = model_->layer(l);
        std::string pfx = "blk." + std::to_string(l) + ".";

        // 2a. Attention RMSNorm on GPU
        if (!vk_ops_.rmsnorm(hidden_.data(), pfx + "attn_norm", normed_.data(), n_embd, hp.rms_norm_eps)) {
            err = "GPU rmsnorm failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }

        // 2b. QKV projections on GPU (quantized SSBO fast path when available)
        if (!runMatvec(pfx + "attn_q", normed_.data(), q_buf_.data(), n_heads * head_dim, n_embd)) {
            err = "GPU matvec attn_q failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!runMatvec(pfx + "attn_k", normed_.data(), k_buf_.data(), n_kv * head_dim, n_embd)) {
            err = "GPU matvec attn_k failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!runMatvec(pfx + "attn_v", normed_.data(), v_buf_.data(), n_kv * head_dim, n_embd)) {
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

        // Optional Qwen3 / Qwen3-MoE per-head QK RMSNorm before RoPE
        if (!w.attn_q_norm.empty()) {
            hydroxl::per_head_rms_norm(q_buf_.data(), w.attn_q_norm.data(),
                                       n_heads, head_dim, hp.rms_norm_eps);
        }
        if (!w.attn_k_norm.empty()) {
            hydroxl::per_head_rms_norm(k_buf_.data(), w.attn_k_norm.data(),
                                       n_kv, head_dim, hp.rms_norm_eps);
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
        if (!runMatvec(pfx + "attn_output", attn_out_.data(), proj_out_.data(), n_embd, n_heads * head_dim)) {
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
        if (!runMatvec(pfx + "ffn_gate", normed_.data(), gate_buf_.data(), n_ff, n_embd)) {
            err = "GPU matvec ffn_gate failed at layer " + std::to_string(l) + ": " + vk_ops_.lastError();
            return false;
        }
        if (!runMatvec(pfx + "ffn_up", normed_.data(), up_buf_.data(), n_ff, n_embd)) {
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
        if (!runMatvec(pfx + "ffn_down", ffn_buf_.data(), ffn_out_.data(), n_embd, n_ff)) {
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

    // Step 4: LM head on GPU (supports both quantized SSBO and F32)
    if (!runMatvec("output.weight", normed_.data(), logits.data(), vocab, n_embd)) {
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
    const bool is_sw_vk = vk_ops_.isSoftwareDevice();
    res.gpu_used = !is_sw_vk;

    // Phase 39: Explicit Vulkan kernel selection and software-ICD telemetry.
    {
        hydroxl::KernelContext kctx;
        kctx.backend = hydroxl::KernelBackend::VULKAN;
        kctx.op = vk_ops_.hasQuantShaders() ? hydroxl::KernelOpKind::MATVEC_QUANT
                                            : hydroxl::KernelOpKind::MATVEC_F32;
        kctx.is_vulkan_software_icd = is_sw_vk;
        const auto kd = hydroxl::KernelSelector::select(kctx);

        res.transparency.pipeline_mode = is_sw_vk ? "vulkan_software_icd" : "vulkan_compute";
        res.transparency.op_timing_mode = "host_wall_clock";
        hydroxl::OpExecutionRecord rec;
        rec.op_name = "vulkan_matvec";
        rec.stage = "decode";
        rec.selected_backend = "hydroxl_vulkan";
        rec.actual_backend = is_sw_vk ? "vulkan_software_icd" : "vulkan_gpu";
        rec.dtype = vk_ops_.hasQuantShaders() ? "QUANT" : "F32";
        rec.executed_on_gpu = !is_sw_vk;
        rec.fallback_occurred = is_sw_vk;
        if (is_sw_vk) {
            rec.fallback_reason = "SOFTWARE_ICD: " + vk_ops_.deviceName();
            res.transparency.fallback_count = 1;
            res.transparency.fallback_reasons.push_back(rec.fallback_reason);
        }
        rec.selected_kernel = kd.kernel_name;
        rec.kernel_reason = kd.reason;
        res.transparency.op_records.push_back(std::move(rec));
    }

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

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    const generation::ReplyRoom room = generation::replyRoom(req.max_new_tokens, res.prompt_tokens, static_cast<int>(kv_cache_->maxSeqLen()));
    if (room.tokens <= 0) return doesNotFit(res, kv_cache_->maxSeqLen());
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
            res.finish_reason = generation::finish::kError;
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
    sp.top_k = (req.top_k > 0) ? req.top_k : 40;
    sp.top_p = req.top_p;
    sp.seed = req.seed;
    sp.repeat_penalty = (req.repeat_penalty > 1.0f) ? req.repeat_penalty : 1.0f;
    hydroxl::HydroXLSampler sampler(sp);

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    const int max_new = room.tokens;

    std::vector<std::string> stop_texts = req.stop_sequences;
    const std::vector<hydroxl::TokenID> stop_tokens = stopTokens(*tokenizer_, stop_texts);
    generation::StopSequenceFilter stop_filter(std::move(stop_texts));
    std::string finish_reason = room.reason;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    int vk_decode_steps = 0;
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

        const bool fed = static_cast<size_t>(i) < req.feed_token_ids.size();
        if (fed) next_tok = static_cast<hydroxl::TokenID>(req.feed_token_ids[static_cast<size_t>(i)]);
        if (next_tok == hydroxl::TOKEN_INVALID) {
            return generationFailed(res, "the model returned no valid scores", out_ids, out_text);
        }
        if (!fed && tokenizer_->isEndOfGeneration(next_tok)) {
            finish_reason = generation::finish::kEos;
            break;
        }
        if (!fed && contains(stop_tokens, next_tok)) {
            finish_reason = generation::finish::kStopSequence;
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
                return generationFailed(res, err, out_ids, out_text);
            }
            ++vk_decode_steps;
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
    if (vk_decode_steps > 0 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(vk_decode_steps) / gen_sec);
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

int HydroXLVulkanEngineAdapter::context_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && kv_cache_ ? static_cast<int>(kv_cache_->maxSeqLen()) : 0;
}

int HydroXLVulkanEngineAdapter::count_tokens(const std::string& text, bool parse_special) const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && tokenizer_ ? static_cast<int>(tokenizer_->encode(text, tokenizer_->addsBos(), parse_special).size()) : -1;
}

std::string HydroXLVulkanEngineAdapter::loaded_model_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && model_ && !model_->files().empty() ? model_->files().front() : std::string();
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
        if (!upload(pfx + "attn_q_norm", w.attn_q_norm)) return false;
        if (!upload(pfx + "attn_k_norm", w.attn_k_norm)) return false;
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
                         bool gpu_geglu,
                         hydroxl::ExecutionTransparencyReport* trace_out = nullptr,
                         const std::string& trace_stage = "decode") {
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
    bool     neox_rope  = (hp.rope_type == hydroxl::RoPEType::NEOX);
    float    attn_scale = hp.attn_scale != 0.0f ? hp.attn_scale : 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::string hsh = "[" + std::to_string(n_embd) + "]";
    const std::string cpu_fb_reason = "Hybrid F32 path (<128 MiB non-mmap model): op executes on CPU host vectors";

    if (logits.size() != vocab) {
        logits.resize(vocab);
    }

    {
        auto tc0 = std::chrono::steady_clock::now();
        if (!model.embedToken(token_id, sc.hidden_.data())) {
            err = "Invalid token_id=" + std::to_string(token_id);
            return false;
        }
        if (hp.embedding_scale != 1.0f) {
            for (uint32_t i = 0; i < n_embd; ++i) {
                sc.hidden_[i] *= hp.embedding_scale;
            }
        }
        double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        recordAuditOp(trace_out, "embed_lookup", trace_stage, "hydroxl_metal", "cpu",
                      "[1]", hsh, "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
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

        {
            auto tc0 = std::chrono::steady_clock::now();
            if (!w.attn_q_bias.empty()) {
                for (uint32_t i = 0; i < n_heads * head_dim; ++i) sc.q_buf_[i] += w.attn_q_bias[i];
            }
            if (!w.attn_k_bias.empty()) {
                for (uint32_t i = 0; i < n_kv * head_dim; ++i) sc.k_buf_[i] += w.attn_k_bias[i];
            }
            if (!w.attn_v_bias.empty()) {
                for (uint32_t i = 0; i < n_kv * head_dim; ++i) sc.v_buf_[i] += w.attn_v_bias[i];
            }
            if (!w.attn_q_norm.empty()) {
                hydroxl::per_head_rms_norm(sc.q_buf_.data(), w.attn_q_norm.data(),
                                           n_heads, head_dim, hp.rms_norm_eps);
            }
            if (!w.attn_k_norm.empty()) {
                hydroxl::per_head_rms_norm(sc.k_buf_.data(), w.attn_k_norm.data(),
                                           n_kv, head_dim, hp.rms_norm_eps);
            }

            hydroxl::rope_apply_ext(sc.q_buf_.data(), n_heads,
                                    sc.k_buf_.data(), n_kv,
                                    head_dim, rope_dim, pos,
                                    hp.layerRopeBase(l), hp.layerRopeScale(l), neox_rope,
                                    hp.rope_factors.empty() ? nullptr : hp.rope_factors.data());

            if (!kv_cache.writeKV(l, pos, sc.k_buf_.data(), sc.v_buf_.data())) {
                err = "KV cache write failed at layer " + std::to_string(l);
                return false;
            }
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            recordAuditOp(trace_out, "qk_norm_rope_kv_write", trace_stage, "hydroxl_metal", "cpu",
                          "[" + std::to_string(n_heads * head_dim) + "]", "kv_cache",
                          "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
        }

        uint32_t seq_len = pos + 1;
        {
            auto tc0 = std::chrono::steady_clock::now();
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
                                          hp.layerWindow(l))) {
                err = "causal_attention failed at layer " + std::to_string(l);
                return false;
            }
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            recordAuditOp(trace_out, "causal_attention", trace_stage, "hydroxl_metal", "cpu",
                          "[" + std::to_string(n_heads * head_dim) + ",seq=" + std::to_string(seq_len) + "]",
                          "[" + std::to_string(n_heads * head_dim) + "]",
                          "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
        }

        if (!ops.matvecHost(pfx + "attn_output", sc.attn_out_.data(), sc.proj_out_.data(), n_embd, n_heads * head_dim)) {
            err = "GPU matvec attn_output failed at layer " + std::to_string(l) + ": " + ops.lastError();
            return false;
        }
        if (!w.post_attn_norm.empty()) {
            auto tc0 = std::chrono::steady_clock::now();
            hydroxl::rms_norm(sc.proj_out_.data(), w.post_attn_norm.data(), sc.proj_out_.data(), n_embd, hp.rms_norm_eps);
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            recordAuditOp(trace_out, "post_attn_norm", trace_stage, "hydroxl_metal", "cpu",
                          hsh, hsh, "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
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
                auto tc0 = std::chrono::steady_clock::now();
                hydroxl::geglu(sc.gate_buf_.data(), sc.up_buf_.data(), sc.ffn_buf_.data(), n_ff);
                double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                recordAuditOp(trace_out, "ffn_geglu", trace_stage, "hydroxl_metal", "cpu",
                              "[" + std::to_string(n_ff) + "]", "[" + std::to_string(n_ff) + "]",
                              "F32", false, true, "Vulkan geglu fallback on CPU", cms, 0.0, 0);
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
            auto tc0 = std::chrono::steady_clock::now();
            hydroxl::rms_norm(sc.ffn_out_.data(), w.post_ffn_norm.data(), sc.ffn_out_.data(), n_embd, hp.rms_norm_eps);
            double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            recordAuditOp(trace_out, "post_ffn_norm", trace_stage, "hydroxl_metal", "cpu",
                          hsh, hsh, "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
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
        auto tc0 = std::chrono::steady_clock::now();
        hydroxl::softcap_inplace(logits.data(), vocab, hp.final_logit_softcap);
        double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        recordAuditOp(trace_out, "final_logit_softcap", trace_stage, "hydroxl_metal", "cpu",
                      "[" + std::to_string(vocab) + "]", "[" + std::to_string(vocab) + "]",
                      "F32", false, true, cpu_fb_reason, cms, 0.0, 0);
    }
    return true;
}

template <typename ForwardTokFn, typename ForwardBatchFn>
bool runHydroXLStreamLoopEx(const std::string& backend_id,
                            bool gpu_used,
                            bool use_batch_prefill,
                            bool can_gpu_greedy_argmax,
                            hydroxl::HydroXLTokenizer& tokenizer,
                            hydroxl::HydroXLKVCache& kv_cache,
                            const InferenceRequest& req,
                            StreamCallback cb,
                            InferenceResult& res,
                            ForwardTokFn&& fwd_tok,
                            ForwardBatchFn&& fwd_batch,
                            std::vector<hydroxl::TokenID>* kv_prefix_tokens = nullptr,
                            hydroxl::GpuSampleFilter* sample_filter = nullptr,
                            const std::function<bool(uint32_t)>& can_resume = nullptr,
                            const hydroxl::SpeculativeDecoder::Model* checker = nullptr) {
    res = InferenceResult();
    res.backend_used = backend_id;
    res.gpu_used = gpu_used;

    auto t_tok0 = std::chrono::steady_clock::now();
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
    double tokenize_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_tok0).count();
    res.transparency.cpu_tokenize_ms = tokenize_ms;
    recordAuditOp(&res.transparency, "tokenize_cpu", "prefill", backend_id, "cpu",
                  "[text]", "[" + std::to_string(prompt_tokens.size()) + "]", "I32",
                  false, false, "", tokenize_ms, 0.0, 0);

    res.prompt_tokens = static_cast<int>(prompt_tokens.size());
    const generation::ReplyRoom room = generation::replyRoom(req.max_new_tokens, res.prompt_tokens, static_cast<int>(kv_cache.maxSeqLen()));
    if (room.tokens <= 0) return doesNotFit(res, kv_cache.maxSeqLen());
    size_t prefix_common = 0;
    if (req.reuse_kv_prefix && kv_prefix_tokens && !kv_prefix_tokens->empty() &&
        prompt_tokens.size() > 1) {
        const size_t limit = std::min(kv_prefix_tokens->size(), prompt_tokens.size() - 1);
        while (prefix_common < limit &&
               (*kv_prefix_tokens)[prefix_common] == prompt_tokens[prefix_common]) {
            ++prefix_common;
        }
    }
    // Recurrent state cannot be rewound: only a pure extension of what was fed is reusable.
    if (can_resume && prefix_common > 0 &&
        (prefix_common != kv_prefix_tokens->size() || !can_resume(static_cast<uint32_t>(prefix_common)))) {
        prefix_common = 0;
    }
    if (prefix_common > 0) {
        kv_cache.truncate(static_cast<uint32_t>(prefix_common));
    } else {
        kv_cache.reset();
        if (kv_prefix_tokens) kv_prefix_tokens->clear();
    }

    hydroxl::SamplerParams sp;
    sp.temperature = req.temperature;
    sp.top_k = (req.top_k > 0) ? req.top_k : 40;
    sp.top_p = req.top_p;
    sp.seed = req.seed;
    sp.repeat_penalty = (req.repeat_penalty > 1.0f) ? req.repeat_penalty : 1.0f;
    hydroxl::HydroXLSampler sampler(sp);

    const bool use_gpu_greedy = can_gpu_greedy_argmax &&
                                sp.temperature <= 0.0f &&
                                sp.repeat_penalty == 1.0f;
    const bool use_gpu_filter = can_gpu_greedy_argmax && !use_gpu_greedy &&
                                sample_filter != nullptr &&
                                (sp.temperature <= 0.0f || (sp.top_k > 0 && sp.top_k <= 256));
    if (sample_filter != nullptr) {
        sample_filter->enabled = use_gpu_filter;
        sample_filter->temperature = sp.temperature;
        sample_filter->repeat_penalty = sp.repeat_penalty;
        sample_filter->top_k = static_cast<uint32_t>(std::max(0, sp.top_k));
        sample_filter->recent_tokens = nullptr;
        sample_filter->n_recent = 0;
        sample_filter->clearOutputs();
    }

    generation::Deadline deadline(req.time_budget_ms);
    std::vector<float> logits;
    std::string err;
    uint32_t pos = static_cast<uint32_t>(prefix_common);
    uint32_t gpu_next_tok = 0;
    bool have_gpu_tok = false;
    const size_t new_prompt_len = prompt_tokens.size() - prefix_common;

    auto t_prefill_start = std::chrono::steady_clock::now();
    if (use_batch_prefill && new_prompt_len > 1) {
        if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
            if (kv_prefix_tokens) kv_prefix_tokens->clear();
            res.success = false;
            res.error = "Cancelled";
            res.finish_reason = generation::finish::kCancelled;
            return false;
        }
        std::vector<uint32_t> u_toks(new_prompt_len);
        for (size_t i = 0; i < new_prompt_len; ++i) {
            u_toks[i] = static_cast<uint32_t>(prompt_tokens[prefix_common + i]);
        }
        uint32_t* gptr = use_gpu_greedy ? &gpu_next_tok : nullptr;
        if (!fwd_batch(u_toks.data(), static_cast<uint32_t>(u_toks.size()),
                       static_cast<uint32_t>(prefix_common),
                       logits, err, true, gptr)) {
            if (kv_prefix_tokens) kv_prefix_tokens->clear();
            res.success = false;
            res.error = err == kGpuOutOfMemory ? err : "Batched prefill failed: " + err;
            res.finish_reason = generation::finish::kError;
            return false;
        }
        pos = static_cast<uint32_t>(prompt_tokens.size());
        have_gpu_tok = use_gpu_greedy;
    } else {
        for (size_t pi = prefix_common; pi < prompt_tokens.size(); ++pi) {
            if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
                if (kv_prefix_tokens) kv_prefix_tokens->clear();
                res.success = false;
                res.error = "Cancelled";
                res.finish_reason = generation::finish::kCancelled;
                return false;
            }
            if (deadline.expired()) {
                if (kv_prefix_tokens) kv_prefix_tokens->clear();
                res.success = true;
                res.finish_reason = generation::finish::kTimeBudget;
                return true;
            }
            const bool compute_logits = (pi + 1 == prompt_tokens.size());
            uint32_t* gptr = (compute_logits && use_gpu_greedy) ? &gpu_next_tok : nullptr;
            if (!fwd_tok(static_cast<uint32_t>(prompt_tokens[pi]), pos, logits, err,
                         compute_logits, gptr, "prefill")) {
                if (kv_prefix_tokens) kv_prefix_tokens->clear();
                res.success = false;
                res.error = err == kGpuOutOfMemory ? err : "Prefill failed: " + err;
                res.finish_reason = generation::finish::kError;
                return false;
            }
            if (compute_logits && use_gpu_greedy) have_gpu_tok = true;
            ++pos;
        }
    }
    if (req.reuse_kv_prefix && kv_prefix_tokens) {
        *kv_prefix_tokens = prompt_tokens;
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    res.prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    if (res.prompt_eval_ms > 0.0 && res.prompt_tokens > 0) {
        res.prompt_tokens_per_second = static_cast<float>(
            static_cast<double>(res.prompt_tokens) / (res.prompt_eval_ms / 1000.0));
    }

    std::vector<int> out_ids;
    std::vector<hydroxl::TokenID> recent_tokens;
    std::string out_text;
    std::string utf8_pending;
    const int max_new = room.tokens;

    std::vector<std::string> stop_texts = req.stop_sequences;
    const std::vector<hydroxl::TokenID> stop_tokens = stopTokens(tokenizer, stop_texts);
    generation::StopSequenceFilter stop_filter(std::move(stop_texts));
    std::string finish_reason = room.reason;
    bool stop_hit = false;

    auto t_gen_start = std::chrono::steady_clock::now();
    auto t_first_token = t_gen_start;
    bool recorded_first_token = false;
    bool cancelled = false;
    double cpu_sample_detok_ms = 0.0;
    int decode_steps = 0;
    std::vector<uint32_t> recent_u32;
    recent_u32.reserve(64);
    static const std::vector<hydroxl::TokenID> kEmptyPast;
    std::unique_ptr<hydroxl::SpeculativeDecoder> speculation;
    if (req.speculate && checker && !use_gpu_greedy && !use_gpu_filter) {
        speculation = std::make_unique<hydroxl::SpeculativeDecoder>(
            *checker, std::vector<uint32_t>(prompt_tokens.begin(), prompt_tokens.end()));
    }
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

        auto ts0 = std::chrono::steady_clock::now();
        hydroxl::TokenID next_tok = hydroxl::TOKEN_INVALID;
        if (have_gpu_tok) {
            next_tok = static_cast<hydroxl::TokenID>(gpu_next_tok);
            have_gpu_tok = false;
        } else if (use_gpu_filter && sample_filter->used_gpu_greedy) {
            next_tok = static_cast<hydroxl::TokenID>(sample_filter->greedy_token);
        } else if (use_gpu_filter && sample_filter->used_gpu_candidates) {
            next_tok = sampler.sampleCandidates(
                sample_filter->cand_vals,
                sample_filter->cand_idxs,
                sample_filter->cand_count);
        } else {
            const bool already_penalized = use_gpu_filter && sample_filter->repeat_penalty_applied_on_gpu;
            if (!already_penalized && sp.repeat_penalty != 1.0f) {
                collectRecentUniqueTokens(out_ids, recent_tokens);
            }
            next_tok = sampler.sample(
                logits.data(),
                static_cast<uint32_t>(logits.size()),
                already_penalized ? kEmptyPast : recent_tokens);
        }
        if (!recorded_first_token) {
            t_first_token = std::chrono::steady_clock::now();
            recorded_first_token = true;
        }

        const bool fed = static_cast<size_t>(i) < req.feed_token_ids.size();
        if (fed) next_tok = static_cast<hydroxl::TokenID>(req.feed_token_ids[static_cast<size_t>(i)]);
        if (next_tok == hydroxl::TOKEN_INVALID) {
            if (kv_prefix_tokens) kv_prefix_tokens->clear();
            return generationFailed(res, "the model returned no valid scores", out_ids, out_text);
        }
        const bool ends = !fed && tokenizer.isEndOfGeneration(next_tok);
        if (ends || (!fed && contains(stop_tokens, next_tok))) {
            cpu_sample_detok_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
            finish_reason = ends ? generation::finish::kEos : generation::finish::kStopSequence;
            break;
        }

        int tid = static_cast<int>(next_tok);
        out_ids.push_back(tid);
        std::string raw_piece = tokenizer.decodeTokenStreaming(next_tok, utf8_pending, true);
        std::string piece = stop_filter.feed(raw_piece, stop_hit);
        out_text += piece;
        cpu_sample_detok_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ts0).count();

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
            if (use_gpu_filter && sp.repeat_penalty > 1.0f) {
                collectRecentUniqueTokens(out_ids, recent_tokens);
                recent_u32.resize(recent_tokens.size());
                for (size_t ri = 0; ri < recent_tokens.size(); ++ri) {
                    recent_u32[ri] = static_cast<uint32_t>(recent_tokens[ri]);
                }
                sample_filter->recent_tokens = recent_u32.empty() ? nullptr : recent_u32.data();
                sample_filter->n_recent = static_cast<uint32_t>(recent_u32.size());
            } else if (use_gpu_filter) {
                sample_filter->recent_tokens = nullptr;
                sample_filter->n_recent = 0;
            }
            uint32_t* gptr = use_gpu_greedy ? &gpu_next_tok : nullptr;
            if (!(speculation ? speculation->step(static_cast<uint32_t>(next_tok), pos,
                                                  static_cast<uint32_t>(max_new - i - 2), logits, err)
                              : fwd_tok(static_cast<uint32_t>(next_tok), pos, logits, err, true, gptr, "decode"))) {
                if (kv_prefix_tokens) kv_prefix_tokens->clear();
                return generationFailed(res, err, out_ids, out_text);
            }
            if (use_gpu_greedy) have_gpu_tok = true;
            if (req.reuse_kv_prefix && kv_prefix_tokens) {
                kv_prefix_tokens->push_back(next_tok);
            }
            ++decode_steps;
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
    if (speculation) {
        std::string settle_err;
        if (!speculation->settle(settle_err) && kv_prefix_tokens) kv_prefix_tokens->clear();
        res.transparency.speculation = speculation->stats();
    }

    res.transparency.cpu_sampling_detok_ms = cpu_sample_detok_ms;
    recordAuditOp(&res.transparency, "sample_and_detokenize_cpu", "postprocess", backend_id, "cpu",
                  use_gpu_greedy ? "[1]" : "[vocab]", "[" + std::to_string(out_ids.size()) + "]",
                  use_gpu_greedy ? "U32" : "F32", false, false, "", cpu_sample_detok_ms, 0.0, 0);

    res.output_token_ids = out_ids;
    res.output_text = out_text;
    res.output_tokens = static_cast<int>(out_ids.size());
    res.finish_reason = finish_reason;
    res.generation_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    res.ttft_ms = recorded_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_prefill_start).count()
        : res.prompt_eval_ms;
    double gen_sec = std::chrono::duration<double>(t_gen_end - t_gen_start).count();
    if (decode_steps > 0 && gen_sec > 0.0) {
        res.tokens_per_second = static_cast<float>(static_cast<double>(decode_steps) / gen_sec);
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

template <typename ForwardFn>
bool runHydroXLStreamLoop(const std::string& backend_id,
                          bool gpu_used,
                          hydroxl::HydroXLTokenizer& tokenizer,
                          hydroxl::HydroXLKVCache& kv_cache,
                          const InferenceRequest& req,
                          StreamCallback cb,
                          InferenceResult& res,
                          ForwardFn&& fwd) {
    return runHydroXLStreamLoopEx(
        backend_id, gpu_used, false, false, tokenizer, kv_cache, req, std::move(cb), res,
        [&](uint32_t tok, uint32_t pos, std::vector<float>& logits, std::string& err,
            bool compute_logits, uint32_t*, const std::string&) {
            return fwd(tok, pos, logits, err, compute_logits);
        },
        [](const uint32_t*, uint32_t, uint32_t, std::vector<float>&, std::string& err, bool, uint32_t*) {
            err = "Batched forward unavailable";
            return false;
        });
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

    use_quant_gpu_ = false;
    unbatched_ = false;
    if (const char* u = std::getenv("HETEROACCEL_METAL_UNBATCHED")) {
        if (u[0] == '1') unbatched_ = true;
    }

    delta_.reset();  // reads the previous model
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

    init_mem_snap_ = agr::MemoryTelemetry::captureSystem();

    const auto& hp = model_->hparams();
    uint32_t max_seq = (n_ctx_ > 0)
                           ? std::min(hp.n_ctx_max, static_cast<uint32_t>(n_ctx_))
                           : std::min(hp.n_ctx_max, 2048u);
    if (max_seq == 0) max_seq = 512;

    if (const std::string gap = hydroxl::gpuGraphGap(hp, false, max_seq); !gap.empty() || (model_->shardCount() > 1 && !hp.hasRecurrentState())) {
        error = "hydroxl_metal cannot run '" + hp.arch_name + "': " +
                (gap.empty() ? std::string("split GGUF files") : gap) +
                " not implemented on this backend. Use hydroxl_cpu or a llama.cpp backend.";
        model_.reset();
        tokenizer_.reset();
        metal_ops_.shutdown();
        is_ready_ = false;
        return false;
    }

    if (hp.hasRecurrentState()) {
        if (!initialize_delta(max_seq, error)) {
            delta_.reset();
            model_.reset();
            tokenizer_.reset();
            kv_cache_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }
        model_path_ = model_path;
        kv_prefix_tokens_.clear();
        is_ready_ = true;
        return true;
    }

    if (model_->isQuantizedMmap()) {
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / std::max(1u, hp.n_heads));
        const uint64_t kv_est = 2ULL * hp.n_layers * hp.n_kv_heads * max_seq * hd * sizeof(uint16_t);
        uint64_t incore_bytes = 0;
        if (model_->mappedData() && model_->mappedSize() > 0) {
            incore_bytes = agr::MemoryTelemetry::inspectMappedRegion(
                               model_->mappedData(), model_->mappedSize()).resident_incore_bytes;
        }
        agr::ModelMemoryInputs mem_in;
        mem_in.file_size_bytes = model_->mappedSize() > 0 ? model_->mappedSize() : model_->memoryBytes();
        mem_in.quantized_mmap_virtual_bytes = model_->mappedSize();
        mem_in.uploaded_f32_bytes = static_cast<uint64_t>(model_->outputNorm().size()) * sizeof(float) +
                                    hp.n_layers * (static_cast<uint64_t>(hp.n_embd) * 4ULL * sizeof(float));
        mem_in.kv_cache_bytes = kv_est;
        mem_in.scratch_bytes = 96ULL * 1024ULL * 1024ULL;
        mem_in.active_weights_per_token_bytes = estimateActivePerTokenBytes(*model_);
        mem_in.already_incore_bytes = incore_bytes;
        mem_in.gpu_recommended_working_set_bytes = metal_ops_.recommendedMaxWorkingSetBytes();
        mem_in.unified_memory = metal_ops_.isUnifiedMemory();
        feasibility_ = agr::MemoryTelemetry::assessFeasibility(mem_in);

        if (!feasibility_.execution_feasible) {
            error = "Insufficient memory for safe Metal execution: " + feasibility_.warning_message;
            model_.reset();
            tokenizer_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }

        // Phase 38: Adaptive madvise residency policy driven by measured memory headroom
        model_->adviseResidency(feasibility_.full_residency_feasible);

        if (!kv_cache_->allocateExternal(hp.n_layers, hp.n_kv_heads, max_seq, hp.n_head_dim)) {
            error = "Failed to initialize GPU KV cache metadata";
            model_.reset();
            tokenizer_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }
        if (model_->mappedData() && model_->mappedSize() > 0) {
            if (!metal_ops_.registerMappedRegion(model_->mappedData(), model_->mappedSize())) {
                error = "Failed to bind zero-copy mmap region to Metal: " + metal_ops_.lastError();
                model_.reset();
                tokenizer_.reset();
                kv_cache_.reset();
                metal_ops_.shutdown();
                is_ready_ = false;
                return false;
            }
        }

        auto upF32 = [&](const std::string& name, const std::vector<float>& vec) -> bool {
            if (vec.empty()) return true;
            if (!metal_ops_.uploadTensor(name, vec.data(), static_cast<uint32_t>(vec.size()))) {
                error = "Failed to upload " + name + ": " + metal_ops_.lastError();
                return false;
            }
            return true;
        };
        auto upQ = [&](const std::string& name, const hydroxl::QuantTensorView& v) -> bool {
            if (!metal_ops_.uploadQuantTensor(name, v)) {
                error = "Failed to bind quantized tensor " + name + ": " + metal_ops_.lastError();
                return false;
            }
            return true;
        };

        if (!upF32("output_norm", model_->outputNorm()) ||
            !upQ("token_embd", model_->tokenEmbeddingView()) ||
            !upQ("output.weight", model_->lmHeadView())) {
            model_.reset();
            tokenizer_.reset();
            kv_cache_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }

        for (uint32_t l = 0; l < hp.n_layers; ++l) {
            const auto& w = model_->layer(l);
            const std::string pfx = "blk." + std::to_string(l) + ".";
            if (!upF32(pfx + "attn_norm", w.attn_norm) ||
                !upF32(pfx + "ffn_norm", w.ffn_norm) ||
                !upF32(pfx + "attn_q_norm", w.attn_q_norm) ||
                !upF32(pfx + "attn_k_norm", w.attn_k_norm) ||
                !upF32(pfx + "attn_q_bias", w.attn_q_bias) ||
                !upF32(pfx + "attn_k_bias", w.attn_k_bias) ||
                !upF32(pfx + "attn_v_bias", w.attn_v_bias) ||
                !upF32(pfx + "post_attn_norm", w.post_attn_norm) ||
                !upF32(pfx + "post_ffn_norm", w.post_ffn_norm) ||
                !upQ(pfx + "attn_q", w.attn_q_view) ||
                !upQ(pfx + "attn_k", w.attn_k_view) ||
                !upQ(pfx + "attn_v", w.attn_v_view) ||
                !upQ(pfx + "attn_output", w.attn_out_view)) {
                model_.reset();
                tokenizer_.reset();
                kv_cache_.reset();
                metal_ops_.shutdown();
                is_ready_ = false;
                return false;
            }
            if (hp.is_moe) {
                if (!upF32(pfx + "ffn_gate_inp", w.ffn_gate_inp) ||
                    !upQ(pfx + "ffn_gate_exps", w.ffn_gate_exps_view) ||
                    !upQ(pfx + "ffn_up_exps", w.ffn_up_exps_view) ||
                    !upQ(pfx + "ffn_down_exps", w.ffn_down_exps_view)) {
                    model_.reset();
                    tokenizer_.reset();
                    kv_cache_.reset();
                    metal_ops_.shutdown();
                    is_ready_ = false;
                    return false;
                }
            } else {
                if (!upQ(pfx + "ffn_gate", w.ffn_gate_view) ||
                    !upQ(pfx + "ffn_up", w.ffn_up_view) ||
                    !upQ(pfx + "ffn_down", w.ffn_down_view)) {
                    model_.reset();
                    tokenizer_.reset();
                    kv_cache_.reset();
                    metal_ops_.shutdown();
                    is_ready_ = false;
                    return false;
                }
            }
        }

        uint32_t batch_cap = unbatched_ ? 1u : std::max<uint32_t>(1u, feasibility_.recommended_prefill_batch);
        // With normal memory pressure and everything resident, prompts run in passes as large as the GPU gains from.
        if (!unbatched_ && feasibility_.recommended_prefill_batch >= 32u &&
            feasibility_.full_residency_feasible) {
            batch_cap = 64u;
            // Larger passes need more working memory. They must not cost the model its place in memory.
            const uint32_t larger = metal_ops_.preferredBatch(hp);
            mem_in.scratch_bytes += hydroxl::MetalTensorOps::batchScratchBytes(hp, larger);
            const auto with_larger = agr::MemoryTelemetry::assessFeasibility(mem_in);
            if (larger > batch_cap && with_larger.full_residency_feasible) {
                batch_cap = larger;
                feasibility_ = with_larger;
            }
        }
        if (!metal_ops_.prepareTransformerState(hp, max_seq, batch_cap, feasibility_.full_residency_feasible)) {
            error = "Failed to prepare Metal transformer state: " + metal_ops_.lastError();
            model_.reset();
            tokenizer_.reset();
            kv_cache_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }
        // M2.5 memory audit: all F32 norm/bias/router vectors are now resident
        // in Metal GPU buffers and never read on CPU by forwardTokenGpu/forwardBatchGpu.
        model_->releaseUploadedF32Weights();
        use_quant_gpu_ = true;
    } else {
        const uint32_t hd = (hp.n_head_dim > 0) ? hp.n_head_dim : (hp.n_embd / std::max(1u, hp.n_heads));
        agr::ModelMemoryInputs mem_in;
        mem_in.file_size_bytes = model_->memoryBytes();
        mem_in.uploaded_f32_bytes = model_->memoryBytes();
        mem_in.kv_cache_bytes = 2ULL * hp.n_layers * hp.n_kv_heads * max_seq * hd * sizeof(float);
        mem_in.scratch_bytes = 16ULL * 1024ULL * 1024ULL;
        mem_in.active_weights_per_token_bytes = model_->memoryBytes();
        mem_in.gpu_recommended_working_set_bytes = metal_ops_.recommendedMaxWorkingSetBytes();
        mem_in.unified_memory = metal_ops_.isUnifiedMemory();
        feasibility_ = agr::MemoryTelemetry::assessFeasibility(mem_in);

        if (!feasibility_.execution_feasible) {
            error = "Insufficient memory for safe execution: " + feasibility_.warning_message;
            model_.reset();
            tokenizer_.reset();
            metal_ops_.shutdown();
            is_ready_ = false;
            return false;
        }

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
    }

    model_path_ = model_path;
    kv_prefix_tokens_.clear();
    is_ready_ = true;
    return true;
}

bool HydroXLMetalEngineAdapter::initialize_delta(uint32_t max_seq, std::string& error) {
    const auto& hp = model_->hparams();
    // What the GPU holds besides experts: every other weight, the state, and working buffers.
    const uint64_t fixed = model_->mappedBytes() - model_->expertBytes() +
                           static_cast<uint64_t>(hp.n_layers) * hp.n_experts * hp.n_embd * 5ull / 4ull +
                           4ull * hp.kvLayers() * hp.n_kv_heads * hp.n_head_dim * max_seq + (128ull << 20);
    // Staying well below what the system recommends for the GPU keeps the machine responsive.
    const uint64_t limit = hydroxl::GatedDeltaMetal::workingSetLimit() / 100 * 85;
    const uint64_t room = limit > fixed ? limit - fixed : 0;
    const uint64_t budget = std::min<uint64_t>({expertBudget(fixed), room, model_->expertBytes() + model_->expertBytes() / 8 + (64ull << 20)});
    delta_ = std::make_unique<hydroxl::GatedDeltaMetal>();
    if (!delta_->init(*model_, max_seq, budget, error)) {
        error = "hydroxl_metal cannot run '" + hp.arch_name + "': " + error + ". Use hydroxl_cpu.";
        return false;
    }
    if (!kv_cache_->allocateExternal(hp.kvLayers(), hp.n_kv_heads, max_seq, hp.n_head_dim)) {
        error = "Failed to initialize GPU KV cache metadata";
        return false;
    }
    model_->releaseUploadedF32Weights();
    feasibility_ = agr::ModelExecutionFeasibility();
    feasibility_.file_size_bytes = model_->mappedBytes();
    feasibility_.quantized_mmap_virtual_bytes = model_->mappedBytes();
    feasibility_.minimum_execution_bytes = delta_->gpuBytes();
    feasibility_.full_residency_working_set_bytes = delta_->gpuBytes() + model_->expertBytes();
    feasibility_.host_available_bytes = agr::MemoryTelemetry::captureSystem().available_reclaimable_bytes;
    feasibility_.gpu_recommended_working_set_bytes = hydroxl::GatedDeltaMetal::workingSetLimit();
    feasibility_.unified_memory = true;
    feasibility_.loadable = feasibility_.execution_feasible = true;
    feasibility_.full_residency_feasible = budget >= model_->expertBytes();
    feasibility_.recommended_prefill_batch = delta_->maxBatch();
    return true;
}

bool HydroXLMetalEngineAdapter::run_delta(const InferenceRequest& req, StreamCallback cb, InferenceResult& res) {
    hydroxl::ExpertCache& experts = *model_->expertCache();
    const auto sys_before = agr::MemoryTelemetry::captureSystem();
    hydroxl::GatedDeltaMetal::Stats prefill;
    hydroxl::ExpertCacheStats prefill_experts;
    bool decoding = false;
    delta_->resetStats();
    experts.resetStats();
    const auto startDecoding = [&] {
        if (decoding) return;
        decoding = true;
        prefill = delta_->stats();
        prefill_experts = experts.stats();
        delta_->resetStats();
        experts.resetStats();
    };
    hydroxl::SpeculativeDecoder::Model checker;
    checker.vocab = model_->hparams().vocab_size;
    checker.max_seq = kv_cache_->maxSeqLen();
    checker.max_pass = std::min(hydroxl::GatedDeltaMetal::kMaxEvery, delta_->maxBatch());
    checker.run = [&](const uint32_t* toks, uint32_t n, uint32_t p, bool every, std::vector<float>& lg, std::string& e) {
        startDecoding();
        return delta_->run(toks, n, p, lg, true, e, every);
    };
    checker.truncate = [this](uint32_t p) { kv_cache_->truncate(p); };
    checker.save = [this](std::string& e) { return delta_->save(e); };
    checker.restore = [this](std::string& e) { return delta_->restore(e); };
    const bool ok = runHydroXLStreamLoopEx(
        "hydroxl_metal", true, /*use_batch_prefill=*/true, /*can_gpu_greedy_argmax=*/false,
        *tokenizer_, *kv_cache_, req, std::move(cb), res,
        [&](uint32_t tok, uint32_t p, std::vector<float>& lg, std::string& e, bool cl, uint32_t*, const std::string& stage) {
            if (stage == "decode") startDecoding();
            return delta_->run(&tok, 1, p, lg, cl, e);
        },
        [&](const uint32_t* toks, uint32_t n, uint32_t sp, std::vector<float>& lg, std::string& e, bool cl, uint32_t*) {
            for (uint32_t i = 0; i < n;) {
                if (req.cancel_flag && req.cancel_flag->load(std::memory_order_acquire)) {
                    e = "Cancelled";
                    return false;
                }
                const uint32_t k = std::min(delta_->maxBatch(), n - i);
                if (!delta_->run(toks + i, k, sp + i, lg, cl && i + k == n, e)) return false;
                i += k;
            }
            return true;
        },
        &kv_prefix_tokens_, nullptr, [this](uint32_t pos) { return delta_->nextPosition() == pos; }, &checker);
    startDecoding();

    const auto decode = delta_->stats();
    auto& t = res.transparency;
    t.expert_prefill = prefill_experts;
    t.expert_decode = experts.stats();
    t.pipeline_mode = delta_->sharedSignalling() ? "batched_prefill+single_cb_decode+cpu_expert_selection"
                                                 : "command_buffer_per_layer+cpu_expert_selection";
    if (!delta_->fallbackReason().empty()) {
        t.fallback_count += 1;
        t.fallback_reasons.push_back(delta_->fallbackReason());
    }
    t.gpu_memory_recoveries = prefill.memory_recoveries + decode.memory_recoveries;
    t.op_timing_mode = "batched_command_buffer_hw_timestamps";
    t.command_buffers_submitted += prefill.command_buffers + decode.command_buffers;
    t.gpu_kernel_dispatches += prefill.dispatches + decode.dispatches;
    t.gpu_op_calls += prefill.dispatches + decode.dispatches;
    t.cpu_op_calls += prefill.cpu_ops + decode.cpu_ops;
    t.prefill_gpu_hardware_ms += prefill.gpu_ms;
    t.decode_gpu_hardware_ms += decode.gpu_ms;
    t.gpu_hardware_ms += prefill.gpu_ms + decode.gpu_ms;
    t.host_encode_and_sync_overhead_ms += prefill.encode_ms + decode.encode_ms;
    t.cpu_expert_selection_ms = decode.serve_ms;
    t.prefill_batched = res.prompt_tokens > 1;
    t.prefill_batch_size_used = std::max(1u, std::min(delta_->maxBatch(), static_cast<uint32_t>(std::max(1, res.prompt_tokens))));
    t.metal_memory.mapped_model_virtual_bytes = model_->mappedBytes();
    t.metal_memory.scratch_allocated_bytes = delta_->gpuBytes();
    t.metal_memory.metal_driver_allocated_bytes = delta_->gpuBytes() + t.expert_decode.resident_bytes;
    t.metal_memory.metal_recommended_max_working_set_bytes = feasibility_.gpu_recommended_working_set_bytes;
    hydroxl::OpExecutionRecord rec;
    rec.op_name = "expert_selection";
    rec.stage = "decode";
    rec.selected_backend = "hydroxl_metal";
    rec.actual_backend = "cpu";
    rec.call_count = decode.handoffs;
    rec.execution_ms = decode.serve_ms;
    rec.kernel_reason = "The CPU picks the experts from the GPU's router scores and loads missing ones from disk";
    t.op_records.push_back(rec);
    rec.op_name = "all_layers";
    rec.actual_backend = "metal_gpu";
    rec.call_count = decode.tokens;
    rec.dispatch_count = decode.dispatches;
    rec.execution_ms = decode.gpu_ms;
    rec.executed_on_gpu = true;
    rec.kernel_reason = "Recurrence, attention, router, experts, shared expert and output projection; includes waiting for experts";
    t.op_records.push_back(rec);
    t.sys_mem_before = sys_before;
    t.sys_mem_after = agr::MemoryTelemetry::captureSystem();
    t.proc_mem_after = agr::MemoryTelemetry::captureProcess();
    t.feasibility = feasibility_;
    res.peak_memory_bytes = static_cast<size_t>(delta_->gpuBytes() + t.expert_decode.resident_bytes);
    return ok;
}

void HydroXLMetalEngineAdapter::reset_kv_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    kv_prefix_tokens_.clear();
    if (kv_cache_) kv_cache_->reset();
}

template <class Pass>
bool HydroXLMetalEngineAdapter::withRoomOnGpu(Pass&& pass) {
    constexpr int kRetries = 3;
    for (int attempt = 0;; ++attempt) {
        if (pass()) {
            memory_recoveries_ += attempt > 0;
            return true;
        }
        if (!metal_ops_.ranOutOfMemory() || attempt == kRetries) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(250 << attempt));
    }
}

bool HydroXLMetalEngineAdapter::forward_token(uint32_t token_id, uint32_t pos,
                                              std::vector<float>& logits,
                                              std::string& err,
                                              bool compute_logits,
                                              uint32_t* greedy_token_out,
                                              hydroxl::ExecutionTransparencyReport* trace_out,
                                              hydroxl::GpuSampleFilter* sample_filter,
                                              bool greedy_continues) {
    if (!model_ || !kv_cache_) {
        err = "Model or KV cache not ready";
        return false;
    }
    if (use_quant_gpu_) {
        if (compute_logits && greedy_token_out == nullptr && logits.size() != model_->hparams().vocab_size) {
            logits.resize(model_->hparams().vocab_size);
        }
        if (!withRoomOnGpu([&] {
                return metal_ops_.forwardTokenGpu(*model_, token_id, pos,
                                                  (compute_logits && greedy_token_out == nullptr) ? logits.data() : nullptr,
                                                  compute_logits, !unbatched_, greedy_token_out, sample_filter,
                                                  greedy_continues);
            })) {
            err = metal_ops_.lastError();
            return false;
        }
        return true;
    }
    return forwardTokenWithOps(metal_ops_, *model_, *kv_cache_, scratch_,
                               token_id, pos, logits, err, compute_logits,
                               /*gpu_geglu=*/true, trace_out,
                               (pos == 0) ? "prefill" : "decode");
}

bool HydroXLMetalEngineAdapter::forward_batch(const uint32_t* token_ids, uint32_t n_tokens,
                                              uint32_t start_pos, std::vector<float>& logits,
                                              std::string& err, bool compute_logits,
                                              uint32_t* greedy_token_out,
                                              hydroxl::GpuSampleFilter* sample_filter) {
    if (!model_ || !kv_cache_ || !use_quant_gpu_) {
        err = "forward_batch requires quantized mmap Metal mode";
        return false;
    }
    if (compute_logits && greedy_token_out == nullptr && logits.size() != model_->hparams().vocab_size) {
        logits.resize(model_->hparams().vocab_size);
    }
    if (!withRoomOnGpu([&] {
            return metal_ops_.forwardBatchGpu(*model_, token_ids, n_tokens, start_pos,
                                              (compute_logits && greedy_token_out == nullptr) ? logits.data() : nullptr,
                                              compute_logits, greedy_token_out, sample_filter);
        })) {
        err = metal_ops_.lastError();
        return false;
    }
    return true;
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
    if (delta_) return run_delta(req, std::move(cb), res);
    metal_ops_.setOpTraceEnabled(req.collect_op_trace);
    metal_ops_.resetTelemetry();
    memory_recoveries_ = 0;
    const auto sys_before = agr::MemoryTelemetry::captureSystem();

    const bool use_batch = use_quant_gpu_ && !unbatched_ && metal_ops_.maxBatchLen() > 1u;
    const bool can_greedy_argmax = use_quant_gpu_ && (model_->hparams().final_logit_softcap <= 0.0f);
    hydroxl::GpuSampleFilter sample_filter;

    bool ok = runHydroXLStreamLoopEx(
        "hydroxl_metal", true, use_batch, can_greedy_argmax,
        *tokenizer_, *kv_cache_, req, std::move(cb), res,
        [&](uint32_t tok, uint32_t p, std::vector<float>& lg, std::string& e,
            bool cl, uint32_t* greedy_out, const std::string& phase) {
            // The reply's last token is chosen but never fed, so the last position fed is two before its end.
            const int64_t last_fed = static_cast<int64_t>(res.prompt_tokens) - 2 +
                generation::replyRoom(req.max_new_tokens, res.prompt_tokens, static_cast<int>(kv_cache_->maxSeqLen())).tokens;
            const bool continues = phase == "decode" && static_cast<int64_t>(p) < last_fed && req.feed_token_ids.empty();
            return forward_token(tok, p, lg, e, cl, greedy_out,
                                 use_quant_gpu_ ? nullptr : &res.transparency,
                                 sample_filter.enabled ? &sample_filter : nullptr, continues);
        },
        [this, &sample_filter](const uint32_t* toks, uint32_t n, uint32_t sp, std::vector<float>& lg,
                               std::string& e, bool cl, uint32_t* greedy_out) {
            return forward_batch(toks, n, sp, lg, e, cl, greedy_out,
                                 sample_filter.enabled ? &sample_filter : nullptr);
        },
        &kv_prefix_tokens_,
        &sample_filter);
    metal_ops_.finishAhead();

    metal_ops_.consumeTelemetry(res.transparency);
    res.transparency.gpu_memory_recoveries = memory_recoveries_;
    res.transparency.sys_mem_before = sys_before;
    res.transparency.sys_mem_after  = agr::MemoryTelemetry::captureSystem();
    res.transparency.proc_mem_after = agr::MemoryTelemetry::captureProcess();
    res.transparency.feasibility    = feasibility_;
    if (!use_quant_gpu_) {
        res.transparency.pipeline_mode = "hybrid_f32_metal_matvec_with_cpu_attention";
    }
    metal_ops_.setOpTraceEnabled(false);

    res.peak_memory_bytes = metal_ops_.memoryUsedBytes();
    return ok;
}

void HydroXLMetalEngineAdapter::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    kv_prefix_tokens_.clear();
    delta_.reset();  // reads the model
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

int HydroXLMetalEngineAdapter::context_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && kv_cache_ ? static_cast<int>(kv_cache_->maxSeqLen()) : 0;
}

int HydroXLMetalEngineAdapter::count_tokens(const std::string& text, bool parse_special) const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && tokenizer_ ? static_cast<int>(tokenizer_->encode(text, tokenizer_->addsBos(), parse_special).size()) : -1;
}

std::string HydroXLMetalEngineAdapter::loaded_model_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return is_ready_ && model_ && !model_->files().empty() ? model_->files().front() : std::string();
}

} // namespace orchestration
} // namespace agr
