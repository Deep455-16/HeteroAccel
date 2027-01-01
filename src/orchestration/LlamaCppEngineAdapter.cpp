// src/orchestration/LlamaCppEngineAdapter.cpp
#include "orchestration/LlamaCppEngineAdapter.h"
#include "compat/ModelValidator.h"
#include "generation/GenerationBudget.h"
#include "hardware/MemoryTelemetry.h"

#include <algorithm>

namespace agr {
namespace orchestration {

LlamaCppEngineAdapter::LlamaCppEngineAdapter(std::string backend_id, std::string preference, int device_index)
    : backend_id_(std::move(backend_id)), preference_(std::move(preference)), device_index_(device_index) {}

LlamaCppEngineAdapter::~LlamaCppEngineAdapter() { shutdown(); }

bool LlamaCppEngineAdapter::initialize(const std::string& model_path, std::string& error) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ready_) return true;

    // Phase 34: header-only validation. Only file-level errors (bad magic,
    // truncation, ...) block llama.cpp; HydroXL-specific verdicts do not apply.
    if (std::string pre = compat::preflightError(model_path, /*hydroxl=*/false); !pre.empty()) {
        error = pre;
        return false;
    }

    LlmConfig cfg;
    cfg.model_path         = model_path;
    cfg.backend_preference = preference_;
    cfg.gpu_device_index   = device_index_;
    cfg.tensor_split       = tensor_split_;
    cfg.n_gpu_layers       = (preference_ == "cpu") ? 0 : 999;   // offload every layer
    cfg.n_ctx              = n_ctx_;
    cfg.capture_first_logits = capture_logits_;

    auto eng = std::make_unique<LlamaCppEngine>();
    if (!eng->initialize(cfg)) {
        error = "llama.cpp (" + preference_ + ") initialization failed: " + eng->lastError();
        return false;
    }

    if (preference_ != "cpu" && eng->gpuLayersActual() <= 0) {
        error = "llama.cpp loaded the model but offloaded no layers to the " + preference_ +
                " device; refusing to report a GPU backend that is not doing the work";
        eng->shutdown();
        return false;
    }

    device_name_ = eng->activeDeviceName();
    dev_total_   = eng->deviceTotalBytes();
    dev_free_    = eng->deviceFreeBytes();
    gpu_layers_  = eng->gpuLayersActual();
    engine_      = std::move(eng);
    model_path_  = model_path;
    ready_       = true;
    return true;
}

InferenceResult LlamaCppEngineAdapter::run(const InferenceRequest& req) {
    InferenceResult out;
    run_stream(req, nullptr, out);
    return out;
}

bool LlamaCppEngineAdapter::run_stream(const InferenceRequest& req,
                                       StreamCallback cb,
                                       InferenceResult& result_out) {
    std::lock_guard<std::mutex> lk(mu_);
    result_out = InferenceResult();
    result_out.backend_used = backend_id_;
    if (!ready_ || !engine_) {
        result_out.error = "llama.cpp adapter is not initialized";
        return false;
    }

    engine_->setGeneration(req.max_new_tokens != 0 ? req.max_new_tokens : 16, req.temperature, req.seed);
    engine_->setBudget(req.time_budget_ms, req.stop_sequences);
    engine_->setParseSpecial(req.parse_special);
    engine_->setRepeatPenalty(req.repeat_penalty);
    if (cb) {
        engine_->setStreamCallback(cb);
    } else {
        engine_->setStreamCallback(nullptr);
    }

    const SystemMemorySnapshot sys_before = MemoryTelemetry::captureSystem();
    LlmResult r = !req.prompt_token_ids.empty()
                      ? engine_->inferTokens(req.prompt_token_ids, req.cancel_flag)
                      : engine_->infer(req.prompt.empty() ? "The capital of France is" : req.prompt, req.cancel_flag);
    const SystemMemorySnapshot sys_after = MemoryTelemetry::captureSystem();
    const ProcessMemorySnapshot proc_after = MemoryTelemetry::captureProcess();
    last_logits_ = r.first_token_logits;

    result_out.success           = r.success;
    result_out.error             = r.error;
    result_out.output_text       = r.output;
    result_out.output_token_ids  = r.output_token_ids;
    result_out.prompt_tokens     = r.prompt_tokens;
    result_out.output_tokens     = static_cast<int>(r.output_token_ids.size());
    result_out.prompt_eval_ms    = r.prompt_eval_ms;
    result_out.generation_ms     = r.generation_ms;
    result_out.ttft_ms           = r.prompt_eval_ms + (r.output_token_ids.empty() ? 0.0 : (r.generation_ms / static_cast<double>(r.output_token_ids.size())));
    result_out.tokens_per_second = static_cast<float>(r.tokens_per_sec);
    result_out.prompt_tokens_per_second = (r.prompt_eval_ms > 0.0 && r.prompt_tokens > 0)
        ? static_cast<float>(static_cast<double>(r.prompt_tokens) / (r.prompt_eval_ms / 1000.0))
        : 0.0f;
    result_out.finish_reason     = r.finish_reason;
    result_out.gpu_used          = (r.backend == "CUDA" || r.backend == "Vulkan" || r.backend == "Metal");
    if (r.device_total_bytes > 0) {
        // Device-resident bytes in use after load (weights + KV + compute buffers).
        result_out.peak_memory_bytes = r.device_total_bytes > r.device_free_bytes
                                           ? r.device_total_bytes - r.device_free_bytes : 0;
    }

    {
        auto& tr = result_out.transparency;
        tr.pipeline_mode = "llama.cpp_ggml_" + r.backend;
        tr.op_timing_mode = "llama_synchronize_wall";
        tr.prefill_batched = true;
        tr.prefill_batch_size_used = static_cast<uint32_t>(std::max(1, engine_->contextSize()));
        tr.sys_mem_before = sys_before;
        tr.sys_mem_after = sys_after;
        tr.proc_mem_after = proc_after;
        tr.gpu_op_calls = result_out.gpu_used ? static_cast<uint64_t>(std::max(0, r.gpu_layers_actual)) : 0ULL;
        tr.cpu_op_calls = result_out.gpu_used ? 1ULL : static_cast<uint64_t>(result_out.prompt_tokens + result_out.output_tokens);
        tr.metal_memory.mapped_model_resident_bytes = proc_after.file_backed_resident_bytes;
        tr.metal_memory.metal_recommended_max_working_set_bytes = r.device_total_bytes;

        hydroxl::OpExecutionRecord pre;
        pre.op_name = "llama_decode_prompt_prefill";
        pre.stage = "prefill";
        pre.selected_backend = backend_id_;
        pre.actual_backend = result_out.gpu_used ? (r.backend + "_ggml") : "cpu";
        pre.input_shape = "[B=" + std::to_string(result_out.prompt_tokens) + "]";
        pre.output_shape = "[logits]";
        pre.dtype = "gguf_mixed";
        pre.call_count = 1;
        pre.execution_ms = r.prompt_eval_ms;
        pre.executed_on_gpu = result_out.gpu_used;
        tr.op_records.push_back(std::move(pre));

        hydroxl::OpExecutionRecord dec;
        dec.op_name = "llama_decode_autoregressive";
        dec.stage = "decode";
        dec.selected_backend = backend_id_;
        dec.actual_backend = result_out.gpu_used ? (r.backend + "_ggml") : "cpu";
        dec.input_shape = "[B=1]";
        dec.output_shape = "[steps=" + std::to_string(result_out.output_tokens) + "]";
        dec.dtype = "gguf_mixed";
        dec.call_count = static_cast<uint64_t>(std::max(0, result_out.output_tokens));
        dec.execution_ms = r.generation_ms;
        dec.executed_on_gpu = result_out.gpu_used;
        tr.op_records.push_back(std::move(dec));
    }
    return result_out.success;
}

void LlamaCppEngineAdapter::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (engine_) {
        engine_->shutdown();
        engine_.reset();
    }
    ready_ = false;
}

bool LlamaCppEngineAdapter::is_ready() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_;
}

std::string LlamaCppEngineAdapter::loaded_model_path() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_ ? model_path_ : std::string();
}

int LlamaCppEngineAdapter::context_size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_ && engine_ ? engine_->contextSize() : 0;
}

int LlamaCppEngineAdapter::count_tokens(const std::string& text, bool parse_special) const {
    std::lock_guard<std::mutex> lk(mu_);
    return ready_ && engine_ ? engine_->countTokens(text, parse_special) : -1;
}

std::string LlamaCppEngineAdapter::device_name() const { std::lock_guard<std::mutex> lk(mu_); return device_name_; }
size_t LlamaCppEngineAdapter::device_total_bytes() const { std::lock_guard<std::mutex> lk(mu_); return dev_total_; }
size_t LlamaCppEngineAdapter::device_free_bytes() const { std::lock_guard<std::mutex> lk(mu_); return dev_free_; }
int LlamaCppEngineAdapter::gpu_layers() const { std::lock_guard<std::mutex> lk(mu_); return gpu_layers_; }

} // namespace orchestration
} // namespace agr
