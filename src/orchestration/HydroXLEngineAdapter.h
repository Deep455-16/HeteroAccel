// src/orchestration/HydroXLEngineAdapter.h
// Phase 21: Native HydroXL adapters implementing IInferenceEngine

#pragma once

#include "orchestration/IInferenceEngine.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLSampler.h"
#include "hydroxl/VulkanTensorOps.h"
#include "hydroxl/GatedDeltaMetal.h"
#include "hydroxl/MetalTensorOps.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace agr {
namespace orchestration {

class HydroXLCpuEngineAdapter : public IInferenceEngine {
public:
    HydroXLCpuEngineAdapter();
    ~HydroXLCpuEngineAdapter() override;

    bool initialize(const std::string& model_path, std::string& error) override;
    void set_context_size(int n_ctx) override { n_ctx_ = n_ctx; }
    void reset_kv_cache() override;
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;
    std::string loaded_model_path() const override;
    int context_size() const override;
    int count_tokens(const std::string& text, bool parse_special) const override;

private:
    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    std::unique_ptr<hydroxl::HydroXLForwardPass> forward_pass_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
    int n_ctx_ = 2048;
    std::string model_path_;
    std::vector<hydroxl::TokenID> kv_prefix_tokens_;
};

class HydroXLVulkanEngineAdapter : public IInferenceEngine {
public:
    HydroXLVulkanEngineAdapter();
    ~HydroXLVulkanEngineAdapter() override;

    bool initialize(const std::string& model_path, std::string& error) override;
    void set_context_size(int n_ctx) override { n_ctx_ = n_ctx; }
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;
    std::string loaded_model_path() const override;
    int context_size() const override;
    int count_tokens(const std::string& text, bool parse_special) const override;

private:
    bool forward_token(uint32_t token_id, uint32_t pos, std::vector<float>& logits, std::string& err, bool compute_logits = true);

    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    hydroxl::VulkanTensorOps                     vk_ops_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
    int n_ctx_ = 2048;
    std::string model_path_;

    std::vector<float> hidden_;
    std::vector<float> normed_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_buf_;
    std::vector<float> up_buf_;
    std::vector<float> ffn_buf_;
    std::vector<float> ffn_out_;
    std::vector<float> attn_scores_;
};

struct HydroXLScratch {
    std::vector<float> hidden_;
    std::vector<float> normed_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_buf_;
    std::vector<float> up_buf_;
    std::vector<float> ffn_buf_;
    std::vector<float> ffn_out_;
    std::vector<float> attn_scores_;

    void resize(uint32_t n_embd, uint32_t n_heads, uint32_t n_kv,
                uint32_t head_dim, uint32_t n_ff, uint32_t max_seq) {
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
    }
};

class HydroXLMetalEngineAdapter : public IInferenceEngine {
public:
    explicit HydroXLMetalEngineAdapter(int device_index = 0);
    ~HydroXLMetalEngineAdapter() override;

    bool initialize(const std::string& model_path, std::string& error) override;
    void set_context_size(int n_ctx) override { n_ctx_ = n_ctx; }
    void reset_kv_cache() override;
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;
    std::string loaded_model_path() const override;
    int context_size() const override;
    int count_tokens(const std::string& text, bool parse_special) const override;

    std::string device_name() const { return metal_ops_.deviceName(); }
    int device_index() const { return device_index_; }
    size_t gpu_memory_used_bytes() const { return metal_ops_.memoryUsedBytes(); }
    const agr::ModelExecutionFeasibility& feasibility() const { return feasibility_; }

private:
    bool initialize_delta(uint32_t max_seq, std::string& error);
    /// Runs a pass of metal_ops_. If the GPU is out of memory, which can pass, waits a little and tries again.
    template <class Pass> bool withRoomOnGpu(Pass&& pass);
    bool run_delta(const InferenceRequest& req, StreamCallback cb, InferenceResult& res);
    bool forward_token(uint32_t token_id, uint32_t pos, std::vector<float>& logits,
                       std::string& err, bool compute_logits = true,
                       uint32_t* greedy_token_out = nullptr,
                       hydroxl::ExecutionTransparencyReport* trace_out = nullptr,
                       hydroxl::GpuSampleFilter* sample_filter = nullptr,
                       bool greedy_continues = false);
    bool forward_batch(const uint32_t* token_ids, uint32_t n_tokens, uint32_t start_pos,
                       std::vector<float>& logits, std::string& err,
                       bool compute_logits = true, uint32_t* greedy_token_out = nullptr,
                       hydroxl::GpuSampleFilter* sample_filter = nullptr);

    int                                          device_index_ = 0;
    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    hydroxl::MetalTensorOps                      metal_ops_;
    std::unique_ptr<hydroxl::GatedDeltaMetal>    delta_;      ///< Runs Gated DeltaNet hybrids instead of metal_ops_
    uint64_t                                     memory_recoveries_ = 0;  ///< Of metal_ops_ during the current run
    agr::ModelExecutionFeasibility               feasibility_;
    agr::SystemMemorySnapshot                    init_mem_snap_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
    int n_ctx_ = 2048;
    bool use_quant_gpu_ = false;
    bool unbatched_ = false;
    std::string model_path_;
    std::vector<hydroxl::TokenID> kv_prefix_tokens_;

    HydroXLScratch scratch_;
};

} // namespace orchestration
} // namespace agr
