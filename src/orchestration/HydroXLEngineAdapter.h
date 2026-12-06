// src/orchestration/HydroXLEngineAdapter.h
// Phase 21: Native HydroXL adapters implementing IInferenceEngine

#pragma once

#include "orchestration/IInferenceEngine.h"
#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLTokenizer.h"
#include "hydroxl/HydroXLKVCache.h"
#include "hydroxl/HydroXLForwardPass.h"
#include "hydroxl/HydroXLSampler.h"
#include "hydroxl/VulkanTensorOps.h"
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
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;

private:
    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    std::unique_ptr<hydroxl::HydroXLForwardPass> forward_pass_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
    std::string model_path_;
};

class HydroXLVulkanEngineAdapter : public IInferenceEngine {
public:
    HydroXLVulkanEngineAdapter();
    ~HydroXLVulkanEngineAdapter() override;

    bool initialize(const std::string& model_path, std::string& error) override;
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;

private:
    bool forward_token(uint32_t token_id, uint32_t pos, std::vector<float>& logits, std::string& err, bool compute_logits = true);

    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    hydroxl::VulkanTensorOps                     vk_ops_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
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
    InferenceResult run(const InferenceRequest& req) override;
    bool run_stream(const InferenceRequest& req,
                    StreamCallback cb,
                    InferenceResult& result_out) override;
    bool supports_streaming() const override { return true; }
    void shutdown() override;
    std::string backend_id() const override;
    bool is_ready() const override;

    std::string device_name() const { return metal_ops_.deviceName(); }
    int device_index() const { return device_index_; }
    size_t gpu_memory_used_bytes() const { return metal_ops_.memoryUsedBytes(); }

private:
    bool forward_token(uint32_t token_id, uint32_t pos, std::vector<float>& logits,
                       std::string& err, bool compute_logits = true);

    int                                          device_index_ = 0;
    std::unique_ptr<hydroxl::HydroXLModel>       model_;
    std::unique_ptr<hydroxl::HydroXLTokenizer>   tokenizer_;
    std::unique_ptr<hydroxl::HydroXLKVCache>     kv_cache_;
    hydroxl::MetalTensorOps                      metal_ops_;

    mutable std::mutex mu_;
    bool is_ready_ = false;
    std::string model_path_;

    HydroXLScratch scratch_;
};

} // namespace orchestration
} // namespace agr
