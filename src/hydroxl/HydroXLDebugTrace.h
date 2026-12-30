// src/hydroxl/HydroXLDebugTrace.h
// Phase 39.1: Optional, zero-default-overhead numerical stage-tracing and
// reference-comparison instrumentation for HydroXL forward passes.
//
// Captures compact statistical summaries (shape, dtype, min, max, mean, stddev,
// L2 norm, NaN/Inf counts, first <=8 values, and optional top-k entries) rather
// than dumping multi-megabyte raw activation tensors. When disabled (the default),
// callers incur only a single null-pointer branch per stage.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

struct TopKEntry {
    uint32_t index = 0;
    float    value = 0.0f;
};

struct StageTensorSummary {
    std::string            stage_name;
    int32_t                layer = -1;       ///< -1 for non-layer tensors (embed, final_norm, logits)
    uint32_t               pos = 0;
    std::string            tensor_name;
    std::vector<uint32_t>  dims;
    std::string            dtype;
    uint64_t               count = 0;
    float                  min_val = 0.0f;
    float                  max_val = 0.0f;
    double                 mean = 0.0;
    double                 stddev = 0.0;
    double                 l2_norm = 0.0;
    uint64_t               nan_count = 0;
    uint64_t               inf_count = 0;
    std::vector<float>     head_values;      ///< First up to 8 values for deterministic spot checks
    std::vector<TopKEntry> top_k;            ///< Optional top-k (router probs, experts, final logits)
};

struct TensorDiffMetrics {
    uint64_t count = 0;
    double   max_abs_diff = 0.0;
    double   mean_abs_diff = 0.0;
    double   rms_diff = 0.0;
    double   max_rel_error = 0.0;
    double   cosine_similarity = 1.0;
    uint64_t nan_or_inf_count = 0;
    uint32_t max_diff_index = 0;
};

class HydroXLDebugTrace {
public:
    bool enabled = false;
    bool trace_all_layers = false;
    uint32_t max_head_values = 8;
    uint32_t top_k_count = 8;
    std::vector<uint32_t> traced_layers; ///< Empty => {0, n_layers/2, n_layers-1}

    std::vector<uint32_t> input_token_ids;
    std::vector<StageTensorSummary> stages;
    uint32_t selected_next_token = 0;
    bool     has_selected_next_token = false;

    void clear();

    bool shouldTraceLayer(uint32_t layer_idx, uint32_t n_layers) const noexcept;

    void recordInputTokens(const uint32_t* tokens, uint32_t count);
    void recordFloatStage(const std::string& stage_name,
                          int32_t layer,
                          uint32_t pos,
                          const std::string& tensor_name,
                          const std::vector<uint32_t>& dims,
                          const float* data,
                          size_t count,
                          bool capture_top_k = false);
    void recordExpertSelection(int32_t layer,
                               uint32_t pos,
                               const uint32_t* expert_ids,
                               const float* expert_weights,
                               uint32_t k_used);
    void recordSelectedToken(uint32_t token_id, float logit_value, uint32_t pos);

    static StageTensorSummary summarizeFloatTensor(const std::string& stage_name,
                                                   int32_t layer,
                                                   uint32_t pos,
                                                   const std::string& tensor_name,
                                                   const std::vector<uint32_t>& dims,
                                                   const float* data,
                                                   size_t count,
                                                   uint32_t max_head = 8,
                                                   uint32_t top_k = 0);

    static StageTensorSummary summarizeIntTokens(const std::string& stage_name,
                                                 const uint32_t* tokens,
                                                 uint32_t count);

    static TensorDiffMetrics compareFloatTensors(const float* actual,
                                                 const float* reference,
                                                 size_t n);

    const StageTensorSummary* findStage(const std::string& stage_name, int32_t layer = -1) const noexcept;

    std::string toJson() const;
    std::string toTextReport() const;
};

} // namespace hydroxl
} // namespace agr
