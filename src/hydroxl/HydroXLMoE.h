// src/hydroxl/HydroXLMoE.h
// Weight-format dispatch and mixture-of-experts kernels shared by every CPU graph.

#pragma once

#include "hydroxl/HydroXLModel.h"

#include <cstdint>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

/// out = W x, reading W from the F32 copy when present, else the quantized view.
bool matvec_auto(const std::vector<float>& f32, const QuantTensorView& view, uint32_t slice,
                 const float* x, float* out, uint32_t m_rows, uint32_t k_cols) noexcept;

/// Batched matvec_auto: X is [batch, k_cols], out is [batch, m_rows].
bool matmul_auto(const std::vector<float>& f32, const QuantTensorView& view, uint32_t slice,
                 const float* X, float* out, uint32_t batch, uint32_t m_rows, uint32_t k_cols) noexcept;

/// Routing decision of the last token in a batch, for debug tracing.
struct MoeRouting {
    std::vector<float>    probs;    ///< [n_experts]
    std::vector<uint32_t> experts;  ///< [k_used]
    std::vector<float>    weights;  ///< [k_used]
};

/// Full MoE FFN (router, top-k experts, optional shared expert) for `count` tokens.
/// Tokens are grouped by expert so each active expert's weights are streamed once.
/// Fails only when the model pages its experts and one cannot be read.
bool moe_ffn_batch(const ModelHParams& hp, const TransformerLayerWeights& w, const float* x,
                   uint32_t count, float* out, std::string& error, MoeRouting* last_routing = nullptr);

/// Guess which experts layer `next` will select and let its cache start reading them. `hidden` is the
/// residual stream [count, n_embd] on entry to the FFN of the layer before it, which is close to
/// what `next` will see. No effect unless experts are paged, and never on results.
void moe_prefetch(const ModelHParams& hp, const TransformerLayerWeights& next, const float* hidden, uint32_t count);

/// Add the shared expert's output to `out`; no-op when the model has none.
void moe_add_shared_expert(const ModelHParams& hp, const TransformerLayerWeights& w, const float* x,
                           uint32_t count, float* out);

} // namespace hydroxl
} // namespace agr
