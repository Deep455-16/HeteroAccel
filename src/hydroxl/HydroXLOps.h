// src/hydroxl/HydroXLOps.h
// Phase 17 / Phase 27: Native transformer operators for HydroXL.
//
// All operators work on FLOAT32 data (post-dequantization).
//
// Supported architectures: Llama/Llama 3, Mistral, Qwen2/Qwen2.5, Phi-3, Gemma, Gemma 2
//   - RMSNorm with epsilon
//   - GEMM: mat-vec product (weight [out, in] × input [in]) → output [out]
//   - Embedding lookup
//   - RoPE (both NEOX split-half and NORM interleaved-pair variants, partial rope_dim)
//   - SiLU / SwiGLU FFN: silu(gate) * up
//   - GELU / GeGLU FFN: gelu(gate) * up (Gemma / Gemma 2)
//   - Tanh logit softcapping (Gemma 2 attention & final logits)
//   - Softmax (causal masked, optional sliding window)
//   - Causal attention (multi-head, grouped-query)
//   - Residual add (in-place)

#pragma once

#include "hydroxl/HydroXLTypes.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace agr {
namespace hydroxl {

/// RMS normalisation: out[i] = x[i] / rms(x) * weight[i]
/// x and out may alias. weight is the learned norm weights (size n).
bool rms_norm(const float* x, const float* weight, float* out,
              uint32_t n, float eps) noexcept;

/// Matrix-vector product: out[m] = A[m,k] * x[k]  (BLAS sgemv variant)
/// A is row-major [m_rows × k_cols], x is [k_cols], out is [m_rows].
bool matvec(const float* A, const float* x, float* out,
            uint32_t m_rows, uint32_t k_cols) noexcept;

/// Quantized row-major matrix-vector product using mmap/raw GGML blocks directly.
bool matvec_quant(GGMLType type, const uint8_t* raw_rows,
                  const float* x, float* out,
                  uint32_t m_rows, uint32_t k_cols,
                  uint64_t row_bytes = 0) noexcept;

/// Phase 39: Batched F32 matrix multiply:
/// out[b, m] = sum_k A[m, k] * X[b, k], where A is [m_rows x k_cols],
/// X is [batch x k_cols], out is [batch x m_rows].
bool matmul(const float* A, const float* X, float* out,
            uint32_t batch, uint32_t m_rows, uint32_t k_cols) noexcept;

/// One of several matrices that are multiplied with the same input.
struct SharedInputMatrix {
    GGMLType type;
    const uint8_t* rows;
    uint64_t row_bytes;
    uint32_t n_rows;
    float* out;  ///< [batch, n_rows]
};

/// matmul_quant() for all `n` matrices at once: the input is converted once, and there is one parallel loop, because
/// starting one costs as much as a small matrix. For single tokens and whole batches. Returns false without computing
/// anything if the batch size or one of the matrices needs another path.
bool matmul_quant_shared(const SharedInputMatrix* m, uint32_t n, const float* X, uint32_t batch, uint32_t k_cols) noexcept;

/// Phase 39: Batched quantized matrix multiply:
/// out[b, m] = dot(dequant(A_row[m]), X[b]), pre-quantizing X to Q8_K/Q8_0 once
/// and reusing each weight row across up to 4 tokens per pass.
bool matmul_quant(GGMLType type, const uint8_t* raw_rows,
                  const float* X, float* out,
                  uint32_t batch, uint32_t m_rows, uint32_t k_cols,
                  uint64_t row_bytes = 0) noexcept;

/// Phase 39: Dispatch `total` independent work items across HydroXL's tuned worker pool.
/// Runs on the calling thread alone while the pool is busy. `few` leaves a fifth of the threads asleep: single tokens wait
/// for memory more than for arithmetic, and all threads at once only get in each other's way there.
void hydroxl_parallel_for(uint32_t total, uint32_t chunk,
                          void (*fn)(uint32_t begin, uint32_t end, void* ctx),
                          void* ctx, bool few = false) noexcept;

/// Phase 39: Active thread count (including calling thread) used by HydroXL's CPU pool.
uint32_t hydroxl_cpu_thread_count() noexcept;

/// fn(begin, end) for parts of [0, total), on all threads. Every part but the last is a multiple of `step`.
template <typename Fn>
void hydroxl_parallel_rows(uint32_t total, Fn&& fn, uint32_t step = 1, bool few = false) {
    const uint32_t parts = (hydroxl_cpu_thread_count() > 0 ? hydroxl_cpu_thread_count() : 1u) * 4u;
    const uint32_t chunk = (total / parts + step - 1u) / step * step;
    hydroxl_parallel_for(total, chunk > step ? chunk : step,
                         [](uint32_t b, uint32_t e, void* p) { (*static_cast<const std::remove_reference_t<Fn>*>(p))(b, e); },
                         const_cast<void*>(static_cast<const void*>(&fn)), few);
}

/// Prompt tokens the CPU reads per pass. In larger passes every expert gets more tokens at once and is read from memory or
/// disk less often. Measured with 32 to 512 tokens on an M5 Pro: 512 was the fastest from 512 tokens on, for 30B and 80B.
inline constexpr uint32_t kCpuPromptBatch = 512;

/// Phase 39: Batched causal GQA attention for `batch` consecutive positions starting at `pos_start`.
/// Q is [batch, n_heads * head_dim], out is [batch, n_heads * head_dim].
bool causal_attention_batch(const float* q_batch,
                            const float* k_cache,
                            const float* v_cache,
                            float* out_batch,
                            uint32_t pos_start,
                            uint32_t batch,
                            uint32_t n_heads,
                            uint32_t n_kv_heads,
                            uint32_t head_dim,
                            uint32_t max_seq_len,
                            float scale,
                            float attn_logit_softcap = 0.0f,
                            uint32_t sliding_window = 0) noexcept;

/// Per-head RMSNorm (Qwen3 / Qwen3-MoE): applies RMSNorm of size head_dim
/// to each of n_heads contiguous slices in x using shared weight[0..head_dim).
bool per_head_rms_norm(float* x, const float* weight,
                       uint32_t n_heads, uint32_t head_dim, float eps) noexcept;

/// Embedding lookup: dst[0..n_embd-1] = table[token_id * n_embd .. (token_id+1)*n_embd - 1]
bool embed_lookup(const float* table, uint32_t token_id,
                  uint32_t vocab_size, uint32_t n_embd,
                  float* dst) noexcept;

/// In-place RoPE for a single token at position pos (NEOX split-half default).
bool rope_apply(float* q, uint32_t n_heads,
                float* k, uint32_t n_kv_heads,
                uint32_t head_dim, uint32_t pos,
                float freq_base, float freq_scale) noexcept;

/// Extended in-place RoPE supporting both NEOX (split-half) and NORM (interleaved)
/// styles as well as partial rotary dimensions (rope_dim <= head_dim).
bool rope_apply_ext(float* q, uint32_t n_heads,
                    float* k, uint32_t n_kv_heads,
                    uint32_t head_dim, uint32_t rope_dim,
                    uint32_t pos,
                    float freq_base, float freq_scale,
                    bool neox_style,
                    const float* freq_factors = nullptr) noexcept;

/// SiLU: out[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
void silu_inplace(float* x, uint32_t n) noexcept;

/// SwiGLU combine: out[i] = silu(gate[i]) * up[i]
void swiglu(const float* gate, const float* up, float* out, uint32_t n) noexcept;

/// GeGLU combine (Gemma / Gemma 2): out[i] = gelu(gate[i]) * up[i]
void geglu(const float* gate, const float* up, float* out, uint32_t n) noexcept;

/// In-place tanh logit softcapping (Gemma 2): x[i] = tanh(x[i] / cap) * cap
void softcap_inplace(float* x, uint32_t n, float cap) noexcept;

/// Residual add: a[i] += b[i]
void residual_add(float* a, const float* b, uint32_t n) noexcept;

/// Softmax in-place over x[0..n-1].
void softmax_inplace(float* x, uint32_t n) noexcept;

/// Causal self-attention for a single query token at position pos.
bool causal_attention(const float* q,
                      const float* k_cache,
                      const float* v_cache,
                      float* out,
                      uint32_t seq_len,
                      uint32_t n_heads,
                      uint32_t n_kv_heads,
                      uint32_t head_dim,
                      uint32_t max_seq_len,
                      float scale,
                      float* scratch_scores = nullptr,
                      float attn_logit_softcap = 0.0f,
                      uint32_t sliding_window = 0) noexcept;

} // namespace hydroxl
} // namespace agr
