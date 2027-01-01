// src/hydroxl/HydroXLModel.h
// Phase 17 / Phase 27: Loaded model weights for HydroXL.
//
// HydroXLModel holds the dequantized FLOAT32 weight tensors for a transformer
// model loaded from a GGUF file (Llama/Llama 3, Mistral, Qwen2/Qwen2.5, Phi-3,
// Gemma, Gemma 2). It owns the weight buffers.
//
// All tensors are stored as flat std::vector<float> after dequantization.
// Standard GGUF tensor names:
//   token_embd.weight                 : [vocab_size, n_embd]
//   output_norm.weight                : [n_embd]
//   output.weight                     : [vocab_size, n_embd]  (LM head, or tied to token_embd)
//   blk.{l}.attn_norm.weight          : [n_embd]
//   blk.{l}.ffn_norm.weight           : [n_embd]
//   blk.{l}.post_attention_norm.weight: [n_embd]              (Gemma 2)
//   blk.{l}.post_ffw_norm.weight      : [n_embd]              (Gemma 2)
//   blk.{l}.attn_q.weight             : [n_heads*head_dim, n_embd]
//   blk.{l}.attn_k.weight             : [n_kv_heads*head_dim, n_embd]
//   blk.{l}.attn_v.weight             : [n_kv_heads*head_dim, n_embd]
//   blk.{l}.attn_qkv.weight           : [(n_heads + 2*n_kv_heads)*head_dim, n_embd] (Phi-3 fused, split on load)
//   blk.{l}.attn_output.weight        : [n_embd, n_heads*head_dim]
//   blk.{l}.ffn_gate.weight           : [n_ff, n_embd]
//   blk.{l}.ffn_up.weight             : [n_ff, n_embd] (or [2*n_ff, n_embd] fused in Phi-3, split on load)
//   blk.{l}.ffn_down.weight           : [n_embd, n_ff]
//   blk.{l}.attn_q/k/v.bias           : optional QKV biases (Qwen2, Phi-3)

#pragma once

#include "hydroxl/HydroXLTypes.h"
#include "hydroxl/GGUFLoader.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace agr {
namespace hydroxl {

/// Zero-copy read-only view into a quantized 2D or 3D GGUF weight tensor
/// backed by the file's memory mapping.
struct QuantTensorView {
    const uint8_t* data        = nullptr;
    uint64_t       file_offset = 0;   ///< Byte offset from start of GGUF file
    uint64_t       n_bytes     = 0;   ///< Total raw byte size
    uint64_t       row_bytes   = 0;   ///< Bytes per output row (cols / bs * bb)
    uint64_t       slice_bytes = 0;   ///< Bytes per 2D matrix slice (rows * row_bytes)
    uint32_t       rows        = 0;   ///< dim[1] (output rows per slice)
    uint32_t       cols        = 0;   ///< dim[0] (inner reduction dim)
    uint32_t       shard       = 0;   ///< Split-GGUF file that file_offset refers to
    uint32_t       n_slices    = 1;   ///< 1 for 2D weights, n_experts for 3D *_exps weights
    GGMLType       type        = GGMLType::UNKNOWN;

    /// Ask the system to read one slice in large blocks. Without this, first use costs one small
    /// synchronous read per page. Correctness never depends on it.
    void prefetchSlice(uint32_t slice) const noexcept;

    bool isValid() const noexcept {
        return data != nullptr && rows > 0 && cols > 0 && n_slices > 0 &&
               row_bytes > 0 && is_quant_type_supported(type);
    }

    const uint8_t* sliceData(uint32_t slice = 0) const noexcept {
        if (!data || slice >= n_slices) return nullptr;
        return data + static_cast<size_t>(slice) * slice_bytes;
    }

    uint64_t sliceFileOffset(uint32_t slice = 0) const noexcept {
        return file_offset + static_cast<uint64_t>(slice) * slice_bytes;
    }

    QuantTensorView rowSlice(uint32_t start_row, uint32_t count) const noexcept {
        QuantTensorView sub = *this;
        if (!data || start_row + count > rows) {
            sub.data = nullptr;
            sub.rows = 0;
            sub.n_bytes = 0;
            return sub;
        }
        const uint64_t byte_delta = static_cast<uint64_t>(start_row) * row_bytes;
        sub.data        = data + byte_delta;
        sub.file_offset = file_offset + byte_delta;
        sub.rows        = count;
        sub.slice_bytes = static_cast<uint64_t>(count) * row_bytes;
        sub.n_bytes     = sub.slice_bytes;
        sub.n_slices    = 1;
        return sub;
    }
};

class ExpertCache;
class MmapRegion;

struct Qwen2LayerWeights {
    std::vector<float> attn_norm;       ///< [n_embd]
    std::vector<float> ffn_norm;        ///< [n_embd]
    std::vector<float> post_attn_norm;  ///< [n_embd] (Gemma 2 post-attention RMSNorm, optional)
    std::vector<float> post_ffn_norm;   ///< [n_embd] (Gemma 2 post-FFN RMSNorm, optional)
    std::vector<float> attn_q_norm;     ///< [head_dim] (Qwen3 / Qwen3-MoE per-head Q RMSNorm, optional)
    std::vector<float> attn_k_norm;     ///< [head_dim] (Qwen3 / Qwen3-MoE per-head K RMSNorm, optional)

    // Dense or small-model F32 tensors (empty in quantized_mmap mode)
    std::vector<float> attn_q;          ///< [n_heads*head_dim, n_embd]  row-major
    std::vector<float> attn_k;          ///< [n_kv_heads*head_dim, n_embd]
    std::vector<float> attn_v;          ///< [n_kv_heads*head_dim, n_embd]
    std::vector<float> attn_out;        ///< [n_embd, n_heads*head_dim]

    std::vector<float> attn_q_bias;     ///< [n_heads*head_dim]   (may be empty)
    std::vector<float> attn_k_bias;     ///< [n_kv_heads*head_dim]
    std::vector<float> attn_v_bias;     ///< [n_kv_heads*head_dim]

    std::vector<float> ffn_gate;        ///< [n_ff, n_embd]
    std::vector<float> ffn_up;          ///< [n_ff, n_embd]
    std::vector<float> ffn_down;        ///< [n_embd, n_ff]

    // MoE router weight [n_experts, n_embd] (always F32 — tiny ~1 MB/layer)
    std::vector<float> ffn_gate_inp;

    // Shared expert (F32 copies only in small-model mode)
    std::vector<float> shexp_gate, shexp_up; ///< [n_ff_shexp, n_embd]
    std::vector<float> shexp_down;           ///< [n_embd, n_ff_shexp]
    std::vector<float> shexp_gate_inp;       ///< [n_embd] sigmoid gate, optional
    ExpertCache* expert_cache = nullptr;  ///< Set when the model exceeds memory: read experts through it
    uint32_t     index = 0;               ///< This layer's number
    std::vector<uint8_t> router_q8;       ///< ffn_gate_inp as Q8_0, for predicting only
    QuantTensorView shexp_gate_view, shexp_up_view, shexp_down_view;

    // Gated DeltaNet layer (qwen3next recurrent layers; attn_* stay empty)
    std::vector<float> gdn_qkv, gdn_gate, gdn_ba, gdn_out;
    QuantTensorView gdn_qkv_view, gdn_gate_view, gdn_ba_view, gdn_out_view;
    std::vector<float> gdn_conv;  ///< [channels, conv width]
    std::vector<float> gdn_a, gdn_dt; ///< [v_heads] decay rate (negative) and bias
    std::vector<float> gdn_norm;  ///< [head_dim]

    // Zero-copy quantized mmap views (populated whenever file is memory-mapped)
    QuantTensorView attn_q_view;
    QuantTensorView attn_k_view;
    QuantTensorView attn_v_view;
    QuantTensorView attn_out_view;
    QuantTensorView ffn_gate_view;
    QuantTensorView ffn_up_view;
    QuantTensorView ffn_down_view;
    QuantTensorView ffn_gate_exps_view; ///< [n_embd, n_ff_exp, n_experts]
    QuantTensorView ffn_up_exps_view;   ///< [n_embd, n_ff_exp, n_experts]
    QuantTensorView ffn_down_exps_view; ///< [n_ff_exp, n_embd, n_experts]

    bool isComplete(bool is_moe = false, bool recurrent = false) const {
        const bool norms_ok = !attn_norm.empty() && !ffn_norm.empty();
        const bool attn_ok  = recurrent
                            ? (gdn_qkv_view.isValid() && gdn_gate_view.isValid() && gdn_ba_view.isValid() &&
                               gdn_out_view.isValid() && !gdn_conv.empty() && !gdn_a.empty() &&
                               !gdn_dt.empty() && !gdn_norm.empty())
                            : (!attn_q.empty() || attn_q_view.isValid()) &&
                              (!attn_k.empty() || attn_k_view.isValid()) &&
                              (!attn_v.empty() || attn_v_view.isValid()) &&
                              (!attn_out.empty() || attn_out_view.isValid());
        if (!norms_ok || !attn_ok) return false;
        if (is_moe) {
            return !ffn_gate_inp.empty() &&
                   ffn_gate_exps_view.isValid() &&
                   ffn_up_exps_view.isValid() &&
                   ffn_down_exps_view.isValid();
        }
        return (!ffn_gate.empty() || ffn_gate_view.isValid()) &&
               (!ffn_up.empty()   || ffn_up_view.isValid())   &&
               (!ffn_down.empty() || ffn_down_view.isValid());
    }
};

using TransformerLayerWeights = Qwen2LayerWeights;

class HydroXLModel {
public:
    HydroXLModel();
    ~HydroXLModel();

    // Non-copyable (large weight tensors), movable
    HydroXLModel(const HydroXLModel&) = delete;
    HydroXLModel& operator=(const HydroXLModel&) = delete;
    HydroXLModel(HydroXLModel&&) noexcept;
    HydroXLModel& operator=(HydroXLModel&&) noexcept;

    /// Load weights from a GGUF file.
    /// Small/dense models keep dequantized FP32 vectors for full compatibility;
    /// large (>=128 MiB), MoE, or prefer_quantized_mmap=true models keep 2D/3D
    /// weights quantized in a zero-copy mmap region.
    bool load(const std::string& path, bool prefer_quantized_mmap = false);

    bool isLoaded() const { return loaded_; }
    /// The files that were opened, in order: one per part of a split model.
    const std::vector<std::string>& files() const { return shard_paths_; }
    bool isQuantizedMmap() const { return quantized_mmap_; }

    const Qwen2HParams&          hparams() const { return hparams_; }
    const std::vector<float>&    tokenEmbedding() const { return tok_embd_; }
    const QuantTensorView&       tokenEmbeddingView() const { return tok_embd_view_; }
    const std::vector<float>&    outputNorm()    const { return output_norm_; }
    const std::vector<float>&    lmHead()        const { return lm_head_tied_ ? tok_embd_ : lm_head_; }
    const QuantTensorView&       lmHeadView()    const { return lm_head_tied_ ? tok_embd_view_ : lm_head_view_; }
    bool                         isLmHeadTied()  const { return lm_head_tied_; }
    const Qwen2LayerWeights&     layer(uint32_t l) const { return layers_.at(l); }

    /// Look up one token embedding row into out_embd[0..n_embd-1].
    /// Works identically in both FP32 and zero-copy quantized mmap modes.
    bool embedToken(uint32_t token_id, float* out_embd) const noexcept;

    /// Mapped file base pointer and size (for zero-copy Metal buffer wrapping).
    /// Covers the first shard only; callers must check shardCount() == 1.
    const uint8_t* mappedData() const noexcept;
    size_t         mappedSize() const noexcept;
    uint32_t       shardCount() const noexcept { return static_cast<uint32_t>(mmaps_.size()); }
    void           adviseResidency(bool full_prefetch) const noexcept;
    /// Bytes of all mapped shards.
    uint64_t       mappedBytes() const noexcept;
    /// Bytes of all expert tensors.
    uint64_t       expertBytes() const noexcept;
    /// For mixture-of-experts models larger than memory: read everything that every token needs
    /// now, and hold at most `budget_bytes` of experts in a cache of their own. On failure the
    /// model still works, with experts paged in by the system.
    bool           enableExpertPaging(uint64_t budget_bytes, std::string& error);
    ExpertCache*   expertCache() const noexcept { return expert_cache_.get(); }

    const std::string& path()      const { return path_; }
    std::string        lastError() const { return last_error_; }

    // Memory footprint of resident host weights + mapped file (bytes)
    size_t memoryBytes() const { return memory_bytes_; }

    /// Phase 35/36: After uploading layer weights to GPU buffers, release
    /// duplicate host-side F32 layer copies while retaining needed metadata.
    void releaseUploadedGpuWeights();

    /// M2.5 memory audit: In zero-copy quantized GPU mode, release duplicate
    /// CPU-side F32 norm/bias/router copies after Metal upload completes.
    /// Returns the number of bytes freed from host vectors.
    size_t releaseUploadedF32Weights();

private:
    bool loadHParams(GGUFLoader& gguf);
    bool loadGatedDeltaLayer(GGUFLoader& gguf, const std::string& prefix, Qwen2LayerWeights& w);
    bool loadTensor(GGUFLoader& gguf, const std::string& name,
                    uint64_t expected_elems, std::vector<float>& out);
    bool mapQuantView(GGUFLoader& gguf, const std::string& name,
                      uint32_t expected_rows, uint32_t expected_cols,
                      uint32_t expected_slices, QuantTensorView& out);

    std::string path_;
    bool loaded_ = false;
    bool quantized_mmap_ = false;
    bool lm_head_tied_ = false;
    std::vector<std::shared_ptr<MmapRegion>> mmaps_;  ///< one per GGUF shard
    std::vector<std::string> shard_paths_;
    std::vector<uint8_t> raw_buf_;
    std::unique_ptr<ExpertCache> expert_cache_;

    Qwen2HParams hparams_;
    std::vector<float> tok_embd_;     ///< [vocab_size * n_embd] (dense/small mode)
    std::vector<float> output_norm_;  ///< [n_embd]
    std::vector<float> lm_head_;      ///< [vocab_size * n_embd] (dense/small mode)

    QuantTensorView tok_embd_view_;
    QuantTensorView lm_head_view_;

    std::vector<Qwen2LayerWeights> layers_;

    size_t memory_bytes_ = 0;
    mutable std::string last_error_;
};

} // namespace hydroxl
} // namespace agr
