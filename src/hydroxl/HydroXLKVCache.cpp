// src/hydroxl/HydroXLKVCache.cpp
// Phase 17: KV cache implementation.

#include "hydroxl/HydroXLKVCache.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace agr {
namespace hydroxl {

bool HydroXLKVCache::allocate(uint32_t n_layers, uint32_t n_kv_heads,
                               uint32_t max_seq_len, uint32_t head_dim) {
    if (n_layers == 0 || n_kv_heads == 0 || max_seq_len == 0 || head_dim == 0)
        return false;

    // Safety: reject combinations that would exceed ~4 GB
    uint64_t per_layer_floats = static_cast<uint64_t>(n_kv_heads) * max_seq_len * head_dim;
    uint64_t total_bytes = static_cast<uint64_t>(n_layers) * 2 * per_layer_floats * 4;
    if (total_bytes > (static_cast<uint64_t>(4) << 30)) return false;

    n_layers_    = n_layers;
    n_kv_heads_  = n_kv_heads;
    max_seq_len_ = max_seq_len;
    head_dim_    = head_dim;
    seq_len_     = 0;
    written_     = 0;

    size_t per_layer = static_cast<size_t>(per_layer_floats);
    try {
        k_data_.assign(n_layers, std::vector<float>(per_layer, 0.0f));
        v_data_.assign(n_layers, std::vector<float>(per_layer, 0.0f));
    } catch (const std::bad_alloc&) {
        allocated_ = false;
        return false;
    }

    allocated_ = true;
    return true;
}

bool HydroXLKVCache::allocateExternal(uint32_t n_layers, uint32_t n_kv_heads,
                                      uint32_t max_seq_len, uint32_t head_dim) {
    if (n_layers == 0 || n_kv_heads == 0 || max_seq_len == 0 || head_dim == 0)
        return false;
    k_data_.clear();
    v_data_.clear();
    n_layers_    = n_layers;
    n_kv_heads_  = n_kv_heads;
    max_seq_len_ = max_seq_len;
    head_dim_    = head_dim;
    seq_len_     = 0;
    allocated_   = true;
    return true;
}

size_t HydroXLKVCache::memoryBytes() const {
    if (!allocated_) return 0;
    size_t per_layer = static_cast<size_t>(n_kv_heads_) * max_seq_len_ * head_dim_;
    return 2 * n_layers_ * per_layer * sizeof(float);
}

void HydroXLKVCache::reset() {
    seq_len_ = 0;
    // Zero what was written (preserves allocation). The rest of a large context was never touched.
    const size_t row = static_cast<size_t>(max_seq_len_) * head_dim_;
    const auto used = static_cast<std::ptrdiff_t>(static_cast<size_t>(written_) * head_dim_);
    for (auto* data : {&k_data_, &v_data_}) {
        for (auto& v : *data) {
            for (size_t at = 0; at < v.size(); at += row) std::fill_n(v.begin() + static_cast<std::ptrdiff_t>(at), used, 0.0f);
        }
    }
    written_ = 0;
}

void HydroXLKVCache::truncate(uint32_t new_len) {
    if (new_len < seq_len_) {
        seq_len_ = new_len;
    }
}

bool HydroXLKVCache::writeKV(uint32_t layer, uint32_t pos,
                              const float* k_vec, const float* v_vec) {
    if (!allocated_)                    return false;
    if (layer >= n_layers_)             return false;
    if (pos >= max_seq_len_)            return false;
    if (!k_vec || !v_vec)              return false;

    for (uint32_t h = 0; h < n_kv_heads_; ++h) {
        size_t dst_off = (static_cast<size_t>(h) * max_seq_len_ + pos) * head_dim_;
        size_t src_off = static_cast<size_t>(h) * head_dim_;
        if (dst_off + head_dim_ > k_data_[layer].size()) return false;
        std::memcpy(k_data_[layer].data() + dst_off, k_vec + src_off, head_dim_ * sizeof(float));
        std::memcpy(v_data_[layer].data() + dst_off, v_vec + src_off, head_dim_ * sizeof(float));
    }
    if (pos + 1u > seq_len_) {
        seq_len_ = pos + 1u;
    }
    written_ = std::max(written_, pos + 1u);
    return true;
}

bool HydroXLKVCache::advanceSeq() {
    if (!allocated_ || seq_len_ >= max_seq_len_) return false;
    ++seq_len_;
    return true;
}

const float* HydroXLKVCache::kLayer(uint32_t layer) const {
    if (!allocated_ || layer >= n_layers_) return nullptr;
    return k_data_[layer].data();
}

const float* HydroXLKVCache::vLayer(uint32_t layer) const {
    if (!allocated_ || layer >= n_layers_) return nullptr;
    return v_data_[layer].data();
}

} // namespace hydroxl
} // namespace agr
