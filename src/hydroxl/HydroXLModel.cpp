// src/hydroxl/HydroXLModel.cpp
// Phase 17 / Phase 27: Universal model weight loader and dequantizer for HydroXL.

#include "hydroxl/HydroXLModel.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/HydroXLOps.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#ifdef ERROR
#undef ERROR
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace agr {
namespace hydroxl {

class MmapRegion {
public:
    MmapRegion() = default;
    ~MmapRegion() { close(); }

    MmapRegion(const MmapRegion&) = delete;
    MmapRegion& operator=(const MmapRegion&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
#if defined(_WIN32)
        int needed = MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
        std::wstring wpath(needed > 0 ? needed : 0, L'\0');
        if (needed > 0) {
            MultiByteToWideChar(CP_UTF8, 0, path.data(), static_cast<int>(path.size()), &wpath[0], needed);
        }
        file_handle_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_handle_ == INVALID_HANDLE_VALUE) {
            err = "CreateFileW failed for mmap: " + path;
            file_handle_ = nullptr;
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(file_handle_, &sz) || sz.QuadPart <= 0) {
            err = "GetFileSizeEx failed for mmap: " + path;
            close();
            return false;
        }
        size_ = static_cast<size_t>(sz.QuadPart);
        map_handle_ = CreateFileMappingW(file_handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!map_handle_) {
            err = "CreateFileMappingW failed for mmap: " + path;
            close();
            return false;
        }
        data_ = static_cast<const uint8_t*>(MapViewOfFile(map_handle_, FILE_MAP_READ, 0, 0, 0));
        if (!data_) {
            err = "MapViewOfFile failed for mmap: " + path;
            close();
            return false;
        }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "open() failed for mmap: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            err = "fstat() failed for mmap: " + path;
            close();
            return false;
        }
        size_ = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (ptr == MAP_FAILED) {
            err = "mmap() failed for " + path;
            close();
            return false;
        }
        data_ = static_cast<const uint8_t*>(ptr);
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (data_) {
            UnmapViewOfFile(data_);
            data_ = nullptr;
        }
        if (map_handle_) {
            CloseHandle(map_handle_);
            map_handle_ = nullptr;
        }
        if (file_handle_) {
            CloseHandle(file_handle_);
            file_handle_ = nullptr;
        }
#else
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size_ = 0;
    }

    const uint8_t* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }

    void adviseForResidency(bool full_prefetch) const noexcept {
#if !defined(_WIN32)
        if (!data_ || size_ == 0) return;
        const int advice = full_prefetch ? POSIX_MADV_WILLNEED : POSIX_MADV_RANDOM;
        (void)::posix_madvise(const_cast<uint8_t*>(data_), size_, advice);
#else
        (void)full_prefetch;
#endif
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_handle_ = nullptr;
    HANDLE map_handle_  = nullptr;
#else
    int fd_ = -1;
#endif
};

HydroXLModel::HydroXLModel() = default;
HydroXLModel::~HydroXLModel() = default;
HydroXLModel::HydroXLModel(HydroXLModel&&) noexcept = default;
HydroXLModel& HydroXLModel::operator=(HydroXLModel&&) noexcept = default;

const uint8_t* HydroXLModel::mappedData() const noexcept {
    return mmap_ ? mmap_->data() : nullptr;
}

size_t HydroXLModel::mappedSize() const noexcept {
    return mmap_ ? mmap_->size() : 0;
}

void HydroXLModel::adviseResidency(bool full_prefetch) const noexcept {
    if (mmap_) {
        mmap_->adviseForResidency(full_prefetch);
    }
}

bool HydroXLModel::embedToken(uint32_t token_id, float* out_embd) const noexcept {
    if (!out_embd || token_id >= hparams_.vocab_size || hparams_.n_embd == 0) return false;
    if (!tok_embd_.empty()) {
        return embed_lookup(tok_embd_.data(), token_id,
                            hparams_.vocab_size, hparams_.n_embd, out_embd);
    }
    if (!tok_embd_view_.isValid() || token_id >= tok_embd_view_.rows) return false;
    const uint8_t* row_ptr = tok_embd_view_.data +
                             static_cast<size_t>(token_id) * tok_embd_view_.row_bytes;
    return dequant_row(tok_embd_view_.type, row_ptr, out_embd, hparams_.n_embd);
}

// ---------------------------------------------------------------------------
// Load hyperparameters from GGUF metadata
// ---------------------------------------------------------------------------
bool HydroXLModel::loadHParams(GGUFLoader& gguf) {
    hparams_ = Qwen2HParams{};

    std::string raw_arch = gguf.kvString("general.architecture", "");
    std::string arch = raw_arch.empty() ? "qwen2" : raw_arch;

    ModelArch parsed_arch = parse_model_arch(arch);
    if (parsed_arch == ModelArch::UNKNOWN) {
        last_error_ = "Unsupported architecture '" + arch +
                      "' (supported: llama, mistral, mistral3, qwen2, qwen3, qwen3moe, phi3, gemma, gemma2)";
        return false;
    }

    hparams_.arch      = parsed_arch;
    hparams_.arch_name = arch;

    // Canonical metadata prefix per architecture family
    std::string primary_prefix = arch;
    if (arch == "qwen2_vl") primary_prefix = "qwen2";

    auto kvU32 = [&](const std::string& suffix, uint32_t def) -> uint32_t {
        std::string k1 = primary_prefix + "." + suffix;
        if (gguf.kv(k1)) return gguf.kvUInt32(k1, def);
        if (arch != primary_prefix) {
            std::string k2 = arch + "." + suffix;
            if (gguf.kv(k2)) return gguf.kvUInt32(k2, def);
        }
        if (parsed_arch == ModelArch::MISTRAL) {
            if (gguf.kv("mistral." + suffix))  return gguf.kvUInt32("mistral." + suffix, def);
            if (gguf.kv("mistral3." + suffix)) return gguf.kvUInt32("mistral3." + suffix, def);
            if (gguf.kv("llama." + suffix))    return gguf.kvUInt32("llama." + suffix, def);
        }
        if (parsed_arch == ModelArch::PHI3) {
            if (gguf.kv("phi3." + suffix)) return gguf.kvUInt32("phi3." + suffix, def);
            if (gguf.kv("phi2." + suffix)) return gguf.kvUInt32("phi2." + suffix, def);
        }
        return def;
    };

    auto kvF32 = [&](const std::string& suffix, float def) -> float {
        std::string k1 = primary_prefix + "." + suffix;
        if (gguf.kv(k1)) return gguf.kvFloat(k1, def);
        if (arch != primary_prefix) {
            std::string k2 = arch + "." + suffix;
            if (gguf.kv(k2)) return gguf.kvFloat(k2, def);
        }
        if (parsed_arch == ModelArch::MISTRAL) {
            if (gguf.kv("mistral." + suffix))  return gguf.kvFloat("mistral." + suffix, def);
            if (gguf.kv("mistral3." + suffix)) return gguf.kvFloat("mistral3." + suffix, def);
            if (gguf.kv("llama." + suffix))    return gguf.kvFloat("llama." + suffix, def);
        }
        if (parsed_arch == ModelArch::PHI3) {
            if (gguf.kv("phi3." + suffix)) return gguf.kvFloat("phi3." + suffix, def);
            if (gguf.kv("phi2." + suffix)) return gguf.kvFloat("phi2." + suffix, def);
        }
        return def;
    };

    // Determine vocab_size from explicit metadata, tokenizer array, or token_embd tensor shape
    hparams_.vocab_size = gguf.kvUInt32("llm.vocab_size", 0);
    if (hparams_.vocab_size == 0) {
        hparams_.vocab_size = kvU32("vocab_size", 0);
    }
    if (hparams_.vocab_size == 0) {
        if (const auto* tok_desc = gguf.findTensor("token_embd.weight")) {
            if (tok_desc->shape.size() >= 2) {
                hparams_.vocab_size = static_cast<uint32_t>(tok_desc->shape[1]);
            }
        }
    }
    if (hparams_.vocab_size == 0) {
        auto toks = gguf.kvStringArray("tokenizer.ggml.tokens");
        if (!toks.empty()) {
            hparams_.vocab_size = static_cast<uint32_t>(toks.size());
        }
    }
    if (hparams_.vocab_size == 0 && parsed_arch == ModelArch::QWEN2) {
        hparams_.vocab_size = 151936;
    }

    // Core dimensions (preserve Qwen2 fallback defaults when arch is qwen2 and keys are omitted)
    const bool is_qwen_fallback = (parsed_arch == ModelArch::QWEN2);
    hparams_.n_embd     = kvU32("embedding_length",         is_qwen_fallback ? 896u   : 0u);
    hparams_.n_heads    = kvU32("attention.head_count",     is_qwen_fallback ? 14u    : 0u);
    hparams_.n_kv_heads = kvU32("attention.head_count_kv",  is_qwen_fallback ? 2u     : hparams_.n_heads);
    hparams_.n_layers   = kvU32("block_count",              is_qwen_fallback ? 24u    : 0u);
    hparams_.n_ff       = kvU32("feed_forward_length",      is_qwen_fallback ? 4864u  : 0u);
    hparams_.n_ctx_max  = kvU32("context_length",           is_qwen_fallback ? 32768u : 4096u);

    // Architecture-specific default norms, RoPE, and activations
    float default_eps       = 1e-6f;
    float default_rope_base = 10000.0f;

    switch (parsed_arch) {
        case ModelArch::LLAMA:
            hparams_.rope_type       = RoPEType::NORM;
            hparams_.ffn_activation  = FFNActivation::SWIGLU;
            hparams_.embedding_scale = 1.0f;
            default_eps              = 1e-5f;
            default_rope_base        = 10000.0f;
            break;
        case ModelArch::MISTRAL:
            hparams_.rope_type       = RoPEType::NORM;
            hparams_.ffn_activation  = FFNActivation::SWIGLU;
            hparams_.embedding_scale = 1.0f;
            default_eps              = 1e-5f;
            default_rope_base        = 10000.0f;
            hparams_.sliding_window  = kvU32("attention.sliding_window", 0);
            break;
        case ModelArch::QWEN2:
            hparams_.rope_type       = RoPEType::NEOX;
            hparams_.ffn_activation  = FFNActivation::SWIGLU;
            hparams_.embedding_scale = 1.0f;
            default_eps              = 1e-6f;
            default_rope_base        = 1000000.0f;
            break;
        case ModelArch::QWEN3:
            hparams_.rope_type       = RoPEType::NEOX;
            hparams_.ffn_activation  = FFNActivation::SWIGLU;
            hparams_.embedding_scale = 1.0f;
            hparams_.has_qk_norm     = true;
            default_eps              = 1e-6f;
            default_rope_base        = 1000000.0f;
            break;
        case ModelArch::QWEN3MOE:
            hparams_.rope_type            = RoPEType::NEOX;
            hparams_.ffn_activation       = FFNActivation::SWIGLU;
            hparams_.embedding_scale      = 1.0f;
            hparams_.has_qk_norm          = true;
            hparams_.is_moe               = true;
            hparams_.norm_expert_weights  = true;
            hparams_.n_experts            = kvU32("expert_count", 0);
            hparams_.n_experts_used       = kvU32("expert_used_count", 0);
            hparams_.n_ff_exp             = kvU32("expert_feed_forward_length", 0);
            hparams_.expert_weights_scale = kvF32("expert_weights_scale", 1.0f);
            if (hparams_.expert_weights_scale == 0.0f) hparams_.expert_weights_scale = 1.0f;
            if (hparams_.n_ff == 0) hparams_.n_ff = hparams_.n_ff_exp;
            default_eps                   = 1e-6f;
            default_rope_base             = 1000000.0f;
            break;
        case ModelArch::PHI3:
            hparams_.rope_type       = RoPEType::NEOX;
            hparams_.ffn_activation  = FFNActivation::SWIGLU;
            hparams_.embedding_scale = 1.0f;
            default_eps              = 1e-5f;
            default_rope_base        = 10000.0f;
            hparams_.sliding_window  = kvU32("attention.sliding_window", 0);
            break;
        case ModelArch::GEMMA:
            hparams_.rope_type       = RoPEType::NEOX;
            hparams_.ffn_activation  = FFNActivation::GEGLU;
            hparams_.embedding_scale = std::sqrt(static_cast<float>(hparams_.n_embd));
            default_eps              = 1e-6f;
            default_rope_base        = 10000.0f;
            break;
        case ModelArch::GEMMA2:
            hparams_.rope_type           = RoPEType::NEOX;
            hparams_.ffn_activation      = FFNActivation::GEGLU;
            hparams_.embedding_scale     = std::sqrt(static_cast<float>(hparams_.n_embd));
            default_eps                  = 1e-6f;
            default_rope_base            = 10000.0f;
            hparams_.attn_logit_softcap  = kvF32("attn_logit_softcapping", 0.0f);
            hparams_.final_logit_softcap = kvF32("final_logit_softcapping", 0.0f);
            hparams_.sliding_window      = kvU32("attention.sliding_window", 0);
            break;
        default:
            break;
    }

    hparams_.rms_norm_eps   = kvF32("attention.layer_norm_rms_epsilon", default_eps);
    hparams_.rope_freq_base = kvF32("rope.freq_base", default_rope_base);

    float scaling_factor = kvF32("rope.scaling.factor", 0.0f);
    if (scaling_factor <= 0.0f) {
        scaling_factor = kvF32("rope.scale_linear", 0.0f);
    }
    hparams_.rope_freq_scale = (scaling_factor > 0.0f) ? (1.0f / scaling_factor) : 1.0f;

    uint32_t default_head_dim = (hparams_.n_heads > 0) ? (hparams_.n_embd / hparams_.n_heads) : 0;
    hparams_.n_head_dim = kvU32("attention.key_length", default_head_dim);
    hparams_.n_rope_dim = kvU32("rope.dimension_count", hparams_.n_head_dim);
    if (hparams_.n_rope_dim == 0 || hparams_.n_rope_dim > hparams_.n_head_dim) {
        hparams_.n_rope_dim = hparams_.n_head_dim;
    }

    if (!hparams_.isValid() || hparams_.n_head_dim == 0 || hparams_.n_rope_dim % 2 != 0) {
        last_error_ = "Invalid hyperparameters for architecture '" + arch + "'";
        return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Generic tensor load + dequantize helper
// ---------------------------------------------------------------------------
bool HydroXLModel::loadTensor(GGUFLoader& gguf, const std::string& name,
                               uint64_t expected_elems, std::vector<float>& out) {
    const GGUFTensorDesc* desc = gguf.findTensor(name);
    if (!desc) {
        return false;
    }

    if (desc->shape.empty()) {
        last_error_ = "Tensor '" + name + "' has empty shape";
        return false;
    }

    uint64_t n_elems = 1;
    for (auto d : desc->shape) {
        if (d == 0) {
            last_error_ = "Tensor '" + name + "' has 0 dimension";
            return false;
        }
        if (n_elems > UINT64_MAX / d) {
            last_error_ = "Tensor '" + name + "' element count overflow";
            return false;
        }
        n_elems *= d;
    }

    if (expected_elems > 0 && n_elems != expected_elems) {
        last_error_ = "Tensor '" + name + "' has " + std::to_string(n_elems) +
                      " elements, expected " + std::to_string(expected_elems);
        return false;
    }

    if (!is_quant_type_supported(desc->type)) {
        last_error_ = "Tensor '" + name + "' has unsupported type " + toString(desc->type);
        return false;
    }

    const uint32_t block_size  = ggml_type_block_size(desc->type);
    const uint32_t block_bytes = ggml_type_block_bytes(desc->type);

    if (n_elems % block_size != 0) {
        last_error_ = "Tensor '" + name + "' n_elems=" + std::to_string(n_elems) +
                      " not divisible by block size " + std::to_string(block_size) +
                      " for type " + toString(desc->type);
        return false;
    }

    const uint64_t n_blocks = n_elems / block_size;
    if (n_blocks > UINT64_MAX / block_bytes) {
        last_error_ = "Tensor '" + name + "' byte size overflow";
        return false;
    }
    const uint64_t min_bytes = n_blocks * block_bytes;
    if (desc->n_bytes < min_bytes) {
        last_error_ = "Tensor '" + name + "' disk size " + std::to_string(desc->n_bytes) +
                      " < minimum expected " + std::to_string(min_bytes);
        return false;
    }

    out.resize(static_cast<size_t>(n_elems));

    if (raw_buf_.size() < desc->n_bytes) {
        raw_buf_.resize(static_cast<size_t>(desc->n_bytes));
    }
    if (!gguf.readTensorData(*desc, raw_buf_.data(), desc->n_bytes)) {
        last_error_ = "IO error reading tensor '" + name + "'";
        return false;
    }

    if (!dequantize_tensor(desc->type, raw_buf_.data(), out.data(), n_elems)) {
        last_error_ = "Dequantization failed for tensor '" + name + "' (" +
                      toString(desc->type) + ")";
        return false;
    }

    memory_bytes_ += n_elems * sizeof(float);
    return true;
}

bool HydroXLModel::mapQuantView(GGUFLoader& gguf, const std::string& name,
                                uint32_t expected_rows, uint32_t expected_cols,
                                uint32_t expected_slices, QuantTensorView& out) {
    out = QuantTensorView{};
    const GGUFTensorDesc* desc = gguf.findTensor(name);
    if (!desc) return false;
    if (!mmap_ || !mmap_->data()) {
        last_error_ = "Memory map unavailable while binding tensor '" + name + "'";
        return false;
    }
    if (desc->shape.empty()) {
        last_error_ = "Tensor '" + name + "' has empty shape";
        return false;
    }
    uint64_t n_elems = 1;
    for (auto d : desc->shape) {
        if (d == 0 || n_elems > UINT64_MAX / d) {
            last_error_ = "Tensor '" + name + "' invalid shape";
            return false;
        }
        n_elems *= d;
    }
    const uint64_t expected_total =
        static_cast<uint64_t>(expected_rows) * expected_cols * expected_slices;
    if (expected_total == 0 || n_elems != expected_total) {
        last_error_ = "Tensor '" + name + "' has " + std::to_string(n_elems) +
                      " elements, expected " + std::to_string(expected_total);
        return false;
    }
    if (!is_quant_type_supported(desc->type)) {
        last_error_ = "Tensor '" + name + "' has unsupported type " + toString(desc->type);
        return false;
    }
    const uint32_t bs = ggml_type_block_size(desc->type);
    const uint32_t bb = ggml_type_block_bytes(desc->type);
    if (bs == 0 || bb == 0 || (expected_cols % bs) != 0) {
        last_error_ = "Tensor '" + name + "' cols=" + std::to_string(expected_cols) +
                      " not divisible by block size " + std::to_string(bs) +
                      " for " + toString(desc->type);
        return false;
    }
    const uint64_t row_bytes   = (static_cast<uint64_t>(expected_cols) / bs) * bb;
    const uint64_t slice_bytes = row_bytes * expected_rows;
    const uint64_t min_bytes   = slice_bytes * expected_slices;
    if (desc->n_bytes < min_bytes) {
        last_error_ = "Tensor '" + name + "' size " + std::to_string(desc->n_bytes) +
                      " < expected " + std::to_string(min_bytes);
        return false;
    }
    const uint64_t file_off = gguf.dataOffset() + desc->offset;
    if (file_off > mmap_->size() || min_bytes > mmap_->size() - file_off) {
        last_error_ = "Tensor '" + name + "' out of mapped file bounds";
        return false;
    }
    out.data        = mmap_->data() + file_off;
    out.file_offset = file_off;
    out.n_bytes     = desc->n_bytes;
    out.row_bytes   = row_bytes;
    out.slice_bytes = slice_bytes;
    out.rows        = expected_rows;
    out.cols        = expected_cols;
    out.n_slices    = expected_slices;
    out.type        = desc->type;
    return true;
}

// ---------------------------------------------------------------------------
// Main load entry point
// ---------------------------------------------------------------------------
bool HydroXLModel::load(const std::string& path, bool prefer_quantized_mmap) {
    path_ = path;
    loaded_ = false;
    quantized_mmap_ = false;
    lm_head_tied_ = false;
    memory_bytes_ = 0;
    last_error_.clear();
    tok_embd_.clear();
    output_norm_.clear();
    lm_head_.clear();
    tok_embd_view_ = QuantTensorView{};
    lm_head_view_  = QuantTensorView{};
    layers_.clear();
    mmap_.reset();

    if (!std::filesystem::exists(path)) {
        last_error_ = "Model file not found: " + path;
        return false;
    }

    GGUFLoader gguf;
    if (!gguf.open(path)) {
        last_error_ = "Failed to open GGUF: " + gguf.lastError();
        return false;
    }

    if (!loadHParams(gguf)) return false;

    auto region = std::make_shared<MmapRegion>();
    std::string mmap_err;
    if (!region->open(path, mmap_err)) {
        last_error_ = mmap_err;
        return false;
    }
    mmap_ = region;

    const auto& hp = hparams_;
    uint32_t head_dim = hp.n_head_dim;

    // Large models (>=128 MiB) and MoE models stay quantized in zero-copy mmap
    // instead of expanding tens of GB into FP32 vectors.
    constexpr uint64_t kLargeModelMmapThresholdBytes = 128ULL * 1024ULL * 1024ULL;
    const bool use_quant_mmap = prefer_quantized_mmap || hp.is_moe ||
                                (gguf.fileSize() >= kLargeModelMmapThresholdBytes);
    quantized_mmap_ = use_quant_mmap;
    if (use_quant_mmap) {
        memory_bytes_ += mmap_->size();
    }

    auto loadMatrix = [&](const std::string& name, uint32_t rows, uint32_t cols,
                          QuantTensorView& view_out, std::vector<float>& f32_out,
                          bool required = true) -> bool {
        if (!mapQuantView(gguf, name, rows, cols, 1, view_out)) {
            if (required && last_error_.empty()) {
                last_error_ = "Missing required tensor '" + name + "'";
            }
            return false;
        }
        if (!use_quant_mmap) {
            if (!loadTensor(gguf, name, static_cast<uint64_t>(rows) * cols, f32_out)) {
                return false;
            }
        }
        return true;
    };

    // --- Embeddings ---
    if (!loadMatrix("token_embd.weight", hp.vocab_size, hp.n_embd,
                    tok_embd_view_, tok_embd_, /*required=*/true)) {
        return false;
    }

    // --- Output norm ---
    if (!loadTensor(gguf, "output_norm.weight", hp.n_embd, output_norm_)) {
        if (last_error_.empty()) last_error_ = "Missing required tensor 'output_norm.weight'";
        return false;
    }

    // --- LM head ---
    if (gguf.findTensor("output.weight")) {
        if (!loadMatrix("output.weight", hp.vocab_size, hp.n_embd,
                        lm_head_view_, lm_head_, /*required=*/true)) {
            return false;
        }
        lm_head_tied_ = false;
    } else {
        // Tied embedding: share tok_embd / tok_embd_view_ without duplicating memory
        lm_head_tied_ = true;
        lm_head_.clear();
        lm_head_.shrink_to_fit();
        lm_head_view_ = QuantTensorView{};
    }

    // --- Transformer layers ---
    layers_.resize(hp.n_layers);
    for (uint32_t l = 0; l < hp.n_layers; ++l) {
        std::string prefix = "blk." + std::to_string(l) + ".";
        auto& w = layers_[l];

        // Norms (tiny 1D vectors, always FP32)
        if (!loadTensor(gguf, prefix + "attn_norm.weight", hp.n_embd, w.attn_norm)) {
            if (last_error_.empty()) last_error_ = "Missing " + prefix + "attn_norm.weight";
            return false;
        }
        if (!loadTensor(gguf, prefix + "ffn_norm.weight", hp.n_embd, w.ffn_norm)) {
            if (last_error_.empty()) last_error_ = "Missing " + prefix + "ffn_norm.weight";
            return false;
        }

        // Qwen3 / Qwen3-MoE per-head QK RMSNorm (optional unless arch has_qk_norm)
        if (gguf.findTensor(prefix + "attn_q_norm.weight")) {
            if (!loadTensor(gguf, prefix + "attn_q_norm.weight", head_dim, w.attn_q_norm)) {
                return false;
            }
        } else if (hp.has_qk_norm) {
            last_error_ = "Missing required Qwen3 Q-norm tensor '" + prefix + "attn_q_norm.weight'";
            return false;
        }
        if (gguf.findTensor(prefix + "attn_k_norm.weight")) {
            if (!loadTensor(gguf, prefix + "attn_k_norm.weight", head_dim, w.attn_k_norm)) {
                return false;
            }
        } else if (hp.has_qk_norm) {
            last_error_ = "Missing required Qwen3 K-norm tensor '" + prefix + "attn_k_norm.weight'";
            return false;
        }

        // Optional Gemma 2 post-attention and post-FFN norms
        if (gguf.findTensor(prefix + "post_attention_norm.weight")) {
            if (!loadTensor(gguf, prefix + "post_attention_norm.weight", hp.n_embd, w.post_attn_norm)) {
                return false;
            }
        }
        if (gguf.findTensor(prefix + "post_ffw_norm.weight")) {
            if (!loadTensor(gguf, prefix + "post_ffw_norm.weight", hp.n_embd, w.post_ffn_norm)) {
                return false;
            }
        }

        // QKV projections (separate attn_q/k/v OR fused attn_qkv as in Phi-3)
        uint32_t q_rows  = hp.n_heads    * head_dim;
        uint32_t kv_rows = hp.n_kv_heads * head_dim;

        if (gguf.findTensor(prefix + "attn_q.weight")) {
            if (!loadMatrix(prefix + "attn_q.weight", q_rows,  hp.n_embd, w.attn_q_view, w.attn_q)) return false;
            if (!loadMatrix(prefix + "attn_k.weight", kv_rows, hp.n_embd, w.attn_k_view, w.attn_k)) return false;
            if (!loadMatrix(prefix + "attn_v.weight", kv_rows, hp.n_embd, w.attn_v_view, w.attn_v)) return false;
        } else if (gguf.findTensor(prefix + "attn_qkv.weight")) {
            QuantTensorView qkv_view;
            if (!mapQuantView(gguf, prefix + "attn_qkv.weight", q_rows + 2 * kv_rows, hp.n_embd, 1, qkv_view)) {
                return false;
            }
            w.attn_q_view = qkv_view.rowSlice(0, q_rows);
            w.attn_k_view = qkv_view.rowSlice(q_rows, kv_rows);
            w.attn_v_view = qkv_view.rowSlice(q_rows + kv_rows, kv_rows);
            if (!use_quant_mmap) {
                std::vector<float> qkv_fused;
                uint64_t q_size  = static_cast<uint64_t>(q_rows)  * hp.n_embd;
                uint64_t kv_size = static_cast<uint64_t>(kv_rows) * hp.n_embd;
                if (!loadTensor(gguf, prefix + "attn_qkv.weight", q_size + 2 * kv_size, qkv_fused)) {
                    return false;
                }
                w.attn_q.assign(qkv_fused.begin(),
                                qkv_fused.begin() + static_cast<std::ptrdiff_t>(q_size));
                w.attn_k.assign(qkv_fused.begin() + static_cast<std::ptrdiff_t>(q_size),
                                qkv_fused.begin() + static_cast<std::ptrdiff_t>(q_size + kv_size));
                w.attn_v.assign(qkv_fused.begin() + static_cast<std::ptrdiff_t>(q_size + kv_size),
                                qkv_fused.end());
            }
        } else {
            last_error_ = "Missing QKV weight tensors at layer " + std::to_string(l);
            return false;
        }

        // Attention output projection
        if (!loadMatrix(prefix + "attn_output.weight", hp.n_embd, q_rows,
                        w.attn_out_view, w.attn_out)) {
            return false;
        }

        // Optional QKV biases (separate or fused)
        if (gguf.findTensor(prefix + "attn_q.bias")) {
            loadTensor(gguf, prefix + "attn_q.bias", q_rows,  w.attn_q_bias);
            loadTensor(gguf, prefix + "attn_k.bias", kv_rows, w.attn_k_bias);
            loadTensor(gguf, prefix + "attn_v.bias", kv_rows, w.attn_v_bias);
        } else if (gguf.findTensor(prefix + "attn_qkv.bias")) {
            std::vector<float> qkv_bias;
            if (loadTensor(gguf, prefix + "attn_qkv.bias", q_rows + 2 * kv_rows, qkv_bias)) {
                w.attn_q_bias.assign(qkv_bias.begin(),
                                     qkv_bias.begin() + static_cast<std::ptrdiff_t>(q_rows));
                w.attn_k_bias.assign(qkv_bias.begin() + static_cast<std::ptrdiff_t>(q_rows),
                                     qkv_bias.begin() + static_cast<std::ptrdiff_t>(q_rows + kv_rows));
                w.attn_v_bias.assign(qkv_bias.begin() + static_cast<std::ptrdiff_t>(q_rows + kv_rows),
                                     qkv_bias.end());
            }
        }

        // FFN projections: MoE packed experts vs Dense SwiGLU/GeGLU
        if (hp.is_moe) {
            uint64_t router_elems = static_cast<uint64_t>(hp.n_experts) * hp.n_embd;
            if (!loadTensor(gguf, prefix + "ffn_gate_inp.weight", router_elems, w.ffn_gate_inp)) {
                if (last_error_.empty()) last_error_ = "Missing " + prefix + "ffn_gate_inp.weight";
                return false;
            }
            if (!mapQuantView(gguf, prefix + "ffn_gate_exps.weight",
                              hp.n_ff_exp, hp.n_embd, hp.n_experts, w.ffn_gate_exps_view)) {
                if (last_error_.empty()) last_error_ = "Missing " + prefix + "ffn_gate_exps.weight";
                return false;
            }
            if (!mapQuantView(gguf, prefix + "ffn_up_exps.weight",
                              hp.n_ff_exp, hp.n_embd, hp.n_experts, w.ffn_up_exps_view)) {
                if (last_error_.empty()) last_error_ = "Missing " + prefix + "ffn_up_exps.weight";
                return false;
            }
            if (!mapQuantView(gguf, prefix + "ffn_down_exps.weight",
                              hp.n_embd, hp.n_ff_exp, hp.n_experts, w.ffn_down_exps_view)) {
                if (last_error_.empty()) last_error_ = "Missing " + prefix + "ffn_down_exps.weight";
                return false;
            }
        } else {
            if (gguf.findTensor(prefix + "ffn_gate.weight")) {
                if (!loadMatrix(prefix + "ffn_gate.weight", hp.n_ff, hp.n_embd,
                                w.ffn_gate_view, w.ffn_gate)) return false;
                if (!loadMatrix(prefix + "ffn_up.weight", hp.n_ff, hp.n_embd,
                                w.ffn_up_view, w.ffn_up)) return false;
            } else if (gguf.findTensor(prefix + "ffn_up.weight")) {
                QuantTensorView fused_view;
                if (!mapQuantView(gguf, prefix + "ffn_up.weight", 2 * hp.n_ff, hp.n_embd, 1, fused_view)) {
                    return false;
                }
                w.ffn_gate_view = fused_view.rowSlice(0, hp.n_ff);
                w.ffn_up_view   = fused_view.rowSlice(hp.n_ff, hp.n_ff);
                if (!use_quant_mmap) {
                    std::vector<float> gate_up_fused;
                    uint64_t ff_in = static_cast<uint64_t>(hp.n_ff) * hp.n_embd;
                    if (!loadTensor(gguf, prefix + "ffn_up.weight", 2 * ff_in, gate_up_fused)) {
                        return false;
                    }
                    w.ffn_gate.assign(gate_up_fused.begin(),
                                      gate_up_fused.begin() + static_cast<std::ptrdiff_t>(ff_in));
                    w.ffn_up.assign(gate_up_fused.begin() + static_cast<std::ptrdiff_t>(ff_in),
                                    gate_up_fused.end());
                }
            } else {
                last_error_ = "Missing FFN gate/up weight tensors at layer " + std::to_string(l);
                return false;
            }

            if (!loadMatrix(prefix + "ffn_down.weight", hp.n_embd, hp.n_ff,
                            w.ffn_down_view, w.ffn_down)) {
                return false;
            }
        }

        if (!w.isComplete(hp.is_moe)) {
            last_error_ = "Layer " + std::to_string(l) + " is incomplete after loading";
            return false;
        }
    }

    raw_buf_.clear();
    raw_buf_.shrink_to_fit();

    // When all weights have been expanded into F32 vectors (!use_quant_mmap),
    // close the mmap immediately so Windows does not hold an open file handle
    // (which blocks deletion while the HydroXLModel instance is still alive),
    // and clear raw view pointers so nothing can dangle.
    if (!use_quant_mmap) {
        tok_embd_view_ = QuantTensorView{};
        lm_head_view_  = QuantTensorView{};
        for (auto& w : layers_) {
            w.attn_q_view        = QuantTensorView{};
            w.attn_k_view        = QuantTensorView{};
            w.attn_v_view        = QuantTensorView{};
            w.attn_out_view      = QuantTensorView{};
            w.ffn_gate_view      = QuantTensorView{};
            w.ffn_up_view        = QuantTensorView{};
            w.ffn_down_view      = QuantTensorView{};
            w.ffn_gate_exps_view = QuantTensorView{};
            w.ffn_up_exps_view   = QuantTensorView{};
            w.ffn_down_exps_view = QuantTensorView{};
        }
        mmap_.reset();
    }

    loaded_ = true;
    return true;
}

void HydroXLModel::releaseUploadedGpuWeights() {
    auto drop = [this](std::vector<float>& v) {
        const size_t bytes = v.size() * sizeof(float);
        if (memory_bytes_ >= bytes) memory_bytes_ -= bytes;
        else memory_bytes_ = 0;
        std::vector<float>().swap(v);
    };
    drop(output_norm_);
    if (!lm_head_tied_) {
        drop(lm_head_);
    }
    for (auto& w : layers_) {
        drop(w.attn_norm);
        drop(w.ffn_norm);
        drop(w.attn_q);
        drop(w.attn_k);
        drop(w.attn_v);
        drop(w.attn_out);
        drop(w.ffn_gate);
        drop(w.ffn_up);
        drop(w.ffn_down);
    }
}

size_t HydroXLModel::releaseUploadedF32Weights() {
    size_t freed = 0;
    auto drop = [this, &freed](std::vector<float>& v) {
        const size_t bytes = v.size() * sizeof(float);
        freed += bytes;
        if (memory_bytes_ >= bytes) memory_bytes_ -= bytes;
        else memory_bytes_ = 0;
        std::vector<float>().swap(v);
    };
    drop(output_norm_);
    for (auto& w : layers_) {
        drop(w.attn_norm);
        drop(w.ffn_norm);
        drop(w.post_attn_norm);
        drop(w.post_ffn_norm);
        drop(w.attn_q_norm);
        drop(w.attn_k_norm);
        drop(w.attn_q_bias);
        drop(w.attn_k_bias);
        drop(w.attn_v_bias);
        drop(w.ffn_gate_inp);
    }
    return freed;
}

} // namespace hydroxl
} // namespace agr
