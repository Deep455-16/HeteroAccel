// src/hydroxl/VulkanTensorOps.h
// Phase 22: Vulkan compute operations for HydroXL tensor inference.
// Wraps VulkanBackend to provide HydroXL-specific tensor operations.
#pragma once

#include "gpu/VulkanBackend.h"
#include "gpu/GPUBackend.h"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#if AGR_HAVE_VULKAN
#include <vulkan/vulkan.h>
#endif

namespace agr {
namespace hydroxl {

#if AGR_HAVE_VULKAN

// Manages Vulkan device buffers for HydroXL tensors.
// Each named tensor can be uploaded once and reused across forward passes.
struct VkTensorBuffer {
    GPUBackend::Buffer buf;
    uint32_t n_elements = 0;
    bool valid = false;
};

struct VkQuantBuffer {
    GPUBackend::Buffer buf;
    size_t   n_bytes   = 0;
    uint32_t qtype     = 0;
    uint32_t row_bytes = 0;
    uint32_t rows      = 0;
    uint32_t cols      = 0;
    bool     valid     = false;
};

// Provides Vulkan compute pipelines for HydroXL tensor operations.
// All operations validate inputs and return false on error.
class VulkanTensorOps {
public:
    VulkanTensorOps();
    ~VulkanTensorOps();

    // Initialize Vulkan backend and load all HydroXL shaders.
    // Returns false if Vulkan is unavailable or any shader fails to load.
    bool initialize(std::string& error_out);

    bool isReady() const { return ready_; }
    bool isSoftwareDevice() const { return is_software_device_; }
    std::string lastError() const { return last_error_; }
    const std::string& deviceName() const { return device_name_; }

    // Phase 39: Command-buffer batching (1 vkQueueSubmit + vkWaitForFences per batch)
    bool beginBatch();
    bool endBatchAndSubmit();
    bool hasQuantShaders() const { return p_qmatvec_.valid; }

    // Upload a float32 tensor to a named device buffer (reuse if same size).
    bool uploadTensor(const std::string& name, const float* data, uint32_t n_elements);

    // Download a named device buffer back to host float32.
    bool downloadTensor(const std::string& name, float* dst, uint32_t n_elements);

    // Upload a raw quantized tensor (padded to 4-byte multiple for uint[] SSBO access).
    bool uploadQuantTensor(const std::string& name, const void* raw_data, size_t n_bytes,
                           uint32_t qtype, uint32_t row_bytes, uint32_t rows, uint32_t cols);
    bool hasQuantTensor(const std::string& name) const;
    static bool supportsQuantType(uint32_t qtype) noexcept {
        return qtype == 0u || qtype == 1u || qtype == 2u || qtype == 7u ||
               qtype == 8u || qtype == 20u || qtype == 23u;
    }

    // Device-resident quantized / fused / MoE / argmax compute dispatches (Phase 39)
    bool qmatvecDevice(const std::string& W_name, const GPUBackend::Buffer& x_buf,
                       GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols);
    bool qmatvecHost(const std::string& W_name, const float* x_host, float* out_host,
                     uint32_t m_rows, uint32_t k_cols);
    bool qmatmulDevice(const std::string& W_name, const GPUBackend::Buffer& X_buf,
                       GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols, uint32_t batch_n);
    bool rmsnormDevice(const GPUBackend::Buffer& x_buf, const std::string& weight_name,
                       GPUBackend::Buffer& out_buf, uint32_t n, float eps);
    bool elemwiseDevice(const GPUBackend::Buffer& a_buf, const GPUBackend::Buffer& b_buf,
                        GPUBackend::Buffer& out_buf, uint32_t n, uint32_t op_type);
    bool qkNormRopeKvDevice(GPUBackend::Buffer& q_buf, GPUBackend::Buffer& k_buf,
                            const GPUBackend::Buffer& v_buf,
                            const GPUBackend::Buffer& q_norm_buf, const GPUBackend::Buffer& k_norm_buf,
                            GPUBackend::Buffer& k_cache_buf, GPUBackend::Buffer& v_cache_buf,
                            uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
                            uint32_t max_seq_len, uint32_t pos, uint32_t neox,
                            uint32_t has_q_norm, uint32_t has_k_norm,
                            float eps, float rope_base, float rope_scale);
    bool gqaAttentionDevice(const GPUBackend::Buffer& q_buf, const GPUBackend::Buffer& k_cache_buf,
                            const GPUBackend::Buffer& v_cache_buf, GPUBackend::Buffer& out_buf,
                            uint32_t seq_len, uint32_t start_t, uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t head_dim, uint32_t max_seq_len, float scale, float softcap);
    bool moeTopKDevice(const GPUBackend::Buffer& logits_buf, GPUBackend::Buffer& top_experts_buf,
                       GPUBackend::Buffer& top_weights_buf, uint32_t batch_n,
                       uint32_t n_experts, uint32_t k_used, uint32_t norm_weights, float weight_scale);
    bool argmaxDevice(const GPUBackend::Buffer& logits_buf, GPUBackend::Buffer& best_token_buf, uint32_t n);

    // Allocate a transient device buffer (not named, caller manages lifetime).
    // Returns buffer id (handle), 0 on failure.
    GPUBackend::Buffer allocTransient(uint32_t n_elements);
    void freeTransient(GPUBackend::Buffer& buf);

    // --- Tensor operations ---

    // Matrix-vector multiply: out[m] = A[m,k] * x[k]
    // A_name: named buffer [m_rows * k_cols], x: transient buffer [k_cols]
    bool matvec(const std::string& A_name, const GPUBackend::Buffer& x_buf,
                GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols);

    // Matvec with host input (uploads x, runs matvec, downloads result)
    bool matvecHost(const std::string& A_name,
                    const float* x_host, float* out_host,
                    uint32_t m_rows, uint32_t k_cols);

    // RMS normalization: out[i] = x[i]/rms(x) * weight[i]
    bool rmsnorm(const float* x_host, const std::string& weight_name,
                 float* out_host, uint32_t n, float eps);

    // Element-wise: residual add (op=0), silu (op=1), swiglu (op=2)
    bool elemwise(const float* a_host, const float* b_host,
                  float* out_host, uint32_t n, uint32_t op_type);

    // Softmax in-place on host array (uses GPU if n large enough, else CPU)
    bool softmax(float* x_host, uint32_t n);

    void shutdown();

private:
    bool loadPipeline(const std::string& spv_name,
                      uint32_t n_bindings, uint32_t push_constant_bytes,
                      VkPipeline& pipeline_out,
                      VkDescriptorSetLayout& dsl_out,
                      VkPipelineLayout& pll_out);

    bool runPipeline(VkPipeline pipeline,
                     VkPipelineLayout pll,
                     VkDescriptorSetLayout dsl,
                     const std::vector<VkBuffer>& bindings,
                     const void* push_data, uint32_t push_bytes,
                     uint32_t group_x, uint32_t group_y = 1, uint32_t group_z = 1);

    VkBuffer getVkBuffer(const GPUBackend::Buffer& buf);

    VulkanBackend vk_;
    bool ready_ = false;
    bool is_software_device_ = false;
    bool in_batch_ = false;
    std::string last_error_;
    std::string device_name_;

    std::unordered_map<std::string, VkTensorBuffer> tensors_;
    std::unordered_map<std::string, VkQuantBuffer>  quant_tensors_;

    // Per-operation pipelines
    struct Pipeline {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout pll = VK_NULL_HANDLE;
        bool valid = false;
    };
    Pipeline p_matvec_;
    Pipeline p_rmsnorm_;
    Pipeline p_elemwise_;
    Pipeline p_softmax_;
    // Phase 39 optional compute pipelines (loaded if .spv exists)
    Pipeline p_qmatvec_;
    Pipeline p_qmatmul_;
    Pipeline p_qknorm_rope_kv_;
    Pipeline p_gqa_attn_;
    Pipeline p_moe_topk_;
    Pipeline p_argmax_;

    // Shared descriptor pool, pipeline cache, and persistent command/fence objects
    VkDescriptorPool desc_pool_      = VK_NULL_HANDLE;
    VkCommandPool    cmd_pool_       = VK_NULL_HANDLE;
    VkCommandBuffer  cmd_buf_        = VK_NULL_HANDLE;
    VkFence          submit_fence_   = VK_NULL_HANDLE;
    VkPipelineCache  pipeline_cache_ = VK_NULL_HANDLE;
    VkDevice         device_         = VK_NULL_HANDLE;
    VkQueue          queue_          = VK_NULL_HANDLE;

    // Transient buffers for host-roundtrip operations
    GPUBackend::Buffer tmp_x_;
    GPUBackend::Buffer tmp_out_;
    GPUBackend::Buffer tmp_b_;
    uint32_t tmp_x_elems_   = 0;
    uint32_t tmp_out_elems_ = 0;
    uint32_t tmp_b_elems_   = 0;
};

#else // !AGR_HAVE_VULKAN

// No-op stub for CPU-only builds
class VulkanTensorOps {
public:
    bool initialize(std::string& e) { e = "Built without Vulkan"; return false; }
    bool isReady() const { return false; }
    bool isSoftwareDevice() const { return false; }
    bool beginBatch() { return false; }
    bool endBatchAndSubmit() { return false; }
    bool hasQuantShaders() const { return false; }
    std::string lastError() const { return "No Vulkan"; }
    const std::string& deviceName() const { static std::string s; return s; }
    bool uploadTensor(const std::string&, const float*, uint32_t) { return false; }
    bool downloadTensor(const std::string&, float*, uint32_t) { return false; }
    bool uploadQuantTensor(const std::string&, const void*, size_t, uint32_t, uint32_t, uint32_t, uint32_t) { return false; }
    bool hasQuantTensor(const std::string&) const { return false; }
    static bool supportsQuantType(uint32_t qtype) noexcept {
        return qtype == 0u || qtype == 1u || qtype == 2u || qtype == 7u ||
               qtype == 8u || qtype == 20u || qtype == 23u;
    }
    bool qmatvecDevice(const std::string&, const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t, uint32_t) { return false; }
    bool qmatvecHost(const std::string&, const float*, float*, uint32_t, uint32_t) { return false; }
    bool qmatmulDevice(const std::string&, const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t, uint32_t, uint32_t) { return false; }
    bool rmsnormDevice(const GPUBackend::Buffer&, const std::string&, GPUBackend::Buffer&, uint32_t, float) { return false; }
    bool elemwiseDevice(const GPUBackend::Buffer&, const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t, uint32_t) { return false; }
    bool qkNormRopeKvDevice(GPUBackend::Buffer&, GPUBackend::Buffer&, const GPUBackend::Buffer&,
                            const GPUBackend::Buffer&, const GPUBackend::Buffer&,
                            GPUBackend::Buffer&, GPUBackend::Buffer&,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, float, float, float) { return false; }
    bool gqaAttentionDevice(const GPUBackend::Buffer&, const GPUBackend::Buffer&,
                            const GPUBackend::Buffer&, GPUBackend::Buffer&,
                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float) { return false; }
    bool moeTopKDevice(const GPUBackend::Buffer&, GPUBackend::Buffer&, GPUBackend::Buffer&,
                       uint32_t, uint32_t, uint32_t, uint32_t, float) { return false; }
    bool argmaxDevice(const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t) { return false; }
    GPUBackend::Buffer allocTransient(uint32_t) { return GPUBackend::Buffer{}; }
    void freeTransient(GPUBackend::Buffer&) {}
    bool matvec(const std::string&, const GPUBackend::Buffer&, GPUBackend::Buffer&, uint32_t, uint32_t) { return false; }
    bool matvecHost(const std::string&, const float*, float*, uint32_t, uint32_t) { return false; }
    bool rmsnorm(const float*, const std::string&, float*, uint32_t, float) { return false; }
    bool elemwise(const float*, const float*, float*, uint32_t, uint32_t) { return false; }
    bool softmax(float*, uint32_t) { return false; }
    void shutdown() {}
};

#endif // AGR_HAVE_VULKAN

} // namespace hydroxl
} // namespace agr
