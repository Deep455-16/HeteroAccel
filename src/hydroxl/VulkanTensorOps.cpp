// src/hydroxl/VulkanTensorOps.cpp
// Phase 22: Vulkan compute operations for HydroXL tensor inference.

#include "hydroxl/VulkanTensorOps.h"

#if AGR_HAVE_VULKAN

#include "gpu/ShaderLocator.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

namespace agr {
namespace hydroxl {

VulkanTensorOps::VulkanTensorOps() = default;

VulkanTensorOps::~VulkanTensorOps() {
    shutdown();
}

bool VulkanTensorOps::initialize(std::string& error_out) {
    if (ready_) return true;

    if (!vk_.initialize()) {
        error_out = "VulkanBackend::initialize failed: " + vk_.lastError();
        last_error_ = error_out;
        ready_ = false;
        return false;
    }

    device_ = vk_.device();
    queue_ = vk_.computeQueue();
    cmd_pool_ = vk_.commandPool();
    device_name_ = vk_.deviceName();
    is_software_device_ = vk_.isSoftwareDevice();

    if (device_ == VK_NULL_HANDLE || queue_ == VK_NULL_HANDLE || cmd_pool_ == VK_NULL_HANDLE) {
        error_out = "Invalid Vulkan handles from VulkanBackend";
        last_error_ = error_out;
        ready_ = false;
        return false;
    }

    // Phase 39: Create VkPipelineCache, persistent fence, and reusable primary VkCommandBuffer.
    VkPipelineCacheCreateInfo cacheInfo{};
    cacheInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    (void)vkCreatePipelineCache(device_, &cacheInfo, nullptr, &pipeline_cache_);

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device_, &fenceInfo, nullptr, &submit_fence_) != VK_SUCCESS) {
        error_out = "Failed to create VkFence";
        last_error_ = error_out;
        shutdown();
        return false;
    }

    VkCommandBufferAllocateInfo cmdAllocInfo{};
    cmdAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdAllocInfo.commandPool = cmd_pool_;
    cmdAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdAllocInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &cmdAllocInfo, &cmd_buf_) != VK_SUCCESS) {
        error_out = "Failed to allocate persistent VkCommandBuffer";
        last_error_ = error_out;
        shutdown();
        return false;
    }

    // Create shared descriptor pool (sized for batched multi-op recording)
    VkDescriptorPoolSize poolSizes[1]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[0].descriptorCount = 1024;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = 256;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;

    if (vkCreateDescriptorPool(device_, &poolInfo, nullptr, &desc_pool_) != VK_SUCCESS) {
        error_out = "Failed to create VkDescriptorPool";
        last_error_ = error_out;
        ready_ = false;
        return false;
    }

    // Load 4 pipelines
    if (!loadPipeline("hydroxl_matvec.comp.spv", 3, 2 * sizeof(uint32_t),
                      p_matvec_.pipeline, p_matvec_.dsl, p_matvec_.pll)) {
        error_out = "Failed to load hydroxl_matvec pipeline: " + last_error_;
        shutdown();
        return false;
    }
    p_matvec_.valid = true;

    if (!loadPipeline("hydroxl_rmsnorm.comp.spv", 3, sizeof(uint32_t) + sizeof(float),
                      p_rmsnorm_.pipeline, p_rmsnorm_.dsl, p_rmsnorm_.pll)) {
        error_out = "Failed to load hydroxl_rmsnorm pipeline: " + last_error_;
        shutdown();
        return false;
    }
    p_rmsnorm_.valid = true;

    if (!loadPipeline("hydroxl_elemwise.comp.spv", 3, 2 * sizeof(uint32_t),
                      p_elemwise_.pipeline, p_elemwise_.dsl, p_elemwise_.pll)) {
        error_out = "Failed to load hydroxl_elemwise pipeline: " + last_error_;
        shutdown();
        return false;
    }
    p_elemwise_.valid = true;

    if (!loadPipeline("hydroxl_softmax.comp.spv", 1, sizeof(uint32_t),
                      p_softmax_.pipeline, p_softmax_.dsl, p_softmax_.pll)) {
        error_out = "Failed to load hydroxl_softmax pipeline: " + last_error_;
        shutdown();
        return false;
    }
    p_softmax_.valid = true;

    // Phase 39: Optionally load new quantized/fused/MoE/argmax pipelines if .spv exists.
    auto tryLoad = [this](const char* spv, uint32_t nb, uint32_t pc, Pipeline& out) {
        if (loadPipeline(spv, nb, pc, out.pipeline, out.dsl, out.pll)) {
            out.valid = true;
        }
    };
    tryLoad("hydroxl_qmatvec.comp.spv",        3, 4 * sizeof(uint32_t),  p_qmatvec_);
    tryLoad("hydroxl_qmatmul.comp.spv",        3, 5 * sizeof(uint32_t),  p_qmatmul_);
    tryLoad("hydroxl_qknorm_rope_kv.comp.spv", 7, 12 * sizeof(uint32_t), p_qknorm_rope_kv_);
    tryLoad("hydroxl_gqa_attention.comp.spv",  4, 8 * sizeof(uint32_t),  p_gqa_attn_);
    tryLoad("hydroxl_moe_topk.comp.spv",       3, 4 * sizeof(uint32_t),  p_moe_topk_);
    tryLoad("hydroxl_argmax.comp.spv",         2, 1 * sizeof(uint32_t),  p_argmax_);

    ready_ = true;
    return true;
}

bool VulkanTensorOps::loadPipeline(const std::string& spv_name,
                                   uint32_t n_bindings, uint32_t push_constant_bytes,
                                   VkPipeline& pipeline_out,
                                   VkDescriptorSetLayout& dsl_out,
                                   VkPipelineLayout& pll_out) {
    std::string spv_path = ShaderLocator::find(spv_name);
    if (spv_path.empty()) {
        last_error_ = "Could not find shader file: " + spv_name;
        return false;
    }

    std::ifstream file(spv_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        last_error_ = "Could not open shader file: " + spv_path;
        return false;
    }
    size_t fileSize = static_cast<size_t>(file.tellg());
    file.seekg(0);
    std::vector<uint32_t> code(fileSize / sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(fileSize));
    file.close();

    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = fileSize;
    moduleInfo.pCode = code.data();

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &moduleInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        last_error_ = "vkCreateShaderModule failed for " + spv_name;
        return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(n_bindings);
    for (uint32_t i = 0; i < n_bindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = n_bindings;
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &dsl_out) != VK_SUCCESS) {
        vkDestroyShaderModule(device_, shaderModule, nullptr);
        last_error_ = "vkCreateDescriptorSetLayout failed for " + spv_name;
        return false;
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &dsl_out;
    if (push_constant_bytes > 0) {
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pcRange;
    }

    if (vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr, &pll_out) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(device_, dsl_out, nullptr);
        vkDestroyShaderModule(device_, shaderModule, nullptr);
        last_error_ = "vkCreatePipelineLayout failed for " + spv_name;
        return false;
    }

    VkPipelineShaderStageCreateInfo stageInfo{};
    stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = shaderModule;
    stageInfo.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = stageInfo;
    pipelineInfo.layout = pll_out;

    VkResult res = vkCreateComputePipelines(device_, pipeline_cache_, 1, &pipelineInfo, nullptr, &pipeline_out);
    vkDestroyShaderModule(device_, shaderModule, nullptr);

    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(device_, pll_out, nullptr);
        vkDestroyDescriptorSetLayout(device_, dsl_out, nullptr);
        last_error_ = "vkCreateComputePipelines failed for " + spv_name + " (VkResult=" + std::to_string(res) + ")";
        return false;
    }

    return true;
}

bool VulkanTensorOps::beginBatch() {
    if (!ready_ || in_batch_ || cmd_buf_ == VK_NULL_HANDLE) return false;
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &beginInfo) != VK_SUCCESS) {
        last_error_ = "vkBeginCommandBuffer failed in beginBatch";
        return false;
    }
    in_batch_ = true;
    return true;
}

bool VulkanTensorOps::endBatchAndSubmit() {
    if (!ready_ || !in_batch_) return false;
    in_batch_ = false;
    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS) {
        vkResetDescriptorPool(device_, desc_pool_, 0);
        last_error_ = "vkEndCommandBuffer failed in endBatchAndSubmit";
        return false;
    }
    vkResetFences(device_, 1, &submit_fence_);
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd_buf_;
    VkResult res = vkQueueSubmit(queue_, 1, &submitInfo, submit_fence_);
    if (res == VK_SUCCESS) {
        res = vkWaitForFences(device_, 1, &submit_fence_, VK_TRUE, UINT64_MAX);
    }
    vkResetDescriptorPool(device_, desc_pool_, 0);
    if (res != VK_SUCCESS) {
        last_error_ = "Batched Vulkan submit/wait failed (VkResult=" + std::to_string(res) + ")";
        return false;
    }
    return true;
}

bool VulkanTensorOps::runPipeline(VkPipeline pipeline,
                                  VkPipelineLayout pll,
                                  VkDescriptorSetLayout dsl,
                                  const std::vector<VkBuffer>& bindings,
                                  const void* push_data, uint32_t push_bytes,
                                  uint32_t group_x, uint32_t group_y, uint32_t group_z) {
    if (!ready_ || device_ == VK_NULL_HANDLE) {
        last_error_ = "VulkanTensorOps not ready";
        return false;
    }
    if (pipeline == VK_NULL_HANDLE || pll == VK_NULL_HANDLE || dsl == VK_NULL_HANDLE) {
        last_error_ = "Invalid pipeline handle in runPipeline";
        return false;
    }

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = desc_pool_;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &dsl;

    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkResult res = vkAllocateDescriptorSets(device_, &allocInfo, &desc_set);
    if (res != VK_SUCCESS) {
        last_error_ = "vkAllocateDescriptorSets failed (VkResult=" + std::to_string(res) + ")";
        return false;
    }

    std::vector<VkDescriptorBufferInfo> buf_infos(bindings.size());
    std::vector<VkWriteDescriptorSet> writes(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
        buf_infos[i].buffer = bindings[i];
        buf_infos[i].offset = 0;
        buf_infos[i].range = VK_WHOLE_SIZE;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = desc_set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].dstArrayElement = 0;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].descriptorCount = 1;
        writes[i].pBufferInfo = &buf_infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    if (in_batch_) {
        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pll, 0, 1, &desc_set, 0, nullptr);
        if (push_data && push_bytes > 0) {
            vkCmdPushConstants(cmd_buf_, pll, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
        }
        vkCmdDispatch(cmd_buf_, group_x, group_y, group_z);
        VkMemoryBarrier memBarrier{};
        memBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_buf_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memBarrier, 0, nullptr, 0, nullptr);
        return true;
    }

    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd_buf_, &beginInfo);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pll, 0, 1, &desc_set, 0, nullptr);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cmd_buf_, pll, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cmd_buf_, group_x, group_y, group_z);
    vkEndCommandBuffer(cmd_buf_);

    vkResetFences(device_, 1, &submit_fence_);
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd_buf_;

    res = vkQueueSubmit(queue_, 1, &submitInfo, submit_fence_);
    if (res == VK_SUCCESS) {
        res = vkWaitForFences(device_, 1, &submit_fence_, VK_TRUE, UINT64_MAX);
    }
    vkResetDescriptorPool(device_, desc_pool_, 0);

    if (res != VK_SUCCESS) {
        last_error_ = "Vulkan compute submit/wait failed (VkResult=" + std::to_string(res) + ")";
        return false;
    }

    return true;
}

VkBuffer VulkanTensorOps::getVkBuffer(const GPUBackend::Buffer& buf) {
    return vk_.vkBufferOf(buf);
}

bool VulkanTensorOps::uploadTensor(const std::string& name, const float* data, uint32_t n_elements) {
    if (!ready_ || !data || n_elements == 0) return false;

    auto it = tensors_.find(name);
    if (it != tensors_.end() && it->second.valid && it->second.n_elements == n_elements) {
        return vk_.upload(it->second.buf, data, n_elements, nullptr);
    }

    if (it != tensors_.end() && it->second.valid) {
        vk_.destroyBuffer(it->second.buf);
        tensors_.erase(it);
    }

    GPUBackend::Buffer buf = vk_.createBuffer(n_elements * sizeof(float));
    if (buf.id == 0) {
        last_error_ = "Failed to create buffer for tensor: " + name;
        return false;
    }

    if (!vk_.upload(buf, data, n_elements, nullptr)) {
        vk_.destroyBuffer(buf);
        last_error_ = "Failed to upload data for tensor: " + name;
        return false;
    }

    tensors_[name] = {buf, n_elements, true};
    return true;
}

bool VulkanTensorOps::downloadTensor(const std::string& name, float* dst, uint32_t n_elements) {
    if (!ready_ || !dst || n_elements == 0) return false;

    auto it = tensors_.find(name);
    if (it == tensors_.end() || !it->second.valid || it->second.n_elements < n_elements) {
        last_error_ = "Tensor not found or insufficient size: " + name;
        return false;
    }

    return vk_.download(it->second.buf, dst, n_elements, nullptr);
}

bool VulkanTensorOps::uploadQuantTensor(const std::string& name, const void* raw_data, size_t n_bytes,
                                        uint32_t qtype, uint32_t row_bytes, uint32_t rows, uint32_t cols) {
    if (!ready_ || !raw_data || n_bytes == 0 || !supportsQuantType(qtype)) return false;

    const size_t padded_bytes = (n_bytes + 3u) & ~size_t(3u);
    const uint32_t n_words = static_cast<uint32_t>(padded_bytes / sizeof(uint32_t));
    std::vector<uint8_t> padded(padded_bytes, 0);
    std::memcpy(padded.data(), raw_data, n_bytes);

    auto it = quant_tensors_.find(name);
    if (it != quant_tensors_.end() && it->second.valid) {
        vk_.destroyBuffer(it->second.buf);
        quant_tensors_.erase(it);
    }

    GPUBackend::Buffer buf = vk_.createBuffer(padded_bytes);
    if (buf.id == 0) {
        last_error_ = "Failed to create quantized buffer for tensor: " + name;
        return false;
    }
    if (!vk_.upload(buf, reinterpret_cast<const float*>(padded.data()), n_words, nullptr)) {
        vk_.destroyBuffer(buf);
        last_error_ = "Failed to upload quantized data for tensor: " + name;
        return false;
    }
    quant_tensors_[name] = {buf, n_bytes, qtype, row_bytes, rows, cols, true};
    return true;
}

bool VulkanTensorOps::hasQuantTensor(const std::string& name) const {
    auto it = quant_tensors_.find(name);
    return it != quant_tensors_.end() && it->second.valid;
}

bool VulkanTensorOps::qmatvecDevice(const std::string& W_name, const GPUBackend::Buffer& x_buf,
                                    GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols) {
    if (!ready_ || !p_qmatvec_.valid || m_rows == 0 || k_cols == 0) return false;
    auto it = quant_tensors_.find(W_name);
    if (it == quant_tensors_.end() || !it->second.valid) return false;
    struct PC { uint32_t m_rows, k_cols, qtype, row_bytes; } pc{m_rows, k_cols, it->second.qtype, it->second.row_bytes};
    static_assert(sizeof(PC) == 4 * sizeof(uint32_t), "qmatvec push constant size mismatch");
    return runPipeline(p_qmatvec_.pipeline, p_qmatvec_.pll, p_qmatvec_.dsl,
                       {getVkBuffer(it->second.buf), getVkBuffer(x_buf), getVkBuffer(out_buf)},
                       &pc, sizeof(pc), m_rows, 1, 1);
}

bool VulkanTensorOps::qmatvecHost(const std::string& W_name, const float* x_host, float* out_host,
                                  uint32_t m_rows, uint32_t k_cols) {
    if (!ready_ || !p_qmatvec_.valid || !x_host || !out_host || m_rows == 0 || k_cols == 0) return false;
    if (tmp_x_elems_ < k_cols || tmp_x_.id == 0) {
        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        tmp_x_ = vk_.createBuffer(k_cols * sizeof(float));
        tmp_x_elems_ = k_cols;
    }
    if (tmp_out_elems_ < m_rows || tmp_out_.id == 0) {
        if (tmp_out_.id != 0) vk_.destroyBuffer(tmp_out_);
        tmp_out_ = vk_.createBuffer(m_rows * sizeof(float));
        tmp_out_elems_ = m_rows;
    }
    if (!vk_.upload(tmp_x_, x_host, k_cols, nullptr)) return false;
    if (!qmatvecDevice(W_name, tmp_x_, tmp_out_, m_rows, k_cols)) return false;
    return vk_.download(tmp_out_, out_host, m_rows, nullptr);
}

bool VulkanTensorOps::qmatmulDevice(const std::string& W_name, const GPUBackend::Buffer& X_buf,
                                    GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols, uint32_t batch_n) {
    if (!ready_ || !p_qmatmul_.valid || m_rows == 0 || k_cols == 0 || batch_n == 0) return false;
    auto it = quant_tensors_.find(W_name);
    if (it == quant_tensors_.end() || !it->second.valid) return false;
    struct PC { uint32_t m_rows, k_cols, qtype, row_bytes, batch_n; } pc{
        m_rows, k_cols, it->second.qtype, it->second.row_bytes, batch_n
    };
    static_assert(sizeof(PC) == 5 * sizeof(uint32_t), "qmatmul push constant size mismatch");
    const uint32_t gy = (batch_n + 3u) / 4u;
    return runPipeline(p_qmatmul_.pipeline, p_qmatmul_.pll, p_qmatmul_.dsl,
                       {getVkBuffer(it->second.buf), getVkBuffer(X_buf), getVkBuffer(out_buf)},
                       &pc, sizeof(pc), m_rows, gy, 1);
}

bool VulkanTensorOps::rmsnormDevice(const GPUBackend::Buffer& x_buf, const std::string& weight_name,
                                    GPUBackend::Buffer& out_buf, uint32_t n, float eps) {
    if (!ready_ || !p_rmsnorm_.valid || n == 0) return false;
    auto it = tensors_.find(weight_name);
    if (it == tensors_.end() || !it->second.valid) return false;
    struct PC { uint32_t n; float eps; } pc{n, eps};
    return runPipeline(p_rmsnorm_.pipeline, p_rmsnorm_.pll, p_rmsnorm_.dsl,
                       {getVkBuffer(x_buf), getVkBuffer(it->second.buf), getVkBuffer(out_buf)},
                       &pc, sizeof(pc), 1, 1, 1);
}

bool VulkanTensorOps::elemwiseDevice(const GPUBackend::Buffer& a_buf, const GPUBackend::Buffer& b_buf,
                                     GPUBackend::Buffer& out_buf, uint32_t n, uint32_t op_type) {
    if (!ready_ || !p_elemwise_.valid || n == 0) return false;
    struct PC { uint32_t n, op_type; } pc{n, op_type};
    return runPipeline(p_elemwise_.pipeline, p_elemwise_.pll, p_elemwise_.dsl,
                       {getVkBuffer(a_buf), getVkBuffer(b_buf), getVkBuffer(out_buf)},
                       &pc, sizeof(pc), (n + 255u) / 256u, 1, 1);
}

bool VulkanTensorOps::qkNormRopeKvDevice(GPUBackend::Buffer& q_buf, GPUBackend::Buffer& k_buf,
                                         const GPUBackend::Buffer& v_buf,
                                         const GPUBackend::Buffer& q_norm_buf, const GPUBackend::Buffer& k_norm_buf,
                                         GPUBackend::Buffer& k_cache_buf, GPUBackend::Buffer& v_cache_buf,
                                         uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t rope_dim,
                                         uint32_t max_seq_len, uint32_t pos, uint32_t neox,
                                         uint32_t has_q_norm, uint32_t has_k_norm,
                                         float eps, float rope_base, float rope_scale) {
    if (!ready_ || !p_qknorm_rope_kv_.valid) return false;
    struct PC {
        uint32_t n_heads, n_kv_heads, head_dim, rope_dim, max_seq_len, pos, neox, has_q_norm, has_k_norm;
        float eps, rope_base, rope_scale;
    } pc{n_heads, n_kv_heads, head_dim, rope_dim, max_seq_len, pos, neox, has_q_norm, has_k_norm,
         eps, rope_base, rope_scale};
    static_assert(sizeof(PC) == 12 * sizeof(uint32_t), "qknorm_rope_kv push constant size mismatch");
    return runPipeline(p_qknorm_rope_kv_.pipeline, p_qknorm_rope_kv_.pll, p_qknorm_rope_kv_.dsl,
                       {getVkBuffer(q_buf), getVkBuffer(k_buf), getVkBuffer(v_buf),
                        getVkBuffer(q_norm_buf), getVkBuffer(k_norm_buf),
                        getVkBuffer(k_cache_buf), getVkBuffer(v_cache_buf)},
                       &pc, sizeof(pc), n_heads + n_kv_heads, 1, 1);
}

bool VulkanTensorOps::gqaAttentionDevice(const GPUBackend::Buffer& q_buf, const GPUBackend::Buffer& k_cache_buf,
                                         const GPUBackend::Buffer& v_cache_buf, GPUBackend::Buffer& out_buf,
                                         uint32_t seq_len, uint32_t start_t, uint32_t n_heads, uint32_t n_kv_heads,
                                         uint32_t head_dim, uint32_t max_seq_len, float scale, float softcap) {
    if (!ready_ || !p_gqa_attn_.valid) return false;
    struct PC {
        uint32_t seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len;
        float scale, softcap;
    } pc{seq_len, start_t, n_heads, n_kv_heads, head_dim, max_seq_len, scale, softcap};
    static_assert(sizeof(PC) == 8 * sizeof(uint32_t), "gqa_attention push constant size mismatch");
    return runPipeline(p_gqa_attn_.pipeline, p_gqa_attn_.pll, p_gqa_attn_.dsl,
                       {getVkBuffer(q_buf), getVkBuffer(k_cache_buf), getVkBuffer(v_cache_buf), getVkBuffer(out_buf)},
                       &pc, sizeof(pc), n_heads, 1, 1);
}

bool VulkanTensorOps::moeTopKDevice(const GPUBackend::Buffer& logits_buf, GPUBackend::Buffer& top_experts_buf,
                                    GPUBackend::Buffer& top_weights_buf, uint32_t batch_n,
                                    uint32_t n_experts, uint32_t k_used, uint32_t norm_weights, float weight_scale) {
    if (!ready_ || !p_moe_topk_.valid || batch_n == 0) return false;
    struct PC { uint32_t n_experts, k_used, norm_weights; float weight_scale; } pc{
        n_experts, k_used, norm_weights, weight_scale
    };
    static_assert(sizeof(PC) == 4 * sizeof(uint32_t), "moe_topk push constant size mismatch");
    return runPipeline(p_moe_topk_.pipeline, p_moe_topk_.pll, p_moe_topk_.dsl,
                       {getVkBuffer(logits_buf), getVkBuffer(top_experts_buf), getVkBuffer(top_weights_buf)},
                       &pc, sizeof(pc), batch_n, 1, 1);
}

bool VulkanTensorOps::argmaxDevice(const GPUBackend::Buffer& logits_buf, GPUBackend::Buffer& best_token_buf, uint32_t n) {
    if (!ready_ || !p_argmax_.valid || n == 0) return false;
    struct PC { uint32_t n; } pc{n};
    static_assert(sizeof(PC) == sizeof(uint32_t), "argmax push constant size mismatch");
    return runPipeline(p_argmax_.pipeline, p_argmax_.pll, p_argmax_.dsl,
                       {getVkBuffer(logits_buf), getVkBuffer(best_token_buf)},
                       &pc, sizeof(pc), 1, 1, 1);
}

GPUBackend::Buffer VulkanTensorOps::allocTransient(uint32_t n_elements) {
    if (!ready_ || n_elements == 0) return {};
    return vk_.createBuffer(n_elements * sizeof(float));
}

void VulkanTensorOps::freeTransient(GPUBackend::Buffer& buf) {
    if (buf.id != 0) {
        vk_.destroyBuffer(buf);
    }
}

bool VulkanTensorOps::matvec(const std::string& A_name, const GPUBackend::Buffer& x_buf,
                             GPUBackend::Buffer& out_buf, uint32_t m_rows, uint32_t k_cols) {
    if (!ready_ || m_rows == 0 || k_cols == 0) return false;

    auto it = tensors_.find(A_name);
    if (it == tensors_.end() || !it->second.valid) {
        last_error_ = "Matrix tensor not found: " + A_name;
        return false;
    }

    VkBuffer A_vk = getVkBuffer(it->second.buf);
    VkBuffer x_vk = getVkBuffer(x_buf);
    VkBuffer out_vk = getVkBuffer(out_buf);

    if (A_vk == VK_NULL_HANDLE || x_vk == VK_NULL_HANDLE || out_vk == VK_NULL_HANDLE) {
        last_error_ = "Invalid VkBuffer handle for matvec";
        return false;
    }

    struct PC {
        uint32_t m_rows;
        uint32_t k_cols;
    } pc{m_rows, k_cols};

    return runPipeline(p_matvec_.pipeline, p_matvec_.pll, p_matvec_.dsl,
                       {A_vk, x_vk, out_vk},
                       &pc, sizeof(pc),
                       m_rows, 1, 1);
}

bool VulkanTensorOps::matvecHost(const std::string& A_name,
                                 const float* x_host, float* out_host,
                                 uint32_t m_rows, uint32_t k_cols) {
    if (!ready_ || !x_host || !out_host || m_rows == 0 || k_cols == 0) return false;

    if (tmp_x_elems_ < k_cols || tmp_x_.id == 0) {
        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        tmp_x_ = vk_.createBuffer(k_cols * sizeof(float));
        tmp_x_elems_ = k_cols;
    }
    if (tmp_out_elems_ < m_rows || tmp_out_.id == 0) {
        if (tmp_out_.id != 0) vk_.destroyBuffer(tmp_out_);
        tmp_out_ = vk_.createBuffer(m_rows * sizeof(float));
        tmp_out_elems_ = m_rows;
    }

    if (!vk_.upload(tmp_x_, x_host, k_cols, nullptr)) return false;

    if (!matvec(A_name, tmp_x_, tmp_out_, m_rows, k_cols)) return false;

    return vk_.download(tmp_out_, out_host, m_rows, nullptr);
}

bool VulkanTensorOps::rmsnorm(const float* x_host, const std::string& weight_name,
                              float* out_host, uint32_t n, float eps) {
    if (!ready_ || !x_host || !out_host || n == 0) return false;

    auto it = tensors_.find(weight_name);
    if (it == tensors_.end() || !it->second.valid) {
        last_error_ = "Weight tensor not found: " + weight_name;
        return false;
    }

    if (tmp_x_elems_ < n || tmp_x_.id == 0) {
        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        tmp_x_ = vk_.createBuffer(n * sizeof(float));
        tmp_x_elems_ = n;
    }
    if (tmp_out_elems_ < n || tmp_out_.id == 0) {
        if (tmp_out_.id != 0) vk_.destroyBuffer(tmp_out_);
        tmp_out_ = vk_.createBuffer(n * sizeof(float));
        tmp_out_elems_ = n;
    }

    if (!vk_.upload(tmp_x_, x_host, n, nullptr)) return false;

    VkBuffer x_vk = getVkBuffer(tmp_x_);
    VkBuffer w_vk = getVkBuffer(it->second.buf);
    VkBuffer out_vk = getVkBuffer(tmp_out_);

    struct PC {
        uint32_t n;
        float eps;
    } pc{n, eps};

    if (!runPipeline(p_rmsnorm_.pipeline, p_rmsnorm_.pll, p_rmsnorm_.dsl,
                     {x_vk, w_vk, out_vk},
                     &pc, sizeof(pc),
                     1, 1, 1)) {
        return false;
    }

    return vk_.download(tmp_out_, out_host, n, nullptr);
}

bool VulkanTensorOps::elemwise(const float* a_host, const float* b_host,
                               float* out_host, uint32_t n, uint32_t op_type) {
    if (!ready_ || !a_host || !out_host || n == 0) return false;

    if (tmp_x_elems_ < n || tmp_x_.id == 0) {
        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        tmp_x_ = vk_.createBuffer(n * sizeof(float));
        tmp_x_elems_ = n;
    }
    if (tmp_b_elems_ < n || tmp_b_.id == 0) {
        if (tmp_b_.id != 0) vk_.destroyBuffer(tmp_b_);
        tmp_b_ = vk_.createBuffer(n * sizeof(float));
        tmp_b_elems_ = n;
    }
    if (tmp_out_elems_ < n || tmp_out_.id == 0) {
        if (tmp_out_.id != 0) vk_.destroyBuffer(tmp_out_);
        tmp_out_ = vk_.createBuffer(n * sizeof(float));
        tmp_out_elems_ = n;
    }

    if (!vk_.upload(tmp_x_, a_host, n, nullptr)) return false;
    if (b_host) {
        if (!vk_.upload(tmp_b_, b_host, n, nullptr)) return false;
    }

    VkBuffer a_vk = getVkBuffer(tmp_x_);
    VkBuffer b_vk = getVkBuffer(tmp_b_);
    VkBuffer out_vk = getVkBuffer(tmp_out_);

    struct PC {
        uint32_t n;
        uint32_t op_type;
    } pc{n, op_type};

    uint32_t group_x = (n + 255) / 256;
    if (!runPipeline(p_elemwise_.pipeline, p_elemwise_.pll, p_elemwise_.dsl,
                     {a_vk, b_vk, out_vk},
                     &pc, sizeof(pc),
                     group_x, 1, 1)) {
        return false;
    }

    return vk_.download(tmp_out_, out_host, n, nullptr);
}

bool VulkanTensorOps::softmax(float* x_host, uint32_t n) {
    if (!ready_ || !x_host || n == 0) return false;

    if (tmp_x_elems_ < n || tmp_x_.id == 0) {
        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        tmp_x_ = vk_.createBuffer(n * sizeof(float));
        tmp_x_elems_ = n;
    }

    if (!vk_.upload(tmp_x_, x_host, n, nullptr)) return false;

    VkBuffer x_vk = getVkBuffer(tmp_x_);

    struct PC {
        uint32_t n;
    } pc{n};

    if (!runPipeline(p_softmax_.pipeline, p_softmax_.pll, p_softmax_.dsl,
                     {x_vk},
                     &pc, sizeof(pc),
                     1, 1, 1)) {
        return false;
    }

    return vk_.download(tmp_x_, x_host, n, nullptr);
}

void VulkanTensorOps::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkQueueWaitIdle(queue_);

        auto destroyPipeline = [this](Pipeline& p) {
            if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
            if (p.pll != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, p.pll, nullptr);
            if (p.dsl != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
            p = Pipeline{};
        };

        destroyPipeline(p_matvec_);
        destroyPipeline(p_rmsnorm_);
        destroyPipeline(p_elemwise_);
        destroyPipeline(p_softmax_);
        destroyPipeline(p_qmatvec_);
        destroyPipeline(p_qmatmul_);
        destroyPipeline(p_qknorm_rope_kv_);
        destroyPipeline(p_gqa_attn_);
        destroyPipeline(p_moe_topk_);
        destroyPipeline(p_argmax_);

        if (cmd_buf_ != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd_buf_);
            cmd_buf_ = VK_NULL_HANDLE;
        }
        if (submit_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(device_, submit_fence_, nullptr);
            submit_fence_ = VK_NULL_HANDLE;
        }
        if (pipeline_cache_ != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        in_batch_ = false;
        is_software_device_ = false;

        if (desc_pool_ != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }

        if (tmp_x_.id != 0) vk_.destroyBuffer(tmp_x_);
        if (tmp_out_.id != 0) vk_.destroyBuffer(tmp_out_);
        if (tmp_b_.id != 0) vk_.destroyBuffer(tmp_b_);
        tmp_x_elems_ = 0;
        tmp_out_elems_ = 0;
        tmp_b_elems_ = 0;

        for (auto& kv : tensors_) {
            if (kv.second.valid && kv.second.buf.id != 0) {
                vk_.destroyBuffer(kv.second.buf);
            }
        }
        tensors_.clear();

        for (auto& kv : quant_tensors_) {
            if (kv.second.valid && kv.second.buf.id != 0) {
                vk_.destroyBuffer(kv.second.buf);
            }
        }
        quant_tensors_.clear();
    }

    vk_.shutdown();

    device_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
    ready_ = false;
}

} // namespace hydroxl
} // namespace agr

#endif // AGR_HAVE_VULKAN
