// src/orchestration/OrchestratorInit.cpp
// Phase 21 / Phase 27: Default Backend Registration

#include "orchestration/OrchestratorInit.h"
#include <string>
#include <vector>

namespace agr {
namespace orchestration {

namespace {

std::vector<int> llamaCppSupportedQuantIds() {
    return {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};
}

std::vector<std::string> llamaCppSupportedDtypes() {
    return {"F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ*"};
}

} // namespace

void register_default_backends(EngineOrchestrator& orch, const HardwareDetector& hw) {
    // HydroXL CPU backend
    BackendCapabilities cpu;
    cpu.backend_id = "hydroxl_cpu";
    cpu.backend_family = "CPU";
    cpu.engine_family = "HydroXL";
    cpu.supported_quant_types = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 20, 23};
    cpu.supported_arch = {
        "llama", "qwen2", "qwen2_vl", "qwen3", "qwen3moe",
        "mistral", "mistral3",
        "phi2", "phi3",
        "gemma", "gemma2"
    };
    cpu.supported_ops = {"matvec", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
    cpu.supported_dtypes = {"F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL", "IQ4_XS"};
    cpu.execution_features = {"streaming", "cancellation", "time_budget", "stop_sequences", "thread_pool", "mmap_quantized"};
    cpu.uses_quantized_weights = true;
    cpu.requires_cuda = false;
    cpu.requires_vulkan = false;
    cpu.requires_metal = false;
    cpu.min_vram_bytes = 0;
    cpu.min_ram_bytes = 512 * 1024 * 1024;  // 512 MB minimum
    cpu.relative_throughput = 1.0f;
    cpu.init_cost_ms = 2000.0f;
    cpu.priority = 10;
    orch.register_backend(cpu);

    // HydroXL Vulkan backend (if Vulkan is available)
    if (hw.has_vulkan()) {
        BackendCapabilities vk;
        vk.backend_id = "hydroxl_vulkan";
        vk.backend_family = "Vulkan";
        vk.engine_family = "HydroXL";
        // Shaders implement ops for quants 0, 1, 7, 8 directly; quant 12 (Q4_K)
        // routes natively to CPU orchestrator target.
        vk.supported_quant_types = {0, 1, 7, 8};
        vk.supported_arch = {
            "llama", "qwen2", "qwen2_vl", "qwen3", "qwen3moe",
            "mistral", "mistral3",
            "phi2", "phi3",
            "gemma", "gemma2"
        };
        vk.supported_ops = {"matvec", "rmsnorm", "elemwise", "swiglu", "softmax"};
        vk.supported_dtypes = {"F32", "F16", "Q5_1", "Q8_0"};
        vk.execution_features = {"streaming", "cancellation", "time_budget", "spirv_compute", "cpu_attention_hybrid"};
        vk.requires_cuda = false;
        vk.requires_vulkan = true;
        vk.requires_metal = false;
        const auto* vdev = hw.best_vulkan_gpu();
        vk.target_device_index = (vdev && vdev->vulkan_device_index >= 0) ? vdev->vulkan_device_index : 0;
        vk.supports_unified_memory = vdev ? vdev->is_unified_memory : false;
        vk.min_vram_bytes = 0;
        vk.min_ram_bytes = 512 * 1024 * 1024;
        vk.relative_throughput = 2.5f;
        vk.init_cost_ms = 500.0f;
        vk.priority = 20;
        orch.register_backend(vk);
    }

    // HydroXL Metal backend (if compiled with Metal and Apple Silicon / Metal GPU is available)
    if (HardwareDetector::metal_inference_compiled() && hw.has_metal()) {
        const auto* mdev = hw.best_metal_gpu();
        BackendCapabilities hmtl;
        hmtl.backend_id = "hydroxl_metal";
        hmtl.backend_family = "Metal";
        hmtl.engine_family = "HydroXL";
        hmtl.supported_quant_types = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 20, 23};
        hmtl.supported_arch = {
            "llama", "qwen2", "qwen2_vl", "qwen3", "qwen3moe",
            "mistral", "mistral3",
            "phi2", "phi3",
            "gemma", "gemma2"
        };
        hmtl.supported_ops = {"matvec", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
        hmtl.supported_dtypes = {"F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ4_NL", "IQ4_XS"};
        hmtl.execution_features = {"streaming", "cancellation", "time_budget", "msl_compute", "unified_memory_zero_copy", "mmap_quantized", "moe_routing"};
        hmtl.requires_metal = true;
        hmtl.uses_quantized_weights = true;
        hmtl.target_device_index = (mdev && mdev->metal_device_index >= 0) ? mdev->metal_device_index : 0;
        hmtl.supports_unified_memory = mdev ? mdev->is_unified_memory : true;
        hmtl.min_vram_bytes = 0;
        hmtl.min_ram_bytes = 512 * 1024 * 1024;
        hmtl.relative_throughput = 5.0f;
        hmtl.init_cost_ms = 300.0f;
        hmtl.estimated_transfer_overhead_ms = 0.0;
        hmtl.priority = 27;
        orch.register_backend(hmtl);
    }

    // Metal backend via llama.cpp GGML_METAL (supports full quantized formats)
    if (HardwareDetector::metal_inference_compiled() && hw.has_metal()) {
        const auto* mdev = hw.best_metal_gpu();
        BackendCapabilities mtl;
        mtl.backend_id = "metal";
        mtl.backend_family = "Metal";
        mtl.engine_family = "llama.cpp";
        mtl.supported_quant_types = llamaCppSupportedQuantIds();
        mtl.supported_ops = {"matvec", "matmul", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
        mtl.supported_dtypes = llamaCppSupportedDtypes();
        mtl.execution_features = {"streaming", "cancellation", "time_budget", "ggml_metal", "quantized_kernels", "unified_memory", "multi_gpu"};
        mtl.requires_metal = true;
        mtl.target_device_index = (mdev && mdev->metal_device_index >= 0) ? mdev->metal_device_index : 0;
        mtl.supports_unified_memory = mdev ? mdev->is_unified_memory : true;
        mtl.supports_multi_gpu = true;
        mtl.uses_quantized_weights = true;
        mtl.min_vram_bytes = 256ULL * 1024 * 1024;
        mtl.min_ram_bytes = 512 * 1024 * 1024;
        mtl.relative_throughput = 6.0f;
        mtl.init_cost_ms = 400.0f;
        mtl.estimated_transfer_overhead_ms = 0.0;
        mtl.priority = 28;
        orch.register_backend(mtl);
    }

    // CUDA backend: real inference through llama.cpp's GGML_CUDA backend
    // (LlamaCppEngineAdapter). Registered only in binaries built with
    // HETEROACCEL_ENABLE_CUDA; whether it is *usable* is decided per run by
    // BackendCapabilities::is_available() against the detected CUDA devices.
#if defined(HETEROACCEL_CUDA_ENABLED) && HETEROACCEL_CUDA_ENABLED
    {
        const auto* cdev = hw.best_cuda_gpu();
        BackendCapabilities cuda_b;
        cuda_b.backend_id = "cuda";
        cuda_b.backend_family = "CUDA";
        cuda_b.engine_family = "llama.cpp";
        cuda_b.supported_quant_types = llamaCppSupportedQuantIds();
        cuda_b.supported_ops = {"matvec", "matmul", "rmsnorm", "rope", "attention", "softmax", "elemwise", "swiglu", "geglu", "dequant"};
        cuda_b.supported_dtypes = llamaCppSupportedDtypes();
        cuda_b.execution_features = {"streaming", "cancellation", "time_budget", "ggml_cuda", "quantized_kernels", "multi_gpu"};
        cuda_b.requires_cuda = true;
        cuda_b.requires_vulkan = false;
        cuda_b.requires_metal = false;
        cuda_b.target_device_index = (cdev && cdev->cuda_device_index >= 0) ? cdev->cuda_device_index : 0;
        cuda_b.supports_unified_memory = cdev ? cdev->is_unified_memory : false;
        cuda_b.supports_multi_gpu = true;
        cuda_b.uses_quantized_weights = true;
        cuda_b.min_vram_bytes = 512ULL * 1024 * 1024;
        cuda_b.min_ram_bytes = 512 * 1024 * 1024;
        cuda_b.relative_throughput = 12.0f;
        cuda_b.init_cost_ms = 3000.0f;
        cuda_b.priority = 30;
        orch.register_backend(cuda_b);
    }
#endif
}
} // namespace orchestration
} // namespace agr
