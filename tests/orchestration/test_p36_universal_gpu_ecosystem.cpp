// tests/orchestration/test_p36_universal_gpu_ecosystem.cpp
// Phase 36: Universal GPU Ecosystem, Intelligent Backend Selection, Multi-GPU Placement,
// Failure/Fallback & Collaborative Routing Tests.

#include "mini_test.h"

#include "collaboration/WorkloadPartitioner.h"
#include "gpu/GPUBackend.h"
#include "gpu/MetalBackend.h"
#include "gpu/VulkanBackend.h"
#include "orchestration/BackendCapabilities.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/MultiGpuPlanner.h"
#include "orchestration/OrchestratorInit.h"
#include "orchestration/PerfProfile.h"

#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::orchestration;

namespace {

DeviceInfo makeCpuDevice() {
    DeviceInfo d;
    d.name = "Mock 16-Core Host CPU";
    d.vendor = DeviceInfo::Vendor::Unknown;
    d.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::CPU);
    d.system_ram_bytes = 32ULL * 1024 * 1024 * 1024;
    return d;
}

DeviceInfo makeCudaDevice(int idx, const std::string& name, size_t vram_gb, double bw_gbps) {
    DeviceInfo d;
    d.name = name;
    d.vendor = DeviceInfo::Vendor::NVIDIA;
    d.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::CUDA);
    d.cuda_ok = true;
    d.cuda_device_index = idx;
    d.cuda_compute_major = 8;
    d.cuda_compute_minor = 9;
    d.cuda_total_bytes = vram_gb * 1024ULL * 1024 * 1024;
    d.vram_bytes = d.cuda_total_bytes;
    d.estimated_memory_bandwidth_gbps = bw_gbps;
    return d;
}

DeviceInfo makeMetalDevice(int idx, const std::string& name, size_t ws_gb, double bw_gbps) {
    DeviceInfo d;
    d.name = name;
    d.vendor = DeviceInfo::Vendor::Apple;
    d.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::Metal);
    d.metal_ok = true;
    d.metal_device_index = idx;
    d.is_unified_memory = true;
    d.metal_gpu_family = "Apple9";
    d.vram_bytes = ws_gb * 1024ULL * 1024 * 1024;
    d.max_buffer_bytes = (ws_gb * 3 / 4) * 1024ULL * 1024 * 1024;
    d.estimated_memory_bandwidth_gbps = bw_gbps;
    return d;
}

DeviceInfo makeVulkanDevice(int idx, DeviceInfo::Vendor v, const std::string& name,
                            size_t vram_gb, bool unified, double bw_gbps) {
    DeviceInfo d;
    d.name = name;
    d.vendor = v;
    d.api_support = static_cast<uint32_t>(DeviceInfo::APISupport::Vulkan);
    d.vulkan_ok = true;
    d.vulkan_device_index = idx;
    d.vulkan_device_name = name;
    d.vram_bytes = vram_gb * 1024ULL * 1024 * 1024;
    d.is_unified_memory = unified;
    d.estimated_memory_bandwidth_gbps = bw_gbps;
    return d;
}

class FailingInitEngine : public IInferenceEngine {
public:
    explicit FailingInitEngine(std::string id) : id_(std::move(id)) {}
    bool initialize(const std::string&, std::string& err) override {
        err = "simulated driver initialization failure on " + id_;
        return false;
    }
    InferenceResult run(const InferenceRequest&) override { return {}; }
    void shutdown() override {}
    std::string backend_id() const override { return id_; }
    bool is_ready() const override { return false; }
private:
    std::string id_;
};

class WorkingStubEngine : public IInferenceEngine {
public:
    explicit WorkingStubEngine(std::string id) : id_(std::move(id)) {}
    bool initialize(const std::string&, std::string&) override { ready_ = true; return true; }
    InferenceResult run(const InferenceRequest& req) override {
        InferenceResult r;
        r.success = true;
        r.backend_used = id_;
        r.output_tokens = req.max_new_tokens;
        return r;
    }
    void shutdown() override { ready_ = false; }
    std::string backend_id() const override { return id_; }
    bool is_ready() const override { return ready_; }
private:
    std::string id_;
    bool ready_ = false;
};

} // namespace

static void testRuntimeRegistrationHealthAndCapabilities() {
    std::cout << "\n[Suite 1] Runtime Backend Registration, Health Checks & Capabilities\n";
    auto& hw = HardwareDetector::instance();
    hw.set_mock_environment({makeCpuDevice()}, 16ULL * 1024 * 1024 * 1024, false, false, false);

    auto& orch = EngineOrchestrator::instance();
    orch.reset();
    register_default_backends(orch, hw);

    // Custom accelerator registration
    BackendCapabilities custom;
    custom.backend_id = "custom_accel";
    custom.backend_family = "Vulkan";
    custom.engine_family = "HydroXL";
    custom.supported_quant_types = {0, 1, 8, 12};
    custom.supported_arch = {"llama", "qwen2"};
    custom.supported_ops = {"matvec", "rmsnorm", "attention", "softmax"};
    custom.supported_dtypes = {"F16", "Q8_0", "Q4_K"};
    custom.execution_features = {"streaming", "fp16_compute"};
    custom.relative_throughput = 5.0f;
    custom.priority = 30;
    orch.register_backend(custom);

    BackendCapabilities fetched;
    AGR_CHECK(orch.get_backend("custom_accel", fetched));
    AGR_CHECK(fetched.healthy);
    AGR_CHECK(fetched.supports_ops({"MatVec", "Attention"}));
    AGR_CHECK(!fetched.supports_ops({"matvec", "tensor_cores_fp8"}));

    // Selection rejects missing required op when CPU fallback is disabled,
    // and falls back to CPU cleanly when fallback is allowed
    EngineOrchestrator::SelectionRequest req;
    req.model_arch = "qwen2";
    req.quant_type = 12;
    req.model_size_bytes = 512ULL * 1024 * 1024;
    req.required_ops = {"tensor_cores_fp8"};
    req.allow_cpu_fallback = false;
    auto no_op = orch.select_backend(req);
    AGR_CHECK(no_op.selected_backend.empty());

    req.allow_cpu_fallback = true;
    auto fallback_op = orch.select_backend(req);
    AGR_CHECK(fallback_op.selected_backend == "hydroxl_cpu");
    AGR_CHECK(fallback_op.is_fallback);

    // Selection picks healthy custom_accel for supported ops
    req.required_ops = {"matvec", "attention"};
    auto ok_sel = orch.select_backend(req);
    AGR_CHECK(ok_sel.selected_backend == "custom_accel");
    AGR_CHECK(!ok_sel.evaluations.empty());

    // Mark unhealthy -> rejected, falls back to hydroxl_cpu
    AGR_CHECK(orch.set_backend_health("custom_accel", false, "thermal throttle"));
    auto degraded = orch.select_backend(req);
    AGR_CHECK(degraded.selected_backend == "hydroxl_cpu");
    bool found_unhealthy_reason = false;
    for (const auto& r : degraded.rejected_backends) {
        if (r.find("custom_accel") != std::string::npos && r.find("unhealthy") != std::string::npos) {
            found_unhealthy_reason = true;
        }
    }
    AGR_CHECK(found_unhealthy_reason);

    // Re-enable health -> selected again; unregister -> removed cleanly
    AGR_CHECK(orch.set_backend_health("custom_accel", true, "OK"));
    AGR_CHECK(orch.select_backend(req).selected_backend == "custom_accel");
    AGR_CHECK(orch.unregister_backend("custom_accel"));
    AGR_CHECK(!orch.get_backend("custom_accel", fetched));
    AGR_CHECK(!orch.unregister_backend("does_not_exist"));
}

static void testSimulatedMultiVendorDiscovery() {
    std::cout << "\n[Suite 2] Simulated Multi-Vendor Ecosystem Discovery (CUDA + Metal + AMD/Intel Vulkan)\n";
    auto& hw = HardwareDetector::instance();
    std::vector<DeviceInfo> devs = {
        makeCpuDevice(),
        makeCudaDevice(0, "NVIDIA GeForce RTX 4090 (Simulated)", 24, 1008.0),
        makeMetalDevice(0, "Apple M5 Pro (Simulated)", 18, 273.0),
        makeVulkanDevice(0, DeviceInfo::Vendor::AMD, "AMD Radeon RX 7900 XTX (Simulated)", 24, false, 960.0),
        makeVulkanDevice(1, DeviceInfo::Vendor::Intel, "Intel Arc B580 (Simulated)", 12, false, 456.0),
    };
    hw.set_mock_environment(devs, 32ULL * 1024 * 1024 * 1024, true, true, true);

    AGR_CHECK(hw.has_cuda());
    AGR_CHECK(hw.has_metal());
    AGR_CHECK(hw.has_vulkan());
    AGR_CHECK(hw.has_physical_vulkan_gpu());
    AGR_CHECK(hw.gpu_devices().size() == 4);
    AGR_CHECK(hw.devices_for_api(DeviceInfo::APISupport::CUDA).size() == 1);
    AGR_CHECK(hw.devices_for_api(DeviceInfo::APISupport::Metal).size() == 1);
    AGR_CHECK(hw.devices_for_api(DeviceInfo::APISupport::Vulkan).size() == 2);
    AGR_CHECK(hw.best_cuda_gpu() != nullptr && hw.best_cuda_gpu()->cuda_device_index == 0);
    AGR_CHECK(hw.best_metal_gpu() != nullptr && hw.best_metal_gpu()->is_unified_memory);
    AGR_CHECK(hw.best_vulkan_gpu() != nullptr && hw.best_vulkan_gpu()->vendor == DeviceInfo::Vendor::AMD);
}

static void testIntelligentVendorNeutralSelection() {
    std::cout << "\n[Suite 3] Intelligent Vendor-Neutral Adaptive Backend Selection\n";
    auto& hw = HardwareDetector::instance();
    auto& orch = EngineOrchestrator::instance();

    // Case A: PCIe GPU with high transfer overhead vs Unified-Memory GPU on small latency workload
    hw.set_mock_environment(
        {
            makeCpuDevice(),
            makeCudaDevice(0, "Simulated Discrete GPU", 16, 400.0),
            makeMetalDevice(0, "Simulated Unified GPU", 16, 400.0)
        },
        24ULL * 1024 * 1024 * 1024,
        false, true, true);

    orch.reset();

    BackendCapabilities cpu;
    cpu.backend_id = "hydroxl_cpu";
    cpu.backend_family = "CPU";
    cpu.supported_quant_types = {0, 1, 8, 12};
    cpu.supported_arch = {"llama", "qwen2"};
    cpu.relative_throughput = 1.0f;
    cpu.init_cost_ms = 500.0f;
    cpu.priority = 10;
    orch.register_backend(cpu);

    BackendCapabilities pcie_gpu;
    pcie_gpu.backend_id = "pcie_gpu";
    pcie_gpu.backend_family = "CUDA";
    pcie_gpu.supported_quant_types = {0, 1, 8, 12};
    pcie_gpu.supported_arch = {"llama", "qwen2"};
    pcie_gpu.requires_cuda = true;
    pcie_gpu.supports_unified_memory = false;
    pcie_gpu.estimated_transfer_overhead_ms = 25.0;
    pcie_gpu.relative_throughput = 4.0f;
    pcie_gpu.init_cost_ms = 500.0f;
    pcie_gpu.priority = 25;
    orch.register_backend(pcie_gpu);

    BackendCapabilities unified_gpu;
    unified_gpu.backend_id = "unified_gpu";
    unified_gpu.backend_family = "Metal";
    unified_gpu.supported_quant_types = {0, 1, 8, 12};
    unified_gpu.supported_arch = {"llama", "qwen2"};
    unified_gpu.requires_metal = true;
    unified_gpu.supports_unified_memory = true;
    unified_gpu.estimated_transfer_overhead_ms = 0.0;
    unified_gpu.relative_throughput = 4.0f;
    unified_gpu.init_cost_ms = 500.0f;
    unified_gpu.priority = 24;
    orch.register_backend(unified_gpu);

    EngineOrchestrator::SelectionRequest req;
    req.model_arch = "qwen2";
    req.quant_type = 8;
    req.model_size_bytes = 512ULL * 1024 * 1024;
    req.prefer_latency = true;
    req.workload_tokens = 16;

    auto res = orch.select_backend(req);
    std::cout << "  Selected on equal-BW unified vs PCIe small latency workload: "
              << res.selected_backend << " (score=" << res.score << ")\n";
    AGR_CHECK(res.selected_backend == "unified_gpu");
    AGR_CHECK(!res.score_breakdown.empty());
    AGR_CHECK(res.evaluations.size() == 3);

    // Case B: PerfProfile historical override promotes observed winner
    PerfProfile prof;
    prof.record("pcie_gpu", "synthetic", 8, 12, 1024, 185.0f);
    prof.record("unified_gpu", "synthetic", 8, 12, 1024, 42.0f);
    orch.load_perf_profile(prof);

    req.prefer_latency = false;
    req.workload_tokens = 512;
    auto hist_res = orch.select_backend(req);
    AGR_CHECK(hist_res.selected_backend == "pcie_gpu");
    AGR_CHECK(hist_res.used_benchmark_history);
}

static void testFailureAndCpuFallbackPaths() {
    std::cout << "\n[Suite 4] Driver Missing, Init Failure & CPU Fallback\n";
    auto& hw = HardwareDetector::instance();
    hw.set_mock_environment(
        {makeCpuDevice(), makeVulkanDevice(0, DeviceInfo::Vendor::Intel, "Mock Vulkan GPU", 8, true, 100.0)},
        16ULL * 1024 * 1024 * 1024,
        true, false, false);

    auto& orch = EngineOrchestrator::instance();
    orch.reset();

    BackendCapabilities cpu;
    cpu.backend_id = "hydroxl_cpu";
    cpu.backend_family = "CPU";
    cpu.supported_quant_types = {0, 1, 8, 12};
    cpu.priority = 10;
    orch.register_backend(cpu);

    BackendCapabilities vk;
    vk.backend_id = "hydroxl_vulkan";
    vk.backend_family = "Vulkan";
    vk.supported_quant_types = {0, 1, 8};
    vk.requires_vulkan = true;
    vk.relative_throughput = 3.0f;
    vk.priority = 20;
    orch.register_backend(vk);

    orch.register_engine_factory("hydroxl_vulkan", []() { return std::make_shared<FailingInitEngine>("hydroxl_vulkan"); });
    orch.register_engine_factory("hydroxl_cpu", []() { return std::make_shared<WorkingStubEngine>("hydroxl_cpu"); });

    EngineOrchestrator::SelectionRequest req;
    req.quant_type = 8;
    req.model_size_bytes = 256ULL * 1024 * 1024;
    req.allow_cpu_fallback = true;
    auto sel = orch.select_backend(req);
    AGR_CHECK(sel.selected_backend == "hydroxl_vulkan");

    std::string err;
    auto eng = orch.create_engine(sel, req, err);
    auto rep = orch.last_creation_report();
    AGR_CHECK(eng != nullptr);
    AGR_CHECK(eng->backend_id() == "hydroxl_cpu");
    AGR_CHECK(rep.fell_back);
    AGR_CHECK(rep.actual_backend == "hydroxl_cpu");
    AGR_CHECK(rep.failure_reason.find("simulated driver initialization failure") != std::string::npos);

    // No GPU allowed + allow_cpu_fallback = false -> empty selection when no GPU usable
    hw.set_mock_environment({makeCpuDevice()}, 16ULL * 1024 * 1024 * 1024, false, false, false);
    EngineOrchestrator::SelectionRequest strict_req = req;
    strict_req.forced_backend = "hydroxl_vulkan";
    strict_req.allow_cpu_fallback = false;
    auto strict_sel = orch.select_backend(strict_req);
    AGR_CHECK(strict_sel.selected_backend.empty());
    AGR_CHECK(!strict_sel.rejected_backends.empty());
}

static void testMultiGpuAndHeterogeneousPlacement() {
    std::cout << "\n[Suite 5] Multi-GPU Layer Split, Hybrid & Heterogeneous Task Placement\n";
    auto& hw = HardwareDetector::instance();

    // Dual GPU setup: 16 GB + 8 GB = 24 GB total
    hw.set_mock_environment(
        {
            makeCpuDevice(),
            makeCudaDevice(0, "Sim GPU 0 (16GB)", 16, 800.0),
            makeCudaDevice(1, "Sim GPU 1 (8GB)", 8, 500.0)
        },
        32ULL * 1024 * 1024 * 1024,
        false, true, false);

    // Fits on GPU 0 -> SingleGpu
    PlacementRequest small_req;
    small_req.n_layers = 24;
    small_req.model_bytes = 8ULL * 1024 * 1024 * 1024;
    small_req.kv_cache_bytes = 512ULL * 1024 * 1024;
    auto single = MultiGpuPlanner::plan(small_req, hw);
    AGR_CHECK(single.valid);
    AGR_CHECK(single.mode == PlacementMode::SingleGpu);
    AGR_CHECK(single.gpu_layers == 24 && single.cpu_layers == 0);

    // Needs 18 GB -> MultiGpuLayerSplit across 16GB + 8GB GPUs
    PlacementRequest large_req;
    large_req.n_layers = 36;
    large_req.model_bytes = 17ULL * 1024 * 1024 * 1024;
    large_req.kv_cache_bytes = 1024ULL * 1024 * 1024;
    auto multi = MultiGpuPlanner::plan(large_req, hw);
    AGR_CHECK(multi.valid);
    AGR_CHECK(multi.mode == PlacementMode::MultiGpuLayerSplit);
    AGR_CHECK(multi.slices.size() == 2);
    AGR_CHECK(multi.tensor_split.size() == 2);
    AGR_CHECK(multi.tensor_split[0] > multi.tensor_split[1]);
    AGR_CHECK(multi.gpu_layers == 36);
    AGR_CHECK(multi.slices[0].layer_start == 0 &&
              multi.slices[0].layer_end == multi.slices[1].layer_start &&
              multi.slices[1].layer_end == 36);

    // Single 6 GB GPU with 10 GB model -> CpuGpuHybrid
    hw.set_mock_environment(
        {makeCpuDevice(), makeMetalDevice(0, "Sim M-Series 6GB", 6, 200.0)},
        32ULL * 1024 * 1024 * 1024,
        false, false, true);
    PlacementRequest hybrid_req;
    hybrid_req.n_layers = 32;
    hybrid_req.model_bytes = 9ULL * 1024 * 1024 * 1024;
    hybrid_req.kv_cache_bytes = 1ULL * 1024 * 1024 * 1024;
    auto hyb = MultiGpuPlanner::plan(hybrid_req, hw);
    AGR_CHECK(hyb.valid);
    AGR_CHECK(hyb.mode == PlacementMode::CpuGpuHybrid);
    AGR_CHECK(hyb.gpu_layers > 0 && hyb.cpu_layers > 0);
    AGR_CHECK(hyb.gpu_layers + hyb.cpu_layers == 32);

    // Heterogeneous per-task placement
    auto assignments = MultiGpuPlanner::planHeterogeneousTasks(
        {
            {"dense_prefill", 2ULL * 1024 * 1024 * 1024, true, "Metal"},
            {"static_verify", 128ULL * 1024 * 1024, false, "CPU"},
            {"oversized_task", 10ULL * 1024 * 1024 * 1024, true, ""}
        },
        hw);
    AGR_CHECK(assignments.size() == 3);
    AGR_CHECK(assignments[0].is_gpu && assignments[0].api == "Metal");
    AGR_CHECK(!assignments[1].is_gpu && assignments[1].api == "CPU");
    AGR_CHECK(!assignments[2].is_gpu); // overflows 6GB GPU -> routed to host RAM
}

static void testGpuBackendInterfaceAndCollaborativeRouting() {
    std::cout << "\n[Suite 6] GPUBackend Polymorphism & Collaborative Metal Routing\n";
    std::unique_ptr<GPUBackend> vk = std::make_unique<VulkanBackend>();
    std::unique_ptr<GPUBackend> mtl = std::make_unique<MetalBackend>(0);
    AGR_CHECK(vk->backendName() == "Vulkan");
    AGR_CHECK(mtl->backendName() == "Metal");

    // Collaborative WorkloadPartitioner Metal routing on simulated Apple Silicon
    auto& hw = HardwareDetector::instance();
    hw.set_mock_environment(
        {makeCpuDevice(), makeMetalDevice(0, "Apple M5 Pro (Mock)", 18, 273.0)},
        24ULL * 1024 * 1024 * 1024,
        false, false, true);

    collaboration::ModelMemoryProfile mp;
    mp.quant_type = 8; // Q8_0 (supported by hydroxl_metal & llamacpp metal)
    mp.hydroxl_estimated_bytes = 512ULL * 1024 * 1024;
    mp.llamacpp_estimated_bytes = 256ULL * 1024 * 1024;

    std::string orch_id, reason;
    auto hb_hydro = collaboration::WorkloadPartitioner::selectHardwareBackendForEngine(
        collaboration::EngineId::HYDROXL, mp, hw, "", false, orch_id, reason);
    auto hb_llama = collaboration::WorkloadPartitioner::selectHardwareBackendForEngine(
        collaboration::EngineId::LLAMA_CPP, mp, hw, "", false, orch_id, reason);
    auto hb_colib = collaboration::WorkloadPartitioner::selectHardwareBackendForEngine(
        collaboration::EngineId::COLIBRI, mp, hw, "", false, orch_id, reason);

    if (HardwareDetector::metal_inference_compiled()) {
        AGR_CHECK(hb_hydro == collaboration::HardwareBackend::METAL);
        AGR_CHECK(hb_llama == collaboration::HardwareBackend::METAL);
    } else {
        AGR_CHECK(hb_hydro == collaboration::HardwareBackend::CPU);
        AGR_CHECK(hb_llama == collaboration::HardwareBackend::CPU);
    }
    AGR_CHECK(hb_colib == collaboration::HardwareBackend::CPU);

    // Verify orchestrator diagnostics formatting includes Phase 36 health & ops fields
    auto& orch = EngineOrchestrator::instance();
    orch.reset();
    register_default_backends(orch, hw);
    std::ostringstream diag;
    orch.print_diagnostics(diag);
    std::string s = diag.str();
    AGR_CHECK(s.find("Orchestrator Diagnostics") != std::string::npos);
    AGR_CHECK(s.find("Health:") != std::string::npos);

    // Restore clean singleton state
    orch.reset();
    hw.reset();
}

int main() {
    std::cout << "=== Phase 36: Universal GPU Ecosystem & Backend Orchestration Tests ===\n";
    testRuntimeRegistrationHealthAndCapabilities();
    testSimulatedMultiVendorDiscovery();
    testIntelligentVendorNeutralSelection();
    testFailureAndCpuFallbackPaths();
    testMultiGpuAndHeterogeneousPlacement();
    testGpuBackendInterfaceAndCollaborativeRouting();
    AGR_TEST_MAIN_END();
}
