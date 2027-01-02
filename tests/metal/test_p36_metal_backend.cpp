// tests/metal/test_p36_metal_backend.cpp
// Phase 36: Apple Metal Compute Backend, Native HydroXL Metal Tensor Ops,
// LlamaCpp Metal Execution & Parity Tests.

#include "mini_test.h"
#include "gguf_fixture.h"

#include "gpu/GPUBackend.h"
#include "gpu/MetalBackend.h"
#include "hardware/MetalDetector.h"
#include "hydroxl/MetalTensorOps.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/HydroXLEngineAdapter.h"
#include "orchestration/IInferenceEngine.h"
#include "orchestration/LlamaCppEngineAdapter.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using namespace agr;
using namespace agr::orchestration;

namespace {

std::string tempGgufPath(const std::string& tag) {
    auto dir = std::filesystem::temp_directory_path();
    return (dir / ("heteroaccel_p36_" + tag + ".gguf")).string();
}

} // namespace

static void testMetalDetectionAndNegativeGuards() {
    std::cout << "\n[Suite 1] Metal Discovery & Negative Error Handling\n";
    MetalInfo mi = MetalDetector::detect();
    std::cout << "  metal_inference_compiled = "
              << (HardwareDetector::metal_inference_compiled() ? "true" : "false") << "\n";
    std::cout << "  MetalDetector::available = " << (mi.available ? "true" : "false")
              << " devices=" << mi.devices.size() << "\n";

#if defined(HETEROACCEL_METAL_ENABLED) && HETEROACCEL_METAL_ENABLED
    AGR_CHECK(HardwareDetector::metal_inference_compiled() == true);
#else
    AGR_CHECK(HardwareDetector::metal_inference_compiled() == false);
    AGR_CHECK(!mi.available);
#endif

    // Invalid device index must fail gracefully on all platforms
    {
        MetalBackend bad(-1);
        AGR_CHECK(!bad.initialize());
        AGR_CHECK(!bad.isAvailable());
        AGR_CHECK(!bad.lastError().empty());
        AGR_CHECK(bad.backendName() == "Metal");

        MetalBackend oob(999);
        AGR_CHECK(!oob.initialize());
        AGR_CHECK(!oob.isAvailable());
        AGR_CHECK(!oob.lastError().empty());

        auto buf = oob.createBuffer(1024);
        AGR_CHECK(buf.id == 0);
        std::vector<float> dummy(16, 1.0f);
        AGR_CHECK(!oob.upload(buf, dummy.data(), dummy.size()));
    }

    // MetalTensorOps out-of-range index must fail gracefully
    {
        hydroxl::MetalTensorOps bad_ops(999);
        std::string err;
        AGR_CHECK(!bad_ops.initialize(err));
        AGR_CHECK(!bad_ops.isReady());
        AGR_CHECK(!err.empty());
    }

    // Adapters must fail cleanly on missing GGUF paths
    {
        HydroXLMetalEngineAdapter adapter(0);
        AGR_CHECK(adapter.backend_id() == "hydroxl_metal");
        std::string err;
        AGR_CHECK(!adapter.initialize("/tmp/nonexistent_p36_model_missing.gguf", err));
        AGR_CHECK(!adapter.is_ready());
        AGR_CHECK(!err.empty());
    }
    {
        LlamaCppEngineAdapter llama_mtl("llamacpp_metal", "metal", 0);
        AGR_CHECK(llama_mtl.backend_id() == "llamacpp_metal");
        std::string err;
        AGR_CHECK(!llama_mtl.initialize("/tmp/nonexistent_p36_model_missing.gguf", err));
        AGR_CHECK(!llama_mtl.is_ready());
        AGR_CHECK(!err.empty());
    }
}

static bool testPhysicalMetalComputeAndHydroXLOps() {
    std::cout << "\n[Suite 2] Physical Metal Compute & HydroXL Tensor Kernels\n";
    MetalBackend mb(0);
    if (!mb.initialize()) {
        std::cout << "  [HW-SKIPPED] Physical Metal device unavailable in this environment: "
                  << mb.lastError() << "\n";
        return false;
    }

    std::cout << "  [HW-VALIDATED] Metal device: " << mb.deviceName()
              << " unified=" << (mb.isUnifiedMemory() ? "yes" : "no")
              << " working_set_mb=" << (mb.deviceMemoryBytes() / (1024 * 1024)) << "\n";

    std::string health_detail;
    AGR_CHECK(mb.healthCheck(health_detail));
    AGR_CHECK(mb.isAvailable());
    AGR_CHECK(!mb.deviceName().empty());
    AGR_CHECK(mb.deviceMemoryBytes() > 0);

    // Vector add accuracy test
    constexpr uint32_t N = 1024;
    std::vector<float> a(N), b(N), c(N, 0.0f);
    for (uint32_t i = 0; i < N; ++i) {
        a[i] = static_cast<float>(i) * 0.25f;
        b[i] = static_cast<float>(N - i) * 0.5f;
    }
    auto ba = mb.createBuffer(N * sizeof(float));
    auto bb = mb.createBuffer(N * sizeof(float));
    auto bc = mb.createBuffer(N * sizeof(float));
    AGR_CHECK(ba.id != 0 && bb.id != 0 && bc.id != 0);
    AGR_CHECK(mb.upload(ba, a.data(), N));
    AGR_CHECK(mb.upload(bb, b.data(), N));
    double exec_ms = 0.0;
    AGR_CHECK(mb.executeVectorAdd(ba, bb, bc, N, &exec_ms));
    AGR_CHECK(mb.download(bc, c.data(), N));
    float max_vec_err = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        max_vec_err = std::max(max_vec_err, std::fabs(c[i] - (a[i] + b[i])));
    }
    std::cout << "  vector_add max_err=" << max_vec_err << " exec_ms=" << exec_ms << "\n";
    AGR_CHECK(max_vec_err < 1e-5f);
    mb.destroyBuffer(ba);
    mb.destroyBuffer(bb);
    mb.destroyBuffer(bc);
    mb.shutdown();

    // HydroXL MetalTensorOps kernels
    hydroxl::MetalTensorOps ops(0);
    std::string err;
    AGR_CHECK(ops.initialize(err));
    AGR_CHECK(ops.isReady());
    AGR_CHECK(ops.healthCheck(health_detail));

    // MatVec: (64 x 128) * 128
    constexpr uint32_t M = 64, K = 128;
    std::vector<float> mat(M * K), vec(K), out(M, 0.0f);
    for (uint32_t r = 0; r < M; ++r) {
        for (uint32_t k = 0; k < K; ++k) {
            mat[r * K + k] = std::sin(static_cast<float>(r * 7 + k) * 0.05f) * 0.1f;
        }
    }
    for (uint32_t k = 0; k < K; ++k) {
        vec[k] = std::cos(static_cast<float>(k) * 0.1f);
    }
    AGR_CHECK(ops.uploadTensor("W", mat.data(), M * K));
    AGR_CHECK(ops.memoryUsedBytes() >= M * K * sizeof(float));
    std::vector<float> roundtrip(M * K, 0.0f);
    AGR_CHECK(ops.downloadTensor("W", roundtrip.data(), M * K));
    AGR_CHECK(std::fabs(roundtrip[0] - mat[0]) < 1e-6f);
    AGR_CHECK(ops.matvecHost("W", vec.data(), out.data(), M, K));

    float max_mv_err = 0.0f;
    for (uint32_t r = 0; r < M; ++r) {
        double ref = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            ref += static_cast<double>(mat[r * K + k]) * static_cast<double>(vec[k]);
        }
        max_mv_err = std::max(max_mv_err, std::fabs(out[r] - static_cast<float>(ref)));
    }
    std::cout << "  hydroxl_matvec(64x128) max_err=" << max_mv_err << "\n";
    AGR_CHECK(max_mv_err < 1e-3f);

    // RMSNorm
    std::vector<float> rms_w(K, 1.25f), rms_out(K, 0.0f);
    AGR_CHECK(ops.uploadTensor("rms_w", rms_w.data(), K));
    AGR_CHECK(ops.rmsnorm(vec.data(), "rms_w", rms_out.data(), K, 1e-5f));
    double ss = 0.0;
    for (float v : vec) ss += static_cast<double>(v) * v;
    float scale = 1.0f / std::sqrt(static_cast<float>(ss / K) + 1e-5f);
    float max_rms_err = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
        max_rms_err = std::max(max_rms_err, std::fabs(rms_out[i] - vec[i] * scale * rms_w[i]));
    }
    std::cout << "  hydroxl_rmsnorm max_err=" << max_rms_err << "\n";
    AGR_CHECK(max_rms_err < 1e-4f);

    // Elemwise (SwiGLU & GeGLU)
    std::vector<float> ew_out(K, 0.0f);
    AGR_CHECK(ops.elemwise(vec.data(), rms_w.data(), ew_out.data(), K, 2)); // SwiGLU
    float max_sw_err = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
        float x = vec[i];
        float silu = x / (1.0f + std::exp(-x));
        max_sw_err = std::max(max_sw_err, std::fabs(ew_out[i] - silu * rms_w[i]));
    }
    AGR_CHECK(max_sw_err < 1e-4f);

    // Softmax
    std::vector<float> sm(vec.begin(), vec.begin() + 32);
    std::vector<float> sm_ref = sm;
    AGR_CHECK(ops.softmax(sm.data(), 32));
    float mx = *std::max_element(sm_ref.begin(), sm_ref.end());
    float sum = 0.0f;
    for (float& v : sm_ref) { v = std::exp(v - mx); sum += v; }
    for (float& v : sm_ref) v /= sum;
    float sm_sum = 0.0f, max_sm_err = 0.0f;
    for (size_t i = 0; i < sm.size(); ++i) {
        sm_sum += sm[i];
        max_sm_err = std::max(max_sm_err, std::fabs(sm[i] - sm_ref[i]));
    }
    AGR_CHECK(std::fabs(sm_sum - 1.0f) < 1e-4f);
    AGR_CHECK(max_sm_err < 1e-5f);

    ops.shutdown();
    return true;
}

static void testMetalInferenceParityAndOffload() {
    std::cout << "\n[Suite 3] HydroXLMetal vs CPU Parity & LlamaCpp Metal Execution\n";

    // Fixture 1: Tiny Llama (F32)
    {
        std::string path = tempGgufPath("llama_f32");
        fixture::TinyLlamaSpec sp;
        sp.n_embd = 64;
        sp.n_head = 4;
        sp.n_kv_head = 2;
        sp.n_layer = 2;
        sp.n_ff = 128;
        fixture::writeTinyLlama(path, sp);

        HydroXLCpuEngineAdapter cpu;
        HydroXLMetalEngineAdapter mtl(0);
        std::string err;
        AGR_CHECK(cpu.initialize(path, err));
        AGR_CHECK(mtl.initialize(path, err));
        AGR_CHECK(cpu.is_ready() && mtl.is_ready());

        InferenceRequest req;
        req.prompt_token_ids = {1, 5, 10, 15};
        req.max_new_tokens = 8;
        req.temperature = 0.0f;

        InferenceResult rc = cpu.run(req);
        InferenceResult rm = mtl.run(req);
        AGR_CHECK(rc.success && rm.success);
        AGR_CHECK(rm.gpu_used);
        AGR_CHECK(rc.output_token_ids.size() == 8);
        AGR_CHECK(rc.output_token_ids == rm.output_token_ids);
        std::cout << "  Llama F32 greedy parity: " << rc.output_token_ids.size()
                  << "/" << rm.output_token_ids.size() << " tokens matched\n";

        // Cancellation test
        std::atomic<bool> cancel(true);
        InferenceRequest creq = req;
        creq.cancel_flag = &cancel;
        InferenceResult cres = mtl.run(creq);
        AGR_CHECK(!cres.success || cres.output_tokens <= 1);

        // A model larger than GPU memory must be refused before loading: pinning it freezes macOS.
        // The file is sparse, so it neither uses disk space nor loads much if the check fails.
        {
            const std::string big = tempGgufPath("oversized");
            std::filesystem::copy_file(path, big, std::filesystem::copy_options::overwrite_existing);
            std::filesystem::resize_file(big, 4096ull << 30);
            LlamaCppEngineAdapter over("llamacpp_metal", "metal", 0);
            std::string why;
            AGR_CHECK(!over.initialize(big, why));
            AGR_CHECK(why.find("GPU memory") != std::string::npos);
            std::filesystem::remove(big);
        }

        // LlamaCpp Metal offload test
        LlamaCppEngineAdapter lm("llamacpp_metal", "metal", 0);
        AGR_CHECK(lm.initialize(path, err));
        AGR_CHECK(lm.is_ready());
        AGR_CHECK(lm.gpu_layers() > 0);
        InferenceResult rl = lm.run(req);
        AGR_CHECK(rl.success);
        AGR_CHECK(rl.gpu_used);
        AGR_CHECK(rl.output_token_ids.size() == 8);
        std::cout << "  llama.cpp Metal device=" << lm.device_name()
                  << " gpu_layers=" << lm.gpu_layers() << "\n";

        cpu.shutdown();
        mtl.shutdown();
        lm.shutdown();
        std::remove(path.c_str());
    }

    // Fixture 2: Tiny Qwen2 (Q8_0) parity
    {
        std::string path = tempGgufPath("qwen2_q8");
        fixture::TinyArchSpec sp;
        sp.arch = "qwen2";
        sp.tok_model = "gpt2";
        sp.n_embd = 64;
        sp.n_head = 4;
        sp.n_kv_head = 2;
        sp.n_layer = 2;
        sp.n_ff = 128;
        sp.qkv_bias = true;
        sp.tied_lm_head = true;
        sp.weight_type = fixture::GGML_Q8_0;
        fixture::writeTinyArchModel(path, sp);

        HydroXLCpuEngineAdapter cpu;
        HydroXLMetalEngineAdapter mtl(0);
        std::string err;
        AGR_CHECK(cpu.initialize(path, err));
        AGR_CHECK(mtl.initialize(path, err));

        InferenceRequest req;
        req.prompt_token_ids = {1, 3, 7};
        req.max_new_tokens = 6;
        req.temperature = 0.0f;

        InferenceResult rc = cpu.run(req);
        InferenceResult rm = mtl.run(req);
        AGR_CHECK(rc.success && rm.success);
        AGR_CHECK(rm.gpu_used);
        AGR_CHECK(rc.output_token_ids == rm.output_token_ids);
        std::cout << "  Qwen2 Q8_0 greedy parity: " << rc.output_token_ids.size()
                  << "/" << rm.output_token_ids.size() << " tokens matched\n";

        cpu.shutdown();
        mtl.shutdown();
        std::remove(path.c_str());
    }
}

int main() {
    std::cout << "=== Phase 36: Apple Metal Backend & Tensor Ops Tests ===\n";
    testMetalDetectionAndNegativeGuards();
    if (testPhysicalMetalComputeAndHydroXLOps()) {
        testMetalInferenceParityAndOffload();
    } else {
        std::cout << "\n[Suite 3] [HW-SKIPPED] Physical Metal GPU not exposed in current sandbox/host.\n";
    }
    AGR_TEST_MAIN_END();
}
