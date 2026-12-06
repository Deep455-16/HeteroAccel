#pragma once
#include <cstdint>
#include <cstddef>
#include <string>

namespace agr {

// Opaque, backend-defined buffer handle. Application code never sees a
// VkBuffer/VkDeviceMemory directly -- that stays inside VulkanBackend.
struct Buffer {
    uint64_t id = 0;        // 0 == invalid/unallocated
    size_t size_bytes = 0;
};

// Vendor-neutral GPU compute backend interface.
//
// Phase 2 implements exactly one concrete backend (VulkanBackend) and
// exactly one real operation (vector addition). The interface is kept
// generic enough that later phases can add operations without breaking
// this contract, but nothing beyond vector-add is implemented yet.
class GPUBackend {
public:
    using Buffer = agr::Buffer;
    virtual ~GPUBackend() = default;

    // Selects a compute-capable device dynamically and brings up the
    // instance/device/queue/command pool. Returns false on any failure;
    // call lastError() for why. Never throws.
    virtual bool initialize() = 0;

    virtual bool isAvailable() const = 0;
    virtual std::string deviceName() const = 0;
    virtual std::string lastError() const = 0;
    virtual std::string backendName() const { return "Unknown"; }
    virtual bool isUnifiedMemory() const { return false; }
    virtual size_t deviceMemoryBytes() const { return 0; }

    // Allocates a GPU-visible buffer of sizeBytes. Returns an invalid
    // Buffer (id == 0) on failure.
    virtual Buffer createBuffer(size_t sizeBytes) = 0;
    virtual void destroyBuffer(Buffer& buffer) = 0;

    // Host -> GPU and GPU -> Host transfers. If outMs is non-null, the
    // wall-clock time of the transfer (including any staging-buffer copy)
    // is written there. Returns false on failure.
    virtual bool upload(const Buffer& buffer, const float* data, size_t count, double* outMs = nullptr) = 0;
    virtual bool download(const Buffer& buffer, float* data, size_t count, double* outMs = nullptr) = 0;

    // Dispatches C[i] = A[i] + B[i] for elementCount elements and blocks
    // until the GPU has finished. If outExecuteMs is non-null, the
    // GPU-side execution time (submit -> fence signaled) is written there
    // -- this deliberately excludes upload/download time so the three
    // phases can be reported separately and honestly.
    virtual bool executeVectorAdd(const Buffer& a, const Buffer& b, Buffer& c,
                                   uint32_t elementCount, double* outExecuteMs = nullptr) = 0;

    // Lightweight runtime health & correctness check (16-element vector add).
    virtual bool healthCheck(std::string& detail_out) {
        if (!isAvailable()) {
            detail_out = lastError().empty() ? (backendName() + " backend is not available") : lastError();
            return false;
        }
        constexpr uint32_t kN = 16;
        float a[kN], b[kN], c[kN];
        for (uint32_t i = 0; i < kN; ++i) {
            a[i] = static_cast<float>(i + 1);
            b[i] = static_cast<float>(2 * i);
            c[i] = 0.0f;
        }
        Buffer ba = createBuffer(sizeof(a));
        Buffer bb = createBuffer(sizeof(b));
        Buffer bc = createBuffer(sizeof(c));
        bool ok = (ba.id != 0 && bb.id != 0 && bc.id != 0) &&
                  upload(ba, a, kN) && upload(bb, b, kN) &&
                  executeVectorAdd(ba, bb, bc, kN) &&
                  download(bc, c, kN);
        destroyBuffer(ba);
        destroyBuffer(bb);
        destroyBuffer(bc);
        if (!ok) {
            detail_out = lastError().empty() ? "Health check dispatch failed" : lastError();
            return false;
        }
        for (uint32_t i = 0; i < kN; ++i) {
            float exp_val = a[i] + b[i];
            float diff = c[i] - exp_val;
            if (diff < -1e-4f || diff > 1e-4f) {
                detail_out = "Health check numerical mismatch at index " + std::to_string(i);
                return false;
            }
        }
        detail_out = backendName() + " (" + deviceName() + ") healthy";
        return true;
    }

    virtual void shutdown() = 0;
};

} // namespace agr
