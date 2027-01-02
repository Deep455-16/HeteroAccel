// src/hydroxl/HydroXLOps.cpp
// Phase 17 / Phase 27 / Phase 39: Transformer operator implementations with
// ARM64 NEON+DotProd, Apple Accelerate AMX cblas_sgemm, spin-yield thread pool
// tuned to performance cores, and Q8_K/Q8_0 pre-quantized batched matmul.

#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLDequant.h"
#include "hydroxl/QuantTiles.h"
#include "hardware/CPUDetector.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#if defined(AGR_HAVE_ACCELERATE) && AGR_HAVE_ACCELERATE
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif
#elif defined(AGR_HAVE_CBLAS) && AGR_HAVE_CBLAS
#include <cblas.h>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace agr {
namespace hydroxl {

namespace {

inline void cpu_pause() noexcept {
#if (defined(__aarch64__) || defined(__arm64__)) && defined(__clang__)
    __builtin_arm_yield();
#elif defined(__aarch64__) && defined(__GNUC__)
    __asm__ __volatile__("yield");  // GCC has no yield builtin
#elif defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER)
#define AGR_OPS_AVX2_FN __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define AGR_OPS_AVX2_FN __attribute__((noinline, target("avx2,fma")))
#else
#define AGR_OPS_AVX2_FN
#endif

static inline bool opsCpuHasAvx2Fma() noexcept {
    static const bool ok = []() {
        const CPUInfo c = CPUDetector::detect();
        return c.has_avx2 && c.has_fma;
    }();
    return ok;
}

AGR_OPS_AVX2_FN
inline void rms_norm_avx2(const float* x, const float* weight, float* out,
                          uint32_t n, float eps) noexcept {
    __m256 vss = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(xv, xv, vss);
    }
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(vss), _mm256_extractf128_ps(vss, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    double sum_sq = static_cast<double>(_mm_cvtss_f32(s128));
    for (; i < n; ++i) sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float rms_inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / n) + eps);
    const __m256 vr = _mm256_set1_ps(rms_inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 xv = _mm256_loadu_ps(x + i);
        __m256 wv = _mm256_loadu_ps(weight + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, vr), wv));
    }
    for (; i < n; ++i) out[i] = x[i] * rms_inv * weight[i];
}

AGR_OPS_AVX2_FN
inline void residual_add_avx2(float* a, const float* b, uint32_t n) noexcept {
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) a[i] += b[i];
}

AGR_OPS_AVX2_FN
inline float dot_f32_avx2(const float* a, const float* b, uint32_t k_cols) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= k_cols; k += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k),     _mm256_loadu_ps(b + k),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    float sum = _mm_cvtss_f32(s128);
    for (; k < k_cols; ++k) sum += a[k] * b[k];
    return sum;
}
#endif

// ---------------------------------------------------------------------------
// Phase 39: Cache-line-isolated, spin-yield ParallelPool tuned to P+Super cores
//
// The pool is intentionally never destroyed (workers are detached) so static
// destruction cannot deadlock during DLL unload on Windows.
// ---------------------------------------------------------------------------
class ParallelPool {
public:
    static ParallelPool& instance() {
        static ParallelPool* p = new ParallelPool();
        return *p;
    }

    unsigned workers() const noexcept { return n_workers_; }
    unsigned totalThreads() const noexcept { return n_workers_ + 1u; }

    /// `few`: leave the last fifth of the threads asleep, for work that waits for memory more than for arithmetic.
    bool parallel_for(uint32_t total, uint32_t chunk,
                      void (*fn)(uint32_t, uint32_t, void*), void* ctx, bool few) noexcept {
        if (n_workers_ == 0 || total == 0 || !fn) return false;
        if (!busy_.try_lock()) return false;

        // Close the last job first. A thread that is late for it may already read the values below, but it can only take
        // work by changing next_ from the value it saw before, and that fails from here on.
        const uint64_t job = ++job_;
        next_.store(pack(job, kClosed), std::memory_order_relaxed);
        fn_.store(fn, std::memory_order_release);
        ctx_.store(ctx, std::memory_order_release);
        total_.store(total, std::memory_order_release);
        chunk = (std::max)(1u, chunk);
        chunk_.store(chunk, std::memory_order_release);
        least_.store(few ? chunk : (chunk + 3u) / 4u, std::memory_order_release);
        done_.store(0, std::memory_order_relaxed);
        next_.store(pack(job, 0), std::memory_order_release);

        // Sequentially consistent, as in worker_loop(): this thread announces work and then looks for sleepers, a worker
        // announces its sleep and then looks for work. With weaker ordering a processor may look first (x86 does), both
        // see nothing, and the worker sleeps through the job while this thread waits for it forever.
        for (Group* g = groups_; g < groups_ + (few ? 1 : 2); ++g) {
            g->gen.store(job, std::memory_order_seq_cst);
            if (g->sleeping.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(g->mu);
                g->cv.notify_all();
            }
        }

        drain(); // calling thread participates

        // Wait for the work, not for the workers: one that the system has paused, or that is still waking up, holds
        // nobody up unless it has taken a part. Spinning avoids the time a condition variable needs to wake up.
        unsigned spins = 0;
        while (done_.load(std::memory_order_acquire) < total) {
            if (++spins < 2000u) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
        busy_.unlock();
        return true;
    }

private:
    ParallelPool() {
        CPUInfo cpu = CPUDetector::detect();
        unsigned total = cpu.performance_cores > 0 ? cpu.performance_cores
                                                   : (cpu.physical_cores > 0 ? cpu.physical_cores : std::thread::hardware_concurrency());
        if (total == 0) total = 1;
        if (const char* e = std::getenv("HETEROACCEL_THREADS")) {
            int v = std::atoi(e);
            if (v >= 1) total = static_cast<unsigned>(v);
        }
        n_workers_ = (total > 1u) ? (total - 1u) : 0u;
        for (unsigned i = 0; i < n_workers_; ++i) {
            Group& group = groups_[i + 1u < total - total / 5u ? 0 : 1];  // the caller is the first thread
            std::thread([this, &group] { worker_loop(group); }).detach();
        }
    }

    static constexpr uint32_t kClosed = 0xFFFFFFFFu;
    static constexpr uint64_t pack(uint64_t job, uint32_t item) noexcept { return (job << 32) | item; }

    /// Takes parts of the current job until none are left.
    void drain() noexcept {
        uint64_t at = next_.load(std::memory_order_acquire);
        for (;;) {
            const auto fn = fn_.load(std::memory_order_acquire);
            void* const ctx = ctx_.load(std::memory_order_acquire);
            const uint32_t total = total_.load(std::memory_order_acquire);
            const uint32_t chunk = chunk_.load(std::memory_order_acquire);
            const uint32_t least = least_.load(std::memory_order_acquire);
            const uint32_t b = static_cast<uint32_t>(at);
            if (b >= total) return;
            // Smaller parts towards the end, so that nobody waits long for the thread that took the last one.
            const uint32_t left = total - b;
            const uint32_t part = (std::min)(chunk, (std::max)(left / (2u * (n_workers_ + 1u)), least));
            const uint32_t e = left > part ? b + part : total;
            // Succeeds only if next_ still holds what was read above, so the values belong to the same job. That job
            // cannot end before this part is done.
            if (!next_.compare_exchange_weak(at, (at & ~uint64_t{0xFFFFFFFFu}) | e, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            fn(b, e, ctx);
            done_.fetch_add(e - b, std::memory_order_acq_rel);
            at = next_.load(std::memory_order_acquire);
        }
    }

    /// Threads that wake up and sleep together.
    struct Group {
        std::mutex mu;
        std::condition_variable cv;
        alignas(128) std::atomic<uint64_t> gen{0};  ///< Last job for this group
        alignas(128) std::atomic<unsigned> sleeping{0};
    };

    void worker_loop(Group& group) noexcept {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        uint64_t seen = 0;
        for (;;) {
            // Spin ~250 us before sleeping on condition_variable.
            auto t0 = std::chrono::steady_clock::now();
            unsigned spins = 0;
            while (group.gen.load(std::memory_order_acquire) == seen) {
                cpu_pause();
                if ((++spins & 255u) == 0u) {
                    if (std::chrono::steady_clock::now() - t0 >= std::chrono::microseconds(250)) {
                        break;
                    }
                }
            }
            if (group.gen.load(std::memory_order_acquire) == seen) {
                group.sleeping.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(group.mu);
                group.cv.wait(lk, [&] { return group.gen.load(std::memory_order_seq_cst) != seen; });
                group.sleeping.fetch_sub(1, std::memory_order_acq_rel);
            }
            seen = group.gen.load(std::memory_order_acquire);
            drain();
        }
    }

    unsigned n_workers_ = 0;
    std::mutex busy_;
    uint64_t job_ = 0;  ///< Guarded by busy_
    Group groups_[2];   ///< The second one only takes part in work for all threads

    alignas(128) std::atomic<uint64_t> next_{kClosed};  ///< Number of the job and its next item, in one value
    alignas(128) std::atomic<uint32_t> done_{0};        ///< Finished items of the job

    alignas(128) std::atomic<void (*)(uint32_t, uint32_t, void*)> fn_{nullptr};
    std::atomic<void*> ctx_{nullptr};
    std::atomic<uint32_t> total_{0};
    std::atomic<uint32_t> chunk_{1};  ///< Items taken at once, at the start of a job
    std::atomic<uint32_t> least_{1};  ///< and at its end
};

template <typename Fn>
inline void parallel_for_lambda(uint32_t total, uint32_t chunk, Fn&& fn, bool few = false) noexcept {
    auto& pool = ParallelPool::instance();
    if (pool.workers() == 0 || total <= 1) {
        fn(0, total);
        return;
    }
    auto tramp = [](uint32_t b, uint32_t e, void* ctx) {
        using FnT = typename std::remove_reference<Fn>::type;
        (*static_cast<FnT*>(ctx))(b, e);
    };
    if (!pool.parallel_for(total, chunk, tramp, &fn, few)) {
        fn(0, total);
    }
}

inline void matvec_rows(const float* A, const float* x, float* out,
                        uint32_t row_begin, uint32_t row_end, uint32_t k_cols) noexcept {
    for (uint32_t m = row_begin; m < row_end; ++m) {
        const float* row = A + static_cast<size_t>(m) * k_cols;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        uint32_t k = 0;
        for (; k + 8 <= k_cols; k += 8) {
            a0 = vfmaq_f32(a0, vld1q_f32(row + k),     vld1q_f32(x + k));
            a1 = vfmaq_f32(a1, vld1q_f32(row + k + 4), vld1q_f32(x + k + 4));
        }
        float acc = vaddvq_f32(vaddq_f32(a0, a1));
        for (; k < k_cols; ++k) acc += row[k] * x[k];
        out[m] = acc;
#else
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint32_t k = 0;
        for (; k + 4 <= k_cols; k += 4) {
            acc0 += row[k + 0] * x[k + 0];
            acc1 += row[k + 1] * x[k + 1];
            acc2 += row[k + 2] * x[k + 2];
            acc3 += row[k + 3] * x[k + 3];
        }
        float acc = (acc0 + acc1) + (acc2 + acc3);
        for (; k < k_cols; ++k) acc += row[k] * x[k];
        out[m] = acc;
#endif
    }
}

} // namespace

void hydroxl_parallel_for(uint32_t total, uint32_t chunk,
                          void (*fn)(uint32_t begin, uint32_t end, void* ctx),
                          void* ctx, bool few) noexcept {
    if (!fn || total == 0) return;
    auto& pool = ParallelPool::instance();
    if (pool.workers() == 0 || total <= 1 || !pool.parallel_for(total, chunk, fn, ctx, few)) {
        fn(0, total, ctx);
    }
}

uint32_t hydroxl_cpu_thread_count() noexcept {
    return ParallelPool::instance().totalThreads();
}

// ---------------------------------------------------------------------------
// RMS Normalisation
// ---------------------------------------------------------------------------
bool rms_norm(const float* x, const float* weight, float* out,
              uint32_t n, float eps) noexcept {
    if (!x || !weight || !out || n == 0) return false;

#if defined(__x86_64__) || defined(_M_X64)
    if (opsCpuHasAvx2Fma()) {
        rms_norm_avx2(x, weight, out, n, eps);
        return true;
    }
#endif
    double sum_sq = 0.0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    float32x4_t vss0 = vdupq_n_f32(0.0f);
    float32x4_t vss1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        vss0 = vfmaq_f32(vss0, x0, x0);
        vss1 = vfmaq_f32(vss1, x1, x1);
    }
    sum_sq = static_cast<double>(vaddvq_f32(vaddq_f32(vss0, vss1)));
    for (; i < n; ++i) sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float rms_inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / n) + eps);
    const float32x4_t vr = vdupq_n_f32(rms_inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        float32x4_t wv = vld1q_f32(weight + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(xv, vr), wv));
    }
    for (; i < n; ++i) out[i] = x[i] * rms_inv * weight[i];
#else
    for (uint32_t i = 0; i < n; ++i) {
        sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float rms_inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / n) + eps);
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = x[i] * rms_inv * weight[i];
    }
#endif
    return true;
}

// ---------------------------------------------------------------------------
// Matrix-vector product (row-major weight matrix)
// ---------------------------------------------------------------------------
bool matvec(const float* A, const float* x, float* out,
            uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!A || !x || !out || m_rows == 0 || k_cols == 0) return false;

    constexpr size_t kParallelThresholdElems = 1u << 16;
    const size_t elems = static_cast<size_t>(m_rows) * k_cols;
    if (elems >= kParallelThresholdElems) {
        const uint32_t nt = hydroxl_cpu_thread_count();
        if (nt > 1) {
            const uint32_t chunk = (std::max)(1u, m_rows / (nt * 4u));
            parallel_for_lambda(m_rows, chunk, [&](uint32_t b, uint32_t e) {
                matvec_rows(A, x, out, b, e, k_cols);
            }, true);
            return true;
        }
    }
    matvec_rows(A, x, out, 0, m_rows, k_cols);
    return true;
}

bool matvec_quant(GGMLType type, const uint8_t* raw_rows,
                  const float* x, float* out,
                  uint32_t m_rows, uint32_t k_cols,
                  uint64_t row_bytes) noexcept {
    if (!raw_rows || !x || !out || m_rows == 0 || k_cols == 0) return false;
    const uint32_t bs = ggml_type_block_size(type);
    const uint32_t bb = ggml_type_block_bytes(type);
    if (bs == 0 || bb == 0 || (k_cols % bs) != 0) return false;
    const uint64_t stride = (row_bytes > 0)
                                ? row_bytes
                                : (static_cast<uint64_t>(k_cols) / bs) * bb;

    const bool use_q8 = quant_supports_q8_dot(type) && (m_rows >= 8);
    if (use_q8) {
        const bool use_q8k = quant_uses_q8_k_dot(type);
        thread_local std::vector<BlockQ8_K> tl_q8k;
        thread_local std::vector<BlockQ8_0> tl_q80;
        const void* q8_ptr = nullptr;
        if (use_q8k && (k_cols % 256) == 0) {
            tl_q8k.resize(k_cols / 256);
            quantize_row_q8_K(x, tl_q8k.data(), k_cols);
            q8_ptr = tl_q8k.data();
        } else if (!use_q8k && (k_cols % 32) == 0) {
            tl_q80.resize(k_cols / 32);
            quantize_row_q8_0(x, tl_q80.data(), k_cols);
            q8_ptr = tl_q80.data();
        }
        if (q8_ptr) {
            auto run_rows = [&](uint32_t b, uint32_t e) {
                for (uint32_t m = b; m < e; ++m) {
                    out[m] = dot_quant_row_q8(type, raw_rows + static_cast<size_t>(m) * stride, q8_ptr, k_cols);
                }
            };
            constexpr size_t kParallelThresholdElems = 1u << 16;
            if (static_cast<size_t>(m_rows) * k_cols >= kParallelThresholdElems && hydroxl_cpu_thread_count() > 1) {
                const uint32_t chunk = (std::max)(1u, m_rows / (hydroxl_cpu_thread_count() * 4u));
                parallel_for_lambda(m_rows, chunk, run_rows, true);
            } else {
                run_rows(0, m_rows);
            }
            return true;
        }
    }

    auto run_rows = [&](uint32_t b, uint32_t e) {
        for (uint32_t m = b; m < e; ++m) {
            out[m] = dot_quant_row(type, raw_rows + static_cast<size_t>(m) * stride, x, k_cols);
        }
    };

    constexpr size_t kParallelThresholdElems = 1u << 16;
    const size_t elems = static_cast<size_t>(m_rows) * k_cols;
    if (elems >= kParallelThresholdElems && hydroxl_cpu_thread_count() > 1) {
        const uint32_t chunk = (std::max)(1u, m_rows / (hydroxl_cpu_thread_count() * 4u));
        parallel_for_lambda(m_rows, chunk, run_rows, true);
    } else {
        run_rows(0, m_rows);
    }
    return true;
}

namespace {

/// Input vectors in one of the two integer formats, two by two for quant_tiles_multiply().
void quantizePairs(TileInputs& in, bool super, const float* X, uint32_t batch, uint32_t k_cols) noexcept {
    in.reset(super, (batch + 1) / 2, k_cols);
    hydroxl_parallel_rows((batch + 1) / 2, [&](uint32_t b, uint32_t e) {
        thread_local PairWriter writer;
        for (uint32_t p = b; p < e; ++p) {
            const float* x = X + static_cast<size_t>(2 * p) * k_cols;
            writer.write(in, p, x, 2 * p + 1 < batch ? x + k_cols : nullptr);
        }
    });
}

} // namespace

bool matmul_quant_shared(const SharedInputMatrix* m, uint32_t n, const float* X, uint32_t batch, uint32_t k_cols) noexcept {
    const bool tiles = batch >= kFastBatch;
    if (batch != 1 && !tiles) return false;
    bool used[2] = {false, false};  // [1]: formats with super blocks
    uint32_t total = 0;
    constexpr uint32_t kRows = 16;  // in one part of the parallel loop for batches
    for (uint32_t i = 0; i < n; ++i) {
        const bool super = quant_uses_q8_k_dot(m[i].type);
        if (!m[i].rows || !quant_supports_q8_dot(m[i].type) || k_cols % (super ? 256u : 32u) != 0) return false;
        if (tiles && !quant_tiles_supported(m[i].type, k_cols)) return false;
        used[super] = true;
        total += tiles ? (m[i].n_rows + kRows - 1) / kRows : m[i].n_rows;
    }
    if (tiles) {
        thread_local TileInputs tl_in[2];
        TileInputs* in = tl_in;  // the caller's, also on the other threads
        for (const bool super : {false, true}) if (used[super]) quantizePairs(in[super], super, X, batch, k_cols);
        hydroxl_parallel_rows(total, [=](uint32_t b, uint32_t e) {
            uint32_t i = 0, first = 0;
            for (uint32_t part = b; part < e; ++part) {
                for (uint32_t parts; part - first >= (parts = (m[i].n_rows + kRows - 1) / kRows); ++i) first += parts;
                const uint32_t row = (part - first) * kRows;
                quant_tiles_multiply(m[i].type, m[i].rows + static_cast<size_t>(row) * m[i].row_bytes, m[i].row_bytes,
                                     (std::min)(kRows, m[i].n_rows - row), in[quant_uses_q8_k_dot(m[i].type)], 0, batch, m[i].out + row, m[i].n_rows);
            }
        });
        return true;
    }
    thread_local std::vector<BlockQ8_K> tl_big;
    thread_local std::vector<BlockQ8_0> tl_small;
    if (used[1]) {
        tl_big.resize(k_cols / 256);
        quantize_row_q8_K(X, tl_big.data(), k_cols);
    }
    if (used[0]) {
        tl_small.resize(k_cols / 32);
        quantize_row_q8_0(X, tl_small.data(), k_cols);
    }
    const BlockQ8_K* big = tl_big.data();
    const BlockQ8_0* small = tl_small.data();
    hydroxl_parallel_rows(total, [=](uint32_t b, uint32_t e) {
        uint32_t i = 0, first = 0;
        for (uint32_t row = b; row < e; ++row) {
            while (row - first >= m[i].n_rows) first += m[i++].n_rows;
            m[i].out[row - first] = dot_quant_row_q8(m[i].type, m[i].rows + static_cast<size_t>(row - first) * m[i].row_bytes,
                                                     quant_uses_q8_k_dot(m[i].type) ? static_cast<const void*>(big) : small, k_cols);
        }
    }, 1, true);
    return true;
}

bool matmul(const float* A, const float* X, float* out,
            uint32_t batch, uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!A || !X || !out || batch == 0 || m_rows == 0 || k_cols == 0) return false;
    if (batch == 1) return matvec(A, X, out, m_rows, k_cols);

#if (defined(__APPLE__) && defined(AGR_HAVE_ACCELERATE) && AGR_HAVE_ACCELERATE) || \
    (defined(AGR_HAVE_CBLAS) && AGR_HAVE_CBLAS)
    if (batch >= kFastBatch) {
        // out[batch, m_rows] = X[batch, k_cols] * A^T[k_cols, m_rows]
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(batch), static_cast<int>(m_rows), static_cast<int>(k_cols),
                    1.0f, X, static_cast<int>(k_cols),
                    A, static_cast<int>(k_cols),
                    0.0f, out, static_cast<int>(m_rows));
        return true;
    }
#endif
    // Cache-friendly 4-row register-tiled parallel fallback (i-k-j order over X tiles).
    const uint32_t nt = hydroxl_cpu_thread_count();
    parallel_for_lambda(m_rows, (std::max)(4u, m_rows / (nt * 4u)),
                        [&](uint32_t mb, uint32_t me) {
        for (uint32_t m = mb; m < me; m += 4u) {
            const uint32_t mr = (std::min)(4u, me - m);
            for (uint32_t b = 0; b < batch; ++b) {
                const float* xb = X + static_cast<size_t>(b) * k_cols;
                for (uint32_t r = 0; r < mr; ++r) {
                    const float* row = A + static_cast<size_t>(m + r) * k_cols;
#if defined(__x86_64__) || defined(_M_X64)
                    out[static_cast<size_t>(b) * m_rows + (m + r)] =
                        opsCpuHasAvx2Fma() ? dot_f32_avx2(row, xb, k_cols)
                                           : dot_quant_row(GGMLType::F32, row, xb, k_cols);
#else
                    out[static_cast<size_t>(b) * m_rows + (m + r)] =
                        dot_quant_row(GGMLType::F32, row, xb, k_cols);
#endif
                }
            }
        }
    });
    return true;
}

bool matmul_quant(GGMLType type, const uint8_t* raw_rows,
                  const float* X, float* out,
                  uint32_t batch, uint32_t m_rows, uint32_t k_cols,
                  uint64_t row_bytes) noexcept {
    if (!raw_rows || !X || !out || batch == 0 || m_rows == 0 || k_cols == 0) return false;
    if (batch == 1) return matvec_quant(type, raw_rows, X, out, m_rows, k_cols, row_bytes);
    if (type == GGMLType::F32) {
        return matmul(reinterpret_cast<const float*>(raw_rows), X, out, batch, m_rows, k_cols);
    }

    const uint32_t bs = ggml_type_block_size(type);
    const uint32_t bb = ggml_type_block_bytes(type);
    if (bs == 0 || bb == 0 || (k_cols % bs) != 0) return false;
    const uint64_t stride = (row_bytes > 0)
                                ? row_bytes
                                : (static_cast<uint64_t>(k_cols) / bs) * bb;

    const bool use_q8 = quant_supports_q8_dot(type);
    const bool use_q8k = quant_uses_q8_k_dot(type);
    const bool aligned = use_q8 && (use_q8k ? ((k_cols % 256) == 0) : ((k_cols % 32) == 0));

    if (batch >= kFastBatch) {
        const SharedInputMatrix one{type, raw_rows, stride, m_rows, out};
        if (matmul_quant_shared(&one, 1, X, batch, k_cols)) return true;
    }

    if (aligned) {
        thread_local std::vector<BlockQ8_K> tl_q8k;
        thread_local std::vector<BlockQ8_0> tl_q80;
        thread_local std::vector<const void*> tl_ptrs;
        tl_ptrs.resize(batch);

        if (use_q8k) {
            const uint32_t nb = k_cols / 256;
            tl_q8k.resize(static_cast<size_t>(batch) * nb);
            for (uint32_t t = 0; t < batch; ++t) {
                quantize_row_q8_K(X + static_cast<size_t>(t) * k_cols, tl_q8k.data() + static_cast<size_t>(t) * nb, k_cols);
                tl_ptrs[t] = tl_q8k.data() + static_cast<size_t>(t) * nb;
            }
        } else {
            const uint32_t nb = k_cols / 32;
            tl_q80.resize(static_cast<size_t>(batch) * nb);
            for (uint32_t t = 0; t < batch; ++t) {
                quantize_row_q8_0(X + static_cast<size_t>(t) * k_cols, tl_q80.data() + static_cast<size_t>(t) * nb, k_cols);
                tl_ptrs[t] = tl_q80.data() + static_cast<size_t>(t) * nb;
            }
        }

        const void* const* act_ptrs = tl_ptrs.data();
        const uint32_t chunk = (std::max)(1u, m_rows / (hydroxl_cpu_thread_count() * 4u));
        parallel_for_lambda(m_rows, chunk, [raw_rows, stride, type, act_ptrs, batch, m_rows, k_cols, out](uint32_t mb, uint32_t me) {
            float tmp[4];
            for (uint32_t m = mb; m < me; ++m) {
                const uint8_t* wrow = raw_rows + static_cast<size_t>(m) * stride;
                for (uint32_t t = 0; t < batch; t += 4) {
                    const uint32_t cnt = (std::min)(4u, batch - t);
                    dot_quant_row_q8_batch4(type, wrow, act_ptrs + t, cnt, k_cols, tmp);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        out[static_cast<size_t>(t + i) * m_rows + m] = tmp[i];
                    }
                }
            }
        });
        return true;
    }

    const uint32_t chunk = (std::max)(1u, m_rows / (hydroxl_cpu_thread_count() * 4u));
    parallel_for_lambda(m_rows, chunk, [&](uint32_t mb, uint32_t me) {
        for (uint32_t m = mb; m < me; ++m) {
            const uint8_t* wrow = raw_rows + static_cast<size_t>(m) * stride;
            for (uint32_t t = 0; t < batch; ++t) {
                out[static_cast<size_t>(t) * m_rows + m] =
                    dot_quant_row(type, wrow, X + static_cast<size_t>(t) * k_cols, k_cols);
            }
        }
    });
    return true;
}

bool per_head_rms_norm(float* x, const float* weight,
                       uint32_t n_heads, uint32_t head_dim, float eps) noexcept {
    if (!x || !weight || n_heads == 0 || head_dim == 0) return false;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float* slice = x + static_cast<size_t>(h) * head_dim;
        if (!rms_norm(slice, weight, slice, head_dim, eps)) return false;
    }
    return true;
}

bool embed_lookup(const float* table, uint32_t token_id,
                  uint32_t vocab_size, uint32_t n_embd,
                  float* dst) noexcept {
    if (!table || !dst || n_embd == 0) return false;
    if (token_id >= vocab_size) return false;
    const float* src = table + static_cast<size_t>(token_id) * n_embd;
    std::memcpy(dst, src, n_embd * sizeof(float));
    return true;
}

bool rope_apply_ext(float* q, uint32_t n_heads,
                    float* k, uint32_t n_kv_heads,
                    uint32_t head_dim, uint32_t rope_dim,
                    uint32_t pos,
                    float freq_base, float freq_scale,
                    bool neox_style,
                    const float* freq_factors) noexcept {
    if (!q || !k || head_dim == 0 || head_dim % 2 != 0) return false;
    if (rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0) return false;
    if (n_heads == 0 || n_kv_heads == 0) return false;

    uint32_t half = rope_dim / 2;
    // Every layer asks for the same factors, and for one token at a time also for the same position.
    struct Last {
        float base = 0.0f, scale = 0.0f;
        uint32_t dim = 0, pos = 0;
        bool angles = false;
        std::vector<float> factors, theta, cosine, sine;
    };
    thread_local Last last;
    const size_t n_factors = freq_factors ? half : 0u;
    if (last.dim != rope_dim || last.base != freq_base || last.scale != freq_scale || last.factors.size() != n_factors ||
        (n_factors > 0 && std::memcmp(last.factors.data(), freq_factors, n_factors * sizeof(float)) != 0)) {
        last.base = freq_base;
        last.scale = freq_scale;
        last.dim = rope_dim;
        last.angles = false;
        last.factors.assign(freq_factors, freq_factors + n_factors);
        last.theta.resize(half);
        last.cosine.resize(half);
        last.sine.resize(half);
        for (uint32_t i = 0; i < half; ++i) {
            last.theta[i] = freq_scale / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
            if (freq_factors) last.theta[i] /= freq_factors[i];
        }
    }
    if (!last.angles || last.pos != pos) {
        for (uint32_t i = 0; i < half; ++i) {
            const float angle = static_cast<float>(pos) * last.theta[i];
            last.cosine[i] = std::cos(angle);
            last.sine[i] = std::sin(angle);
        }
        last.pos = pos;
        last.angles = true;
    }
    const float* cos_tab = last.cosine.data();
    const float* sin_tab = last.sine.data();

    auto rotate_heads = [&](float* buf, uint32_t count) {
        for (uint32_t h = 0; h < count; ++h) {
            float* hd = buf + static_cast<size_t>(h) * head_dim;
            for (uint32_t i = 0; i < half; ++i) {
                const float cos_a = cos_tab[i];
                const float sin_a = sin_tab[i];
                if (neox_style) {
                    float v0 = hd[i];
                    float v1 = hd[i + half];
                    hd[i]        = v0 * cos_a - v1 * sin_a;
                    hd[i + half] = v0 * sin_a + v1 * cos_a;
                } else {
                    float v0 = hd[2 * i];
                    float v1 = hd[2 * i + 1];
                    hd[2 * i]     = v0 * cos_a - v1 * sin_a;
                    hd[2 * i + 1] = v0 * sin_a + v1 * cos_a;
                }
            }
        }
    };

    rotate_heads(q, n_heads);
    rotate_heads(k, n_kv_heads);
    return true;
}

bool rope_apply(float* q, uint32_t n_heads,
                float* k, uint32_t n_kv_heads,
                uint32_t head_dim, uint32_t pos,
                float freq_base, float freq_scale) noexcept {
    return rope_apply_ext(q, n_heads, k, n_kv_heads,
                          head_dim, head_dim, pos,
                          freq_base, freq_scale, true);
}

void silu_inplace(float* x, uint32_t n) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
        float v = x[i];
        x[i] = v / (1.0f + std::exp(-v));
    }
}

namespace {

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
/// e^x to about one unit in the last place, for x limited to what a float can hold.
inline float32x4_t expVector(float32x4_t x) noexcept {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, n, vdupq_n_f32(1.42860677e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    for (const float c : {1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f}) p = vfmaq_f32(vdupq_n_f32(c), p, r);
    const int32x4_t power = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(power));
}
#endif

} // namespace

void swiglu(const float* gate, const float* up, float* out, uint32_t n) noexcept {
    uint32_t i = 0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t g = vld1q_f32(gate + i);
        vst1q_f32(out + i, vmulq_f32(vdivq_f32(g, vaddq_f32(one, expVector(vnegq_f32(g)))), vld1q_f32(up + i)));
    }
#endif
    for (; i < n; ++i) {
        float g = gate[i];
        float activated = g / (1.0f + std::exp(-g));
        out[i] = activated * up[i];
    }
}

void geglu(const float* gate, const float* up, float* out, uint32_t n) noexcept {
    static constexpr float SQRT_2_OVER_PI = 0.79788456080286535588f;
    static constexpr float GELU_COEF_A    = 0.044715f;
    for (uint32_t i = 0; i < n; ++i) {
        float x = gate[i];
        float gelu_x = 0.5f * x * (1.0f + std::tanh(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
        out[i] = gelu_x * up[i];
    }
}

void softcap_inplace(float* x, uint32_t n, float cap) noexcept {
    if (!x || cap <= 0.0f) return;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = std::tanh(x[i] / cap) * cap;
    }
}

void residual_add(float* a, const float* b, uint32_t n) noexcept {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(a + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; ++i) a[i] += b[i];
#elif defined(__x86_64__) || defined(_M_X64)
    if (opsCpuHasAvx2Fma()) {
        residual_add_avx2(a, b, n);
        return;
    }
    for (uint32_t i = 0; i < n; ++i) a[i] += b[i];
#else
    for (uint32_t i = 0; i < n; ++i) a[i] += b[i];
#endif
}

void softmax_inplace(float* x, uint32_t n) noexcept {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    if (n >= 4) {
        uint32_t i = 0;
        float32x4_t most = vld1q_f32(x);
        for (; i + 4 <= n; i += 4) most = vmaxq_f32(most, vld1q_f32(x + i));
        float mx = vmaxvq_f32(most);
        for (; i < n; ++i) mx = std::max(mx, x[i]);
        float32x4_t total = vdupq_n_f32(0.0f);
        for (i = 0; i + 4 <= n; i += 4) {
            const float32x4_t e = expVector(vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(mx)));
            vst1q_f32(x + i, e);
            total = vaddq_f32(total, e);
        }
        float sum = vaddvq_f32(total);
        for (; i < n; ++i) sum += x[i] = std::exp(x[i] - mx);
        const float inv = 1.0f / sum;  // at least one term is 1
        for (i = 0; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), inv));
        for (; i < n; ++i) x[i] *= inv;
        return;
    }
#endif
    if (n == 0) return;
    float mx = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
    }
}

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
                      float* scratch_scores,
                      float attn_logit_softcap,
                      uint32_t sliding_window) noexcept {
    if (!q || !k_cache || !v_cache || !out) return false;
    if (seq_len == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0) return false;
    if (n_heads % n_kv_heads != 0) return false;
    if (seq_len > max_seq_len) return false;

    const uint32_t heads_per_kv = n_heads / n_kv_heads;
    const uint32_t start_t = (sliding_window > 0 && seq_len > sliding_window)
                                 ? (seq_len - sliding_window)
                                 : 0u;
    const uint32_t active_len = seq_len - start_t;

    auto run_head = [&](uint32_t h, float* scores_ptr) {
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        float* outh     = out + static_cast<size_t>(h) * head_dim;
        const uint32_t kv_h = h / heads_per_kv;
        const float* kbase = k_cache + static_cast<size_t>(kv_h) * max_seq_len * head_dim;
        const float* vbase = v_cache + static_cast<size_t>(kv_h) * max_seq_len * head_dim;

        for (uint32_t t = start_t; t < seq_len; ++t) {
            const float* kt = kbase + static_cast<size_t>(t) * head_dim;
            float s = dot_quant_row(GGMLType::F32, kt, qh, head_dim) * scale;
            if (attn_logit_softcap > 0.0f) {
                s = std::tanh(s / attn_logit_softcap) * attn_logit_softcap;
            }
            scores_ptr[t - start_t] = s;
        }
        softmax_inplace(scores_ptr, active_len);
        std::fill(outh, outh + head_dim, 0.0f);
        for (uint32_t t = start_t; t < seq_len; ++t) {
            const float s = scores_ptr[t - start_t];
            const float* vt = vbase + static_cast<size_t>(t) * head_dim;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
            const float32x4_t vs = vdupq_n_f32(s);
            uint32_t d = 0;
            for (; d + 4 <= head_dim; d += 4) {
                vst1q_f32(outh + d, vfmaq_f32(vld1q_f32(outh + d), vs, vld1q_f32(vt + d)));
            }
            for (; d < head_dim; ++d) outh[d] += s * vt[d];
#else
            for (uint32_t d = 0; d < head_dim; ++d) outh[d] += s * vt[d];
#endif
        }
    };

    if (n_heads >= 4 && seq_len >= 64 && hydroxl_cpu_thread_count() > 1) {
        parallel_for_lambda(n_heads, 1u, [&](uint32_t hb, uint32_t he) {
            thread_local std::vector<float> tl_scores;
            tl_scores.resize(active_len);
            for (uint32_t h = hb; h < he; ++h) {
                run_head(h, tl_scores.data());
            }
        }, true);
        return true;
    }

    std::vector<float> local_scores;
    float* scores_ptr = scratch_scores;
    if (!scores_ptr) {
        local_scores.resize(active_len);
        scores_ptr = local_scores.data();
    }
    for (uint32_t h = 0; h < n_heads; ++h) {
        run_head(h, scores_ptr);
    }
    return true;
}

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
                            float attn_logit_softcap,
                            uint32_t sliding_window) noexcept {
    if (!q_batch || !k_cache || !v_cache || !out_batch || batch == 0) return false;
    if (pos_start + batch > max_seq_len) return false;
    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t total_work = batch * n_heads;
    const uint32_t heads_per_kv = n_heads / n_kv_heads;

#if (defined(__APPLE__) && defined(AGR_HAVE_ACCELERATE) && AGR_HAVE_ACCELERATE) || \
    (defined(AGR_HAVE_CBLAS) && AGR_HAVE_CBLAS)
    if (batch >= kFastBatch && attn_logit_softcap <= 0.0f) {
        // One head and a group of tokens at a time, as two matrix products.
        constexpr uint32_t kGroup = 64;
        const uint32_t groups = (batch + kGroup - 1) / kGroup;
        parallel_for_lambda(groups * n_heads, 1u, [&](uint32_t ub, uint32_t ue) {
          for (uint32_t unit = ub; unit < ue; ++unit) {
            thread_local std::vector<float> scores;
            const uint32_t h = unit % n_heads, first = unit / n_heads * kGroup, n = (std::min)(kGroup, batch - first);
            const uint32_t seen = pos_start + first + n;  // positions the last token of the group looks at
            const uint32_t from = sliding_window > 0 && pos_start + first + 1u > sliding_window ? pos_start + first + 1u - sliding_window : 0u;
            const uint32_t width = seen - from;
            scores.resize(static_cast<size_t>(n) * width);
            const size_t at = static_cast<size_t>(first) * q_dim + static_cast<size_t>(h) * head_dim;
            const size_t kv = (static_cast<size_t>(h / heads_per_kv) * max_seq_len + from) * head_dim;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(n), static_cast<int>(width), static_cast<int>(head_dim),
                        scale, q_batch + at, static_cast<int>(q_dim), k_cache + kv, static_cast<int>(head_dim), 0.0f, scores.data(), static_cast<int>(width));
            for (uint32_t t = 0; t < n; ++t) {
                float* s = scores.data() + static_cast<size_t>(t) * width;
                const uint32_t end = pos_start + first + t + 1u - from;
                const uint32_t begin = sliding_window > 0 && end > sliding_window ? end - sliding_window : 0u;
                softmax_inplace(s + begin, end - begin);
                std::fill(s, s + begin, 0.0f);
                std::fill(s + end, s + width, 0.0f);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n), static_cast<int>(head_dim), static_cast<int>(width),
                        1.0f, scores.data(), static_cast<int>(width), v_cache + kv, static_cast<int>(head_dim), 0.0f, out_batch + at, static_cast<int>(q_dim));
          }
        });
        return true;
    }
#endif

    parallel_for_lambda(total_work, (std::max)(1u, total_work / (hydroxl_cpu_thread_count() * 2u)),
                        [&](uint32_t wb, uint32_t we) {
        thread_local std::vector<float> tl_scores;
        for (uint32_t wi = wb; wi < we; ++wi) {
            const uint32_t t_idx = wi / n_heads;
            const uint32_t h = wi % n_heads;
            const uint32_t seq_len = pos_start + t_idx + 1u;
            const uint32_t start_t = (sliding_window > 0 && seq_len > sliding_window)
                                         ? (seq_len - sliding_window) : 0u;
            const uint32_t active_len = seq_len - start_t;
            tl_scores.resize(active_len);

            const float* qh = q_batch + static_cast<size_t>(t_idx) * q_dim + static_cast<size_t>(h) * head_dim;
            float* outh = out_batch + static_cast<size_t>(t_idx) * q_dim + static_cast<size_t>(h) * head_dim;
            const uint32_t kv_h = h / heads_per_kv;
            const float* kbase = k_cache + static_cast<size_t>(kv_h) * max_seq_len * head_dim;
            const float* vbase = v_cache + static_cast<size_t>(kv_h) * max_seq_len * head_dim;

            for (uint32_t t = start_t; t < seq_len; ++t) {
                const float* kt = kbase + static_cast<size_t>(t) * head_dim;
                float s = dot_quant_row(GGMLType::F32, kt, qh, head_dim) * scale;
                if (attn_logit_softcap > 0.0f) {
                    s = std::tanh(s / attn_logit_softcap) * attn_logit_softcap;
                }
                tl_scores[t - start_t] = s;
            }
            softmax_inplace(tl_scores.data(), active_len);
            std::fill(outh, outh + head_dim, 0.0f);
            for (uint32_t t = start_t; t < seq_len; ++t) {
                const float s = tl_scores[t - start_t];
                const float* vt = vbase + static_cast<size_t>(t) * head_dim;
                for (uint32_t d = 0; d < head_dim; ++d) outh[d] += s * vt[d];
            }
        }
    });
    return true;
}

} // namespace hydroxl
} // namespace agr
