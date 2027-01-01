// src/hydroxl/HydroXLOps.cpp
// Phase 17 / Phase 27 / Phase 39: Transformer operator implementations with
// ARM64 NEON+DotProd, Apple Accelerate AMX cblas_sgemm, spin-yield thread pool
// tuned to performance cores, and Q8_K/Q8_0 pre-quantized batched matmul.

#include "hydroxl/HydroXLOps.h"
#include "hydroxl/HydroXLDequant.h"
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

    bool parallel_for(uint32_t total, uint32_t chunk,
                      void (*fn)(uint32_t, uint32_t, void*), void* ctx) noexcept {
        if (n_workers_ == 0 || total == 0 || !fn) return false;
        if (!busy_.try_lock()) return false;

        fn_ = fn;
        ctx_ = ctx;
        total_ = total;
        chunk_ = (chunk > 0) ? chunk : 1u;
        next_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1u;
        // Sequentially consistent, as in worker_loop(): this thread announces work and then looks for sleepers, a worker
        // announces its sleep and then looks for work. With weaker ordering a processor may look first (x86 does), both
        // see nothing, and the worker sleeps through the job while this thread waits for it forever.
        gen_.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        drain(); // calling thread participates

        // Hybrid spin-wait for completion (avoids CV wakeup latency during decode).
        unsigned spins = 0;
        while (done_count_.load(std::memory_order_acquire) < n_workers_) {
            if (++spins < 2000u) {
                cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
        fn_ = nullptr;
        ctx_ = nullptr;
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
            std::thread([this] { worker_loop(); }).detach();
        }
    }

    void drain() noexcept {
        auto fn = fn_;
        void* ctx = ctx_;
        const uint32_t total = total_;
        const uint32_t chunk = chunk_;
        for (;;) {
            const uint32_t b = next_.fetch_add(chunk, std::memory_order_relaxed);
            if (b >= total) break;
            const uint32_t e = (std::min)(b + chunk, total);
            fn(b, e, ctx);
        }
    }

    void worker_loop() noexcept {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        uint64_t seen = 0;
        for (;;) {
            // Spin ~250 us before sleeping on condition_variable.
            auto t0 = std::chrono::steady_clock::now();
            bool woke = false;
            unsigned spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                cpu_pause();
                if ((++spins & 255u) == 0u) {
                    if (std::chrono::steady_clock::now() - t0 >= std::chrono::microseconds(250)) {
                        break;
                    }
                }
            }
            if (gen_.load(std::memory_order_acquire) == seen) {
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_.load(std::memory_order_seq_cst) != seen; });
                sleeping_.fetch_sub(1, std::memory_order_acq_rel);
            }
            (void)woke;
            seen = gen_.load(std::memory_order_acquire);
            drain();
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    unsigned n_workers_ = 0;
    std::mutex busy_;
    std::mutex mu_;
    std::condition_variable cv_;

    alignas(128) std::atomic<uint64_t> gen_{0};
    alignas(128) std::atomic<uint32_t> next_{0};
    alignas(128) std::atomic<unsigned> done_count_{0};
    alignas(128) std::atomic<unsigned> sleeping_{0};

    void (*fn_)(uint32_t, uint32_t, void*) = nullptr;
    void* ctx_ = nullptr;
    uint32_t total_ = 0;
    uint32_t chunk_ = 1;
};

template <typename Fn>
inline void parallel_for_lambda(uint32_t total, uint32_t chunk, Fn&& fn) noexcept {
    auto& pool = ParallelPool::instance();
    if (pool.workers() == 0 || total <= 1) {
        fn(0, total);
        return;
    }
    auto tramp = [](uint32_t b, uint32_t e, void* ctx) {
        using FnT = typename std::remove_reference<Fn>::type;
        (*static_cast<FnT*>(ctx))(b, e);
    };
    if (!pool.parallel_for(total, chunk, tramp, &fn)) {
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
                          void* ctx) noexcept {
    if (!fn || total == 0) return;
    auto& pool = ParallelPool::instance();
    if (pool.workers() == 0 || total <= 1 || !pool.parallel_for(total, chunk, fn, ctx)) {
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
            });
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
                parallel_for_lambda(m_rows, chunk, run_rows);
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
        parallel_for_lambda(m_rows, chunk, run_rows);
    } else {
        run_rows(0, m_rows);
    }
    return true;
}

bool matmul(const float* A, const float* X, float* out,
            uint32_t batch, uint32_t m_rows, uint32_t k_cols) noexcept {
    if (!A || !X || !out || batch == 0 || m_rows == 0 || k_cols == 0) return false;
    if (batch == 1) return matvec(A, X, out, m_rows, k_cols);

#if (defined(__APPLE__) && defined(AGR_HAVE_ACCELERATE) && AGR_HAVE_ACCELERATE) || \
    (defined(AGR_HAVE_CBLAS) && AGR_HAVE_CBLAS)
    // BLAS rounds differently from matvec. Small batches stay exact, so that checking guessed tokens
    // (at most SpeculativeDecoder's max_pass) gives the very scores that single steps would.
    if (batch >= 16) {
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
    constexpr uint32_t kStackPairs = 128;
    float cos_stack[kStackPairs];
    float sin_stack[kStackPairs];
    std::vector<float> cos_heap, sin_heap;
    float* cos_tab = cos_stack;
    float* sin_tab = sin_stack;
    if (half > kStackPairs) {
        cos_heap.resize(half);
        sin_heap.resize(half);
        cos_tab = cos_heap.data();
        sin_tab = sin_heap.data();
    }
    for (uint32_t i = 0; i < half; ++i) {
        float theta = freq_scale / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        if (freq_factors) theta /= freq_factors[i];
        float angle = static_cast<float>(pos) * theta;
        cos_tab[i] = std::cos(angle);
        sin_tab[i] = std::sin(angle);
    }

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

void swiglu(const float* gate, const float* up, float* out, uint32_t n) noexcept {
    for (uint32_t i = 0; i < n; ++i) {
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
        });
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
