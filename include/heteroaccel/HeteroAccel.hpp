// include/heteroaccel/HeteroAccel.hpp
// HeteroAccel Phase 24: Header-only Modern C++ RAII SDK Wrapper
//
// Provides safe, idiomatic C++ RAII classes wrapping the C API.

#ifndef HETEROACCEL_HPP
#define HETEROACCEL_HPP

#include "heteroaccel.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ha {

class Exception : public std::exception {
public:
    Exception(HaError code, const std::string& message)
        : code_(code), msg_(message) {}

    const char* what() const noexcept override { return msg_.c_str(); }

    HaError code() const noexcept { return code_; }

private:
    HaError code_;
    std::string msg_;
};

struct BackendInfo {
    std::string backend_id;
    bool available = false;
    bool requires_vulkan = false;
    bool requires_cuda = false;
};

struct InferParams {
    std::string prompt;
    std::vector<int> token_ids;
    int max_new_tokens = 16;
    float temperature = 0.0f;
    float top_p = 0.95f;

    HaInferParams to_c_params() const {
        HaInferParams p;
        p.prompt = prompt.empty() ? nullptr : prompt.c_str();
        p.token_ids = token_ids.empty() ? nullptr : token_ids.data();
        p.n_token_ids = static_cast<int>(token_ids.size());
        p.max_new_tokens = max_new_tokens;
        p.temperature = temperature;
        p.top_p = top_p;
        return p;
    }
};

struct Result {
    std::string output_text;
    std::vector<int> output_token_ids;
    int n_output_tokens = 0;
    int n_prompt_tokens = 0;
    float tokens_per_second = 0.0f;
    bool gpu_used = false;
    std::string backend_used;
    HaError error = HA_OK;
    std::string error_message;

    bool ok() const noexcept { return error == HA_OK; }
};

struct MemoryEstimate {
    size_t weights_bytes = 0;
    size_t kv_cache_bytes = 0;
    size_t activations_bytes = 0;
    size_t overhead_bytes = 0;
    size_t total_estimated = 0;
    bool unified_memory = false;
    std::string notes;
};

struct CollaborateParams {
    std::string prompt;
    int max_new_tokens = 24;
    float temperature = 0.0f;
    float top_p = 0.95f;
    size_t max_ram_budget_bytes = 0;
    bool allow_parallel_waves = true;
    std::string preferred_gpu_backend;

    HaCollaborateParams to_c_params() const {
        HaCollaborateParams p = {};
        p.prompt = prompt.empty() ? nullptr : prompt.c_str();
        p.max_new_tokens = max_new_tokens;
        p.temperature = temperature;
        p.top_p = top_p;
        p.max_ram_budget_bytes = max_ram_budget_bytes;
        p.allow_parallel_waves = allow_parallel_waves ? 1 : 0;
        p.preferred_gpu_backend = preferred_gpu_backend.empty() ? nullptr : preferred_gpu_backend.c_str();
        return p;
    }
};

struct CollaborateResult {
    std::string unified_response;
    std::string telemetry_report;
    std::string query_category;
    int n_tasks_total = 0;
    int n_tasks_completed = 0;
    int n_waves = 0;
    bool hydroxl_participated = false;
    bool llamacpp_participated = false;
    bool colibri_participated = false;
    bool memory_constrained_mode = false;
    bool concurrent_wave_ran = false;
    int conflicts_detected = 0;
    int deduplicated_findings = 0;
    float overall_confidence = 0.0f;
    double total_ms = 0.0;
    HaError error = HA_OK;
    std::string error_message;

    bool ok() const noexcept { return error == HA_OK; }
};

class Session {
public:
    explicit Session(HaSession handle) : handle_(handle) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Cannot wrap null HaSession handle");
        }
    }

    ~Session() {
        if (handle_) {
            ha_session_destroy(handle_);
            handle_ = nullptr;
        }
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    Session(Session&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    Session& operator=(Session&& other) noexcept {
        if (this != &other) {
            if (handle_) {
                ha_session_destroy(handle_);
            }
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    HaSession handle() const noexcept { return handle_; }

    Result infer(const InferParams& params) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Session is not initialized");
        }
        HaInferParams c_params = params.to_c_params();
        HaResult res = ha_infer(handle_, &c_params);

        Result r;
        r.error = res.error;
        if (res.error_message) r.error_message = res.error_message;
        if (res.error != HA_OK) {
            return r;
        }

        if (res.output_text) r.output_text = res.output_text;
        if (res.output_token_ids && res.n_output_tokens > 0) {
            r.output_token_ids.assign(res.output_token_ids, res.output_token_ids + res.n_output_tokens);
        }
        r.n_output_tokens = res.n_output_tokens;
        r.n_prompt_tokens = res.n_prompt_tokens;
        r.tokens_per_second = res.tokens_per_second;
        r.gpu_used = (res.gpu_used != 0);
        if (res.backend_used) r.backend_used = res.backend_used;
        return r;
    }

    Result infer(const std::string& prompt, int max_new_tokens = 16) {
        InferParams params;
        params.prompt = prompt;
        params.max_new_tokens = max_new_tokens;
        return infer(params);
    }

    using TokenCallback = std::function<bool(const std::string& token_text, int token_id)>;

    /// Runs native incremental token streaming.
    /// The callback is invoked as each token is generated.
    HaError infer_stream(const InferParams& params, const TokenCallback& callback) {
        if (!handle_) {
            return HA_ERR_INVALID_ARG;
        }
        HaInferParams c_params = params.to_c_params();

        auto trampoline = [](const char* text, int tid, void* user_data) -> int {
            auto* cb = static_cast<const TokenCallback*>(user_data);
            if (!cb || !(*cb)) return 0;
            bool continue_stream = (*cb)(text ? text : "", tid);
            return continue_stream ? 0 : 1; // 0 to continue, 1 to cancel
        };

        return ha_infer_stream(handle_, &c_params, trampoline, const_cast<void*>(static_cast<const void*>(&callback)));
    }

    Result infer_stream(const std::string& prompt, const TokenCallback& callback, int max_new_tokens = 16) {
        InferParams params;
        params.prompt = prompt;
        params.max_new_tokens = max_new_tokens;
        HaError err = infer_stream(params, callback);
        Result r;
        r.error = err;
        r.error_message = ha_error_string(err);
        return r;
    }

    void cancel() {
        if (handle_) {
            ha_session_cancel(handle_);
        }
    }

    CollaborateResult collaborate(const CollaborateParams& params) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Session is not initialized");
        }
        HaCollaborateParams c_params = params.to_c_params();
        HaCollaborateResult c_res = ha_collaborate(handle_, &c_params);
        return from_c_collab_result(c_res);
    }

    CollaborateResult collaborate(const std::string& prompt, int max_new_tokens = 24) {
        CollaborateParams p;
        p.prompt = prompt;
        p.max_new_tokens = max_new_tokens;
        return collaborate(p);
    }

    CollaborateResult collaborate_stream(const CollaborateParams& params, const TokenCallback& callback) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Session is not initialized");
        }
        HaCollaborateParams c_params = params.to_c_params();
        HaCollaborateResult c_res = {};
        auto trampoline = [](const char* text, int tid, void* user_data) -> int {
            auto* cb = static_cast<const TokenCallback*>(user_data);
            if (!cb || !(*cb)) return 0;
            bool cont = (*cb)(text ? text : "", tid);
            return cont ? 0 : 1;
        };
        ha_collaborate_stream(handle_, &c_params, trampoline,
                              const_cast<void*>(static_cast<const void*>(&callback)), &c_res);
        return from_c_collab_result(c_res);
    }

    HaSession release() noexcept {
        HaSession h = handle_;
        handle_ = nullptr;
        return h;
    }

private:
    static CollaborateResult from_c_collab_result(const HaCollaborateResult& c_res) {
        CollaborateResult r;
        r.error = c_res.error;
        if (c_res.error_message) r.error_message = c_res.error_message;
        if (c_res.unified_response) r.unified_response = c_res.unified_response;
        if (c_res.telemetry_report) r.telemetry_report = c_res.telemetry_report;
        if (c_res.query_category) r.query_category = c_res.query_category;
        r.n_tasks_total = c_res.n_tasks_total;
        r.n_tasks_completed = c_res.n_tasks_completed;
        r.n_waves = c_res.n_waves;
        r.hydroxl_participated = (c_res.hydroxl_participated != 0);
        r.llamacpp_participated = (c_res.llamacpp_participated != 0);
        r.colibri_participated = (c_res.colibri_participated != 0);
        r.memory_constrained_mode = (c_res.memory_constrained_mode != 0);
        r.concurrent_wave_ran = (c_res.concurrent_wave_ran != 0);
        r.conflicts_detected = c_res.conflicts_detected;
        r.deduplicated_findings = c_res.deduplicated_findings;
        r.overall_confidence = c_res.overall_confidence;
        r.total_ms = c_res.total_ms;
        return r;
    }

    HaSession handle_ = nullptr;
};

class Model {
public:
    explicit Model(HaModel handle) : handle_(handle) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Cannot wrap null HaModel handle");
        }
    }

    ~Model() {
        if (handle_) {
            ha_model_unload(handle_);
            handle_ = nullptr;
        }
    }

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    Model(Model&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    Model& operator=(Model&& other) noexcept {
        if (this != &other) {
            if (handle_) {
                ha_model_unload(handle_);
            }
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    HaModel handle() const noexcept { return handle_; }

    std::string arch() const {
        const char* a = ha_model_arch(handle_);
        return a ? a : "";
    }

    uint32_t context_length() const {
        return ha_model_context_length(handle_);
    }

    uint32_t vocab_size() const {
        return ha_model_vocab_size(handle_);
    }

    MemoryEstimate memory_estimate(uint32_t max_seq_len = 2048) const {
        HaMemoryEstimate est = {};
        HaError err = ha_model_memory_estimate(handle_, max_seq_len, &est);
        if (err != HA_OK) {
            throw Exception(err, "Failed to compute model memory estimate");
        }
        MemoryEstimate me;
        me.weights_bytes = est.weights_bytes;
        me.kv_cache_bytes = est.kv_cache_bytes;
        me.activations_bytes = est.activations_bytes;
        me.overhead_bytes = est.overhead_bytes;
        me.total_estimated = est.total_estimated;
        me.unified_memory = (est.unified_memory != 0);
        if (est.notes) me.notes = est.notes;
        return me;
    }

    Session create_session() {
        HaError err = HA_OK;
        HaSession s = ha_session_create(handle_, &err);
        if (!s || err != HA_OK) {
            throw Exception(err, std::string("Failed to create session: ") + ha_error_string(err));
        }
        return Session(s);
    }

    HaModel release() noexcept {
        HaModel h = handle_;
        handle_ = nullptr;
        return h;
    }

private:
    HaModel handle_ = nullptr;
};

class Runtime {
public:
    Runtime() {
        handle_ = ha_runtime_create();
        if (!handle_) {
            throw Exception(HA_ERR_INTERNAL, "Failed to initialize HeteroAccel runtime");
        }
    }

    explicit Runtime(HaRuntime handle) : handle_(handle) {
        if (!handle_) {
            throw Exception(HA_ERR_INVALID_ARG, "Cannot wrap null HaRuntime handle");
        }
    }

    ~Runtime() {
        if (handle_) {
            ha_runtime_destroy(handle_);
            handle_ = nullptr;
        }
    }

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    Runtime(Runtime&& other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    Runtime& operator=(Runtime&& other) noexcept {
        if (this != &other) {
            if (handle_) {
                ha_runtime_destroy(handle_);
            }
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    HaRuntime handle() const noexcept { return handle_; }

    static std::string version() {
        return ha_version_string();
    }

    int backend_count() const {
        return ha_backend_count(handle_);
    }

    BackendInfo backend_info(int index) const {
        HaBackendInfo c_info = {};
        HaError err = ha_backend_get(handle_, index, &c_info);
        if (err != HA_OK) {
            throw Exception(err, std::string("Failed to get backend info: ") + ha_error_string(err));
        }
        BackendInfo bi;
        bi.backend_id = c_info.backend_id ? c_info.backend_id : "";
        bi.available = (c_info.available != 0);
        bi.requires_vulkan = (c_info.requires_vulkan != 0);
        bi.requires_cuda = (c_info.requires_cuda != 0);
        return bi;
    }

    std::vector<BackendInfo> backends() const {
        std::vector<BackendInfo> list;
        int count = backend_count();
        list.reserve(count);
        for (int i = 0; i < count; ++i) {
            list.push_back(backend_info(i));
        }
        return list;
    }

    Model load_model(const std::string& path) {
        HaError err = HA_OK;
        HaModel m = ha_model_load(handle_, path.c_str(), &err);
        if (!m || err != HA_OK) {
            throw Exception(err, std::string("Failed to load model: ") + ha_error_string(err));
        }
        return Model(m);
    }

    void perf_reset() {
        if (handle_) {
            ha_runtime_perf_reset(handle_);
        }
    }

    std::string perf_path() const {
        if (!handle_) return "";
        char buf[512] = {0};
        ha_runtime_perf_path(handle_, buf, sizeof(buf));
        return std::string(buf);
    }

    HaRuntime release() noexcept {
        HaRuntime h = handle_;
        handle_ = nullptr;
        return h;
    }

    // Phase 38 additive C++17 developer APIs
    struct BackendCapabilities {
        std::string id;
        std::string name;
        std::string architecture;
        bool        available = false;
        bool        is_gpu = false;
        bool        unified_memory = false;
        bool        supports_fp16 = false;
        bool        supports_int4 = false;
        bool        supports_quantized_mmap = false;
        bool        supports_op_trace = false;
        uint64_t    total_memory_bytes = 0;
        uint64_t    recommended_max_working_set_bytes = 0;
        int         compute_units = 0;
    };

    struct SystemMemoryInfo {
        uint64_t total_physical_bytes = 0;
        uint64_t available_reclaimable_bytes = 0;
        uint64_t free_bytes = 0;
        uint64_t swap_total_bytes = 0;
        uint64_t swap_used_bytes = 0;
        uint64_t process_rss_bytes = 0;
        uint64_t process_peak_rss_bytes = 0;
        uint64_t process_phys_footprint_bytes = 0;
        int      pressure_level = 0;
    };

    struct ValidationInfo {
        bool        valid = false;
        bool        hydroxl_supported = false;
        bool        llamacpp_supported = false;
        std::string architecture;
        std::string quantization;
        std::string chat_family;
        uint64_t    file_size_bytes = 0;
        uint64_t    estimated_hydroxl_bytes = 0;
        uint64_t    estimated_llamacpp_bytes = 0;
        std::string error_summary;
    };

    struct MemoryAssessment {
        uint64_t    file_size_bytes = 0;
        uint64_t    quantized_mmap_virtual_bytes = 0;
        uint64_t    kv_cache_bytes = 0;
        uint64_t    scratch_bytes = 0;
        uint64_t    active_weights_per_token_bytes = 0;
        uint64_t    minimum_execution_bytes = 0;
        uint64_t    full_residency_working_set_bytes = 0;
        uint64_t    host_available_bytes = 0;
        uint64_t    gpu_recommended_working_set_bytes = 0;
        bool        loadable = false;
        bool        execution_feasible = false;
        bool        full_residency_feasible = false;
        bool        performance_feasible = false;
        uint32_t    recommended_prefill_batch = 32;
        int         pressure_level = 0;
        std::string summary;
    };

    struct SessionOptions {
        uint32_t    n_ctx = 2048;
        std::string backend_override;
        bool        allow_cpu_fallback = true;
    };

    struct InferParamsEx {
        std::string prompt;
        int         max_tokens = 64;
        float       temperature = 0.0f;
        float       top_p = 0.95f;
        int         top_k = 40;
        float       repeat_penalty = 1.0f;
        uint32_t    seed = 42;
        bool        use_chat_template = true;
        bool        no_think = true;
        std::string system_prompt;
        bool        collect_op_trace = false;
    };

    struct ExecutionTelemetry {
        std::string pipeline_mode;
        std::string actual_backend;
        bool        prefill_batched = false;
        uint32_t    prefill_batch_size_used = 1;
        bool        zero_copy_mmap = false;
        bool        residency_set_pinned = false;
        uint64_t    command_buffers_submitted = 0;
        uint64_t    gpu_kernel_dispatches = 0;
        uint64_t    gpu_op_calls = 0;
        uint64_t    cpu_op_calls = 0;
        uint64_t    fallback_count = 0;
        double      gpu_hardware_ms = 0.0;
        double      prefill_gpu_hardware_ms = 0.0;
        double      decode_gpu_hardware_ms = 0.0;
        double      host_sync_overhead_ms = 0.0;
        double      cpu_tokenize_ms = 0.0;
        double      cpu_sampling_detok_ms = 0.0;
        uint64_t    mapped_model_virtual_bytes = 0;
        uint64_t    mapped_model_resident_bytes = 0;
        uint64_t    kv_cache_allocated_bytes = 0;
        uint64_t    scratch_allocated_bytes = 0;
        uint64_t    metal_driver_allocated_bytes = 0;
        uint64_t    process_rss_bytes = 0;
        uint64_t    process_phys_footprint_bytes = 0;
        uint64_t    swap_delta_bytes = 0;
        int         pressure_after = 0;
        std::string json;
    };

    class ExtendedSession {
    public:
        ExtendedSession(HaModel m, HaSession s) noexcept : model_(m), session_(s) {}
        ~ExtendedSession() { reset(); }
        ExtendedSession(const ExtendedSession&) = delete;
        ExtendedSession& operator=(const ExtendedSession&) = delete;
        ExtendedSession(ExtendedSession&& o) noexcept : model_(o.model_), session_(o.session_) {
            o.model_ = nullptr; o.session_ = nullptr;
        }
        ExtendedSession& operator=(ExtendedSession&& o) noexcept {
            if (this != &o) { reset(); model_ = o.model_; session_ = o.session_; o.model_ = nullptr; o.session_ = nullptr; }
            return *this;
        }

        Result infer(const InferParamsEx& p) {
            return infer_stream(p, nullptr);
        }

        Result infer_stream(const InferParamsEx& p, std::function<bool(const std::string&, int)> cb) {
            HaInferParamsEx c{};
            c.prompt = p.prompt.c_str();
            c.max_tokens = p.max_tokens;
            c.temperature = p.temperature;
            c.top_p = p.top_p;
            c.top_k = p.top_k;
            c.repeat_penalty = p.repeat_penalty;
            c.seed = p.seed;
            c.use_chat_template = p.use_chat_template ? 1 : 0;
            c.no_think = p.no_think ? 1 : 0;
            c.system_prompt = p.system_prompt.empty() ? nullptr : p.system_prompt.c_str();
            c.collect_op_trace = p.collect_op_trace ? 1 : 0;

            struct Ctx { std::function<bool(const std::string&, int)> fn; } ctx{std::move(cb)};
            HaTokenCallback trampoline = [](const char* piece, int tid, void* ud) -> int {
                auto* cptr = static_cast<Ctx*>(ud);
                if (!cptr || !cptr->fn) return 0;
                return cptr->fn(piece ? std::string(piece) : std::string(), tid) ? 0 : 1;
            };
            HaTokenCallback cb_ptr = ctx.fn ? trampoline : nullptr;
            void* ud_ptr = ctx.fn ? static_cast<void*>(&ctx) : nullptr;

            HaResult hr{};
            HaError err = ha_infer_stream_ex(session_, &c, cb_ptr, ud_ptr, &hr);
            if (err != HA_OK && hr.error == HA_OK) hr.error = err;
            if (hr.error != HA_OK) {
                throw Exception(hr.error, hr.error_message ? hr.error_message : ha_error_string(hr.error));
            }
            Result out;
            out.output_text = hr.output_text ? hr.output_text : "";
            if (hr.output_token_ids && hr.n_output_tokens > 0) {
                out.output_token_ids.assign(hr.output_token_ids, hr.output_token_ids + hr.n_output_tokens);
            }
            out.n_prompt_tokens = hr.n_prompt_tokens;
            out.n_output_tokens = hr.n_output_tokens;
            out.tokens_per_second = hr.tokens_per_second;
            out.gpu_used = hr.gpu_used != 0;
            out.backend_used = hr.backend_used ? hr.backend_used : "";
            out.error = hr.error;
            return out;
        }

        ExecutionTelemetry last_telemetry(bool include_json = false) const {
            HaExecutionTelemetry ct{};
            std::vector<char> jbuf(include_json ? 65536u : 1u, '\0');
            HaError err = ha_session_last_telemetry(session_, &ct, include_json ? jbuf.data() : nullptr,
                                                    include_json ? jbuf.size() : 0);
            if (err != HA_OK) {
                throw Exception(err, ha_error_string(err));
            }
            ExecutionTelemetry t;
            t.pipeline_mode = ct.pipeline_mode;
            t.actual_backend = ct.actual_backend;
            t.prefill_batched = ct.prefill_batched != 0;
            t.prefill_batch_size_used = ct.prefill_batch_size_used;
            t.zero_copy_mmap = ct.zero_copy_mmap != 0;
            t.residency_set_pinned = ct.residency_set_pinned != 0;
            t.command_buffers_submitted = ct.command_buffers_submitted;
            t.gpu_kernel_dispatches = ct.gpu_kernel_dispatches;
            t.gpu_op_calls = ct.gpu_op_calls;
            t.cpu_op_calls = ct.cpu_op_calls;
            t.fallback_count = ct.fallback_count;
            t.gpu_hardware_ms = ct.gpu_hardware_ms;
            t.prefill_gpu_hardware_ms = ct.prefill_gpu_hardware_ms;
            t.decode_gpu_hardware_ms = ct.decode_gpu_hardware_ms;
            t.host_sync_overhead_ms = ct.host_sync_overhead_ms;
            t.cpu_tokenize_ms = ct.cpu_tokenize_ms;
            t.cpu_sampling_detok_ms = ct.cpu_sampling_detok_ms;
            t.mapped_model_virtual_bytes = ct.mapped_model_virtual_bytes;
            t.mapped_model_resident_bytes = ct.mapped_model_resident_bytes;
            t.kv_cache_allocated_bytes = ct.kv_cache_allocated_bytes;
            t.scratch_allocated_bytes = ct.scratch_allocated_bytes;
            t.metal_driver_allocated_bytes = ct.metal_driver_allocated_bytes;
            t.process_rss_bytes = ct.process_rss_bytes;
            t.process_phys_footprint_bytes = ct.process_phys_footprint_bytes;
            t.swap_delta_bytes = ct.swap_delta_bytes;
            t.pressure_after = ct.pressure_after;
            if (include_json) t.json = jbuf.data();
            return t;
        }

        HaSession handle() const noexcept { return session_; }

    private:
        void reset() noexcept {
            if (session_) { ha_session_destroy(session_); session_ = nullptr; }
            if (model_)   { ha_model_unload(model_);    model_ = nullptr;   }
        }
        HaModel   model_ = nullptr;
        HaSession session_ = nullptr;
    };

    BackendCapabilities backend_capabilities(int index) const {
        HaBackendCapabilities c{};
        HaError err = ha_backend_get_capabilities(handle_, index, &c);
        if (err != HA_OK) throw Exception(err, ha_error_string(err));
        BackendCapabilities b;
        b.id = c.id;
        b.name = c.name;
        b.architecture = c.architecture;
        b.available = c.available != 0;
        b.is_gpu = c.is_gpu != 0;
        b.unified_memory = c.unified_memory != 0;
        b.supports_fp16 = c.supports_fp16 != 0;
        b.supports_int4 = c.supports_int4 != 0;
        b.supports_quantized_mmap = c.supports_quantized_mmap != 0;
        b.supports_op_trace = c.supports_op_trace != 0;
        b.total_memory_bytes = c.total_memory_bytes;
        b.recommended_max_working_set_bytes = c.recommended_max_working_set_bytes;
        b.compute_units = c.compute_units;
        return b;
    }

    SystemMemoryInfo system_memory() const {
        HaSystemMemoryInfo c{};
        HaError err = ha_system_memory_query(&c);
        if (err != HA_OK) throw Exception(err, ha_error_string(err));
        SystemMemoryInfo m;
        m.total_physical_bytes = c.total_physical_bytes;
        m.available_reclaimable_bytes = c.available_reclaimable_bytes;
        m.free_bytes = c.free_bytes;
        m.swap_total_bytes = c.swap_total_bytes;
        m.swap_used_bytes = c.swap_used_bytes;
        m.process_rss_bytes = c.process_rss_bytes;
        m.process_peak_rss_bytes = c.process_peak_rss_bytes;
        m.process_phys_footprint_bytes = c.process_phys_footprint_bytes;
        m.pressure_level = c.pressure_level;
        return m;
    }

    ValidationInfo validate_model(const std::string& path, bool use_hydroxl = true) const {
        HaValidationInfo c{};
        HaError err = ha_model_validate_path(path.c_str(), use_hydroxl ? 1 : 0, &c);
        if (err != HA_OK) throw Exception(err, ha_error_string(err));
        ValidationInfo v;
        v.valid = c.valid != 0;
        v.hydroxl_supported = c.hydroxl_supported != 0;
        v.llamacpp_supported = c.llamacpp_supported != 0;
        v.architecture = c.architecture;
        v.quantization = c.quantization;
        v.chat_family = c.chat_family;
        v.file_size_bytes = c.file_size_bytes;
        v.estimated_hydroxl_bytes = c.estimated_hydroxl_bytes;
        v.estimated_llamacpp_bytes = c.estimated_llamacpp_bytes;
        v.error_summary = c.error_summary;
        return v;
    }

    MemoryAssessment assess_memory(const std::string& path, uint32_t n_ctx = 2048) const {
        HaMemoryAssessment c{};
        HaError err = ha_model_assess_memory(handle_, path.c_str(), n_ctx, &c);
        if (err != HA_OK) throw Exception(err, ha_error_string(err));
        MemoryAssessment a;
        a.file_size_bytes = c.file_size_bytes;
        a.quantized_mmap_virtual_bytes = c.quantized_mmap_virtual_bytes;
        a.kv_cache_bytes = c.kv_cache_bytes;
        a.scratch_bytes = c.scratch_bytes;
        a.active_weights_per_token_bytes = c.active_weights_per_token_bytes;
        a.minimum_execution_bytes = c.minimum_execution_bytes;
        a.full_residency_working_set_bytes = c.full_residency_working_set_bytes;
        a.host_available_bytes = c.host_available_bytes;
        a.gpu_recommended_working_set_bytes = c.gpu_recommended_working_set_bytes;
        a.loadable = c.loadable != 0;
        a.execution_feasible = c.execution_feasible != 0;
        a.full_residency_feasible = c.full_residency_feasible != 0;
        a.performance_feasible = c.performance_feasible != 0;
        a.recommended_prefill_batch = c.recommended_prefill_batch;
        a.pressure_level = c.pressure_level;
        a.summary = c.summary;
        return a;
    }

    ExtendedSession open_session(const std::string& model_path) {
        return open_session(model_path, SessionOptions{});
    }

    ExtendedSession open_session(const std::string& model_path, const SessionOptions& opts) {
        HaError err = HA_OK;
        HaModel m = ha_model_load(handle_, model_path.c_str(), &err);
        if (!m || err != HA_OK) {
            throw Exception(err, std::string("Failed to load model: ") + ha_error_string(err));
        }
        HaSessionOptions co{};
        co.n_ctx = opts.n_ctx;
        co.backend_override = opts.backend_override.empty() ? nullptr : opts.backend_override.c_str();
        co.allow_cpu_fallback = opts.allow_cpu_fallback ? 1 : 0;
        HaSession s = ha_session_create_ex(m, &co, &err);
        if (!s || err != HA_OK) {
            ha_model_unload(m);
            throw Exception(err, std::string("Failed to create session: ") + ha_error_string(err));
        }
        return ExtendedSession(m, s);
    }

private:
    HaRuntime handle_ = nullptr;
};

} // namespace ha

#endif // HETEROACCEL_HPP
