// include/heteroaccel/heteroaccel.h
// HeteroAccel Phase 24: Native Streaming and Intelligent Runtime Resource Management
//
// Standalone C API header providing full access to HeteroAccel runtime,
// model loading, hardware-aware backend orchestration, memory estimation,
// persistent performance profiling, native token streaming, and inference.

#ifndef HETEROACCEL_H
#define HETEROACCEL_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Windows DLL symbol export/import macros
#ifdef _WIN32
  #ifdef HETEROACCEL_BUILDING_DLL
    #define HA_API __declspec(dllexport)
  #elif defined(HETEROACCEL_STATIC)
    #define HA_API
  #else
    #define HA_API __declspec(dllimport)
  #endif
#else
  #define HA_API __attribute__((visibility("default")))
#endif

// Versioning
#define HETEROACCEL_VERSION_MAJOR 0
#define HETEROACCEL_VERSION_MINOR 36
#define HETEROACCEL_VERSION_PATCH 0
#define HETEROACCEL_VERSION_STRING "0.36.0"

// Opaque handles
typedef struct HaRuntime_  *HaRuntime;
typedef struct HaModel_    *HaModel;
typedef struct HaSession_  *HaSession;

// Error codes
typedef enum {
    HA_OK              = 0,
    HA_ERR_INVALID_ARG = 1,
    HA_ERR_MODEL_LOAD  = 2,
    HA_ERR_NO_BACKEND  = 3,
    HA_ERR_INFERENCE   = 4,
    HA_ERR_CANCELLED   = 5,
    HA_ERR_OOM         = 6,
    HA_ERR_UNSUPPORTED = 7,
    HA_ERR_INTERNAL    = 8,
} HaError;

// Runtime lifecycle
HA_API HaRuntime   ha_runtime_create(void);
HA_API void        ha_runtime_destroy(HaRuntime rt);
HA_API const char* ha_version_string(void);

// Persistent performance profiling
HA_API HaError     ha_runtime_perf_reset(HaRuntime rt);
HA_API HaError     ha_runtime_perf_path(HaRuntime rt, char* buf, size_t buf_size);

// Model loading
HA_API HaModel     ha_model_load(HaRuntime rt, const char* path, HaError* err_out);
HA_API void        ha_model_unload(HaModel model);
HA_API const char* ha_model_arch(HaModel model);
HA_API uint32_t    ha_model_context_length(HaModel model);
HA_API uint32_t    ha_model_vocab_size(HaModel model);

// Context-aware memory estimation
typedef struct {
    size_t      weights_bytes;       // dequantized float32 model weights
    size_t      kv_cache_bytes;      // KV cache for requested max_seq_len
    size_t      activations_bytes;   // per-token scratch buffers
    size_t      overhead_bytes;      // safety overhead
    size_t      total_estimated;     // sum of above
    int         unified_memory;      // 1 if GPU and CPU share system RAM
    const char* notes;               // human-readable explanation
} HaMemoryEstimate;

HA_API HaError     ha_model_memory_estimate(HaModel model, uint32_t max_seq_len,
                                            HaMemoryEstimate* out);

// Inference session
HA_API HaSession   ha_session_create(HaModel model, HaError* err_out);
HA_API void        ha_session_destroy(HaSession session);

// Inference request params
typedef struct {
    const char* prompt;          // text prompt (may be NULL if token_ids provided)
    const int*  token_ids;       // pre-tokenized ids (may be NULL)
    int         n_token_ids;     // count of token_ids
    int         max_new_tokens;  // maximum number of generated tokens; negative: until the model is done or the context is full
    float       temperature;     // sampling temperature (0.0 = greedy)
    float       top_p;           // nucleus sampling threshold
} HaInferParams;

// Inference result
typedef struct {
    char*       output_text;       // caller must NOT free (valid until next call or session destroy)
    const int*  output_token_ids;  // valid until next call or session destroy
    int         n_output_tokens;
    int         n_prompt_tokens;
    float       tokens_per_second;
    int         gpu_used;          // 1 if GPU ran, 0 if CPU
    const char* backend_used;
    HaError     error;
    const char* error_message;
} HaResult;

// Synchronous inference
HA_API HaResult    ha_infer(HaSession session, const HaInferParams* params);

// Streaming token callback (return 0 to continue, non-zero to cancel)
typedef int (*HaTokenCallback)(const char* token_text, int token_id, void* user_data);

// Streaming inference: native incremental token streaming (or post-hoc fallback)
HA_API HaError     ha_infer_stream(HaSession session, const HaInferParams* params,
                                   HaTokenCallback cb, void* user_data);

// Cancellation
HA_API HaError     ha_session_cancel(HaSession session);
HA_API HaError     ha_infer_cancel(HaSession session);

// Backend introspection
typedef struct {
    const char* backend_id;
    int         available;
    int         requires_vulkan;
    int         requires_cuda;
} HaBackendInfo;

HA_API int         ha_backend_count(HaRuntime rt);
HA_API HaError     ha_backend_get(HaRuntime rt, int index, HaBackendInfo* info_out);
HA_API const char* ha_error_string(HaError err);

// Unified Collaborative Multi-Engine Inference (HydroXL + llama.cpp + Colibri)
typedef struct {
    const char* prompt;                 // User query (required)
    int         max_new_tokens;         // Max tokens per engine subtask (default 24)
    float       temperature;            // Sampling temperature (0.0 = greedy)
    float       top_p;                  // Nucleus sampling threshold
    size_t      max_ram_budget_bytes;   // 0 = auto (80% of available RAM)
    int         allow_parallel_waves;   // 1 = parallel waves when memory permits, 0 = sequential
    const char* preferred_gpu_backend;  // NULL/"" = auto, "cpu", "vulkan", "cuda"
} HaCollaborateParams;

typedef struct {
    const char* unified_response;       // Fused response (valid until next call or session destroy)
    const char* telemetry_report;       // Detailed collaboration & resource telemetry report
    const char* query_category;         // Classified query category
    int         n_tasks_total;
    int         n_tasks_completed;
    int         n_waves;
    int         hydroxl_participated;   // 1 if HydroXL completed >= 1 task
    int         llamacpp_participated;  // 1 if llama.cpp completed >= 1 task
    int         colibri_participated;   // 1 if Colibri completed >= 1 task
    int         memory_constrained_mode;// 1 if sequential model swapping was activated
    int         concurrent_wave_ran;    // 1 if independent tasks ran in parallel
    int         conflicts_detected;
    int         deduplicated_findings;
    float       overall_confidence;
    double      total_ms;
    HaError     error;
    const char* error_message;
} HaCollaborateResult;

HA_API HaCollaborateResult ha_collaborate(HaSession session, const HaCollaborateParams* params);
HA_API HaError             ha_collaborate_stream(HaSession session,
                                                 const HaCollaborateParams* params,
                                                 HaTokenCallback cb,
                                                 void* user_data,
                                                 HaCollaborateResult* result_out);

// ---------------------------------------------------------------------------
// Phase 38: Hardware Capabilities, Unified Memory Telemetry, Validation &
// Transparent Execution APIs (additive; full backwards compatibility preserved)
// ---------------------------------------------------------------------------

typedef struct {
    char     id[64];
    char     name[128];
    char     architecture[64];
    int      available;
    int      is_gpu;
    int      unified_memory;
    int      supports_fp16;
    int      supports_int4;
    int      supports_quantized_mmap;
    int      supports_op_trace;
    uint64_t total_memory_bytes;
    uint64_t recommended_max_working_set_bytes;
    int      compute_units;
} HaBackendCapabilities;

typedef struct {
    uint64_t total_physical_bytes;
    uint64_t available_reclaimable_bytes;
    uint64_t free_bytes;
    uint64_t swap_total_bytes;
    uint64_t swap_used_bytes;
    uint64_t process_rss_bytes;
    uint64_t process_peak_rss_bytes;
    uint64_t process_phys_footprint_bytes;
    int      pressure_level; // 0 = NORMAL, 1 = WARNING, 2 = CRITICAL
} HaSystemMemoryInfo;

typedef struct {
    int      valid;
    int      hydroxl_supported;
    int      llamacpp_supported;
    char     architecture[64];
    char     quantization[32];
    char     chat_family[32];
    uint64_t file_size_bytes;
    uint64_t estimated_hydroxl_bytes;
    uint64_t estimated_llamacpp_bytes;
    char     error_summary[256];
} HaValidationInfo;

typedef struct {
    uint64_t file_size_bytes;
    uint64_t quantized_mmap_virtual_bytes;
    uint64_t kv_cache_bytes;
    uint64_t scratch_bytes;
    uint64_t active_weights_per_token_bytes;
    uint64_t minimum_execution_bytes;
    uint64_t full_residency_working_set_bytes;
    uint64_t host_available_bytes;
    uint64_t gpu_recommended_working_set_bytes;
    int      loadable;
    int      execution_feasible;
    int      full_residency_feasible;
    int      performance_feasible;
    uint32_t recommended_prefill_batch;
    int      pressure_level;
    char     summary[256];
} HaMemoryAssessment;

typedef struct {
    uint32_t    n_ctx;              // 0 = auto (default 2048, capped to model n_ctx_max)
    const char* backend_override;   // NULL or "" = auto, or "hydroxl_metal", "metal", "hydroxl_cpu"
    int         allow_cpu_fallback; // 1 = allow fallback, 0 = fail if accelerator unavailable
} HaSessionOptions;

typedef struct {
    const char* prompt;
    int         max_tokens;         // negative: until the model is done or the context is full
    float       temperature;
    float       top_p;
    int         top_k;
    float       repeat_penalty;
    uint32_t    seed;
    int         use_chat_template;  // 1 = format prompt using model chat template
    int         no_think;           // 1 = insert empty <think></think> block for Qwen3
    const char* system_prompt;      // Optional system message when use_chat_template=1
    int         collect_op_trace;   // 1 = record per-op execution telemetry
} HaInferParamsEx;

typedef struct {
    char     pipeline_mode[64];
    char     actual_backend[64];
    int      prefill_batched;
    uint32_t prefill_batch_size_used;
    int      zero_copy_mmap;
    int      residency_set_pinned;
    uint64_t command_buffers_submitted;
    uint64_t gpu_kernel_dispatches;
    uint64_t gpu_op_calls;
    uint64_t cpu_op_calls;
    uint64_t fallback_count;
    double   gpu_hardware_ms;
    double   prefill_gpu_hardware_ms;
    double   decode_gpu_hardware_ms;
    double   host_sync_overhead_ms;
    double   cpu_tokenize_ms;
    double   cpu_sampling_detok_ms;
    uint64_t mapped_model_virtual_bytes;
    uint64_t mapped_model_resident_bytes;
    uint64_t kv_cache_allocated_bytes;
    uint64_t scratch_allocated_bytes;
    uint64_t metal_driver_allocated_bytes;
    uint64_t process_rss_bytes;
    uint64_t process_phys_footprint_bytes;
    uint64_t swap_delta_bytes;
    int      pressure_after;
} HaExecutionTelemetry;

HA_API HaError ha_backend_get_capabilities(HaRuntime rt, int index, HaBackendCapabilities* out);
HA_API HaError ha_system_memory_query(HaSystemMemoryInfo* out);
HA_API HaError ha_model_validate_path(const char* path, int use_hydroxl, HaValidationInfo* out);
HA_API HaError ha_model_assess_memory(HaRuntime rt, const char* path, uint32_t n_ctx, HaMemoryAssessment* out);

HA_API HaSession ha_session_create_ex(HaModel model, const HaSessionOptions* opts, HaError* err_out);
HA_API HaError   ha_infer_stream_ex(HaSession session,
                                    const HaInferParamsEx* params,
                                    HaTokenCallback cb,
                                    void* user_data,
                                    HaResult* result_out);
HA_API HaResult  ha_infer_ex(HaSession session, const HaInferParamsEx* params);
/// Why the last inference of this session ended: "eos", "stop_sequence", "max_tokens", "context_limit", "time_budget",
/// "cancelled" or "error". Only the first two are complete replies. Valid until the next call; "" if there was none.
HA_API const char* ha_session_last_finish_reason(HaSession session);
HA_API HaError   ha_session_last_telemetry(HaSession session,
                                           HaExecutionTelemetry* out,
                                           char* json_buf,
                                           size_t json_buf_size);

#ifdef __cplusplus
}
#endif

#endif // HETEROACCEL_H
