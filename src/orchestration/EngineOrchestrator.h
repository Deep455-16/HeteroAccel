// src/orchestration/EngineOrchestrator.h
// Phase 21: Engine Orchestrator

#pragma once

#include "orchestration/BackendCapabilities.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/IInferenceEngine.h"
#include "orchestration/PerfProfile.h"

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <iostream>

namespace agr {
namespace orchestration {

class EngineOrchestrator {
public:
    struct SelectionRequest {
        std::string model_path;
        std::string model_arch;       // from GGUF metadata or empty
        int quant_type = 0;           // GGML type ID
        size_t model_size_bytes = 0;
        size_t n_ctx = 512;
        int context_size_override = 0; // >0 overrides engine adapter default context window
        bool prefer_latency = false;  // true = minimize TTFT, false = maximize throughput
        bool allow_cpu_fallback = true;
        std::string forced_backend;   // empty = auto-select

        // Model hyperparameter metadata (for memory estimation)
        uint32_t n_layers = 0;
        uint32_t n_embd = 0;
        uint32_t n_heads = 0;
        uint32_t n_kv_heads = 0;
        uint32_t n_ff = 0;
        uint32_t vocab_size = 0;

        // Phase 36: operation requirements & workload characterization
        std::vector<std::string> required_ops;
        size_t workload_tokens = 128;
        double measured_host_bw_gbps = 0.0;

        size_t expert_bytes = 0;      ///< Part of model_size_bytes that is mixture-of-experts weights
        std::string model_hash;       ///< PerfProfile::compute_model_hash; speeds are then compared for this model only
        std::string engine_family;    ///< Consider only this family ("HydroXL", "llama.cpp"); empty = all
    };

    struct CandidateEvaluation {
        std::string backend_id;
        float score = 0.0f;
        bool eligible = false;
        std::string detail;
    };

    struct SelectionResult {
        std::string selected_backend;
        std::string reason;           // human-readable explanation
        std::vector<std::string> rejected_backends;  // with reasons
        bool is_fallback = false;
        bool used_benchmark_history = false;
        size_t estimated_memory_bytes = 0;

        // Phase 36: device assignment & evaluation audit trail
        int selected_device_index = 0;
        std::string selected_device_name;
        float score = 0.0f;
        std::string score_breakdown;
        std::vector<CandidateEvaluation> evaluations;
    };

    /// What actually happened in the most recent create_engine() call.
    struct CreationReport {
        std::string requested_backend;  // forced backend, or the auto-selected one
        std::string selected_backend;   // backend chosen by select_backend()
        std::string actual_backend;     // backend of the engine returned ("" if none)
        bool fell_back = false;         // true if actual != requested (CPU fallback)
        std::string failure_reason;     // why the primary backend was not used
    };

    using EngineFactory = std::function<std::shared_ptr<IInferenceEngine>()>;

    static EngineOrchestrator& instance();

    void register_backend(BackendCapabilities caps);
    bool unregister_backend(const std::string& backend_id);
    bool set_backend_health(const std::string& backend_id, bool healthy, const std::string& status);
    bool get_backend(const std::string& backend_id, BackendCapabilities& out) const;
    void register_engine_factory(const std::string& backend_id, EngineFactory factory);
    void load_perf_profile(const PerfProfile& profile);

    SelectionResult select_backend(const SelectionRequest& req) const;

    /// Fills in everything select_backend needs to know about the model file req.model_path.
    /// False if it is not a readable GGUF; req then only has the file's size.
    static bool describe_model(SelectionRequest& req);

    // Create and initialize the selected engine
    // Returns nullptr + populates error on failure
    std::shared_ptr<IInferenceEngine> create_engine(
        const SelectionResult& sel,
        const SelectionRequest& req,
        std::string& error_out
    );

    CreationReport last_creation_report() const;

    // Record observed performance for future selection decisions
    void record_performance(const std::string& backend_id,
                            float tokens_per_second,
                            size_t peak_rss_bytes,
                            const std::string& model_hash = "");

    void print_diagnostics(std::ostream& out) const;

    // Testing helpers
    void reset();
    std::vector<BackendCapabilities> backends() const;
    std::map<std::string, float> perf_history() const;

private:
    EngineOrchestrator();

    std::vector<BackendCapabilities> backends_;
    std::map<std::string, float> perf_history_;  // backend_id -> best observed tok/s
    std::map<std::string, std::map<std::string, float>> model_history_;  // model hash -> backend_id -> tok/s
    std::map<std::string, size_t> rss_history_;   // backend_id -> peak rss
    std::map<std::string, EngineFactory> factories_;
    CreationReport last_report_;
    mutable std::mutex mu_;
};

} // namespace orchestration
} // namespace agr
