// apps/hydroxl-cli/src/monitor.h
// Unified model discovery, device inspection, bandwidth probe, resource monitoring,
// storage verification, and live/historical telemetry state for HydroXL CLI.
#pragma once

#include "commands.h"
#include "config.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hydroxl_cli {

struct RuntimeSpeedSample {
    std::string timestamp;
    std::string model_path;
    std::string backend;
    int prompt_tokens = 0;
    int output_tokens = 0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double ttft_ms = 0.0;
    double ms_per_token = 0.0;
    double generation_ms = 0.0;
    uint64_t rss_bytes = 0;
    bool live_from_session = false;
};

/// Single shared telemetry accumulator used by both CLI commands and interactive chat.
class SessionTelemetry {
public:
    void record(const RuntimeSpeedSample& s);
    void setActive(const std::string& model, const std::string& backend,
                   const std::string& device, int n_ctx, int threads,
                   int used_ctx_tokens, uint64_t cache_bytes);
    void clear();

    std::string active_model;
    std::string active_backend;
    std::string active_device;
    int active_n_ctx = 0;
    int active_threads = 0;
    int active_ctx_used = 0;
    uint64_t active_cache_bytes = 0;
    bool busy = false;

    std::vector<RuntimeSpeedSample> history;
    double peak_decode_tps = 0.0;
    double min_decode_tps = 0.0;
    double rolling_avg_decode_tps = 0.0;
    double last_decode_tps = 0.0;
    double last_prefill_tps = 0.0;
    double last_ttft_ms = 0.0;
    double last_ms_per_token = 0.0;
};

struct DiscoveredModel {
    std::string path;            ///< Of a split model: the first part
    std::string filename;
    uint32_t parts = 1;          ///< Files the model consists of
    uint64_t size_bytes = 0;     ///< Of all parts
    std::string type;            ///< general.type: "model", or "mmproj", "imatrix", "adapter"
    bool accessible = false;
    bool valid_gguf = false;
    uint32_t gguf_version = 0;
    uint32_t n_tensors = 0;
    uint32_t n_kv = 0;
    std::string architecture = "N/A";
    std::string quantization = "N/A";
    std::string error;
    uint32_t n_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t n_experts = 0;
    uint32_t n_experts_used = 0;
    uint32_t context_length = 0;
    std::string chat_template;
};

/// Inspect a model safely without loading tensor weights. For a split model, every part is opened and checked.
DiscoveredModel inspectGgufModel(const std::string& path);

/// GGUF models below a folder, sorted. A split model is one entry, its first part.
/// `levels`: how many folders deep, -1 for all.
std::vector<std::string> modelFilesIn(const std::string& dir, int levels = -1);
/// The same for all configured folders, each model once.
std::vector<std::string> modelFiles(const HydroXLConfig& cfg);

/// Discover the models in configured directories and read their metadata.
std::vector<DiscoveredModel> scanModels(const HydroXLConfig& cfg);

/// Dispatch monitoring/discovery commands.
int runModelsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runDevicesCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd);
int runMemoryCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runCacheCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runDiagnosticsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runLogsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd);
int runStorageCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd);
int runSpeedCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runPerfCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runLatencyCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);
int runTelemetryCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel);

} // namespace hydroxl_cli
