// apps/hydroxl-cli/src/config.h
// Portable TOML configuration loader/saver for HydroXL CLI (.hydroxl/config.toml).
#pragma once

#include "generation/Completion.h"

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

/// How a user calls this program, for messages.
#if defined(HYDROXL_PACKAGED)
#define HYDROXL_COMMAND "hydroxl"
#else
#define HYDROXL_COMMAND "./hydroxl"
#endif

namespace hydroxl_cli {

struct HydroXLConfig {
    // Root directory of the HeteroAccel repository
    std::string repo_root;
    std::string config_path;

    // [model]
    std::string default_model = "models/Qwen3-30B-A3B/Qwen_Qwen3-30B-A3B-IQ4_XS.gguf";
    std::vector<std::string> model_dirs = {"models"};
    std::vector<std::string> external_dirs;
    bool ask_to_search = false;     // "ask_to_search": the first chat offers to look for models of other programs

    // [runtime]
    std::string default_backend = "metal";
    std::string missing_backend;    // not in the file: what default_backend said before the CPU replaced it
    int context_length = 0;     // 0 = "auto": as much as the model and this machine's memory allow, see automaticContext()
    int max_tokens = agr::generation::kUntilDone;  // "unlimited": the model ends its answers itself
    float temperature = 0.6f;
    float top_p = 0.9f;
    int top_k = 20;
    float repeat_penalty = 1.05f;
    uint32_t seed = 42;
    int threads = 0; // 0 = auto
    std::string chat_mode = "auto"; // "auto" | "chat" | "raw"
    bool think = false;
    bool runtime_identity = true;   // Inject concise HydroXL runtime identity in interactive chat
    bool math_assist = true;        // Exact calculator, equation checks and readable formulas in chat
    bool reuse_kv_prefix = true;    // Reuse unchanged KV prefix across multi-turn chat
    std::string system_prompt;      // Empty => model-agnostic default assistant instruction
    bool verbose = false;

    // [benchmark]
    std::string bench_prompt = "Explain heterogeneous Mixture-of-Experts inference.";
    int bench_context_length = 2048;
    int bench_max_tokens = 256;
    int bench_warmup_runs = 1;
    int bench_measured_runs = 5;
    std::string bench_output_dir = "docs/benchmarks";
    std::string bench_log_dir = ".hydroxl/logs";

    // [updates]
    bool update_check = true;       // "check": a line in chat when there is a newer release (packages only)

    // [paths]
    std::string history_dir = ".hydroxl/history";
    std::string log_dir = ".hydroxl/logs";
    std::string cache_dir = ".hydroxl/cache";

    /// Resolve a potentially relative path against repo_root.
    std::string resolvePath(const std::string& p) const;

    /// Use the models in these folders from now on, and write that down. Everything else in the file stays as it is.
    /// A source checkout uses .hydroxl/local.toml, because Git tracks its config.toml.
    bool addExternalDirs(const std::vector<std::string>& dirs, std::string* err_out = nullptr);

    /// The first chat has offered the search; do not ask again.
    bool searchOffered();

    /// Load configuration from .hydroxl/config.toml under repo_root, then .hydroxl/local.toml if there is one.
    /// Returns true if loaded from disk, false if defaults were kept.
    bool load(const std::string& root_dir, std::string* err_out = nullptr);

    /// Save current configuration to config_path.
    bool save(std::string* err_out = nullptr) const;

private:
    void read(std::istream& in);
};

/// Detect repo root via HYDROXL_ROOT env var, executable location, or CWD.
std::string detectRepoRoot();

} // namespace hydroxl_cli
