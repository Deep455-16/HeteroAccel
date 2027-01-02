// apps/hydroxl-cli/src/performance.h
// Performance objectives: which one applies to a model, and whether measurements meet it.
#pragma once

#include "config.h"

#include <cstdint>
#include <iosfwd>
#include <map>
#include <string>
#include <vector>

namespace hydroxl_cli {

/// What the model file says. Parameters are counted from the tensors of all parts of a split file.
struct ModelFacts {
    std::string name, architecture = "N/A", quantization = "N/A", error;
    uint64_t parameters = 0;
    uint64_t size_bytes = 0;
    uint32_t experts = 0;
    uint32_t layers = 0;
    uint64_t bytes_per_token = 0;  ///< Weights read for one token: of the experts only those that are used
    double   wanted_tps = 0, wanted_goal_tps = 0;  ///< From targets.json, 0 if it does not name the model
};
ModelFacts modelFacts(const std::string& path);

/// Everything measured that decides whether an objective is met.
struct Measured {
    double   sustained_tps = 0;      ///< Harmonic mean over the runs: all tokens divided by all the time
    double   peak_tps = 0;           ///< Fastest single run
    int      runs = 0;
    int      fewest_tokens = 0;      ///< Of any run
    bool     new_prompts = false;
    bool     experts_paged = false;  ///< Experts were read from disk while running
    double   waiting_ms_per_token = 0;  ///< Of that, time spent waiting for them
    uint64_t memory_bytes = 0;       ///< Installed memory
    double   memory_gbps = 0;        ///< What the GPU reads per second (targets.json); 0 on the CPU or if unknown
};

struct Objective {
    std::string tier;
    double      target_tps = 0;
    double      goal_tps = 0;        ///< Worth reaching, above the target; 0 if there is none
    double      limit_tps = 0;       ///< More is impossible when every token reads its weights once; 0 if unknown
};
/// Every model has the floor of its class (50 tok/s, 35 for the largest). A model that fits into memory gets more on a
/// GPU of known bandwidth: reading its weights sets the pace, plus a fixed cost per layer.
Objective objectiveFor(const ModelFacts& m, uint64_t memory_bytes, double memory_gbps = 0);

/// `targets.json` in the benchmark directory.
struct Targets {
    struct Model { std::string model; double decode_min = 0, decode_goal = 0; };
    std::map<std::string, double> gpu_read_gbps;  ///< By machine
    std::vector<Model> models;
    double llama_cpp_min = 0, llama_cpp_goal = 0; ///< Times as fast as llama.cpp
};
Targets parseTargets(const std::string& json, std::string& error);
/// Reads them; anything missing or broken leaves the floors in place and is reported in `error`.
Targets loadTargets(const HydroXLConfig& cfg, std::string& error);
/// Enters the targets for this model and returns the bandwidth of this machine for that backend.
double applyTargets(const Targets& t, const std::string& machine, const std::string& backend, ModelFacts& m);

inline constexpr const char* kAchieved = "TARGET ACHIEVED";
inline constexpr const char* kBelow = "BELOW TARGET";
inline constexpr const char* kHardwareLimited = "HARDWARE LIMITED";
inline constexpr const char* kUnsupported = "UNSUPPORTED";
inline constexpr const char* kNotBenchmarked = "NOT BENCHMARKED";

struct Verdict {
    Objective   objective;
    std::string status, reason;
};
/// TARGET ACHIEVED needs at least three runs, and new prompts if experts are paged: a repeated prompt finds its
/// experts in memory, which normal use does not.
Verdict judge(const ModelFacts& m, const Measured& r);
/// The same for a stored result that had enough runs.
Verdict verdictFor(const Objective& objective, double sustained_tps, double waiting_ms_per_token, int runs = 0);

/// "Apple M5 Pro, 15 threads, 24 GiB": results are only compared on the same kind of machine.
std::string machineName();

/// A speed that must be preserved (`baselines.json` in the benchmark directory).
struct Baseline {
    std::string model, backend, machine, prompt_mode;
    int         max_tokens = 0, runs = 0;
    double      decode_tps = 0;
};
std::vector<Baseline> parseBaselines(const std::string& json, std::string& error);
/// More than this much slower is a regression. Repeated measurements differ by up to about 5%.
inline constexpr double kRegressionTolerance = 0.10;

/// Speeds of llama.cpp's own llama-bench (`llama_cpp_reference.json` in the benchmark directory), measured here.
struct Reference {
    std::string model, machine, version;
    std::map<std::string, double> tests;  ///< "pp512" or "tg128" -> tokens per second
    std::string backend;                  ///< "cpu" or "metal"; empty in old files

    /// Only the same kind of processor is a fair comparison: CPU with CPU, GPU with GPU.
    bool comparableTo(const std::string& hydroxl_backend) const { return backend.empty() || hydroxl_backend == "hydroxl_" + backend; }
};
std::vector<Reference> parseReferences(const std::string& json, std::string& error);

/// `bench --report`: every local model on every HydroXL backend of this build, from stored results.
int runPerformanceReport(const HydroXLConfig& cfg, bool as_json, std::ostream& out);

} // namespace hydroxl_cli
