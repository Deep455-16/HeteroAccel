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
};

struct Objective {
    std::string tier;
    double      target_tps = 0;
};
Objective objectiveFor(const ModelFacts& m, uint64_t memory_bytes);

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
};
std::vector<Reference> parseReferences(const std::string& json, std::string& error);

/// `bench --report`: every local model on every HydroXL backend of this build, from stored results.
int runPerformanceReport(const HydroXLConfig& cfg, bool as_json, std::ostream& out);

} // namespace hydroxl_cli
