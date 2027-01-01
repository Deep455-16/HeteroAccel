// apps/hydroxl-cli/src/model_library.h
// The models installed here: what to call them, which one a user means, and which backends can run each.
#pragma once

#include "config.h"
#include "monitor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hydroxl_cli {

/// "Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf" -> "Qwen3-Coder-Next". Safe to print: a file name may hold
/// control characters. Files called just "model" are named after their folder.
std::string modelDisplayName(const std::string& path);

/// "Metal", "CPU", "llama.cpp on Metal"; an unknown id is returned as it is.
std::string backendLabel(const std::string& backend_id);

/// Why llama.cpp must not load a model of this size on Metal, or "". It pins all weights, and more than the limit can
/// freeze the Mac.
std::string gpuMemoryGap(uint64_t model_bytes, uint64_t gpu_limit_bytes);

/// One backend of this build and machine, and whether it can run a certain model.
struct BackendSupport {
    std::string id;
    bool        usable = false;
    std::string reason;  ///< Why not
};

struct InstalledModel {
    DiscoveredModel file;
    std::string     name;
    std::vector<BackendSupport> backends;  ///< HydroXL's own first

    bool usable() const;
    const BackendSupport* backend(const std::string& id) const;
    /// "Metal + CPU": the HydroXL backends that can run it, and llama.cpp where it can too.
    std::string usableBackends() const;
    /// Why no backend can run it.
    std::string problem() const;
};

/// The context a chat gets unless one is asked for: 8,192 tokens if the model and the memory allow it, else less.
/// The KV cache takes its memory for the whole context at once, so more would cost every model on every machine.
/// `backend_id` may be empty if it is not decided yet.
int automaticContext(const std::string& path, const std::string& backend_id);
constexpr int kSmallestContext = 2048;

/// Reads the metadata of all parts and checks every backend. Loads no weights.
InstalledModel describeModel(const std::string& path, int n_ctx);

/// Every model in the configured folders, the usable ones first. Projectors and similar companions are left out.
std::vector<InstalledModel> installedModels(const HydroXLConfig& cfg, int n_ctx);

/// What a name or path refers to. Exactly one path if it is clear; several if the name fits several models.
struct ModelLookup {
    std::vector<std::string> paths;
    std::string error;  ///< Set if there is none
};

/// A path is taken literally and never replaced by something similar. A name matches whole words of the file name,
/// in order: "coder-next" finds Qwen3-Coder-Next, but "qwen3-3" does not find Qwen3-30B.
ModelLookup findModel(const HydroXLConfig& cfg, const std::string& wanted);

/// The name part of findModel(), for models at `paths`.
std::vector<std::string> matchModelName(const std::vector<std::string>& paths, const std::string& wanted);

} // namespace hydroxl_cli
