// apps/hydroxl-cli/src/model_library.cpp
#include "model_library.h"

#include "hub.h"
#include "terminal.h"

#include "compat/ModelValidator.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/GGUFLoader.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/OrchestratorInit.h"

#include <algorithm>
#include <cctype>
#include <filesystem>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

struct KnownBackend { const char* id; const char* label; const char* verdict; };
constexpr KnownBackend kBackends[] = {
    {"hydroxl_metal", "Metal", "hydroxl_metal"},
    {"hydroxl_vulkan", "Vulkan", "hydroxl_vulkan"},
    {"hydroxl_cpu", "CPU", "hydroxl_cpu"},
    {"metal", "llama.cpp on Metal", "llamacpp"},
    {"cuda", "llama.cpp on CUDA", "llamacpp"},
};

bool isHydroXL(const std::string& id) { return id.rfind("hydroxl_", 0) == 0; }

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool endsWith(const std::string& s, const std::string& end) {
    return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

/// The file name without ".gguf" and without "-00001-of-00002".
std::string stemOf(const std::string& path) {
    const std::string file = fs::path(path).filename().string();
    std::string prefix;
    uint32_t no = 0, count = 0;
    if (agr::hydroxl::parseShardName(file, prefix, no, count)) return prefix;
    return endsWith(lower(file), ".gguf") ? file.substr(0, file.size() - 5) : file;
}

/// Runs of letters and digits, in lower case.
std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> out;
    bool open = false;
    for (unsigned char c : s) {
        if (c < 128 && !std::isalnum(c)) { open = false; continue; }
        if (!open) out.emplace_back();
        open = true;
        out.back() += static_cast<char>(std::tolower(c));
    }
    return out;
}

std::string joined(const std::vector<std::string>& w) {
    std::string out;
    for (const auto& s : w) out += s;
    return out;
}

/// Whether `wanted` is made of some consecutive whole words.
bool holdsWords(const std::vector<std::string>& have, const std::string& wanted) {
    for (size_t i = 0; i < have.size(); ++i) {
        std::string s;
        for (size_t j = i; j < have.size() && s.size() < wanted.size(); ++j) {
            s += have[j];
            if (s == wanted) return true;
        }
    }
    return false;
}

/// Absolute, and the first part if it names another part of a split model.
std::string modelPath(const fs::path& given) {
    std::error_code ec;
    fs::path p = fs::absolute(given, ec);
    if (ec) p = given;
    const std::string path = p.lexically_normal().string();
    std::string prefix;
    uint32_t no = 0, count = 0;
    if (agr::hydroxl::parseShardName(path, prefix, no, count) && no != 1) {
        const std::string first = agr::hydroxl::shardName(prefix, 1, count);
        if (fs::exists(first, ec)) return first;  // otherwise the loader explains what is missing
    }
    return path;
}

} // namespace

std::string modelDisplayName(const std::string& path) {
    std::string name = stemOf(path);
    const std::string quant = lower(quantizationFromFileName(fs::path(path).filename().string()));
    if (!quant.empty() && endsWith(lower(name), quant)) {
        name.resize(name.size() - quant.size());
        while (!name.empty() && (name.back() == '-' || name.back() == '_' || name.back() == '.')) name.pop_back();
    }
    // Publishers are often put in front: "Qwen_Qwen3-30B-A3B".
    const size_t sep = name.find('_');
    if (sep != std::string::npos && sep > 0 && lower(name.substr(sep + 1)).rfind(lower(name.substr(0, sep)), 0) == 0) name.erase(0, sep + 1);
    const std::string plain = lower(name);
    if (plain.empty() || plain == "model" || plain == "ggml-model" || plain == "ggml_model") {
        const std::string folder = fs::path(path).parent_path().filename().string();
        name = folder.empty() ? stemOf(path) : folder;
    }
    return term::printable(name);
}

std::string backendLabel(const std::string& id) {
    for (const auto& b : kBackends) {
        if (id == b.id) return b.label;
    }
    return id;
}

std::string gpuMemoryGap(uint64_t model_bytes, uint64_t gpu_limit_bytes) {
    if (gpu_limit_bytes == 0) return "the GPU's memory limit is unknown";
    if (model_bytes <= gpu_limit_bytes) return "";
    return "llama.cpp needs the whole model (" + term::formatBytes(model_bytes) + ") in GPU memory; this Mac allows " + term::formatBytes(gpu_limit_bytes);
}

bool InstalledModel::usable() const {
    return std::any_of(backends.begin(), backends.end(), [](const BackendSupport& b) { return b.usable; });
}

const BackendSupport* InstalledModel::backend(const std::string& id) const {
    for (const auto& b : backends) {
        if (b.id == id) return &b;
    }
    return nullptr;
}

std::string InstalledModel::usableBackends() const {
    std::string own, other;
    for (const auto& b : backends) {
        if (!b.usable) continue;
        std::string& s = isHydroXL(b.id) ? own : other;
        s += (s.empty() ? "" : " + ") + backendLabel(b.id);
    }
    return own + (own.empty() || other.empty() ? "" : ", also ") + other;
}

std::string InstalledModel::problem() const {
    if (!file.valid_gguf) return file.error;
    if (usable()) return "";
    return backends.empty() ? "no backend in this build" : backends.front().reason;
}

int automaticContext(const std::string& path, const std::string& backend_id) {
    const auto report = agr::compat::validateModelFile(path);
    const int most = report.info.context_length > 0 ? static_cast<int>(std::min<uint64_t>(report.info.context_length, 8192)) : kSmallestContext;
    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    const bool cpu = backend_id == "hydroxl_cpu";
    const auto* gpu = cpu ? nullptr : hw.best_metal_gpu();
    const uint64_t gpu_limit = gpu ? gpu->vram_bytes : 0, room = 512ull << 20;
    const uint64_t free = agr::MemoryTelemetry::captureSystem().available_reclaimable_bytes;
    const uint64_t per_value = cpu || backend_id == "hydroxl_vulkan" ? 4 : 2;
    const uint64_t kv_limit = std::min<uint64_t>(free / 2, 4ull << 30);  // HydroXLKVCache takes no more than 4 GiB
    const auto kv = [&](int ctx) { return report.kv_values_per_token * static_cast<uint64_t>(ctx) * per_value; };
    const auto onGpu = [&](int ctx) { return report.info.file_size_bytes + kv(ctx) + room <= gpu_limit; };
    for (int ctx = most; ctx > kSmallestContext; ctx /= 2) {
        // It may take half of what is free now, and must not push a model off the GPU that fits otherwise.
        if (kv(ctx) <= kv_limit && (gpu_limit == 0 || onGpu(ctx) || !onGpu(kSmallestContext))) return ctx;
    }
    return std::min(most, kSmallestContext);
}

InstalledModel describeModel(const std::string& path, int n_ctx) {
    InstalledModel m;
    m.file = inspectGgufModel(path);
    m.name = modelDisplayName(path);
    if (!m.file.valid_gguf) return m;

    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    if (orch.backends().empty()) agr::orchestration::register_default_backends(orch, hw);
    const auto registered = orch.backends();

    agr::compat::ValidateOptions opt;
    opt.requested_ctx = static_cast<uint32_t>(n_ctx > 0 ? n_ctx : kSmallestContext);
    if (m.file.context_length) opt.requested_ctx = std::min(opt.requested_ctx, m.file.context_length);
    opt.available_ram_bytes = agr::MemoryTelemetry::captureSystem().total_physical_bytes;
    const auto report = agr::compat::validateModelFile(path, opt);

    for (const auto& known : kBackends) {
        const bool here = std::any_of(registered.begin(), registered.end(), [&](const auto& r) { return r.backend_id == known.id; });
        if (!here) continue;
        BackendSupport b;
        b.id = known.id;
        agr::orchestration::EngineOrchestrator::SelectionRequest req;
        req.model_path = path;
        req.forced_backend = known.id;
        req.allow_cpu_fallback = false;
        req.n_ctx = opt.requested_ctx;
        const auto sel = orch.select_backend(req);
        const auto* verdict = report.verdict(known.verdict);
        const auto* gpu = hw.best_metal_gpu();
        if (sel.selected_backend != known.id) {
            b.reason = sel.rejected_backends.empty() ? sel.reason : sel.rejected_backends.front();
        } else if (!verdict || !verdict->usable) {
            b.reason = verdict ? verdict->reason : "not checked";
        } else {
            if (b.id == "metal") b.reason = gpu ? gpuMemoryGap(m.file.size_bytes, gpu->vram_bytes) : "no Metal GPU";
            b.usable = b.reason.empty();
        }
        m.backends.push_back(b);
    }
    return m;
}

std::vector<InstalledModel> installedModels(const HydroXLConfig& cfg, int n_ctx) {
    std::vector<InstalledModel> out;
    for (const auto& path : modelFiles(cfg)) {
        InstalledModel m = describeModel(path, n_ctx);
        const std::string& type = m.file.type;
        if (m.file.architecture == "clip" || type == "mmproj" || type == "clip-vision" || type == "imatrix" || type == "adapter") continue;
        out.push_back(std::move(m));
    }
    std::stable_partition(out.begin(), out.end(), [](const InstalledModel& m) { return m.usable(); });
    return out;
}

std::vector<std::string> matchModelName(const std::vector<std::string>& paths, const std::string& wanted) {
    const std::string want = joined(words(wanted));
    if (want.empty()) return {};
    std::vector<std::string> exact, same, part;
    for (const auto& p : paths) {
        const std::string file = fs::path(p).filename().string(), stem = stemOf(p), name = modelDisplayName(p);
        if (lower(wanted) == lower(file) || lower(wanted) == lower(stem)) exact.push_back(p);
        if (want == joined(words(stem)) || want == joined(words(name))) same.push_back(p);
        if (holdsWords(words(stem), want) || holdsWords(words(name), want)) part.push_back(p);
    }
    return !exact.empty() ? exact : !same.empty() ? same : part;
}

ModelLookup findModel(const HydroXLConfig& cfg, const std::string& wanted) {
    ModelLookup r;
    const bool is_path = wanted.find_first_of("/\\") != std::string::npos;
    std::error_code ec;
    for (const fs::path& p : {fs::path(wanted), fs::path(cfg.resolvePath(wanted))}) {  // from here, then from the root
        if (fs::is_regular_file(p, ec)) {
            r.paths = {modelPath(p)};
            return r;
        }
        if (!fs::is_directory(p, ec)) continue;
        for (const auto& f : modelFilesIn(p.string())) r.paths.push_back(modelPath(f));
        if (!r.paths.empty()) return r;
        if (is_path) {
            r.error = "There is no GGUF model in the folder " + wanted;
            return r;
        }
    }
    if (is_path) {
        r.error = "There is no model file at " + wanted;
        return r;
    }
    const auto files = modelFiles(cfg);
    r.paths = matchModelName(files, wanted);
    if (r.paths.empty()) {
        r.error = "No installed model is called '" + wanted + "'.";
        for (const auto& f : files) r.error += (&f == &files.front() ? " Installed: " : ", ") + modelDisplayName(f);
    }
    return r;
}

} // namespace hydroxl_cli
