// apps/hydroxl-cli/src/monitor.cpp
#include "monitor.h"

#include "home.h"
#include "hub.h"
#include "model_library.h"
#include "terminal.h"

#include "hardware/HardwareDetector.h"
#include "hardware/MemoryBandwidthBench.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/GGUFLoader.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/OrchestratorInit.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace hydroxl_cli {

void SessionTelemetry::record(const RuntimeSpeedSample& s) {
    history.push_back(s);
    last_decode_tps = s.decode_tps;
    last_prefill_tps = s.prefill_tps;
    last_ttft_ms = s.ttft_ms;
    last_ms_per_token = s.ms_per_token;
    if (s.decode_tps > 0.0) {
        if (peak_decode_tps <= 0.0 || s.decode_tps > peak_decode_tps) peak_decode_tps = s.decode_tps;
        if (min_decode_tps <= 0.0 || s.decode_tps < min_decode_tps) min_decode_tps = s.decode_tps;
    }
    double sum = 0.0;
    size_t cnt = 0;
    const size_t start = (history.size() > 10) ? (history.size() - 10) : 0;
    for (size_t i = start; i < history.size(); ++i) {
        if (history[i].decode_tps > 0.0) { sum += history[i].decode_tps; ++cnt; }
    }
    rolling_avg_decode_tps = cnt ? (sum / static_cast<double>(cnt)) : 0.0;
}

void SessionTelemetry::setActive(const std::string& model, const std::string& backend,
                                 const std::string& device, int n_ctx, int threads,
                                 int used_ctx_tokens, uint64_t cache_bytes) {
    active_model = model;
    active_backend = backend;
    active_device = device;
    active_n_ctx = n_ctx;
    active_threads = threads;
    active_ctx_used = used_ctx_tokens;
    active_cache_bytes = cache_bytes;
}

void SessionTelemetry::clear() {
    history.clear();
    peak_decode_tps = 0.0;
    min_decode_tps = 0.0;
    rolling_avg_decode_tps = 0.0;
    last_decode_tps = 0.0;
    last_prefill_tps = 0.0;
    last_ttft_ms = 0.0;
    last_ms_per_token = 0.0;
    active_ctx_used = 0;
}

namespace {

const char* fileTypeName(uint32_t ft) {
    switch (ft) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 7:  return "Q8_0";
        case 8:  return "Q5_0";
        case 9:  return "Q5_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 13: return "Q3_K_L";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";
        case 22: return "IQ3_XS";
        case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";
        case 25: return "IQ4_NL";
        case 26: return "IQ3_S";
        case 27: return "IQ3_M";
        case 28: return "IQ2_S";
        case 29: return "IQ2_M";
        case 30: return "IQ4_XS";
        case 31: return "IQ1_M";
        case 32: return "BF16";
        default: return "UNKNOWN";
    }
}

std::string toLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::vector<fs::path> collectModelDirs(const HydroXLConfig& cfg) {
    std::vector<fs::path> dirs;
    for (const auto& d : cfg.model_dirs) dirs.push_back(fs::path(cfg.resolvePath(d)));
    for (const auto& d : cfg.external_dirs) dirs.push_back(fs::path(cfg.resolvePath(d)));
    return dirs;
}

bool readFileTail(const fs::path& p, size_t max_lines, std::vector<std::string>& lines) {
    std::ifstream in(p);
    if (!in) return false;
    std::vector<std::string> all;
    std::string line;
    while (std::getline(in, line)) all.push_back(line);
    size_t start = (all.size() > max_lines) ? (all.size() - max_lines) : 0;
    for (size_t i = start; i < all.size(); ++i) lines.push_back(all[i]);
    return true;
}

std::string modelToJson(const DiscoveredModel& m) {
    std::ostringstream o;
    o << "{\n"
      << "  \"path\": \"" << term::jsonEscape(m.path) << "\",\n"
      << "  \"filename\": \"" << term::jsonEscape(m.filename) << "\",\n"
      << "  \"size_bytes\": " << m.size_bytes << ",\n"
      << "  \"parts\": " << m.parts << ",\n"
      << "  \"accessible\": " << (m.accessible ? "true" : "false") << ",\n"
      << "  \"valid_gguf\": " << (m.valid_gguf ? "true" : "false") << ",\n"
      << "  \"architecture\": \"" << term::jsonEscape(m.architecture) << "\",\n"
      << "  \"quantization\": \"" << term::jsonEscape(m.quantization) << "\",\n"
      << "  \"n_layers\": " << m.n_layers << ",\n"
      << "  \"n_embd\": " << m.n_embd << ",\n"
      << "  \"n_heads\": " << m.n_heads << ",\n"
      << "  \"n_kv_heads\": " << m.n_kv_heads << ",\n"
      << "  \"n_experts\": " << m.n_experts << ",\n"
      << "  \"n_experts_used\": " << m.n_experts_used << ",\n"
      << "  \"context_length\": " << m.context_length << ",\n"
      << "  \"n_tensors\": " << m.n_tensors << ",\n"
      << "  \"error\": \"" << term::jsonEscape(m.error) << "\"\n"
      << "}";
    return o.str();
}

} // namespace

DiscoveredModel inspectGgufModel(const std::string& path) {
    DiscoveredModel m;
    m.path = path;
    m.filename = fs::path(path).filename().string();

    std::error_code ec;
    if (!fs::exists(path, ec) || ec) {
        m.error = "File not found";
        return m;
    }
    if (!fs::is_regular_file(path, ec) || ec) {
        m.error = "Not a regular file";
        return m;
    }
    m.size_bytes = fs::file_size(path, ec);
    if (ec) {
        m.error = "Unable to read file size";
        return m;
    }
    m.accessible = true;

    // Fast magic/header check before full GGUFLoader parse
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            m.accessible = false;
            m.error = "Permission denied or unreadable";
            return m;
        }
        uint32_t magic = 0, version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&version), 4);
        f.read(reinterpret_cast<char*>(&n_tensors), 8);
        f.read(reinterpret_cast<char*>(&n_kv), 8);
        if (!f || magic != 0x46554747u) {
            m.error = "Invalid GGUF magic header";
            return m;
        }
        m.gguf_version = version;
        m.n_tensors = static_cast<uint32_t>(n_tensors);
        m.n_kv = static_cast<uint32_t>(n_kv);
    }

    agr::hydroxl::GGUFLoader loader;
    if (!loader.open(path)) {
        m.error = loader.lastError();
        return m;
    }
    m.valid_gguf = true;
    m.parts = loader.shardCount();
    m.size_bytes = loader.fileSize();
    m.n_tensors = static_cast<uint32_t>(loader.tensors().size());
    m.type = loader.kvString("general.type", "");
    m.architecture = loader.kvString("general.architecture", "N/A");
    m.chat_template = loader.kvString("tokenizer.chat_template", "");
    uint32_t ft = loader.kvUInt32("general.file_type", 9999);
    if (ft != 9999) m.quantization = fileTypeName(ft);
    if (ft == 9999 || m.quantization == "UNKNOWN") {
        if (const std::string named = quantizationFromFileName(m.filename); !named.empty()) m.quantization = named;
    }
    const std::string pfx = (m.architecture != "N/A") ? (m.architecture + ".") : "";
    if (!pfx.empty()) {
        m.n_layers = loader.kvUInt32(pfx + "block_count", 0);
        m.n_embd = loader.kvUInt32(pfx + "embedding_length", 0);
        m.n_heads = loader.kvUInt32(pfx + "attention.head_count", 0);
        m.n_kv_heads = loader.kvUInt32(pfx + "attention.head_count_kv", m.n_heads);
        m.n_experts = loader.kvUInt32(pfx + "expert_count", 0);
        m.n_experts_used = loader.kvUInt32(pfx + "expert_used_count", 0);
        m.context_length = loader.kvUInt32(pfx + "context_length", 0);
    }
    return m;
}

std::vector<std::string> modelFilesIn(const std::string& dir, int levels) {
    // Parts of a split model: prefix and number of parts -> the first part that is there.
    std::map<std::string, std::pair<uint32_t, std::string>> split;
    std::vector<std::string> out;
    std::error_code ec;
    fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code file_ec;
        if (levels >= 0 && it.depth() >= levels) it.disable_recursion_pending();
        if (!it->is_regular_file(file_ec) || toLowerCopy(it->path().extension().string()) != ".gguf") continue;
        const std::string path = it->path().string();
        std::string prefix;
        uint32_t no = 0, count = 0;
        if (!agr::hydroxl::parseShardName(path, prefix, no, count)) {
            out.push_back(path);
            continue;
        }
        auto& first = split[prefix + "/" + std::to_string(count)];
        if (first.first == 0 || no < first.first) first = {no, path};
    }
    for (const auto& s : split) out.push_back(s.second.second);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> modelFiles(const HydroXLConfig& cfg) {
    std::vector<std::string> out;
    std::set<std::string> seen;  // folders may overlap or be linked
    for (const auto& dir : collectModelDirs(cfg)) {
        for (const auto& p : modelFilesIn(dir.string(), levelsFor(dir.string()))) {
            std::error_code ec;
            const fs::path real = fs::canonical(p, ec);
            if (seen.insert(ec ? p : real.string()).second) out.push_back(p);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<DiscoveredModel> scanModels(const HydroXLConfig& cfg) {
    std::vector<DiscoveredModel> out;
    for (const auto& p : modelFiles(cfg)) out.push_back(inspectGgufModel(p));
    return out;
}

int runModelsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    const std::string sub = cmd.subcommand.empty() ? "scan" : cmd.subcommand;

    if (sub == "loaded") {
        if (cmd.json) {
            std::cout << "{\n"
                      << "  \"loaded\": " << (tel.active_model.empty() ? "false" : "true") << ",\n"
                      << "  \"model\": \"" << term::jsonEscape(tel.active_model) << "\",\n"
                      << "  \"backend\": \"" << term::jsonEscape(tel.active_backend) << "\",\n"
                      << "  \"device\": \"" << term::jsonEscape(tel.active_device) << "\",\n"
                      << "  \"n_ctx\": " << tel.active_n_ctx << "\n}\n";
            return 0;
        }
        if (tel.active_model.empty()) {
            std::cout << "No model is currently loaded in this process.\n"
                      << "Default configured model: " << cfg.resolvePath(cfg.default_model) << "\n";
        } else {
            std::cout << "Loaded model : " << tel.active_model << "\n"
                      << "Backend      : " << tel.active_backend << "\n"
                      << "Device       : " << tel.active_device << "\n"
                      << "Context      : " << tel.active_ctx_used << " / " << tel.active_n_ctx << " tokens\n";
        }
        return 0;
    }

    if (sub == "search") return runModelSearch(cmd);
    if (sub == "compatibility") return runModelCompatibility(cfg, cmd);
    if (sub == "discover" || (sub == "inspect" && !cmd.positional.empty() && looksLikeRepository(cmd.positional[0]))) {
        if (cmd.positional.empty() || !looksLikeRepository(cmd.positional[0])) {
            std::cerr << "Usage: " HYDROXL_COMMAND " models discover <owner/name> [--json]\n";
            return 1;
        }
        return runRepositoryReport(cmd.positional[0], cmd.json);
    }

    if (sub == "info" || sub == "inspect") {
        std::string target = !cmd.positional.empty() ? cmd.positional[0]
                           : (!cmd.model.empty() ? cmd.model : cfg.resolvePath(cfg.default_model));
        if (const ModelLookup found = findModel(cfg, target); found.paths.size() == 1) target = found.paths[0];
        DiscoveredModel m = inspectGgufModel(target);
        if (cmd.json) {
            std::cout << modelToJson(m) << "\n";
            return m.valid_gguf ? 0 : 1;
        }
        if (!m.accessible) {
            std::cerr << term::red() << "Model unavailable: " << target << " (" << m.error << ")\n" << term::reset();
            return 1;
        }
        std::cout << term::bold() << "Model Inspection" << term::reset() << "\n"
                  << "  File          : " << m.filename << "\n"
                  << "  Path          : " << m.path << "\n"
                  << "  Size          : " << term::formatBytes(m.size_bytes) << "\n"
                  << "  GGUF Valid    : " << (m.valid_gguf ? "YES" : "NO")
                  << " (v" << m.gguf_version << ", " << m.n_tensors << " tensors, " << m.n_kv << " KV)\n"
                  << "  Architecture  : " << m.architecture << "\n"
                  << "  Quantization  : " << m.quantization << "\n"
                  << "  Layers        : " << (m.n_layers ? std::to_string(m.n_layers) : "N/A") << "\n"
                  << "  Hidden Dim    : " << (m.n_embd ? std::to_string(m.n_embd) : "N/A") << "\n"
                  << "  Heads / KV    : " << (m.n_heads ? std::to_string(m.n_heads) : "N/A")
                  << " / " << (m.n_kv_heads ? std::to_string(m.n_kv_heads) : "N/A") << "\n"
                  << "  MoE Experts   : " << (m.n_experts ? (std::to_string(m.n_experts) + " (top-" + std::to_string(m.n_experts_used) + ")") : "Dense (N/A)") << "\n"
                  << "  Max Context   : " << (m.context_length ? std::to_string(m.context_length) : "N/A") << "\n";
        if (!m.error.empty()) std::cout << "  Note          : " << m.error << "\n";
        return m.valid_gguf ? 0 : 1;
    }

    if (sub == "compare") {
        if (cmd.positional.size() < 2) {
            std::cerr << "Usage: " HYDROXL_COMMAND " models compare <model1.gguf> <model2.gguf> [--json]\n";
            return 1;
        }
        DiscoveredModel a = inspectGgufModel(cmd.positional[0]);
        DiscoveredModel b = inspectGgufModel(cmd.positional[1]);
        if (cmd.json) {
            std::cout << "{\n  \"model_a\": " << modelToJson(a)
                      << ",\n  \"model_b\": " << modelToJson(b) << "\n}\n";
            return (a.valid_gguf && b.valid_gguf) ? 0 : 1;
        }
        std::cout << term::bold() << "Model Comparison" << term::reset() << "\n"
                  << std::left << std::setw(18) << "Field"
                  << std::setw(36) << a.filename << b.filename << "\n"
                  << std::string(86, '-') << "\n"
                  << std::setw(18) << "Size" << std::setw(36) << term::formatBytes(a.size_bytes) << term::formatBytes(b.size_bytes) << "\n"
                  << std::setw(18) << "Architecture" << std::setw(36) << a.architecture << b.architecture << "\n"
                  << std::setw(18) << "Quantization" << std::setw(36) << a.quantization << b.quantization << "\n"
                  << std::setw(18) << "Layers" << std::setw(36) << a.n_layers << b.n_layers << "\n"
                  << std::setw(18) << "Hidden Dim" << std::setw(36) << a.n_embd << b.n_embd << "\n"
                  << std::setw(18) << "MoE Experts" << std::setw(36) << a.n_experts << b.n_experts << "\n"
                  << std::setw(18) << "Max Context" << std::setw(36) << a.context_length << b.context_length << "\n";
        return (a.valid_gguf && b.valid_gguf) ? 0 : 1;
    }

    if (sub != "scan" && sub != "list") {
        std::cerr << "Unknown models subcommand '" << sub << "'. Use scan|info|loaded|inspect|compare|compatibility|search|discover.\n";
        return 1;
    }

    auto models = scanModels(cfg);
    if (cmd.json) {
        std::cout << "[\n";
        for (size_t i = 0; i < models.size(); ++i) {
            if (i) std::cout << ",\n";
            std::cout << modelToJson(models[i]);
        }
        std::cout << "\n]\n";
        return 0;
    }
    if (models.empty()) {
        std::cout << "No GGUF models found in configured directories.\n";
        return 0;
    }
    std::cout << term::bold() << "Discovered Models (" << models.size() << "):" << term::reset() << "\n";
    for (const auto& m : models) {
        std::cout << "  - " << m.filename
                  << " | " << term::formatBytes(m.size_bytes)
                  << " | arch=" << m.architecture
                  << " | quant=" << m.quantization;
        if (m.n_experts > 0) {
            std::cout << " | MoE=" << m.n_experts << " (top-" << m.n_experts_used << ")";
        }
        if (m.parts > 1) std::cout << " | " << m.parts << " files";
        if (!m.valid_gguf) std::cout << " | " << term::red() << m.error << term::reset();
        std::cout << "\n    " << term::dim() << m.path << term::reset() << "\n";
    }
    return 0;
}

int runDevicesCommand(const HydroXLConfig& /*cfg*/, const ParsedCommand& cmd) {
    auto hw = agr::HardwareDetector::detectAll();
    auto& orch_hw = agr::orchestration::HardwareDetector::instance();
    orch_hw.detect();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    orch.reset();
    agr::orchestration::register_default_backends(orch, orch_hw);
    auto backends = orch.backends();

    agr::BandwidthBenchResult bw;
    bool ran_bw = cmd.bandwidth || cmd.subcommand == "bandwidth";
    if (ran_bw) {
        bw = agr::MemoryBandwidthBench::measureMetal(256ULL * 1024ULL * 1024ULL, /*use_private=*/true, 2, 10);
    }

    if (cmd.json) {
        std::ostringstream o;
        o << std::fixed << std::setprecision(2);
        o << "{\n"
          << "  \"cpu\": {\n"
          << "    \"model\": \"" << term::jsonEscape(hw.cpu.model_name) << "\",\n"
          << "    \"arch\": \"" << term::jsonEscape(hw.cpu.architecture) << "\",\n"
          << "    \"physical_cores\": " << hw.cpu.physical_cores << ",\n"
          << "    \"performance_cores\": " << hw.cpu.performance_cores << ",\n"
          << "    \"cache_line_bytes\": " << hw.cpu.cache_line_bytes << "\n  },\n"
          << "  \"memory\": {\n"
          << "    \"total_mb\": " << hw.memory.total_physical_mb << ",\n"
          << "    \"available_mb\": " << hw.memory.available_physical_mb << "\n  },\n"
          << "  \"metal_available\": " << (hw.metal.available ? "true" : "false") << ",\n"
          << "  \"vulkan_available\": " << (hw.vulkan.available ? "true" : "false") << ",\n"
          << "  \"cuda_available\": " << (hw.cuda.available ? "true" : "false") << ",\n"
          << "  \"thermal_status\": \"N/A (no portable platform thermal API)\",\n"
          << "  \"backends\": [";
        for (size_t i = 0; i < backends.size(); ++i) {
            if (i) o << ", ";
            o << "{\"id\": \"" << term::jsonEscape(backends[i].backend_id)
              << "\", \"family\": \"" << term::jsonEscape(backends[i].backend_family)
              << "\", \"engine\": \"" << term::jsonEscape(backends[i].engine_family) << "\"}";
        }
        o << "]";
        if (ran_bw) {
            o << ",\n  \"bandwidth\": {\n"
              << "    \"available\": " << (bw.available ? "true" : "false") << ",\n"
              << "    \"reason\": \"" << term::jsonEscape(bw.reason) << "\",\n"
              << "    \"device\": \"" << term::jsonEscape(bw.device_name) << "\",\n"
              << "    \"storage_mode\": \"" << term::jsonEscape(bw.storage_mode) << "\",\n"
              << "    \"buffer_bytes\": " << bw.buffer_bytes << ",\n"
              << "    \"read_median_gbps\": " << bw.read.median_gbps << ",\n"
              << "    \"copy_median_gbps\": " << bw.copy.median_gbps << ",\n"
              << "    \"triad_median_gbps\": " << bw.triad.median_gbps << "\n  }";
        }
        o << "\n}\n";
        std::cout << o.str();
        return 0;
    }

    const bool show_all = !cmd.detail && !cmd.memory && !cmd.backends && !cmd.bandwidth &&
                          cmd.subcommand.empty();
    std::cout << term::bold() << "Detected Hardware & Devices" << term::reset() << "\n";
    if (show_all || cmd.detail || cmd.detect || cmd.subcommand == "list" || cmd.subcommand == "detail") {
        std::cout << "  CPU    : " << (hw.cpu.model_name.empty() ? "N/A" : hw.cpu.model_name)
                  << " (" << hw.cpu.architecture << ", " << hw.cpu.physical_cores << " physical / "
                  << hw.cpu.performance_cores << " perf cores, cache line " << hw.cpu.cache_line_bytes << " B)\n";
        if (hw.metal.available) {
            for (const auto& md : hw.metal.devices) {
                std::cout << "  Metal  : " << md.name
                          << (md.has_unified_memory ? " (unified memory)" : " (discrete)")
                          << " | family=" << md.gpu_family
                          << " | simdgroup_mma=" << (md.supports_simdgroup_matrix ? "YES" : "NO")
                          << " | rec_working_set=" << term::formatBytes(md.recommended_max_working_set_bytes) << "\n";
            }
        } else {
            std::cout << "  Metal  : N/A (" << (hw.metal.unavailable_reason.empty() ? "unavailable" : hw.metal.unavailable_reason) << ")\n";
        }
        std::cout << "  Vulkan : " << (hw.vulkan.available ? "available" : ("N/A (" + hw.vulkan.unavailable_reason + ")")) << "\n";
        std::cout << "  CUDA   : " << (hw.cuda.available ? "available" : ("N/A (" + hw.cuda.unavailable_reason + ")")) << "\n";
        std::cout << "  Thermal: N/A (not exposed through a portable unprivileged API)\n";
    }
    if (show_all || cmd.memory || cmd.subcommand == "memory") {
        std::cout << "  Memory : " << hw.memory.total_physical_mb << " MiB total | "
                  << hw.memory.available_physical_mb << " MiB available\n";
    }
    if (show_all || cmd.backends || cmd.subcommand == "backends") {
        std::cout << "  Registered Backends:\n";
        for (const auto& b : backends) {
            std::cout << "    - " << b.backend_id << " (" << b.engine_family << " / " << b.backend_family << ")\n";
        }
    }
    if (ran_bw) {
        std::cout << term::bold() << "\nMeasured Metal Memory Bandwidth (StorageModePrivate, 256 MiB):" << term::reset() << "\n";
        if (!bw.available) {
            std::cout << "  N/A (" << bw.reason << ")\n";
        } else {
            std::cout << std::fixed << std::setprecision(2)
                      << "  Device : " << bw.device_name << " (" << bw.timing_source << ")\n"
                      << "  Read   : median=" << bw.read.median_gbps << " GB/s (mean=" << bw.read.mean_gbps
                      << ", min=" << bw.read.min_gbps << ", max=" << bw.read.max_gbps << ")\n"
                      << "  Copy   : median=" << bw.copy.median_gbps << " GB/s (mean=" << bw.copy.mean_gbps
                      << ", min=" << bw.copy.min_gbps << ", max=" << bw.copy.max_gbps << ")\n"
                      << "  Triad  : median=" << bw.triad.median_gbps << " GB/s (mean=" << bw.triad.mean_gbps
                      << ", min=" << bw.triad.min_gbps << ", max=" << bw.triad.max_gbps << ")\n";
        }
    }
    return 0;
}

int runMemoryCommand(const HydroXLConfig& /*cfg*/, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    auto sys = agr::MemoryTelemetry::captureSystem();
    auto proc = agr::MemoryTelemetry::captureProcess();
    const char* psrc = sys.os_pressure_queried
                           ? "os"
                           : (sys.pressure_from_heuristic ? "heuristic" : "unknown");
    if (cmd.json) {
        std::cout << "{\n"
                  << "  \"process_rss_bytes\": " << proc.resident_rss_bytes << ",\n"
                  << "  \"process_peak_rss_bytes\": " << proc.peak_resident_rss_bytes << ",\n"
                  << "  \"process_footprint_bytes\": " << proc.phys_footprint_bytes << ",\n"
                  << "  \"sys_total_bytes\": " << sys.total_physical_bytes << ",\n"
                  << "  \"sys_available_bytes\": " << sys.available_reclaimable_bytes << ",\n"
                  << "  \"sys_wired_bytes\": " << sys.wired_bytes << ",\n"
                  << "  \"sys_compressed_bytes\": " << sys.compressed_bytes << ",\n"
                  << "  \"sys_swap_used_bytes\": " << sys.swap_used_bytes << ",\n"
                  << "  \"pressure\": \"" << agr::memoryPressureToString(sys.pressure) << "\",\n"
                  << "  \"pressure_source\": \"" << psrc << "\",\n"
                  << "  \"runtime_cache_bytes\": " << tel.active_cache_bytes << "\n}\n";
        return 0;
    }
    std::cout << term::bold() << "Memory & Pressure Monitor" << term::reset() << "\n"
              << "  Process RSS      : " << term::formatBytes(proc.resident_rss_bytes) << "\n"
              << "  Process Peak RSS : " << term::formatBytes(proc.peak_resident_rss_bytes) << "\n"
              << "  Phys Footprint   : " << term::formatBytes(proc.phys_footprint_bytes) << "\n"
              << "  System Total     : " << term::formatBytes(sys.total_physical_bytes) << "\n"
              << "  System Available : " << term::formatBytes(sys.available_reclaimable_bytes) << "\n";
    if (sys.wired_bytes > 0) {
        std::cout << "  System Wired     : " << term::formatBytes(sys.wired_bytes) << "\n";
    }
    if (sys.compressed_bytes > 0) {
        std::cout << "  System Compressed: " << term::formatBytes(sys.compressed_bytes) << "\n";
    }
    std::cout << "  Swap Used        : " << term::formatBytes(sys.swap_used_bytes) << "\n"
              << "  Memory Pressure  : " << agr::memoryPressureToString(sys.pressure)
              << " (" << psrc << ")\n"
              << "  Active KV/Cache  : " << (tel.active_cache_bytes ? term::formatBytes(tel.active_cache_bytes) : "N/A (no active session)") << "\n";
    return 0;
}

int runCacheCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    std::error_code ec;
    uint64_t disk_cache = 0;
    fs::path cdir(cfg.resolvePath(cfg.cache_dir));
    if (fs::exists(cdir, ec) && fs::is_directory(cdir, ec)) {
        for (const auto& e : fs::recursive_directory_iterator(cdir, ec)) {
            if (e.is_regular_file(ec)) disk_cache += e.file_size(ec);
        }
    }
    if (cmd.json) {
        std::cout << "{\n  \"kv_cache_bytes\": " << tel.active_cache_bytes
                  << ",\n  \"disk_cache_bytes\": " << disk_cache
                  << ",\n  \"cache_dir\": \"" << term::jsonEscape(cdir.string()) << "\"\n}\n";
        return 0;
    }
    std::cout << term::bold() << "Cache Status" << term::reset() << "\n"
              << "  KV/Runtime Cache : " << (tel.active_cache_bytes ? term::formatBytes(tel.active_cache_bytes) : "0 B (no active model)") << "\n"
              << "  Disk Cache Dir   : " << cdir.string() << " (" << term::formatBytes(disk_cache) << ")\n"
              << "  MoE Expert Cache : Not enabled (M3 pending user approval)\n";
    return 0;
}

int runDiagnosticsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    auto hw = agr::HardwareDetector::detectAll();
    auto sys = agr::MemoryTelemetry::captureSystem();
    auto proc = agr::MemoryTelemetry::captureProcess();
    std::string def_model = cfg.resolvePath(cfg.default_model);
    bool model_ok = fs::exists(def_model);
    if (cmd.json) {
        std::cout << "{\n"
                  << "  \"version\": \"" << HYDROXL_CLI_VERSION << "\",\n"
                  << "  \"commit\": \"" << HYDROXL_GIT_COMMIT << "\",\n"
                  << "  \"repo_root\": \"" << term::jsonEscape(cfg.repo_root) << "\",\n"
                  << "  \"default_model\": \"" << term::jsonEscape(def_model) << "\",\n"
                  << "  \"default_model_exists\": " << (model_ok ? "true" : "false") << ",\n"
                  << "  \"metal_available\": " << (hw.metal.available ? "true" : "false") << ",\n"
                  << "  \"pressure\": \"" << agr::memoryPressureToString(sys.pressure) << "\",\n"
                  << "  \"rss_bytes\": " << proc.resident_rss_bytes << ",\n"
                  << "  \"session_samples\": " << tel.history.size() << "\n}\n";
        return 0;
    }
    std::cout << term::bold() << "HydroXL Diagnostics" << term::reset() << "\n"
              << "  Version        : " << HYDROXL_CLI_VERSION << " (" << HYDROXL_GIT_COMMIT << ")\n"
              << "  Config         : " << cfg.config_path << "\n"
              << "  Default Model  : " << def_model << " [" << (model_ok ? "FOUND" : "MISSING") << "]\n"
              << "  Default Backend: " << cfg.default_backend << "\n"
              << "  Metal          : " << (hw.metal.available ? "AVAILABLE" : "UNAVAILABLE") << "\n"
              << "  Vulkan         : " << (hw.vulkan.available ? "AVAILABLE" : "UNAVAILABLE") << "\n"
              << "  CUDA           : " << (hw.cuda.available ? "AVAILABLE" : "UNAVAILABLE") << "\n"
              << "  Mem Pressure   : " << agr::memoryPressureToString(sys.pressure) << "\n"
              << "  Process RSS    : " << term::formatBytes(proc.resident_rss_bytes) << "\n"
              << "  Active Queue   : " << (tel.busy ? "RUNNING" : "IDLE") << "\n";
    return 0;
}

int runLogsCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd) {
    fs::path ldir(cfg.resolvePath(cfg.log_dir));
    std::error_code ec;
    std::vector<fs::path> logs;
    if (fs::exists(ldir, ec) && fs::is_directory(ldir, ec)) {
        for (const auto& e : fs::directory_iterator(ldir, ec)) {
            if (e.is_regular_file(ec)) logs.push_back(e.path());
        }
    }
    std::sort(logs.begin(), logs.end());
    if (cmd.json) {
        std::cout << "{\"log_dir\": \"" << term::jsonEscape(ldir.string()) << "\", \"files\": [";
        for (size_t i = 0; i < logs.size(); ++i) {
            if (i) std::cout << ", ";
            std::cout << "\"" << term::jsonEscape(logs[i].string()) << "\"";
        }
        std::cout << "]}\n";
        return 0;
    }
    if (logs.empty()) {
        std::cout << "No log files found in " << ldir.string() << "\n";
        return 0;
    }
    std::cout << term::bold() << "Recent Logs (" << logs.size() << "):" << term::reset() << "\n";
    for (const auto& p : logs) {
        std::cout << "  - " << p.filename().string() << "\n";
    }
    std::vector<std::string> tail;
    if (readFileTail(logs.back(), 20, tail)) {
        std::cout << "\n--- Tail of " << logs.back().filename().string() << " ---\n";
        for (const auto& l : tail) std::cout << l << "\n";
    }
    return 0;
}

int runStorageCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd) {
    const std::string sub = cmd.subcommand.empty() ? "scan" : cmd.subcommand;
    auto dirs = collectModelDirs(cfg);
    auto models = scanModels(cfg);

    if (cmd.json) {
        std::cout << "{\n  \"directories\": [";
        for (size_t i = 0; i < dirs.size(); ++i) {
            if (i) std::cout << ", ";
            std::error_code ec;
            std::cout << "{\"path\": \"" << term::jsonEscape(dirs[i].string())
                      << "\", \"exists\": " << (fs::exists(dirs[i], ec) ? "true" : "false") << "}";
        }
        std::cout << "],\n  \"models\": [\n";
        for (size_t i = 0; i < models.size(); ++i) {
            if (i) std::cout << ",\n";
            std::cout << modelToJson(models[i]);
        }
        std::cout << "\n  ]\n}\n";
        return 0;
    }

    std::cout << term::bold() << "Model Storage (" << sub << ")" << term::reset() << "\n";
    for (const auto& d : dirs) {
        std::error_code ec;
        bool ex = fs::exists(d, ec);
        std::cout << "  Dir: " << d.string() << " [" << (ex ? "OK" : "MISSING") << "]";
        if (ex) {
            auto sp = fs::space(d, ec);
            if (!ec) std::cout << " | free=" << term::formatBytes(sp.available);
        }
        std::cout << "\n";
    }
    if (sub == "verify") {
        int bad = 0;
        for (const auto& m : models) {
            std::cout << "  [" << (m.valid_gguf ? "PASS" : "FAIL") << "] " << m.filename
                      << " (" << term::formatBytes(m.size_bytes) << ")";
            if (!m.valid_gguf) { std::cout << " — " << m.error; ++bad; }
            std::cout << "\n";
        }
        return bad == 0 ? 0 : 1;
    }
    std::cout << "  Models found: " << models.size() << "\n";
    return 0;
}

int runSpeedCommand(const HydroXLConfig& /*cfg*/, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    if (cmd.json) {
        std::cout << std::fixed << std::setprecision(2)
                  << "{\n"
                  << "  \"source\": \"" << (tel.history.empty() ? "unavailable" : "session_live") << "\",\n"
                  << "  \"samples\": " << tel.history.size() << ",\n"
                  << "  \"last_decode_tps\": " << tel.last_decode_tps << ",\n"
                  << "  \"rolling_avg_decode_tps\": " << tel.rolling_avg_decode_tps << ",\n"
                  << "  \"peak_decode_tps\": " << tel.peak_decode_tps << ",\n"
                  << "  \"min_decode_tps\": " << tel.min_decode_tps << ",\n"
                  << "  \"last_prefill_tps\": " << tel.last_prefill_tps << ",\n"
                  << "  \"last_ttft_ms\": " << tel.last_ttft_ms << ",\n"
                  << "  \"last_ms_per_token\": " << tel.last_ms_per_token << "\n}\n";
        return 0;
    }
    if (tel.history.empty()) {
        std::cout << "Speed metrics: N/A (no inference executed in this session yet).\n"
                  << "Run '" HYDROXL_COMMAND " bench' or send a prompt in '" HYDROXL_COMMAND " chat'.\n";
        return 0;
    }
    std::cout << std::fixed << std::setprecision(2)
              << term::bold() << "Throughput Metrics (source: live session)" << term::reset() << "\n"
              << "  Decode (last)    : " << tel.last_decode_tps << " tok/s (" << tel.last_ms_per_token << " ms/tok)\n"
              << "  Decode (rolling) : " << tel.rolling_avg_decode_tps << " tok/s\n"
              << "  Decode (peak/min): " << tel.peak_decode_tps << " / " << tel.min_decode_tps << " tok/s\n"
              << "  Prefill (last)   : " << tel.last_prefill_tps << " tok/s\n"
              << "  TTFT (last)      : " << tel.last_ttft_ms << " ms\n";
    if (cmd.history || cmd.subcommand == "history") {
        std::cout << "\nHistory (" << tel.history.size() << "):\n";
        for (size_t i = 0; i < tel.history.size(); ++i) {
            const auto& s = tel.history[i];
            std::cout << "  #" << (i + 1) << " [" << s.backend << "] pp=" << s.prefill_tps
                      << " tok/s (" << s.prompt_tokens << " tok), tg=" << s.decode_tps
                      << " tok/s (" << s.output_tokens << " tok), ttft=" << s.ttft_ms << " ms\n";
        }
    }
    return 0;
}

int runPerfCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    if (!tel.history.empty()) return runSpeedCommand(cfg, cmd, tel);
    fs::path bdir(cfg.resolvePath(cfg.bench_output_dir));
    std::error_code ec;
    std::vector<fs::path> jsons;
    if (fs::exists(bdir, ec) && fs::is_directory(bdir, ec)) {
        for (const auto& e : fs::directory_iterator(bdir, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".json") jsons.push_back(e.path());
        }
    }
    std::sort(jsons.begin(), jsons.end());
    if (cmd.json) {
        std::cout << "{\"source\": \"historical_files\", \"count\": " << jsons.size() << ", \"latest\": \""
                  << term::jsonEscape(jsons.empty() ? "" : jsons.back().string()) << "\"}\n";
        return 0;
    }
    std::cout << term::bold() << "Performance Summary (source: historical benchmark artifacts)" << term::reset() << "\n";
    if (jsons.empty()) {
        std::cout << "  No benchmark JSON files found in " << bdir.string() << ".\n";
        return 0;
    }
    for (const auto& p : jsons) std::cout << "  - " << p.filename().string() << "\n";
    std::cout << "Run '" HYDROXL_COMMAND " bench' to collect a fresh live measurement.\n";
    return 0;
}

int runLatencyCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    return runSpeedCommand(cfg, cmd, tel);
}

int runTelemetryCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, const SessionTelemetry& tel) {
    runSpeedCommand(cfg, cmd, tel);
    std::cout << "\n";
    return runMemoryCommand(cfg, cmd, tel);
}

} // namespace hydroxl_cli
