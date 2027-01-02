// apps/hydroxl-cli/src/hub.cpp
#include "hub.h"
#include "model_library.h"

#include "subprocess.h"
#include "terminal.h"

#include "compat/CapabilityRegistry.h"
#include "compat/ModelValidator.h"
#include "hydroxl/ArchRegistry.h"
#include "hydroxl/GGUFLoader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace hydroxl_cli {

namespace {

using agr::compat::CapabilityRegistry;
using agr::compat::EngineSupport;
using agr::compat::SupportLevel;
using agr::hydroxl::ArchRegistry;

struct HubError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Remote text shown on a terminal must not carry control characters.
std::string clean(const std::string& s) {
    std::string out;
    for (char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (u >= 0x20 && u != 0x7f) out += c;
    }
    return out.substr(0, 200);
}

std::string urlEncode(const std::string& s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o << static_cast<char>(c);
        else o << '%' << std::uppercase << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c);
    }
    return o.str();
}

json fetch(const std::string& path, const std::string& what) {
    const auto r = runProcess({systemTool("curl"), "-q", "--silent", "--proto", "=https", "--proto-redir", "=https", "--location", "--max-redirs", "5",
                               "--connect-timeout", "15", "--max-time", "60", "--max-filesize", "67108864", "--write-out", "\n%{http_code}",
                               "https://huggingface.co/api/" + path},
                              Output::CAPTURE);
    if (!r.started) throw HubError("The 'curl' program is required and was not found.");
    if (r.exit_code != 0) throw HubError("Cannot reach huggingface.co. Check your internet connection.");
    const size_t nl = r.out.rfind('\n');
    const std::string code = nl == std::string::npos ? "" : r.out.substr(nl + 1);
    if (code == "401" || code == "403" || code == "404") throw HubError(what + " does not exist, or is private or gated.");
    if (code == "429") throw HubError("huggingface.co is rate-limiting this address. Try again later.");
    if (code != "200") throw HubError("huggingface.co answered HTTP " + clean(code) + ".");
    json j = json::parse(r.out.substr(0, nl), nullptr, false);
    if (j.is_discarded()) throw HubError("huggingface.co sent an unreadable answer.");
    return j;
}

std::string text(const json& j, const char* key) {
    const auto it = j.find(key);
    return it != j.end() && it->is_string() ? clean(it->get<std::string>()) : "";
}
uint64_t number(const json& j, const char* key) {
    const auto it = j.find(key);
    return it != j.end() && it->is_number_unsigned() ? it->get<uint64_t>() : 0;
}

/// The GGUF architecture for a Hugging Face class such as "Qwen3NextForCausalLM".
std::string ggufNameForClass(const std::string& cls) {
    for (const auto& r : ArchRegistry::instance().catalog()) {
        std::istringstream list(r.hf_classes ? r.hf_classes : "");
        for (std::string c; std::getline(list, c, ',');) {
            c.erase(std::remove(c.begin(), c.end(), ' '), c.end());
            if (c == cls) return r.gguf_name;
        }
    }
    return "";
}

struct BackendStatus {
    std::string backend, status, detail;
};

const char* wording(SupportLevel l) {
    switch (l) {
        case SupportLevel::PERFORMANCE_VALIDATED: return "Verified, performance measured";
        case SupportLevel::GENERATES_CORRECTLY:   return "Verified";
        case SupportLevel::LOADABLE:              return "Runs, output not verified";
        case SupportLevel::RECOGNIZED:            return "Experimental";
        default:                                  return "Unsupported";
    }
}

/// Architecture-level status from the registry; a concrete file can still add restrictions.
std::vector<BackendStatus> architectureStatus(const std::string& arch) {
    std::vector<BackendStatus> out;
    const auto* a = CapabilityRegistry::instance().findArch(arch);
    const auto* known = ArchRegistry::instance().recognized(arch);
    const auto add = [&](const char* name, const EngineSupport* s) {
        if (s) out.push_back({name, wording(s->level), s->level == SupportLevel::UNSUPPORTED ? s->note : ""});
        else out.push_back({name, "Unsupported", known ? "known architecture without a HydroXL execution graph" : "unknown architecture"});
    };
    add("CPU", a ? &a->hydroxl_cpu : nullptr);
    add("Metal", a ? &a->hydroxl_metal : nullptr);
    add("Vulkan", a ? &a->hydroxl_vulkan : nullptr);
    out.push_back({"llama.cpp", a ? wording(a->llamacpp.level) : known ? "Listed by llama.cpp, not tested here" : "Unknown", ""});
    return out;
}

json toJson(const std::vector<BackendStatus>& v) {
    json j = json::array();
    for (const auto& b : v) j.push_back({{"backend", b.backend}, {"status", b.status}, {"detail", b.detail}});
    return j;
}

void print(const std::vector<BackendStatus>& v) {
    for (const auto& b : v) {
        const bool no = b.status == "Unsupported" || b.status == "Unknown";
        std::cout << "  " << std::left << std::setw(10) << b.backend << ": " << (no ? term::red() : term::green()) << b.status << term::reset()
                  << (b.detail.empty() ? "" : " (" + b.detail + ")") << "\n";
    }
}

std::string kindOf(const std::string& arch) {
    const auto* r = ArchRegistry::instance().recognized(arch);
    return r ? r->kind : "";
}

struct GgufChoice {
    uint64_t bytes = 0;
    int files = 0, shards = 0;  ///< shards: total stated by the file names
    std::string first;
};

/// "name-00002-of-00005.gguf" -> 5
int statedShards(const std::string& f) {
    const size_t of = f.rfind("-of-");
    if (of == std::string::npos || of < 6 || f.size() < of + 14) return 1;
    try {
        return std::max(1, std::stoi(f.substr(of + 4, 5)));
    } catch (const std::exception&) {
        return 1;
    }
}

} // namespace

std::string quantizationFromFileName(const std::string& file) {
    std::string s = file.substr(file.find_last_of('/') + 1);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    // The last part that starts like a tensor type: Q4_K_M, IQ4_XS, TQ1_0, BF16, F16, MXFP4.
    std::string best;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i > 0 && std::isalnum(static_cast<unsigned char>(s[i - 1]))) continue;
        size_t p = i;
        const auto digitAt = [&](size_t k) { return k < s.size() && std::isdigit(static_cast<unsigned char>(s[k])); };
        if (s.compare(i, 5, "MXFP4") == 0) { best = "MXFP4"; continue; }
        if (s.compare(i, 4, "BF16") == 0 || s.compare(i, 3, "F16") == 0 || s.compare(i, 3, "F32") == 0) {
            best = s.substr(i, s[i] == 'B' ? 4 : 3);
            continue;
        }
        if ((s[p] == 'I' || s[p] == 'T') && p + 1 < s.size() && s[p + 1] == 'Q') ++p;
        if (s[p] != 'Q' || !digitAt(p + 1)) continue;
        size_t e = p + 2;
        while (e < s.size() && (std::isalnum(static_cast<unsigned char>(s[e])) || s[e] == '_')) ++e;
        best = s.substr(i, e - i);
    }
    return best;
}

bool looksLikeRepository(const std::string& t) {
    std::error_code ec;
    if (fs::exists(t, ec)) return false;
    const size_t slash = t.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 == t.size() || t.find('/', slash + 1) != std::string::npos || t.size() > 200) return false;
    if (t.size() > 5 && t.compare(t.size() - 5, 5, ".gguf") == 0) return false;
    if (t[0] == '.' || t[slash + 1] == '.') return false;
    return std::all_of(t.begin(), t.end(), [](unsigned char c) { return c < 128 && (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.'); });
}

int runModelSearch(const ParsedCommand& cmd) {
    std::string query;
    for (const auto& p : cmd.positional) query += (query.empty() ? "" : " ") + p;
    if (query.empty()) {
        std::cerr << "Usage: " HYDROXL_COMMAND " models search <words> [--json]\n";
        return 1;
    }
    try {
        const json list = fetch("models?search=" + urlEncode(query) + "&filter=gguf&sort=downloads&direction=-1&limit=20&expand[]=gguf&expand[]=downloads",
                                "The search");
        if (!list.is_array()) throw HubError("huggingface.co sent an unexpected answer.");
        json out = json::array();
        for (const auto& m : list) {
            const std::string arch = m.contains("gguf") && m["gguf"].is_object() ? text(m["gguf"], "architecture") : "";
            const auto* a = CapabilityRegistry::instance().findArch(arch);
            const auto yes = [](const EngineSupport& s) { return s.level > SupportLevel::RECOGNIZED; };
            out.push_back({{"repository", text(m, "id")}, {"architecture", arch}, {"downloads", number(m, "downloads")},
                           {"cpu", a && yes(a->hydroxl_cpu)}, {"metal", a && yes(a->hydroxl_metal)}});
        }
        if (cmd.json) {
            std::cout << out.dump(2) << "\n";
            return 0;
        }
        if (out.empty()) {
            std::cout << "No GGUF repositories match '" << query << "'.\n";
            return 0;
        }
        std::cout << std::left << std::setw(62) << "GGUF repository" << std::setw(18) << "Architecture" << std::setw(6) << "CPU" << "Metal\n"
                  << std::string(91, '-') << "\n";
        for (const auto& r : out) {
            const std::string arch = r["architecture"];
            std::cout << std::setw(62) << r["repository"].get<std::string>() + "  " << std::setw(18) << (arch.empty() ? "unknown" : arch)
                      << std::setw(6) << (r["cpu"].get<bool>() ? "yes" : "no") << (r["metal"].get<bool>() ? "yes" : "no") << "\n";
        }
        std::cout << "\nDetails: " HYDROXL_COMMAND " models inspect <repository>\n";
        return 0;
    } catch (const HubError& e) {
        std::cerr << term::red() << e.what() << term::reset() << "\n";
        return 1;
    }
}

int runRepositoryReport(const std::string& repo, bool as_json) {
    try {
        const json m = fetch("models/" + repo + "?blobs=true", "Repository '" + repo + "'");
        const json gguf = m.value("gguf", json::object()), config = m.value("config", json::object());
        std::string cls;
        if (config.is_object() && config.contains("architectures") && config["architectures"].is_array() && !config["architectures"].empty() &&
            config["architectures"][0].is_string()) cls = clean(config["architectures"][0].get<std::string>());
        std::string arch = gguf.is_object() ? text(gguf, "architecture") : "";
        if (arch.empty()) arch = ggufNameForClass(cls);

        std::map<std::string, GgufChoice> quants;
        uint64_t safetensors = 0, pytorch = 0;
        int st_files = 0, pt_files = 0;
        const json files = m.value("siblings", json::array());
        for (const auto& f : files) {
            const std::string name = text(f, "rfilename");
            const uint64_t size = number(f, "size");
            const auto ends = [&](const char* e) { const std::string s = e; return name.size() > s.size() && name.compare(name.size() - s.size(), s.size(), s) == 0; };
            if (ends(".gguf")) {
                if (name.find("imatrix") != std::string::npos || name.find("mmproj") != std::string::npos) continue;
                std::string q = quantizationFromFileName(name);
                auto& c = quants[q.empty() ? "unnamed" : q];
                c.bytes += size;
                ++c.files;
                c.shards = statedShards(name);
                if (c.first.empty()) c.first = name;
            } else if (ends(".safetensors")) { safetensors += size; ++st_files; }
            else if (ends(".pt") || ends(".pth") || (ends(".bin") && name.find("pytorch_model") != std::string::npos)) { pytorch += size; ++pt_files; }
        }
        uint64_t params = 0;
        if (m.contains("safetensors") && m["safetensors"].is_object()) params = number(m["safetensors"], "total");
        if (params == 0 && gguf.is_object()) params = number(gguf, "total");
        const uint64_t context = gguf.is_object() ? number(gguf, "context_length") : 0;
        const uint64_t experts = config.is_object() ? std::max(number(config, "num_experts"), number(config, "num_local_experts")) : 0;
        const uint64_t active = config.is_object() ? number(config, "num_experts_per_tok") : 0;
        const auto status = architectureStatus(arch);
        const bool runnable = !quants.empty() && CapabilityRegistry::instance().findArch(arch);

        if (as_json) {
            json q = json::array();
            for (const auto& [name, c] : quants) q.push_back({{"quantization", name}, {"bytes", c.bytes}, {"shards", c.shards}, {"first_file", c.first}});
            std::cout << json{{"repository", repo}, {"architecture", arch}, {"hf_class", cls}, {"kind", kindOf(arch)}, {"task", text(m, "pipeline_tag")},
                              {"parameters", params}, {"context_length", context}, {"experts", experts}, {"experts_per_token", active},
                              {"gguf", q}, {"safetensors_files", st_files}, {"pytorch_files", pt_files}, {"backends", toJson(status)},
                              {"hydroxl_can_load_a_file", runnable}}.dump(2) << "\n";
            return 0;
        }
        std::cout << term::bold() << repo << term::reset() << "\n"
                  << "  Architecture : " << (arch.empty() ? "not recognized" : arch) << (cls.empty() ? "" : " (" + cls + ")") << "\n";
        if (!kindOf(arch).empty()) std::cout << "  Family       : " << kindOf(arch) << "\n";
        if (!text(m, "pipeline_tag").empty()) std::cout << "  Task         : " << text(m, "pipeline_tag") << "\n";
        if (params) std::cout << "  Parameters   : " << std::fixed << std::setprecision(2) << static_cast<double>(params) / 1e9 << " billion\n";
        if (context) std::cout << "  Context      : " << context << " tokens\n";
        if (experts) std::cout << "  Experts      : " << experts << (active ? " (" + std::to_string(active) + " active per token)" : "") << "\n";
        std::cout << "\nFormats\n";
        if (!quants.empty()) {
            std::cout << "  GGUF         : loadable by HydroXL if the backend below supports the architecture\n";
            for (const auto& [name, c] : quants) {
                std::cout << "    " << std::left << std::setw(12) << name << std::right << std::setw(12) << term::formatBytes(c.bytes) << std::left
                          << (c.shards > 1 ? "  " + std::to_string(c.shards) + " shards" : "")
                          << (c.shards > 1 && c.files != c.shards ? " (" + std::to_string(c.files) + " present)" : "") << "\n";
            }
        }
        if (st_files) std::cout << "  Safetensors  : " << st_files << " file(s), " << term::formatBytes(safetensors) << "; HydroXL has no loader for this format\n";
        if (pt_files) std::cout << "  PyTorch      : " << pt_files << " file(s), " << term::formatBytes(pytorch) << "; HydroXL has no loader for this format\n";
        if (quants.empty()) {
            std::cout << "  To run it, use a GGUF version (" HYDROXL_COMMAND " models search \"" << repo.substr(repo.find('/') + 1) << "\") or convert the files with\n"
                      << "  llama.cpp's convert_hf_to_gguf.py.\n";
        }
        std::cout << "\nArchitecture support in this build\n";
        print(status);
        std::cout << "\nThis is based on metadata. After downloading, check the real file with:\n  " HYDROXL_COMMAND " models compatibility <file.gguf>\n";
        return 0;
    } catch (const HubError& e) {
        std::cerr << term::red() << e.what() << term::reset() << "\n";
        return 1;
    } catch (const json::exception&) {
        std::cerr << term::red() << "huggingface.co sent unexpected metadata for '" << repo << "'." << term::reset() << "\n";
        return 1;
    }
}

int runModelCompatibility(const HydroXLConfig& cfg, const ParsedCommand& cmd) {
    std::string target = !cmd.positional.empty() ? cmd.positional[0] : !cmd.model.empty() ? cmd.model : cfg.resolvePath(cfg.default_model);
    if (looksLikeRepository(target)) return runRepositoryReport(target, cmd.json);
    if (const ModelLookup found = findModel(cfg, target); found.paths.size() == 1) target = found.paths[0];

    const uint32_t ctx = static_cast<uint32_t>(cmd.n_ctx > 0 ? cmd.n_ctx : cfg.context_length > 0 ? cfg.context_length : kSmallestContext);
    agr::compat::ValidateOptions opt;
    opt.requested_ctx = ctx;
    const auto rep = agr::compat::validateModelFile(target, opt);
    const auto& caps = CapabilityRegistry::instance();
    auto status = architectureStatus(rep.info.architecture);

    agr::hydroxl::GGUFLoader g;
    agr::hydroxl::ModelHParams hp;
    std::string error;
    const bool parsed = g.open(target) && agr::hydroxl::parseModelHParams(g, hp, error);
    // Tensor types each backend has no kernel for, from the file itself.
    const bool hybrid = parsed && hp.graph == agr::hydroxl::GraphKind::GATED_DELTA_HYBRID;
    const auto missingTypes = [&](EngineSupport agr::compat::QuantEntry::* field) {
        std::string out;
        if (hybrid && field == &agr::compat::QuantEntry::hydroxl_metal) {  // this graph has Metal kernels of its own
            std::set<std::string> names;
            for (const auto& t : g.tensors()) {
                if (!agr::hydroxl::gatedDeltaGpuType(t.type)) names.insert(agr::hydroxl::toString(t.type));
            }
            for (const auto& n : names) out += (out.empty() ? "" : ", ") + n;
            return out;
        }
        for (const auto& [name, n] : rep.info.quant_histogram) {
            (void)n;
            for (const auto& q : caps.quants()) {
                if (q.name == name && (q.*field).level < SupportLevel::LOADABLE) out += (out.empty() ? "" : ", ") + name;
            }
        }
        return out;
    };
    for (auto& s : status) {
        if (s.backend == "llama.cpp") continue;
        if (const auto* issue = rep.firstError("hydroxl")) {
            s.status = "Unsupported";
            s.detail = issue->message;
            continue;
        }
        if (s.backend == "CPU" || !parsed) continue;
        const bool vulkan = s.backend == "Vulkan";
        std::string why = agr::hydroxl::gpuGraphGap(hp, vulkan, ctx);
        if (!why.empty()) why = "missing on this backend: " + why;
        const std::string types = missingTypes(vulkan ? &agr::compat::QuantEntry::hydroxl_vulkan : &agr::compat::QuantEntry::hydroxl_metal);
        if (!types.empty()) why += (why.empty() ? "" : "; ") + std::string("no verified kernel for ") + types;
        if (!why.empty()) {
            // The graph refuses to run; a missing kernel for some tensors means those run on the CPU.
            s.status = agr::hydroxl::gpuGraphGap(hp, vulkan, ctx).empty() ? "Experimental" : "Unsupported";
            s.detail = why;
        }
    }
    const uint32_t shards = g.isOpen() ? g.shardCount() : 0;
    std::string types;
    for (const auto& [name, n] : rep.info.quant_histogram) types += (types.empty() ? "" : ", ") + name + " (" + std::to_string(n) + ")";

    if (cmd.json) {
        json issues = json::array();
        for (const auto& i : rep.issues) issues.push_back({{"code", i.code}, {"message", i.message}, {"remediation", i.remediation}});
        std::cout << json{{"path", target}, {"format", "GGUF"}, {"architecture", rep.info.architecture}, {"shards", shards},
                          {"tensor_types", rep.info.quant_histogram}, {"context", ctx}, {"backends", toJson(status)}, {"issues", issues}}.dump(2) << "\n";
        return rep.hasErrors() ? 1 : 0;
    }
    std::cout << term::bold() << "Model compatibility" << term::reset() << "\n"
              << "  File         : " << fs::path(target).filename().string() << "\n"
              << "  Architecture : " << (rep.info.architecture.empty() ? "unknown" : rep.info.architecture) << "\n"
              << "  Format       : GGUF" << (shards ? ", " + std::to_string(shards) + (shards == 1 ? " file" : " shards") : "") << "\n"
              << "  Tensor types : " << (types.empty() ? "unknown" : types) << "\n";
    if (rep.estimated_hydroxl_bytes) {
        std::cout << "  Memory       : about " << term::formatBytes(rep.estimated_hydroxl_bytes);
        if (rep.estimated_hydroxl_min_bytes) std::cout << ", or at least " << term::formatBytes(rep.estimated_hydroxl_min_bytes) << " with experts read from disk";
        std::cout << "\n";
    }
    std::cout << "\nBackends (context " << ctx << ")\n";
    print(status);
    bool first = true;
    for (const auto& i : rep.issues) {
        if (i.severity == agr::compat::Severity::INFO) continue;
        std::cout << (first ? "\nNotes\n" : "") << "  - " << i.message << " " << i.remediation << "\n";
        first = false;
    }
    return rep.hasErrors() ? 1 : 0;
}

} // namespace hydroxl_cli
