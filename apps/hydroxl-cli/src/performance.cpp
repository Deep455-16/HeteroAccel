// apps/hydroxl-cli/src/performance.cpp
#include "performance.h"

#include "compat/ModelValidator.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/GGUFLoader.h"
#include "monitor.h"
#include "orchestration/HardwareDetector.h"
#include "terminal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <set>
#include <sstream>
#include <thread>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

constexpr int kMinRuns = 3, kMinTokens = 32;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

std::string number(double v, int digits = 1) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(digits) << v;
    return o.str();
}

/// The newest stored result that decides the status, or the newest of any kind.
nlohmann::json latestResult(const std::vector<nlohmann::json>& files, const std::string& model, const std::string& backend,
                            const std::string& machine) {
    nlohmann::json any, decisive;
    for (const auto& f : files) {  // oldest first
        for (const auto& r : f["results"]) {
            if (!r.is_object() || !r.contains("status") || r.value("model_name", "") != model || r.value("backend", "") != backend ||
                r.value("machine", "") != machine) continue;
            any = r;
            any["prompt_mode"] = f.value("prompt_mode", "");
            any["max_tokens"] = f.value("max_tokens", 0);
            any["timestamp"] = f.value("timestamp", "");
            if (r.value("status", "") != kNotBenchmarked) decisive = any;
        }
    }
    return decisive.is_null() ? any : decisive;
}

} // namespace

ModelFacts modelFacts(const std::string& path) {
    ModelFacts m;
    m.name = fs::path(path).filename().string();
    const DiscoveredModel d = inspectGgufModel(path);
    m.architecture = d.architecture;
    m.quantization = d.quantization;
    m.experts = d.n_experts;
    m.layers = d.n_layers;
    agr::hydroxl::GGUFLoader g;
    if (!g.open(path)) {
        m.error = g.lastError();
        return m;
    }
    m.size_bytes = g.fileSize();
    for (const auto& t : g.tensors()) {
        uint64_t n = 1;
        for (uint64_t s : t.shape) n *= s;
        m.parameters += n;
        if (t.name.rfind("token_embd", 0) == 0) continue;  // one row per token
        const bool expert = t.name.find("_exps") != std::string::npos && d.n_experts > 0;
        m.bytes_per_token += expert ? t.n_bytes / d.n_experts * d.n_experts_used : t.n_bytes;
    }
    if (!g.findTensor("output.weight")) {  // the embeddings also give the scores
        if (const auto* e = g.findTensor("token_embd.weight")) m.bytes_per_token += e->n_bytes;
    }
    return m;
}

Objective objectiveFor(const ModelFacts& m, uint64_t memory_bytes, double memory_gbps) {
    // What does not fit decides, not the parameter count alone: on a machine with enough memory a 120B
    // mixture-of-experts model is an ordinary large model.
    const bool fits = memory_bytes == 0 || m.size_bytes < memory_bytes;
    if (m.parameters >= 110000000000ull && !fits) return {"Extremely large (120B class)", 35.0};
    if (!fits) return {m.experts ? "Large MoE, larger than memory" : "Large, larger than memory", 50.0};
    const double gib = static_cast<double>(m.size_bytes) / kGiB;
    Objective o{gib >= 8.0 ? (m.experts ? "Large MoE, fits in memory" : "Large, fits in memory") : gib >= 3.0 ? "Medium" : "Small", 50.0};
    if (memory_gbps <= 0 || m.bytes_per_token == 0) return o;
    const double reading_ms = static_cast<double>(m.bytes_per_token) / memory_gbps / 1e6;
    o.limit_tps = 1000.0 / reading_ms;
    // Cost per layer beyond reading the weights: good kernels stay below the first value, excellent ones below the second.
    o.target_tps = std::max(50.0, std::floor(1000.0 / (reading_ms + 0.059 * m.layers)));
    o.goal_tps = std::floor(1000.0 / (reading_ms + 0.028 * m.layers));
    if (m.wanted_tps > 0) o.target_tps = m.wanted_tps;
    if (m.wanted_goal_tps > 0) o.goal_tps = m.wanted_goal_tps;
    if (o.goal_tps <= o.target_tps) o.goal_tps = 0;
    return o;
}

Verdict verdictFor(const Objective& objective, double sustained_tps, double waiting_ms_per_token, int runs) {
    Verdict v;
    v.objective = objective;
    const double target = objective.target_tps;
    v.reason = number(sustained_tps) + " of " + number(target, 0) + " tok/s";
    if (sustained_tps >= target) {
        v.status = kAchieved;
        if (runs > 0) v.reason += " over " + std::to_string(runs) + " runs";
        if (objective.goal_tps > 0) v.reason += sustained_tps >= objective.goal_tps ? "; the goal of " + number(objective.goal_tps, 0) + " as well" : "; the goal is " + number(objective.goal_tps, 0);
        return v;
    }
    const double ms = sustained_tps > 0 ? 1000.0 / sustained_tps : 0.0;
    const double without_waiting = waiting_ms_per_token > 0 && ms > waiting_ms_per_token ? 1000.0 / (ms - waiting_ms_per_token) : 0.0;
    v.status = kBelow;
    if (without_waiting >= target) {
        v.status = kHardwareLimited;
        v.reason += "; the model is larger than memory, and without waiting for the disk it would be " + number(without_waiting);
    } else if (objective.limit_tps > 0 && objective.limit_tps < target) {
        v.status = kHardwareLimited;
        v.reason += "; this memory can supply the weights for " + number(objective.limit_tps, 0) + " tok/s at most";
    }
    return v;
}

Verdict judge(const ModelFacts& m, const Measured& r) {
    const Objective objective = objectiveFor(m, r.memory_bytes, r.memory_gbps);
    if (r.runs < kMinRuns || r.fewest_tokens < kMinTokens) {
        return {objective, kNotBenchmarked, "a verdict needs at least " + std::to_string(kMinRuns) + " runs of " + std::to_string(kMinTokens) + " tokens"};
    }
    if (r.experts_paged && !r.new_prompts) {
        return {objective, kNotBenchmarked, "a repeated prompt finds its experts in memory; use --new-prompts for a verdict"};
    }
    return verdictFor(objective, r.sustained_tps, r.waiting_ms_per_token, r.runs);
}

Targets parseTargets(const std::string& text, std::string& error) {
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object()) {
        error = "not a JSON object";
        return {};
    }
    try {
        Targets t;
        for (const auto& e : j.at("machines")) {
            const double gbps = e.at("gpu_read_gbps").get<double>();
            if (gbps <= 0) throw std::runtime_error("a bandwidth must be positive");
            t.gpu_read_gbps[e.at("machine").get<std::string>()] = gbps;
        }
        for (const auto& e : j.at("models")) {
            const Targets::Model m{e.at("model").get<std::string>(), e.at("decode_min").get<double>(), e.at("decode_goal").get<double>()};
            if (m.decode_min <= 0 || m.decode_goal < m.decode_min) throw std::runtime_error("invalid targets for " + m.model);
            t.models.push_back(m);
        }
        t.llama_cpp_min = j.at("times_llama_cpp").at("min").get<double>();
        t.llama_cpp_goal = j.at("times_llama_cpp").at("goal").get<double>();
        return t;
    } catch (const std::exception& e) {
        error = e.what();
        return {};
    }
}

Targets loadTargets(const HydroXLConfig& cfg, std::string& error) {
    std::ifstream f(fs::path(cfg.resolvePath(cfg.bench_output_dir)) / "targets.json");
    if (!f) return {};
    std::stringstream text;
    text << f.rdbuf();
    return parseTargets(text.str(), error);
}

double applyTargets(const Targets& t, const std::string& machine, const std::string& backend, ModelFacts& m) {
    const auto it = t.gpu_read_gbps.find(machine);
    if (backend != "hydroxl_metal" || it == t.gpu_read_gbps.end()) return 0;
    for (const auto& x : t.models) {
        if (x.model != m.name) continue;
        m.wanted_tps = x.decode_min;
        m.wanted_goal_tps = x.decode_goal;
    }
    return it->second;
}

std::string machineName() {
    auto& hw = agr::orchestration::HardwareDetector::instance();
    std::string name;
    if (const auto* gpu = hw.best_metal_gpu()) name = gpu->name;
    else if (const auto* other = hw.best_gpu()) name = other->name;
    else name = "CPU only";
    const double gib = static_cast<double>(agr::MemoryTelemetry::captureSystem().total_physical_bytes) / kGiB;
    return name + ", " + std::to_string(std::thread::hardware_concurrency()) + " threads, " + number(gib, 0) + " GiB";
}

std::vector<Baseline> parseBaselines(const std::string& text, std::string& error) {
    std::vector<Baseline> out;
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("baselines") || !j["baselines"].is_array()) {
        error = "no \"baselines\" list";
        return out;
    }
    try {
        for (const auto& e : j["baselines"]) {
            Baseline b;
            b.model = e.at("model").get<std::string>();
            b.backend = e.at("backend").get<std::string>();
            b.machine = e.at("machine").get<std::string>();
            b.prompt_mode = e.at("prompt_mode").get<std::string>();
            b.max_tokens = e.at("max_tokens").get<int>();
            b.runs = e.at("runs").get<int>();
            b.decode_tps = e.at("decode_tps").get<double>();
            if (b.max_tokens <= 0 || b.runs <= 0 || b.decode_tps <= 0 || (b.prompt_mode != "new" && b.prompt_mode != "repeated")) {
                error = "invalid entry for " + b.model;
                return {};
            }
            out.push_back(b);
        }
    } catch (const nlohmann::json::exception& e) {
        error = e.what();
        return {};
    }
    return out;
}

std::vector<Reference> parseReferences(const std::string& text, std::string& error) {
    std::vector<Reference> out;
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object() || !j.contains("references") || !j["references"].is_array()) {
        error = "no \"references\" list";
        return out;
    }
    try {
        for (const auto& e : j["references"]) {
            Reference r{e.at("model").get<std::string>(), e.at("machine").get<std::string>(), e.at("version").get<std::string>(), {}};
            for (const auto& t : e.at("tests").items()) r.tests[t.key()] = t.value().get<double>();
            out.push_back(r);
        }
    } catch (const nlohmann::json::exception& e) {
        error = e.what();
        return {};
    }
    return out;
}

int runPerformanceReport(const HydroXLConfig& cfg, bool as_json, std::ostream& out) {
    agr::orchestration::HardwareDetector::instance().detect();
    const std::string machine = machineName();
    const uint64_t memory = agr::MemoryTelemetry::captureSystem().total_physical_bytes;

    std::string error;
    const Targets targets = loadTargets(cfg, error);
    if (!error.empty()) out << "targets.json: " << error << "\n";

    std::vector<fs::path> paths;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(cfg.resolvePath(cfg.bench_output_dir), ec)) {
        const std::string n = e.path().filename().string();
        if ((n.rfind("hydroxl_bench_", 0) == 0 || n.rfind("hydroxl_standard_", 0) == 0) && e.path().extension() == ".json") paths.push_back(e.path());
    }
    std::sort(paths.begin(), paths.end());
    std::vector<nlohmann::json> files, standard;
    for (const auto& p : paths) {
        std::ifstream f(p);
        auto j = nlohmann::json::parse(f, nullptr, false);
        if (j.is_object() && j.contains("results") && j["results"].is_array()) files.push_back(std::move(j));
        else if (j.is_object() && j.value("kind", "") == "standard" && j["tests"].is_array()) standard.push_back(std::move(j));
    }

    std::vector<std::string> backends = {"hydroxl_cpu"};
    if (agr::orchestration::HardwareDetector::instance().best_metal_gpu()) backends.insert(backends.begin(), "hydroxl_metal");

    nlohmann::json rows = nlohmann::json::array();
    for (const auto& d : scanModels(cfg)) {
        // The first part of a split model stands for all of them.
        const auto of = d.filename.find("-of-");
        if (of != std::string::npos && of >= 6 && d.filename.compare(of - 6, 6, "-00001") != 0) continue;
        const ModelFacts facts = modelFacts(d.path);
        const auto report = agr::compat::validateModelFile(d.path);
        for (const auto& b : backends) {
            ModelFacts m = facts;
            const double gbps = applyTargets(targets, machine, b, m);
            const Objective o = objectiveFor(m, memory, gbps);
            const auto* verdict = report.verdict(b);
            nlohmann::json r = latestResult(files, m.name, b, machine);
            if (!m.error.empty() || (verdict && !verdict->usable)) {
                r = {{"status", kUnsupported}, {"reason", !m.error.empty() ? m.error : verdict->reason}};
            } else if (r.is_null()) {
                r = {{"status", kNotBenchmarked}, {"reason", "no stored result; run: hydroxl bench --new-prompts"}};
            }
            else if (r["status"] != kNotBenchmarked && r.contains("decode_tps_harmonic_mean")) {
                // Judged by the objectives of today, not by those of the day it was measured.
                const double waiting = r.contains("experts") ? r["experts"].value("stall_ms_per_token", 0.0) : 0.0;
                const Verdict v = verdictFor(o, r["decode_tps_harmonic_mean"].get<double>(), waiting);
                r["status"] = v.status;
                r["reason"] = v.reason;
            }
            for (const auto& s : standard) {  // the newest one stays
                if (s.value("model_name", "") == m.name && s.value("backend", "") == b && s.value("machine", "") == machine) r["standard_tests"] = s["tests"];
            }
            r["model_name"] = m.name;
            r["backend"] = b;
            r["architecture"] = m.architecture;
            r["quantization"] = m.quantization;
            r["parameters"] = m.parameters;
            r["model_bytes"] = m.size_bytes;
            r["tier"] = o.tier;
            r["target_tps"] = o.target_tps;
            r["goal_tps"] = o.goal_tps;
            r["limit_tps"] = o.limit_tps;
            rows.push_back(r);
        }
    }

    if (as_json) {
        out << nlohmann::json{{"machine", machine}, {"models", rows}}.dump(2) << "\n";
        return 0;
    }
    out << term::bold() << "Performance by model" << term::reset() << " (" << machine << ")\n";
    if (rows.empty()) out << "  No models found.\n";
    std::string last;
    for (const auto& r : rows) {
        const std::string name = r["model_name"];
        if (name != last) {
            out << "\n  " << name << "\n    " << r["architecture"].get<std::string>() << ", " << r["quantization"].get<std::string>() << ", "
                << number(r["parameters"].get<double>() / 1e9) << "B parameters, " << term::formatBytes(r["model_bytes"].get<uint64_t>())
                << "\n    " << r["tier"].get<std::string>() << ": at least " << number(r["target_tps"].get<double>(), 0) << " tok/s";
            if (r["goal_tps"].get<double>() > 0) out << ", goal " << number(r["goal_tps"].get<double>(), 0);
            if (r["limit_tps"].get<double>() > 0) out << "; one pass per token allows " << number(r["limit_tps"].get<double>(), 0) << " at most";
            out << "\n";
            last = name;
        }
        out << "    " << std::left << std::setw(14) << r["backend"].get<std::string>() << std::setw(17) << r["status"].get<std::string>();
        if (r.contains("decode_tps_harmonic_mean")) {
            out << number(r["decode_tps_harmonic_mean"].get<double>()) << " tok/s sustained, " << number(r["decode_tps_max"].get<double>())
                << " peak; " << r["prompt_mode"].get<std::string>() << " prompts, " << r["max_tokens"].get<int>() << " tokens, "
                << r["timestamp"].get<std::string>() << "\n";
        } else {
            out << r["reason"].get<std::string>() << "\n";
        }
        if (r.contains("standard_tests")) {
            int met = 0, compared = 0;
            out << "      " << std::setw(12) << "like llama-bench:";
            for (const auto& t : r["standard_tests"]) {
                out << "  " << t.value("test", "") << " " << number(t.value("tps_mean", 0.0), 0);
                if (!t.contains("ratio")) continue;
                out << " (" << number(t["ratio"].get<double>(), 2) << "x)";
                ++compared;
                met += t["ratio"].get<double>() >= targets.llama_cpp_min;
            }
            out << "\n";
            if (compared && targets.llama_cpp_min > 0) {
                out << "      " << met << " of " << compared << " at least " << number(targets.llama_cpp_min, 1) << " times as fast as llama.cpp\n";
            }
        }
    }
    return 0;
}

} // namespace hydroxl_cli
