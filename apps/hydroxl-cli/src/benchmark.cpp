// apps/hydroxl-cli/src/benchmark.cpp
#include "backend_choice.h"
#include "benchmark.h"
#include "monitor.h"
#include "performance.h"
#include "terminal.h"
#include "update.h"

#include "compat/ModelValidator.h"
#include "hardware/MemoryTelemetry.h"
#include "hydroxl/GGUFLoader.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/OrchestratorInit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

std::string timestampTag() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm);
    return buf;
}

struct Stats {
    double mean = 0, median = 0, min = 0, max = 0, stddev = 0;
};

Stats calcStats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.mean = sum / static_cast<double>(v.size());
    size_t mid = v.size() / 2;
    s.median = (v.size() % 2 == 0) ? 0.5 * (v[mid - 1] + v[mid]) : v[mid];
    if (v.size() > 1) {
        double var = 0.0;
        for (double x : v) var += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(var / static_cast<double>(v.size() - 1));
    }
    return s;
}

/// Prompts for --new-prompts: different subjects, languages and kinds of text, because those decide
/// which experts a mixture-of-experts model uses.
const std::vector<std::string>& newPrompts() {
    static const std::vector<std::string> p = {
        "Explain TCP slow start to a network engineer.",
        "Schreibe eine kurze Geschichte \xC3\xBC" "ber einen Drachen.",
        "Implement quicksort in Rust with comments.",
        "Summarise the causes of World War I.",
        "Write a Python web scraper with retries and a SQLite cache.",
        "What should I consider when buying a used bicycle?",
        "Prove that the square root of two is irrational.",
        "Write a SQL query that finds the three best customers per region.",
        "Describe how photosynthesis works to a ten-year-old.",
        "Refactor a 300-line JavaScript function: give a step-by-step plan.",
    };
    return p;
}

double harmonicMean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x > 0 ? 1.0 / x : 0.0;
    return s > 0 ? static_cast<double>(v.size()) / s : 0.0;
}

/// Adds the decode phases of several runs. Arena figures describe the last one.
void accumulate(agr::hydroxl::ExpertCacheStats& sum, const agr::hydroxl::ExpertCacheStats& s) {
    agr::hydroxl::ExpertCacheStats r = s;
    r.tokens += sum.tokens;
    r.hits += sum.hits;
    r.late += sum.late;
    r.misses += sum.misses;
    r.prefetch_hits += sum.prefetch_hits;
    r.prefetch_issued += sum.prefetch_issued;
    r.prefetch_used += sum.prefetch_used;
    r.prefetch_unused += sum.prefetch_unused;
    r.prefetch_cancelled += sum.prefetch_cancelled;
    r.predicted += sum.predicted;
    r.predicted_right += sum.predicted_right;
    r.prediction_targets += sum.prediction_targets;
    r.evictions += sum.evictions;
    r.bytes_read += sum.bytes_read;
    r.experts_read += sum.experts_read;
    r.read_latency_ns += sum.read_latency_ns;
    r.io_busy_ns += sum.io_busy_ns;
    r.stall_ns += sum.stall_ns;
    r.execution_ns += sum.execution_ns;
    r.pressure_shrinks += sum.pressure_shrinks;
    r.growth_refusals += sum.growth_refusals;
    for (size_t i = 0; i < r.reuse.size(); ++i) r.reuse[i] += sum.reuse[i];
    sum = r;
}

void printExperts(const agr::hydroxl::ExpertCacheStats& s) {
    const double n = s.selections() ? static_cast<double>(s.selections()) / 100.0 : 1.0;
    const auto ratio = [](uint64_t a, uint64_t b) { return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0; };
    std::cout << std::fixed << std::setprecision(1)
              << "  Experts (decode, per token):\n"
              << "    Memory    : " << term::formatBytes(s.resident_bytes) << " of " << term::formatBytes(s.budget_bytes)
              << " allowed, " << s.resident_experts << " of " << s.total_experts << " experts resident\n"
              << "    Cache     : " << static_cast<double>(s.hits) / n << "% in memory, " << static_cast<double>(s.late) / n
              << "% still loading, " << static_cast<double>(s.misses) / n << "% read on demand, "
              << ratio(s.evictions, s.tokens) << " evicted\n"
              << "    Disk      : " << s.readMBPerToken() << " MB, " << s.readGBps() << " GB/s while reading, "
              << std::setprecision(2) << s.readLatencyMs() << " ms per expert\n"
              << "    Time      : " << s.perTokenMs(s.stall_ns) << " ms waiting for experts";
    if (s.execution_ns) std::cout << ", " << s.perTokenMs(s.execution_ns) << " ms multiplying with them";
    std::cout << "\n" << std::setprecision(1);
    if (s.prediction_targets) {
        std::cout << "    Prefetch  : " << 100.0 * s.predictionRecall() << "% of selected experts predicted, "
                  << ratio(s.prefetch_issued, s.tokens) << " fetched ahead, " << 100.0 * s.prefetchAccuracy() << "% of them used\n";
    }
    std::cout << "    Use       : " << s.distinct_used << " distinct experts, busiest 10% got " << 100.0 * s.top_tenth_share
              << "% of selections\n    Reuse     :";
    uint64_t reused = 0;
    for (uint64_t r : s.reuse) reused += r;
    for (size_t i = 0; i < s.reuse.size() && reused; ++i) {
        if (s.reuse[i]) std::cout << " " << (1u << i) << (i + 1 < s.reuse.size() ? "" : "+") << ":" << 100.0 * ratio(s.reuse[i], reused) << "%";
    }
    std::cout << " (tokens since last use)\n";
    if (s.pressure_shrinks || s.growth_refusals) {
        std::cout << "    Pressure  : gave memory back " << s.pressure_shrinks << " times, did not grow " << s.growth_refusals << " times\n";
    }
}

std::string expertsJson(const agr::hydroxl::ExpertCacheStats& s) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4) << "{\"tokens\": " << s.tokens << ", \"hit_rate\": " << s.hitRate()
      << ", \"hits\": " << s.hits << ", \"late\": " << s.late << ", \"misses\": " << s.misses
      << ", \"prefetch_hits\": " << s.prefetch_hits << ", \"prefetch_issued\": " << s.prefetch_issued
      << ", \"prefetch_used\": " << s.prefetch_used << ", \"prefetch_unused\": " << s.prefetch_unused
      << ", \"prefetch_cancelled\": " << s.prefetch_cancelled << ", \"prediction_recall\": " << s.predictionRecall()
      << ", \"prefetch_accuracy\": " << s.prefetchAccuracy() << ", \"evictions\": " << s.evictions
      << ", \"read_mb_per_token\": " << s.readMBPerToken() << ", \"read_gb_per_s\": " << s.readGBps()
      << ", \"read_latency_ms\": " << s.readLatencyMs() << ", \"stall_ms_per_token\": " << s.perTokenMs(s.stall_ns)
      << ", \"execution_ms_per_token\": " << s.perTokenMs(s.execution_ns) << ", \"resident_bytes\": " << s.resident_bytes
      << ", \"budget_bytes\": " << s.budget_bytes << ", \"distinct_used\": " << s.distinct_used
      << ", \"pressure_shrinks\": " << s.pressure_shrinks << ", \"reuse_tokens_log2\": [";
    for (size_t i = 0; i < s.reuse.size(); ++i) o << (i ? ", " : "") << s.reuse[i];
    o << "]}";
    return o.str();
}

/// Runs the benchmark. `measured` receives the sustained decode speed of the last backend that ran.
int runBench(const HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel, double* measured = nullptr) {
    const std::string model_path = cfg.resolvePath(cmd.model.empty() ? cfg.default_model : cmd.model);
    if (!fs::exists(model_path)) {
        std::cerr << term::red() << "Model file not found: " << model_path << term::reset() << "\n";
        return 1;
    }
    const std::string prompt = cmd.prompt.empty() ? cfg.bench_prompt : cmd.prompt;
    const int n_ctx = (cmd.n_ctx > 0) ? cmd.n_ctx : cfg.bench_context_length;
    const int max_tokens = (cmd.max_tokens > 0) ? cmd.max_tokens : cfg.bench_max_tokens;
    const int warmup = (cmd.warmup >= 0) ? cmd.warmup : cfg.bench_warmup_runs;
    const int runs = (cmd.runs > 0) ? cmd.runs : cfg.bench_measured_runs;

    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    orch.reset();
    agr::orchestration::register_default_backends(orch, hw);

    std::vector<std::string> targets;
    if (cmd.all) {
        for (const auto& b : orch.backends()) {
            targets.push_back(b.backend_id);
        }
    } else {
        std::string requested = cmd.backend.empty() ? cfg.default_backend : cmd.backend;
        std::string canonical = normalizeBackendName(requested);
        if (canonical.empty()) {
            std::cerr << term::red() << "Unsupported backend '" << requested
                      << "'. Verified options: auto, metal, cpu, llama.cpp, vulkan, cuda.\n" << term::reset();
            return 1;
        }
        if (canonical == "auto") {
            std::string reason;
            canonical = chooseBackend(cfg, orch, model_path, n_ctx, reason);
            if (canonical.empty()) {
                std::cerr << term::red() << "Cannot choose a backend: " << reason << term::reset() << "\n";
                return 1;
            }
            std::cerr << term::dim() << "Chose " << canonical << ": " << reason << term::reset() << "\n";
        }
        targets.push_back(canonical);
    }

    const std::string machine = machineName();
    const ModelFacts facts = modelFacts(model_path);
    std::string targets_error;
    const Targets speed_targets = loadTargets(cfg, targets_error);
    if (!targets_error.empty()) std::cerr << "targets.json: " << targets_error << "\n";
    bool any_ok = false;
    bool first_json = true;
    std::ostringstream json_out;
    // For a backend that did not run: says whether the model is unsupported there or something else went wrong.
    const auto notRun = [&](const std::string& bid, const std::string& why) {
        const auto report = agr::compat::validateModelFile(model_path);
        const auto* v = report.verdict(bid);
        const bool unsupported = v && !v->usable;
        const char* status = unsupported ? kUnsupported : kNotBenchmarked;
        std::cerr << "  " << status << ": " << (unsupported ? v->reason : why) << "\n";
        json_out << (first_json ? "" : ",\n") << "    {\"model_name\": \"" << term::jsonEscape(facts.name) << "\", \"machine\": \""
                 << term::jsonEscape(machine) << "\", \"backend\": \"" << bid << "\", \"status\": \"" << status
                 << "\", \"reason\": \"" << term::jsonEscape(unsupported ? v->reason : why) << "\"}";
        first_json = false;
    };

    const std::string tag = timestampTag();
    fs::path out_dir(cfg.resolvePath(cfg.bench_output_dir));
    fs::path log_dir(cfg.resolvePath(cfg.bench_log_dir));
    std::error_code ec;
    fs::create_directories(out_dir, ec);
    fs::create_directories(log_dir, ec);

    json_out << std::fixed << std::setprecision(4)
             << "{\n"
             << "  \"timestamp\": \"" << tag << "\",\n"
             << "  \"model\": \"" << term::jsonEscape(model_path) << "\",\n"
             << "  \"prompt\": \"" << term::jsonEscape(cmd.new_prompts ? "(a different built-in prompt per run)" : prompt) << "\",\n"
             << "  \"prompt_mode\": \"" << (cmd.new_prompts ? "new" : "repeated") << "\",\n"
             << "  \"n_ctx\": " << n_ctx << ",\n"
             << "  \"max_tokens\": " << max_tokens << ",\n"
             << "  \"warmup_runs\": " << warmup << ",\n"
             << "  \"measured_runs\": " << runs << ",\n"
             << "  \"results\": [\n";

    for (const auto& bid : targets) {
        agr::orchestration::EngineOrchestrator::SelectionRequest sreq;
        sreq.model_path = model_path;
        sreq.forced_backend = bid;
        sreq.allow_cpu_fallback = false; // NEVER silently switch backends
        sreq.n_ctx = static_cast<size_t>(n_ctx);
        sreq.context_size_override = n_ctx;
        auto sel = orch.select_backend(sreq);
        if (sel.selected_backend != bid) {
            std::cerr << term::red() << "Backend '" << bid << "' is unavailable (" << sel.reason << ").\n"
                      << term::reset();
            notRun(bid, sel.reason);
            if (!cmd.all) return 1;
            continue;
        }

        std::string err;
        auto engine = orch.create_engine(sel, sreq, err);
        if (!engine) {
            std::cerr << term::red() << "Failed to initialize backend '" << bid << "': " << err << term::reset() << "\n";
            if (err.find("ARCH_UNSUPPORTED") != std::string::npos) explainOutdatedBuild(cfg);
            notRun(bid, err);
            if (!cmd.all) return 1;
            continue;
        }

        std::string device_name = "CPU";
        if (bid == "hydroxl_metal" || bid == "metal") {
            if (const auto* dev = hw.best_metal_gpu()) {
                device_name = dev->name;
            }
        } else if (bid == "hydroxl_vulkan") {
            device_name = "Vulkan";
        } else if (bid == "cuda") {
            device_name = "CUDA";
        }

        const auto sys_before = agr::MemoryTelemetry::captureSystem();
        if (!cmd.json) {
            std::cout << term::bold() << "\n=== HydroXL Benchmark: " << bid << " ===" << term::reset() << "\n"
                      << "  Model   : " << fs::path(model_path).filename().string() << "\n"
                      << "  Device  : " << device_name << "\n"
                      << "  Config  : n_ctx=" << n_ctx << ", max_tokens=" << max_tokens
                      << ", greedy, warmup=" << warmup << ", runs=" << runs
                      << (cmd.new_prompts ? ", new prompt every run" : ", same prompt every run") << "\n";
        }

        fs::path raw_log = log_dir / ("bench_" + bid + "_" + tag + ".log");
        std::ofstream logf(raw_log);
        std::vector<double> pp_tps, tg_tps, ttfts, ms_tok;
        uint64_t peak_rss = 0, peak_footprint = 0;
        double duration_s = 0, decode_ms = 0, decode_gpu_ms = 0;
        uint64_t gpu_ops = 0, cpu_ops = 0, fallbacks = 0;
        int fewest_tokens = 0;
        int64_t max_swap_delta = 0;
        std::string last_pressure = "UNKNOWN";
        bool gpu_used_flag = false;
        agr::hydroxl::ExpertCacheStats experts;
        agr::hydroxl::SpeculativeDecoder::Stats guesses;

        for (int r = 0; r < warmup + runs; ++r) {
            agr::orchestration::InferenceRequest ireq;
            ireq.prompt = cmd.new_prompts ? newPrompts()[static_cast<size_t>(r) % newPrompts().size()] : prompt;
            ireq.max_new_tokens = max_tokens;
            ireq.temperature = 0.0f;
            ireq.top_p = 1.0f;
            ireq.repeat_penalty = 1.0f;
            ireq.parse_special = false;
            ireq.collect_op_trace = false;
            ireq.speculate = cmd.speculate;

            const auto run_start = std::chrono::steady_clock::now();
            auto res = engine->run(ireq);
            const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
            const bool is_warm = (r >= warmup);
            if (!res.success) {
                std::cerr << term::red() << "Run failed on '" << bid << "': " << res.error << term::reset() << "\n";
                engine->shutdown();
                if (!cmd.all) return 1;
                break;
            }
            if (res.backend_used != bid) {
                std::cerr << term::red() << "Backend mismatch: requested '" << bid
                          << "' but got '" << res.backend_used << "'. Refusing silent fallback.\n" << term::reset();
                engine->shutdown();
                return 1;
            }
            gpu_used_flag = res.gpu_used;
            double mpt = (res.tokens_per_second > 0.0f) ? (1000.0 / res.tokens_per_second) : 0.0;
            auto proc = agr::MemoryTelemetry::captureProcess();
            auto sys_after = agr::MemoryTelemetry::captureSystem();
            int64_t swap_delta = static_cast<int64_t>(sys_after.swap_used_bytes) -
                                 static_cast<int64_t>(sys_before.swap_used_bytes);
            std::string pressure = agr::memoryPressureToString(sys_after.pressure);
            peak_rss = std::max(peak_rss, proc.peak_resident_rss_bytes);
            peak_footprint = std::max(peak_footprint, proc.peak_phys_footprint_bytes);
            if (logf) {
                logf << (is_warm ? "MEASURED" : "WARMUP") << " run=" << r
                     << " backend=" << res.backend_used
                     << " gpu_used=" << (res.gpu_used ? "true" : "false")
                     << " device=\"" << device_name << "\""
                     << " pp_tps=" << res.prompt_tokens_per_second
                     << " tg_tps=" << res.tokens_per_second
                     << " ttft_ms=" << res.ttft_ms
                     << " out_tok=" << res.output_tokens
                     << " rss=" << proc.peak_resident_rss_bytes
                     << " pressure=" << pressure
                     << " swap_delta=" << swap_delta << "\n";
            }
            if (!cmd.json) {
                std::cout << "  [" << (is_warm ? ("run " + std::to_string(r - warmup + 1)) : "warmup")
                          << "] prefill=" << std::fixed << std::setprecision(2) << res.prompt_tokens_per_second
                          << " tok/s | decode=" << res.tokens_per_second
                          << " tok/s | ttft=" << res.ttft_ms << " ms"
                          << " | " << res.output_tokens << " tok"
                          << " | swap_d=" << (static_cast<double>(swap_delta) / (1024.0 * 1024.0)) << " MiB"
                          << " | pressure=" << pressure << "\n";
            }
            if (is_warm) {
                if (res.transparency.expert_decode.active) accumulate(experts, res.transparency.expert_decode);
                duration_s += run_s;
                decode_ms += res.generation_ms;
                decode_gpu_ms += res.transparency.decode_gpu_hardware_ms;
                gpu_ops += res.transparency.gpu_op_calls;
                cpu_ops += res.transparency.cpu_op_calls;
                fallbacks += res.transparency.fallback_count;
                fewest_tokens = tg_tps.empty() ? res.output_tokens : std::min(fewest_tokens, res.output_tokens);
                const auto& g = res.transparency.speculation;
                guesses.steps += g.steps;
                guesses.passes += g.passes;
                guesses.guessed += g.guessed;
                guesses.accepted += g.accepted;
                guesses.rewinds += g.rewinds;
                pp_tps.push_back(res.prompt_tokens_per_second);
                tg_tps.push_back(res.tokens_per_second);
                ttfts.push_back(res.ttft_ms);
                ms_tok.push_back(mpt);
                if (pp_tps.size() == 1 || swap_delta > max_swap_delta) max_swap_delta = swap_delta;
                last_pressure = pressure;
                RuntimeSpeedSample s;
                s.timestamp = tag;
                s.model_path = model_path;
                s.backend = res.backend_used;
                s.prompt_tokens = res.prompt_tokens;
                s.output_tokens = res.output_tokens;
                s.prefill_tps = res.prompt_tokens_per_second;
                s.decode_tps = res.tokens_per_second;
                s.ttft_ms = res.ttft_ms;
                s.ms_per_token = mpt;
                s.generation_ms = res.generation_ms;
                s.rss_bytes = proc.peak_resident_rss_bytes;
                s.live_from_session = true;
                tel.record(s);
            }
        }
        engine->shutdown();

        if (tg_tps.empty()) continue;
        any_ok = true;
        auto pp_s = calcStats(pp_tps);
        auto tg_s = calcStats(tg_tps);
        auto tt_s = calcStats(ttfts);
        auto mp_s = calcStats(ms_tok);
        Measured m;
        m.sustained_tps = harmonicMean(tg_tps);
        m.peak_tps = tg_s.max;
        m.runs = static_cast<int>(tg_tps.size());
        m.fewest_tokens = fewest_tokens;
        m.new_prompts = cmd.new_prompts;
        m.experts_paged = experts.active;
        m.waiting_ms_per_token = experts.active ? experts.perTokenMs(experts.stall_ns) : 0.0;
        m.memory_bytes = sys_before.total_physical_bytes;
        ModelFacts judged = facts;
        m.memory_gbps = applyTargets(speed_targets, machine, bid, judged);
        const Verdict verdict = judge(judged, m);
        if (measured) *measured = m.sustained_tps;
        // Share of the decoding time in which the GPU was at work, from its own clock. The CPU may be working then, too.
        const double gpu_share = decode_ms > 0 ? std::min(1.0, decode_gpu_ms / decode_ms) : 0.0;
        if (max_tokens >= 32) rememberSpeed(cfg, bid, model_path, tg_s.median);

        if (!first_json) json_out << ",\n";
        first_json = false;
        json_out << "    {\n"
                 << "      \"backend\": \"" << bid << "\",\n"
                 << "      \"status\": \"" << verdict.status << "\",\n"
                 << "      \"reason\": \"" << term::jsonEscape(verdict.reason) << "\",\n"
                 << "      \"tier\": \"" << verdict.objective.tier << "\",\n"
                 << "      \"target_tps\": " << verdict.objective.target_tps << ",\n"
                 << "      \"goal_tps\": " << verdict.objective.goal_tps << ",\n"
                 << "      \"peak_above_90_tps\": " << (m.peak_tps > 90.0 ? "true" : "false") << ",\n"
                 << "      \"model_name\": \"" << term::jsonEscape(facts.name) << "\",\n"
                 << "      \"architecture\": \"" << term::jsonEscape(facts.architecture) << "\",\n"
                 << "      \"quantization\": \"" << term::jsonEscape(facts.quantization) << "\",\n"
                 << "      \"parameters\": " << facts.parameters << ",\n"
                 << "      \"model_bytes\": " << facts.size_bytes << ",\n"
                 << "      \"machine\": \"" << term::jsonEscape(machine) << "\",\n"
                 << "      \"decode_gpu_time_share\": " << gpu_share << ",\n"
                 << "      \"gpu_operations\": " << gpu_ops << ",\n"
                 << "      \"cpu_operations\": " << cpu_ops << ",\n"
                 << "      \"fallbacks\": " << fallbacks << ",\n"
                 << "      \"duration_s\": " << duration_s << ",\n"
                 << "      \"peak_footprint_bytes\": " << peak_footprint << ",\n"
                 << "      \"device_name\": \"" << term::jsonEscape(device_name) << "\",\n"
                 << "      \"gpu_used\": " << (gpu_used_flag ? "true" : "false") << ",\n"
                 << "      \"prefill_tps_median\": " << pp_s.median << ",\n"
                 << "      \"prefill_tps_mean\": " << pp_s.mean << ",\n"
                 << "      \"decode_tps_median\": " << tg_s.median << ",\n"
                 << "      \"decode_tps_mean\": " << tg_s.mean << ",\n"
                 << "      \"decode_tps_harmonic_mean\": " << harmonicMean(tg_tps) << ",\n"
                 << "      \"decode_tps_stddev\": " << tg_s.stddev << ",\n"
                 << "      \"decode_tps_min\": " << tg_s.min << ",\n"
                 << "      \"decode_tps_max\": " << tg_s.max << ",\n"
                 << "      \"ttft_ms_median\": " << tt_s.median << ",\n"
                 << "      \"ms_per_token_median\": " << mp_s.median << ",\n"
                 << "      \"peak_rss_bytes\": " << peak_rss << ",\n"
                 << "      \"memory_pressure\": \"" << last_pressure << "\",\n"
                 << "      \"swap_delta_bytes\": " << max_swap_delta << ",\n"
                 << (experts.active ? "      \"experts\": " + expertsJson(experts) + ",\n" : std::string())
                 << "      \"speculation\": {\"enabled\": " << (guesses.steps > 0 ? "true" : "false") << ", \"tokens\": " << guesses.steps
                 << ", \"passes\": " << guesses.passes << ", \"guessed\": " << guesses.guessed << ", \"accepted\": " << guesses.accepted
                 << ", \"rewinds\": " << guesses.rewinds << "},\n"
                 << "      \"raw_log\": \"" << term::jsonEscape(raw_log.string()) << "\"\n"
                 << "    }";

        if (!cmd.json) {
            std::cout << term::green() << std::fixed << std::setprecision(2)
                      << "  Summary (" << bid << " | " << device_name
                      << " | gpu_used=" << (gpu_used_flag ? "true" : "false") << "): "
                      << "decode median=" << tg_s.median
                      << " tok/s (mean=" << tg_s.mean << " ± " << tg_s.stddev
                      << ", min=" << tg_s.min << ", max=" << tg_s.max << ", harmonic " << harmonicMean(tg_tps) << ")"
                      << " | prefill median=" << pp_s.median << " tok/s"
                      << " | ttft median=" << tt_s.median << " ms"
                      << " | peak RSS=" << term::formatBytes(peak_rss)
                      << " | pressure=" << last_pressure
                      << " | swap_d=" << (static_cast<double>(max_swap_delta) / (1024.0 * 1024.0)) << " MiB"
                      << term::reset() << "\n";
            std::cout << std::setprecision(1) << "  Model     : " << facts.architecture << ", " << facts.quantization << ", "
                      << static_cast<double>(facts.parameters) / 1e9 << "B parameters, " << term::formatBytes(facts.size_bytes) << "\n"
                      << "  Ran on    : " << (gpu_used_flag ? "GPU at work " + std::to_string(static_cast<int>(100.0 * gpu_share + 0.5)) + "% of decoding" +
                                                                  (experts.active ? " (waiting for experts included)" : "")
                                                            : std::string("CPU only"));
            if (fallbacks) std::cout << ", " << fallbacks << " fallbacks";
            std::cout << "; " << duration_s << " s in total\n"
                      << "  Objective : " << verdict.status << " - " << verdict.objective.tier << ", at least "
                      << std::setprecision(0) << verdict.objective.target_tps << " tok/s: " << verdict.reason << "\n" << std::setprecision(2);
            if (experts.active) printExperts(experts);
            if (cmd.speculate && guesses.steps == 0) {
                std::cout << "  Guessing  : not available for this model on this backend\n";
            } else if (cmd.speculate) {
                std::cout << "  Guessing  : " << guesses.accepted << " of " << guesses.steps << " tokens came from "
                          << guesses.passes << " checking passes (" << guesses.guessed << " guessed, " << guesses.rewinds << " passes undone in part)\n";
            }
            std::cout << "  Raw log: " << raw_log.string() << "\n";
        }
    }

    json_out << "\n  ]\n}\n";
    fs::path json_file = out_dir / ("hydroxl_bench_" + tag + ".json");
    {
        std::ofstream jf(json_file);
        if (jf) jf << json_out.str();
    }
    if (cmd.json) {
        std::cout << json_out.str();
    } else if (any_ok) {
        std::cout << "\nSaved JSON: " << json_file.string() << "\n";
    }
    return any_ok ? 0 : 1;
}

/// Prompt speed and decode speed as llama-bench measures them: random tokens, also while decoding, and an empty
/// context. Compared with llama-bench itself where that was measured on this machine.
int runStandardBench(const HydroXLConfig& cfg, const ParsedCommand& cmd) {
    const std::string model_path = cfg.resolvePath(cmd.model.empty() ? cfg.default_model : cmd.model);
    agr::hydroxl::GGUFLoader gguf;
    if (!gguf.open(model_path)) {
        std::cerr << term::red() << model_path << ": " << gguf.lastError() << term::reset() << "\n";
        return 1;
    }
    const size_t vocab = std::max<size_t>(1, gguf.kvStringArray("tokenizer.ggml.tokens").size());
    const std::string backend = normalizeBackendName(cmd.backend.empty() ? cfg.default_backend : cmd.backend);
    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    auto& orch = agr::orchestration::EngineOrchestrator::instance();
    orch.reset();
    agr::orchestration::register_default_backends(orch, hw);
    agr::orchestration::EngineOrchestrator::SelectionRequest req;
    req.model_path = model_path;
    req.forced_backend = backend;
    req.allow_cpu_fallback = false;
    req.n_ctx = 2048;
    req.context_size_override = 2048;
    const auto sel = orch.select_backend(req);
    std::string err = sel.reason;
    auto engine = sel.selected_backend == backend && !backend.empty() ? orch.create_engine(sel, req, err) : nullptr;
    if (!engine) {
        std::cerr << term::red() << "Cannot run on '" << backend << "': " << err << term::reset() << "\n";
        return 1;
    }

    const std::string machine = machineName(), name = fs::path(model_path).filename().string(), tag = timestampTag();
    Reference ref;
    {
        std::ifstream f(fs::path(cfg.resolvePath(cfg.bench_output_dir)) / "llama_cpp_reference.json");
        std::stringstream text;
        text << f.rdbuf();
        std::string error;
        if (f) {
            for (const auto& r : parseReferences(text.str(), error)) {
                if (r.model == name && r.machine == machine) ref = r;
            }
            if (!error.empty()) std::cerr << "llama_cpp_reference.json: " << error << "\n";
        }
    }
    const int runs = cmd.runs > 0 ? cmd.runs : 3;
    std::ostringstream json;
    json << std::fixed << std::setprecision(3) << "{\n  \"timestamp\": \"" << tag << "\",\n  \"kind\": \"standard\",\n  \"model_name\": \""
         << term::jsonEscape(name) << "\",\n  \"machine\": \"" << term::jsonEscape(machine) << "\",\n  \"backend\": \"" << backend
         << "\",\n  \"runs\": " << runs << ",\n  \"tests\": [";
    std::ostringstream table;
    table << std::fixed << std::setprecision(1);
    std::mt19937 rng(1);
    bool first = true;
    for (const auto& [prompt, decode] : std::vector<std::pair<int, int>>{{32, 0}, {128, 0}, {512, 0}, {1024, 0}, {0, 128}}) {
        const std::string test = decode ? "tg" + std::to_string(decode) : "pp" + std::to_string(prompt);
        std::vector<double> tps;
        for (int r = -1; r < runs; ++r) {  // the first one warms up, as in llama-bench
            agr::orchestration::InferenceRequest ireq;
            for (int i = 0; i < std::max(1, prompt); ++i) ireq.prompt_token_ids.push_back(static_cast<int>(rng() % vocab));
            ireq.max_new_tokens = std::max(1, decode);
            for (int i = 0; i < ireq.max_new_tokens; ++i) ireq.feed_token_ids.push_back(static_cast<int>(rng() % vocab));
            const auto res = engine->run(ireq);
            if (!res.success || res.backend_used != backend || (decode && res.output_tokens != decode) ||
                (prompt && res.prompt_tokens != prompt)) {
                std::cerr << term::red() << test << " failed: " << res.error << term::reset() << "\n";
                engine->shutdown();
                return 1;
            }
            if (r >= 0) tps.push_back(decode ? res.tokens_per_second : res.prompt_tokens_per_second);
        }
        const Stats s = calcStats(tps);
        const auto other = ref.tests.find(test);
        table << "  " << std::left << std::setw(8) << test << std::right << std::setw(9) << s.mean << " ± " << std::setw(5) << s.stddev;
        if (other != ref.tests.end()) table << std::setw(12) << other->second << std::setw(9) << std::setprecision(2) << s.mean / other->second << "x" << std::setprecision(1);
        else table << std::setw(12) << "-";
        table << "\n";
        json << (first ? "" : ",") << "\n    {\"test\": \"" << test << "\", \"tps_mean\": " << s.mean << ", \"tps_stddev\": " << s.stddev;
        if (other != ref.tests.end()) json << ", \"llama_cpp_tps\": " << other->second << ", \"ratio\": " << s.mean / other->second;
        json << "}";
        first = false;
    }
    engine->shutdown();
    json << "\n  ]\n}\n";
    std::error_code ec;
    const fs::path dir(cfg.resolvePath(cfg.bench_output_dir));
    fs::create_directories(dir, ec);
    std::ofstream(dir / ("hydroxl_standard_" + tag + ".json")) << json.str();
    if (cmd.json) std::cout << json.str();
    else std::cout << term::bold() << name << " on " << backend << term::reset() << " (" << machine << ")\n"
                   << "  test    HydroXL tok/s    llama.cpp" << (ref.version.empty() ? " (not measured here)" : " (" + ref.version + ")") << "\n" << table.str();
    return 0;
}

/// Repeats the measurements in `baselines.json` that were made on this machine. Returns 3 on a regression.
int runRegressionCheck(const HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel) {
    const fs::path file = fs::path(cfg.resolvePath(cfg.bench_output_dir)) / "baselines.json";
    std::ifstream f(file);
    std::stringstream text;
    text << f.rdbuf();
    std::string error = f ? "" : "cannot be read";
    const auto baselines = f ? parseBaselines(text.str(), error) : std::vector<Baseline>{};
    if (!error.empty()) {
        std::cerr << term::red() << file.string() << ": " << error << term::reset() << "\n";
        return 1;
    }
    agr::orchestration::HardwareDetector::instance().detect();
    const std::string machine = machineName();
    const auto models = scanModels(cfg);
    std::ostringstream summary;
    summary << std::fixed << std::setprecision(1);
    int regressions = 0, failures = 0, compared = 0;
    for (const auto& b : baselines) {
        if (!cmd.model.empty() && fs::path(cmd.model).filename().string() != b.model) continue;
        if (!cmd.backend.empty() && normalizeBackendName(cmd.backend) != b.backend) continue;
        summary << "  " << b.model << ", " << b.backend << ", " << b.prompt_mode << " prompts, " << b.max_tokens << " tokens: ";
        const auto model = std::find_if(models.begin(), models.end(), [&](const DiscoveredModel& m) { return m.filename == b.model; });
        if (b.machine != machine || model == models.end()) {
            summary << kNotBenchmarked << " (" << (b.machine != machine ? "measured on " + b.machine : std::string("model not found")) << ")\n";
            continue;
        }
        ParsedCommand one = cmd;
        one.all = one.json = one.speculate = false;
        one.model = model->path;
        one.backend = b.backend;
        one.new_prompts = b.prompt_mode == "new";
        one.prompt = "";
        one.max_tokens = b.max_tokens;
        one.runs = b.runs;
        one.warmup = 1;
        one.n_ctx = 2048;
        double tps = 0;
        if (runBench(cfg, one, tel, &tps) != 0 || tps <= 0) {
            ++failures;
            summary << "FAILED\n";
            continue;
        }
        ++compared;
        const double change = tps / b.decode_tps - 1.0;
        const bool worse = change < -kRegressionTolerance;
        regressions += worse;
        summary << tps << " tok/s, baseline " << b.decode_tps << " (" << std::showpos << 100.0 * change << std::noshowpos << "%) "
                << (worse ? "REGRESSION" : "ok") << "\n";
    }
    std::cout << "\nRegression check (" << machine << ", tolerance " << static_cast<int>(100 * kRegressionTolerance) << "%)\n" << summary.str();
    if (failures) return 1;
    if (regressions) return 3;
    if (compared == 0) std::cout << "  Nothing was compared.\n";
    return compared ? 0 : 1;
}

} // namespace

int runBenchCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel) {
    if (cmd.report) return runPerformanceReport(cfg, cmd.json, std::cout);
    if (cmd.standard) return runStandardBench(cfg, cmd);
    if (cmd.check) return runRegressionCheck(cfg, cmd, tel);
    return runBench(cfg, cmd, tel);
}

} // namespace hydroxl_cli
