// apps/hydroxl-cli/src/chat.cpp
// Full interactive HydroXL terminal chat session with streaming, live throughput
// footer, multiline input, graceful Ctrl+C cancellation, conversation history
// management, strict no-silent-fallback backend handling, and all slash commands.
#include "chat.h"
#include "backend_choice.h"
#include "benchmark.h"
#include "commands.h"
#include "selector.h"
#include "terminal.h"
#include "update.h"

#include "generation/Calculator.h"
#include "generation/ConversationManager.h"
#include "generation/LoopGuard.h"
#include "generation/MathText.h"
#include "generation/ModelChatAdapter.h"
#include "hardware/MemoryTelemetry.h"
#include "orchestration/EngineOrchestrator.h"
#include "orchestration/HardwareDetector.h"
#include "orchestration/OrchestratorInit.h"
#include "orchestration/ResponseGenerator.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

std::atomic<bool> g_sigint_requested{false};
std::atomic<bool> g_generating{false};
std::atomic<bool> g_cancel_active{false};

void handleSigint(int) {
    if (g_generating.load(std::memory_order_acquire)) {
        g_cancel_active.store(true, std::memory_order_release);
    } else {
        g_sigint_requested.store(true, std::memory_order_release);
    }
}

using agr::generation::ChatMessage;

std::string nowTag() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

agr::generation::ConversationConfig makeConvConfig(const HydroXLConfig& cfg, int n_ctx) {
    agr::generation::ConversationConfig cc;
    cc.context_tokens = n_ctx;
    cc.safety_margin_tokens = 64;
    cc.custom_system_prompt = cfg.system_prompt;
    cc.include_runtime_identity = cfg.runtime_identity;
    return cc;
}

agr::generation::ModelChatProfile detectProfileForRuntime(const DiscoveredModel& meta,
                                                          const std::string& mode) {
    return agr::generation::detectModelChatProfile(meta.architecture, meta.chat_template, mode);
}

bool readPromptInput(std::string& out) {
    out.clear();
    std::string line;
    if (!std::getline(std::cin, line)) return false;

    // Triple-quote multiline block
    if (line.rfind("\"\"\"", 0) == 0) {
        std::string buf = line.substr(3);
        auto end_pos = buf.find("\"\"\"");
        if (end_pos != std::string::npos) {
            out = buf.substr(0, end_pos);
            return true;
        }
        while (std::getline(std::cin, line)) {
            end_pos = line.find("\"\"\"");
            if (end_pos != std::string::npos) {
                buf += "\n" + line.substr(0, end_pos);
                break;
            }
            buf += "\n" + line;
        }
        out = buf;
        return true;
    }

    // Backslash continuation
    out = line;
    while (!out.empty() && out.back() == '\\') {
        out.pop_back();
        std::cout << term::dim() << "... " << term::reset() << std::flush;
        if (!std::getline(std::cin, line)) break;
        out += "\n" + line;
    }
    return true;
}

bool saveHistory(const std::string& path, const std::vector<ChatMessage>& history, std::string& err) {
    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p);
    if (!out) {
        err = "Failed to open file for writing: " + path;
        return false;
    }
    for (const auto& m : history) {
        out << "[" << m.role << "]\n" << m.content << "\n<<END>>\n";
    }
    return out.good();
}

bool loadHistory(const std::string& path, std::vector<ChatMessage>& history, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "Failed to open history file: " + path;
        return false;
    }
    std::vector<ChatMessage> loaded;
    std::string line, role, content;
    bool in_msg = false;
    while (std::getline(in, line)) {
        if (!in_msg && (line == "[user]" || line == "[assistant]")) {
            role = line.substr(1, line.size() - 2);
            content.clear();
            in_msg = true;
        } else if (in_msg && line == "<<END>>") {
            loaded.push_back({role, content});
            in_msg = false;
        } else if (in_msg) {
            if (!content.empty()) content.push_back('\n');
            content += line;
        }
    }
    history = std::move(loaded);
    return true;
}

std::string resolveBackendDeviceName(const std::string& bid) {
    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    if (bid == "hydroxl_metal" || bid == "metal") {
        if (const auto* d = hw.best_metal_gpu()) return d->name;
        return "Metal GPU";
    }
    if (bid == "hydroxl_vulkan") {
        if (const auto* d = hw.best_vulkan_gpu()) return d->name;
        return "Vulkan GPU";
    }
    if (bid == "cuda") {
        if (const auto* d = hw.best_cuda_gpu()) return d->name;
        return "CUDA GPU";
    }
    for (const auto& d : hw.devices()) {
        if (d.api_support & static_cast<uint32_t>(agr::orchestration::DeviceInfo::APISupport::CPU)) {
            return d.name;
        }
    }
    return "CPU";
}

/// Last stage before the terminal: renders formulas and checks each finished line's arithmetic.
class AnswerPrinter {
public:
    explicit AnswerPrinter(bool enabled)
        : enabled_(enabled),
          math_([this](const std::string& t) { print(t); }, term::isTty() ? term::bold() : "", term::isTty() ? term::reset() : "") {}

    void feed(const std::string& text) {
        if (enabled_) math_.feed(text);
        else std::cout << text << std::flush;
    }
    /// Shows what the formula renderer still holds back, before something else is printed.
    void flush() {
        if (enabled_) math_.finish();
    }
    void finish() {
        if (!enabled_) return;
        math_.finish();
        checkLine();
    }

private:
    void print(const std::string& t) {
        size_t a = 0;
        for (size_t nl; (nl = t.find('\n', a)) != std::string::npos; a = nl + 1) {
            std::cout << t.substr(a, nl - a);
            line_ += t.substr(a, nl - a);
            checkLine();
            std::cout << "\n";
        }
        std::cout << t.substr(a) << std::flush;
        line_ += t.substr(a);
    }
    void checkLine() {
        std::string plain;
        for (size_t i = 0; i < line_.size(); ++i) {
            if (line_[i] == '\x1b') {  // terminal style codes end with a letter
                while (i < line_.size() && !std::isalpha(static_cast<unsigned char>(line_[i]))) ++i;
            } else {
                plain += line_[i];
            }
        }
        line_.clear();
        if (plain.rfind("```", 0) == 0) { code_ = !code_; return; }
        if (code_) return;
        for (const auto& fix : agr::generation::checkEquations(plain)) {
            std::cout << "\n" << term::yellow() << "  ↳ corrected: " << fix << term::reset();
        }
    }

    bool enabled_, code_ = false;
    std::string line_;
    agr::generation::MathTextStream math_;
};

struct ActiveRuntime {
    const HydroXLConfig& cfg;
    std::shared_ptr<agr::orchestration::IInferenceEngine> engine;
    std::string model_path;
    std::string backend_id;
    std::string device_name;
    DiscoveredModel meta;
    int n_ctx = 0;  ///< What the engine really has

    void unload() {
        if (engine) {
            engine->shutdown();
            engine.reset();
        }
    }

    /// `ctx_len` 0: as much as the model and the memory allow
    bool load(const std::string& mpath, const std::string& requested_backend,
              int ctx_len, std::string& err) {
        unload();
        std::string canonical = normalizeBackendName(requested_backend);
        if (canonical.empty()) {
            err = "Unsupported backend '" + requested_backend +
                  "'. Valid options: auto, metal, cpu, llama.cpp, vulkan, cuda.";
            return false;
        }
        DiscoveredModel dm = inspectGgufModel(mpath);
        if (!dm.accessible) {
            err = "Model not accessible: " + mpath + " (" + dm.error + ")";
            return false;
        }
        if (!dm.valid_gguf) {
            err = "Invalid GGUF model: " + mpath + " (" + dm.error + ")";
            return false;
        }

        auto& hw = agr::orchestration::HardwareDetector::instance();
        hw.detect();
        auto& orch = agr::orchestration::EngineOrchestrator::instance();
        orch.reset();
        agr::orchestration::register_default_backends(orch, hw);

        if (canonical == "auto") {
            std::string reason;
            canonical = chooseBackend(cfg, orch, mpath, ctx_len > 0 ? ctx_len : kSmallestContext, reason);
            if (canonical.empty()) {
                err = "Cannot choose a backend: " + reason;
                return false;
            }
            std::cout << term::dim() << "Chose " << canonical << ": " << reason << term::reset() << "\n";
        }

        if (ctx_len <= 0) ctx_len = automaticContext(mpath, canonical);

        agr::orchestration::EngineOrchestrator::SelectionRequest sreq;
        sreq.model_path = mpath;
        sreq.forced_backend = canonical;
        sreq.allow_cpu_fallback = false; // Strict: never silently switch backend!
        sreq.n_ctx = static_cast<size_t>(ctx_len);
        sreq.context_size_override = ctx_len;

        auto sel = orch.select_backend(sreq);
        if (sel.selected_backend != canonical) {
            err = "Backend '" + canonical + "' is unavailable (" + sel.reason +
                  "). Use '/backend cpu' or '/backend metal' to switch explicitly.";
            return false;
        }

        std::cout << term::dim() << "Loading " << modelDisplayName(mpath) << " on " << canonical
                  << "..." << term::reset() << std::flush;
        auto eng = orch.create_engine(sel, sreq, err);
        std::cout << "\r" << std::string(72, ' ') << "\r" << std::flush;
        if (!eng) {
            err = "Failed to initialize '" + canonical + "': " + err;
            return false;
        }

        // Only the chosen model may answer, by the engine's own account of what it has loaded.
        const std::string loaded = eng->loaded_model_path();
        std::error_code ec;
        if (loaded.empty() || !fs::equivalent(loaded, mpath, ec) || ec) {
            err = "The engine should have loaded " + mpath + " but reports '" + loaded + "'.";
            eng->shutdown();
            return false;
        }

        engine = std::move(eng);
        model_path = mpath;
        backend_id = engine->backend_id();
        device_name = resolveBackendDeviceName(backend_id);
        meta = std::move(dm);
        n_ctx = engine->context_size() > 0 ? engine->context_size() : ctx_len;
        return true;
    }
};

} // namespace

int runChatSession(HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel) {
    InstalledModel chosen;
    const Choice choice = chooseModel(cfg, cmd, "chat with", chosen);
    if (choice != Choice::SELECTED) return choice == Choice::CANCELLED ? kCancelled : 1;
    std::string model_path = chosen.file.path;
    std::string backend_req = cmd.backend.empty() ? cfg.default_backend : cmd.backend;
    const int n_ctx = (cmd.n_ctx >= 0) ? cmd.n_ctx : cfg.context_length;
    const int max_tokens = (cmd.max_tokens != 0) ? cmd.max_tokens : cfg.max_tokens;
    float temperature = (cmd.temperature >= 0.0f) ? cmd.temperature : cfg.temperature;

    ActiveRuntime rt{cfg, nullptr, "", "", "", {}, 0};
    std::string err;
    if (!rt.load(model_path, backend_req, n_ctx, err)) {
        std::cerr << term::red() << "Error: " << err << term::reset() << "\n";
        if (err.find("ARCH_UNSUPPORTED") != std::string::npos) explainOutdatedBuild(cfg);
        const std::string usable = chosen.usableBackends();
        if (!usable.empty()) std::cerr << chosen.name << " runs on: " << usable << ". Choose one with --backend.\n";
        return 1;
    }

    tel.setActive(rt.model_path, rt.backend_id, rt.device_name, rt.n_ctx, cfg.threads, 0, 0);

    std::string model_label = modelDisplayName(rt.model_path) + " (";
    if (rt.meta.quantization != "N/A") model_label += rt.meta.quantization + ", ";
    model_label += term::formatBytes(rt.meta.size_bytes) + (rt.meta.parts > 1 ? " in " + std::to_string(rt.meta.parts) + " files)" : ")");
    term::printBanner(model_label, rt.backend_id, rt.device_name, "Ready");
    std::cout << term::dim() << "Type /help for commands, /exit to quit.\n\n" << term::reset();

    auto prev_sigint = std::signal(SIGINT, handleSigint);
    agr::generation::ModelChatProfile profile = detectProfileForRuntime(rt.meta, cfg.chat_mode);
    agr::generation::ConversationManager conv(profile, makeConvConfig(cfg, rt.n_ctx));
    int total_ctx_used = 0;
    uint32_t turn_counter = 0;
    std::string last_reply = "none yet";

    while (true) {
        g_sigint_requested.store(false, std::memory_order_release);
        std::cout << term::bold() << "You: " << term::reset() << std::flush;

        std::string input;
        if (!readPromptInput(input)) {
            std::cout << "\n";
            break;
        }
        if (g_sigint_requested.load(std::memory_order_acquire)) {
            std::cout << "\n";
            if (input.empty()) break;
            continue;
        }

        // Trim leading/trailing whitespace
        size_t s0 = input.find_first_not_of(" \t\r\n");
        if (s0 == std::string::npos) continue;
        size_t s1 = input.find_last_not_of(" \t\r\n");
        input = input.substr(s0, s1 - s0 + 1);

        // Slash command handling — NEVER sent to model as a prompt
        SlashCommand sc = parseSlashCommand(input);
        if (sc.is_slash) {
            if (sc.name == "/exit" || sc.name == "/quit") {
                std::cout << term::dim() << "Goodbye.\n" << term::reset();
                break;
            } else if (sc.name == "/help") {
                printChatHelp();
            } else if (sc.name == "/clear") {
                term::clearScreen();
            } else if (sc.name == "/reset") {
                conv.reset();
                rt.engine->reset_kv_cache();
                total_ctx_used = 0;
                tel.active_ctx_used = 0;
                std::cout << term::green() << "Conversation history and context reset.\n" << term::reset();
            } else if (sc.name == "/version") {
                std::cout << "hydroxl " << HYDROXL_CLI_VERSION
                          << " (HeteroAccel commit " << HYDROXL_GIT_COMMIT << ")\n";
            } else if (sc.name == "/info") {
                std::cout << term::bold() << "Runtime Info" << term::reset() << "\n"
                          << "  Model       : " << rt.model_path << "\n"
                          << "  Arch / Quant: " << rt.meta.architecture << " / " << rt.meta.quantization << "\n"
                          << "  Chat Format : " << profile.format_name
                          << " (mode=" << cfg.chat_mode
                          << ", think=" << (cfg.think ? "on" : "off")
                          << ", kv_reuse=" << (cfg.reuse_kv_prefix ? "on" : "off") << ")\n"
                          << "  Backend     : " << rt.backend_id << "\n"
                          << "  Device      : " << rt.device_name << "\n"
                          << "  Context     : " << total_ctx_used << " / " << rt.n_ctx << "\n"
                          << "  Sampling    : max_tokens=" << max_tokens
                          << " | temp=" << temperature
                          << " | top_p=" << cfg.top_p
                          << " | top_k=" << cfg.top_k
                          << " | repeat_penalty=" << cfg.repeat_penalty << "\n";
            } else if (sc.name == "/status") {
                ParsedCommand p; p.command = "memory";
                std::cout << "Status: " << (tel.busy ? "BUSY" : "READY")
                          << " | Backend: " << rt.backend_id
                          << " | Device: " << rt.device_name << "\n";
                runMemoryCommand(cfg, p, tel);
            } else if (sc.name == "/bench") {
                ParsedCommand bp;
                bp.command = "bench";
                bp.model = rt.model_path;
                bp.backend = backendArgument(rt.backend_id);
                bp.runs = 3;
                bp.warmup = 1;
                for (size_t i = 0; i < sc.args.size(); ++i) {
                    if (sc.args[i] == "--runs" && i + 1 < sc.args.size()) {
                        try { bp.runs = std::stoi(sc.args[++i]); } catch (...) {}
                    } else if (sc.args[i] == "--warmup" && i + 1 < sc.args.size()) {
                        try { bp.warmup = std::stoi(sc.args[++i]); } catch (...) {}
                    }
                }
                // Release active model first to avoid doubling 16.46 GB on 24 GB unified RAM!
                rt.unload();
                runBenchCommand(cfg, bp, tel);
                std::string rerr;
                if (!rt.load(model_path, backendArgument(rt.backend_id), n_ctx, rerr)) {
                    std::cerr << term::red() << "Reload failed: " << rerr << term::reset() << "\n";
                    return 1;
                }
            } else if (sc.name == "/models") {
                ParsedCommand p; p.command = "models";
                if (!sc.args.empty()) p.subcommand = sc.args[0];
                runModelsCommand(cfg, p, tel);
            } else if (sc.name == "/model") {
                if (sc.args.empty()) {
                    std::cout << "Active model: " << rt.model_path << "\n";
                } else if (sc.args[0] == "inspect") {
                    ParsedCommand p; p.command = "models"; p.subcommand = "inspect";
                    p.positional.push_back(sc.args.size() > 1 ? cfg.resolvePath(sc.args[1]) : rt.model_path);
                    runModelsCommand(cfg, p, tel);
                } else {
                    // "/model switch", "/model switch NAME" or "/model NAME"; names and paths may contain spaces.
                    ParsedCommand want;
                    want.command = "chat";
                    want.backend = backendArgument(rt.backend_id);
                    want.n_ctx = n_ctx;
                    want.model = sc.raw_arg;
                    if (sc.args[0] == "switch") {
                        const size_t at = sc.raw_arg.find_first_not_of(" \t", std::string("switch").size());
                        want.model = at == std::string::npos ? "" : sc.raw_arg.substr(at);
                    }
                    InstalledModel next;
                    if (chooseModel(cfg, want, "switch to", next) != Choice::SELECTED) continue;
                    const std::string resolved = next.file.path, previous = rt.model_path;
                    std::string lerr;
                    if (rt.load(resolved, want.backend, want.n_ctx, lerr)) {
                        model_path = resolved;
                        profile = detectProfileForRuntime(rt.meta, cfg.chat_mode);
                        conv.setProfile(profile);
                        conv.setConfig(makeConvConfig(cfg, rt.n_ctx));
                        conv.reset();
                        total_ctx_used = 0;
                        tel.setActive(rt.model_path, rt.backend_id, rt.device_name, rt.n_ctx, cfg.threads, 0, 0);
                        std::cout << term::green() << "Switched model to " << modelDisplayName(rt.model_path)
                                  << " (format=" << profile.format_name << ")" << term::reset() << "\n";
                    } else {
                        std::cerr << term::red() << lerr << term::reset() << "\n";
                        // The old model had to make room first. Without one there is nobody to chat with.
                        if (!rt.load(previous, want.backend, want.n_ctx, lerr)) {
                            std::cerr << term::red() << "The previous model could not be loaded again: " << lerr << term::reset() << "\n";
                            return 1;
                        }
                        std::cerr << "Continuing with " << modelDisplayName(previous) << ".\n";
                    }
                }
            } else if (sc.name == "/backend") {
                if (sc.args.empty()) {
                    std::cout << "Active backend: " << rt.backend_id << " (" << rt.device_name << ")\n";
                } else {
                    std::string next_b = sc.args[0];
                    std::string prev_b = rt.backend_id;
                    std::string lerr;
                    if (rt.load(rt.model_path, next_b, n_ctx, lerr)) {
                        profile = detectProfileForRuntime(rt.meta, cfg.chat_mode);
                        conv.setProfile(profile);
                        tel.setActive(rt.model_path, rt.backend_id, rt.device_name, rt.n_ctx, cfg.threads, total_ctx_used, 0);
                        std::cout << term::green() << "Switched backend: " << prev_b << " -> " << rt.backend_id << term::reset() << "\n";
                    } else {
                        std::cerr << term::red() << lerr << term::reset() << "\n";
                        // Restore previous backend cleanly if available
                        std::string dummy;
                        if (!rt.load(model_path, backendArgument(prev_b), n_ctx, dummy)) {
                            std::cerr << term::red() << "The previous backend could not be started again: " << dummy << term::reset() << "\n";
                            return 1;
                        }
                    }
                }
            } else if (sc.name == "/history") {
                const auto& hist = conv.history();
                if (hist.empty()) {
                    std::cout << "Conversation history is empty.\n";
                } else {
                    for (size_t i = 0; i < hist.size(); ++i) {
                        std::cout << term::bold() << "[" << (i + 1) << " " << hist[i].role << "] "
                                  << term::reset() << hist[i].content << "\n";
                    }
                }
            } else if (sc.name == "/save") {
                if (sc.raw_arg.empty()) {
                    std::cerr << "Usage: /save <filename>\n";
                } else {
                    std::string serr;
                    if (saveHistory(cfg.resolvePath(sc.raw_arg), conv.history(), serr)) {
                        std::cout << term::green() << "Saved " << conv.history().size() << " messages to " << sc.raw_arg << term::reset() << "\n";
                    } else {
                        std::cerr << term::red() << serr << term::reset() << "\n";
                    }
                }
            } else if (sc.name == "/load") {
                if (sc.raw_arg.empty()) {
                    std::cerr << "Usage: /load <filename>\n";
                } else {
                    std::string lerr;
                    std::vector<ChatMessage> loaded;
                    if (loadHistory(cfg.resolvePath(sc.raw_arg), loaded, lerr)) {
                        conv.setHistory(loaded);
                        rt.engine->reset_kv_cache();
                        total_ctx_used = 0;
                        std::cout << term::green() << "Loaded " << loaded.size() << " messages from " << sc.raw_arg << term::reset() << "\n";
                    } else {
                        std::cerr << term::red() << lerr << term::reset() << "\n";
                    }
                }
            } else if (sc.name == "/think") {
                if (sc.args.empty()) {
                    std::cout << "Thinking output: " << (cfg.think ? "on" : "off")
                              << " (model supports thinking: " << (profile.supports_thinking ? "yes" : "no") << ")\n";
                } else if (sc.args[0] == "on" || sc.args[0] == "true" || sc.args[0] == "1") {
                    cfg.think = true;
                    rt.engine->reset_kv_cache();
                    std::cout << term::green() << "Thinking output enabled.\n" << term::reset();
                } else if (sc.args[0] == "off" || sc.args[0] == "false" || sc.args[0] == "0") {
                    cfg.think = false;
                    rt.engine->reset_kv_cache();
                    std::cout << term::green() << "Thinking output hidden.\n" << term::reset();
                } else {
                    std::cerr << "Usage: /think [on|off]\n";
                }
            } else if (sc.name == "/mode") {
                if (sc.args.empty()) {
                    std::cout << "Chat mode: " << cfg.chat_mode << " (active format: " << profile.format_name << ")\n";
                } else if (sc.args[0] == "auto" || sc.args[0] == "chat" || sc.args[0] == "raw") {
                    cfg.chat_mode = sc.args[0];
                    profile = detectProfileForRuntime(rt.meta, cfg.chat_mode);
                    conv.setProfile(profile);
                    rt.engine->reset_kv_cache();
                    std::cout << term::green() << "Chat mode set to '" << cfg.chat_mode
                              << "' (active format: " << profile.format_name << ").\n" << term::reset();
                } else {
                    std::cerr << "Usage: /mode [auto|chat|raw]\n";
                }
            } else if (sc.name == "/system") {
                if (sc.raw_arg.empty() || sc.raw_arg == "show") {
                    std::cout << "Effective system prompt:\n" << conv.effectiveSystemPrompt() << "\n";
                } else if (sc.raw_arg == "reset") {
                    cfg.system_prompt.clear();
                    conv.setCustomSystemPrompt("");
                    rt.engine->reset_kv_cache();
                    std::cout << term::green() << "System prompt reset to default.\n" << term::reset();
                } else {
                    cfg.system_prompt = sc.raw_arg;
                    conv.setCustomSystemPrompt(cfg.system_prompt);
                    rt.engine->reset_kv_cache();
                    std::cout << term::green() << "System prompt updated.\n" << term::reset();
                }
            } else if (sc.name == "/speed") {
                ParsedCommand p; p.command = "speed";
                if (!sc.args.empty()) p.subcommand = sc.args[0];
                runSpeedCommand(cfg, p, tel);
            } else if (sc.name == "/perf") {
                ParsedCommand p; p.command = "perf";
                runPerfCommand(cfg, p, tel);
            } else if (sc.name == "/latency") {
                ParsedCommand p; p.command = "latency";
                runLatencyCommand(cfg, p, tel);
            } else if (sc.name == "/telemetry") {
                ParsedCommand p; p.command = "telemetry";
                runTelemetryCommand(cfg, p, tel);
            } else if (sc.name == "/device" || sc.name == "/devices") {
                ParsedCommand p; p.command = "devices";
                if (!sc.args.empty()) p.subcommand = sc.args[0];
                if (p.subcommand == "bandwidth") p.bandwidth = true;
                else if (p.subcommand == "detail") p.detail = true;
                else if (p.subcommand == "memory") p.memory = true;
                else if (p.subcommand == "backends") p.backends = true;
                runDevicesCommand(cfg, p);
            } else if (sc.name == "/memory") {
                ParsedCommand p; p.command = "memory";
                if (!sc.args.empty() && sc.args[0] == "pressure") p.pressure = true;
                runMemoryCommand(cfg, p, tel);
            } else if (sc.name == "/cache") {
                ParsedCommand p; p.command = "cache";
                runCacheCommand(cfg, p, tel);
            } else if (sc.name == "/threads") {
                std::cout << "Configured threads: " << (cfg.threads > 0 ? std::to_string(cfg.threads) : "auto (all performance cores)") << "\n";
            } else if (sc.name == "/context") {
                std::cout << "Context window: " << total_ctx_used << " / " << rt.n_ctx << " tokens\n"
                          << "Answer length : " << agr::generation::tokenLimitText(max_tokens) << (max_tokens > 0 ? " tokens" : ", up to the context window") << "\n"
                          << "Last answer   : " << last_reply << "\n";
            } else if (sc.name == "/queue") {
                std::cout << "Execution queue: " << (tel.busy ? "1 active" : "0 active (idle)") << "\n";
            } else if (sc.name == "/diagnostics") {
                ParsedCommand p; p.command = "diagnostics";
                runDiagnosticsCommand(cfg, p, tel);
            } else if (sc.name == "/logs") {
                ParsedCommand p; p.command = "logs";
                runLogsCommand(cfg, p);
            } else if (sc.name == "/storage") {
                ParsedCommand p; p.command = "storage";
                if (!sc.args.empty()) p.subcommand = sc.args[0];
                runStorageCommand(cfg, p);
            } else if (sc.name == "/update") {
                std::vector<std::string> up = {"update"};
                up.insert(up.end(), sc.args.begin(), sc.args.end());
                const ParsedCommand p = parseCliArgs(up);
                if (!p.error.empty()) std::cerr << term::yellow() << p.error << term::reset() << "\n";
                else if (p.help) printCliHelp("update");
                else runUpdate(cfg, p);
            } else {
                std::cerr << term::yellow() << "Unknown command '" << sc.name
                          << "'. Type /help for available commands.\n" << term::reset();
            }
            std::cout << "\n";
            continue;
        }

        // Normal prompt -> stream generation via universal ConversationManager + ReasoningStreamParser
        std::string message = input;
        if (cfg.math_assist) {
            const auto math = agr::generation::findCalculations(input);
            std::string verified;
            for (const auto& r : math.results) verified += (verified.empty() ? "" : "\n") + r.line();
            if (math.complete) {
                // Nothing here needs a language model, and it could only get the digits wrong.
                std::cout << "\n" << term::cyan() << term::bold() << "HydroXL: " << term::reset() << verified << "\n"
                          << term::dim() << "[exact calculator]\n\n" << term::reset();
                conv.addUserMessage(input);
                conv.commitAssistantReply(verified);
                continue;
            }
            if (!verified.empty() && verified.size() < 1000) {
                message += "\n\n(Verified calculator results, use these values as they are:\n" + verified + ")";
            }
        }
        conv.addUserMessage(message);

        agr::orchestration::ReplyOptions options;
        options.think = cfg.think;
        options.repetition_requested = agr::generation::LoopGuard::asksForRepetition(input);
        auto& req = options.request;
        req.max_new_tokens = max_tokens;
        req.temperature = temperature;
        req.top_p = cfg.top_p;
        req.top_k = cfg.top_k;
        req.repeat_penalty = cfg.repeat_penalty;
        req.seed = cfg.seed + turn_counter++;
        req.reuse_kv_prefix = cfg.reuse_kv_prefix;
        req.speculate = cmd.speculate;
        g_cancel_active.store(false, std::memory_order_release);
        req.cancel_flag = &g_cancel_active;

        std::cout << "\n" << term::cyan() << term::bold() << "HydroXL: " << term::reset() << std::flush;
        bool thinking = false, line_start = false;
        AnswerPrinter printer(cfg.math_assist);
        const auto endThinking = [&] {
            if (thinking) std::cout << term::reset() << "\n\n" << std::flush;
            thinking = false;
        };
        agr::orchestration::ReplyEvents events;
        events.on_thought = [&](const std::string& thought) {
            if (!cfg.think) return;
            if (!thinking) std::cout << term::dim() << "(thinking) ";
            thinking = true;
            std::cout << thought << std::flush;
        };
        events.on_text = [&](const std::string& answer) {
            endThinking();
            printer.feed(answer);
            line_start = answer.back() == '\n';
        };
        events.on_note = [&](const std::string& what) {
            endThinking();
            printer.flush();
            std::cout << (line_start ? "" : "\n") << term::dim() << "[" << what << "]" << term::reset() << "\n" << std::flush;
            line_start = true;
        };

        g_generating.store(true, std::memory_order_release);
        tel.busy = true;
        const auto reply = agr::orchestration::generateReply(*rt.engine, conv, options, events);
        endThinking();
        printer.finish();
        tel.busy = false;
        g_generating.store(false, std::memory_order_release);
        std::cout << "\n";

        using agr::generation::Completion;
        const auto& res = reply.result;
        last_reply = std::string(agr::generation::completionName(reply.status)) + ", " + std::to_string(res.output_tokens) + " tokens";
        const std::string more = reply.keep.empty() ? "" : "; say \"continue\" for more";
        std::string ending;
        switch (reply.status) {
            case Completion::COMPLETED_EOS:
            case Completion::COMPLETED_STOP_SEQUENCE:  break;
            case Completion::USER_INTERRUPTED:         ending = "interrupted"; break;
            case Completion::USER_TOKEN_LIMIT_REACHED: ending = "incomplete: your limit of " + std::to_string(max_tokens) + " tokens is reached" + more; break;
            case Completion::TIME_LIMIT_REACHED:       ending = "incomplete: the time limit is reached" + more; break;
            case Completion::CONTEXT_EXHAUSTED:        ending = (reply.sent ? "incomplete: " : "not sent: ") + reply.detail + more; break;
            case Completion::REPETITION_STOPPED:       ending = "incomplete: stopped because " + reply.detail; break;
            case Completion::BACKEND_ERROR:
                ending = (reply.keep.empty() ? "not answered: " : "incomplete: ") +
                         std::string(reply.detail == agr::kGpuOutOfMemory ? "" : "the backend failed: ") + reply.detail + more;
                break;
        }
        if (reply.passages_left_out > 0) {
            std::cout << term::dim() << "[" << reply.passages_left_out << (reply.passages_left_out == 1 ? " repeated passage" : " repeated passages")
                      << " left out]\n" << term::reset();
        }
        if (!ending.empty()) {
            const bool failed = reply.status == Completion::BACKEND_ERROR;
            (failed ? std::cerr : std::cout) << (failed ? term::red() : term::yellow()) << "[" << ending << "]\n" << term::reset();
        }
        // An incomplete answer stays in the conversation, so that the model can go on with it.
        if (reply.keep.find_first_not_of(" \t\r\n") != std::string::npos) {
            conv.commitAssistantReply(reply.keep);
        } else {
            if (agr::generation::isComplete(reply.status)) {
                std::cout << term::dim() << "(the model ended without a visible answer)\n" << term::reset();
            }
            conv.rollbackLastUserMessage();
        }
        if (!reply.sent || reply.status == Completion::BACKEND_ERROR) {
            std::cout << "\n";
            continue;
        }
        total_ctx_used = reply.context_used;
        auto proc = agr::MemoryTelemetry::captureProcess();
        tel.setActive(rt.model_path, res.backend_used, rt.device_name, rt.n_ctx, cfg.threads,
                      total_ctx_used, static_cast<uint64_t>(res.peak_memory_bytes));

        double mpt = (res.tokens_per_second > 0.0f) ? (1000.0 / res.tokens_per_second) : 0.0;
        RuntimeSpeedSample s;
        s.timestamp = nowTag();
        s.model_path = rt.model_path;
        s.backend = res.backend_used;
        s.prompt_tokens = res.prompt_tokens;
        s.output_tokens = res.output_tokens;
        s.prefill_tps = res.prompt_tokens_per_second;
        s.decode_tps = res.tokens_per_second;
        if (res.output_tokens >= 32) rememberSpeed(cfg, res.backend_used, rt.model_path, res.tokens_per_second);
        s.ttft_ms = res.ttft_ms;
        s.ms_per_token = mpt;
        s.generation_ms = res.generation_ms;
        s.rss_bytes = proc.resident_rss_bytes;
        s.live_from_session = true;
        tel.record(s);

        std::cout << term::dim() << std::fixed << std::setprecision(2)
                  << "[" << res.backend_used
                  << " | pp=" << res.prompt_tokens_per_second << " tok/s (" << res.prompt_tokens << " tok)"
                  << " | tg=" << res.tokens_per_second << " tok/s (" << res.output_tokens << " tok, " << mpt << " ms/tok)"
                  << " | ttft=" << res.ttft_ms << " ms]\n\n" << term::reset();
    }

    std::signal(SIGINT, prev_sigint);
    rt.unload();
    return 0;
}

} // namespace hydroxl_cli
