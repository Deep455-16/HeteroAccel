// apps/hydroxl-cli/src/commands.cpp
#include "commands.h"

#include "config.h"
#include "home.h"
#include "terminal.h"

#include "generation/Completion.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace hydroxl_cli {

namespace {

std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool isKnownCommand(const std::string& c) {
    static const char* const kCmds[] = {
        "chat", "bench", "update", "help", "version",
        "models", "calc", "speed", "perf", "latency", "telemetry",
        "devices", "memory", "cache", "diagnostics", "logs", "storage"
    };
    for (const char* k : kCmds) {
        if (c == k) return true;
    }
    return false;
}

} // namespace

std::string normalizeBackendName(const std::string& name) {
    std::string low = toLower(name);
    if (low == "metal" || low == "hydroxl_metal" || low == "hydroxl-metal") return "hydroxl_metal";
    if (low == "cpu" || low == "hydroxl_cpu" || low == "hydroxl-cpu") return "hydroxl_cpu";
    if (low == "llama.cpp" || low == "llamacpp" || low == "llama_metal" || low == "ggml_metal") return "metal";
    if (low == "vulkan" || low == "hydroxl_vulkan") return "hydroxl_vulkan";
    if (low == "cuda" || low == "ggml_cuda") return "cuda";
    if (low == "auto") return "auto";
    return "";
}

std::string backendArgument(const std::string& id) {
    if (id == "hydroxl_metal") return "metal";
    if (id == "hydroxl_cpu") return "cpu";
    if (id == "hydroxl_vulkan") return "vulkan";
    if (id == "metal") return "llama.cpp";
    return id;
}

ParsedCommand parseCliArgs(const std::vector<std::string>& args) {
    ParsedCommand cmd;
    if (args.empty()) {
        cmd.command = "chat";
        return cmd;
    }

    size_t i = 0;
    if (args[0] == "--help" || args[0] == "-h") {
        cmd.command = "help";
        cmd.help = true;
        return cmd;
    }
    if (args[0] == "--version" || args[0] == "-v" || args[0] == "-V") {
        cmd.command = "version";
        return cmd;
    }

    std::string first = toLower(args[0]);
    if (isKnownCommand(first)) {
        cmd.command = first;
        i = 1;
    } else if (!args[0].empty() && args[0][0] == '-') {
        // Flags passed directly default to chat
        cmd.command = "chat";
    } else {
        cmd.error = "Unknown command '" + args[0] + "'. Run '" HYDROXL_COMMAND " help' for usage. To use a model: " HYDROXL_COMMAND " chat \"" + args[0] + "\"";
        return cmd;
    }

    // Everything after "calc" is the expression, including negative numbers.
    if (cmd.command == "calc") {
        for (; i < args.size(); ++i) {
            if (args[i] == "--help" || args[i] == "-h") cmd.help = true;
            else if (args[i] == "--json") cmd.json = true;
            else cmd.expression += (cmd.expression.empty() ? "" : " ") + args[i];
        }
        if (cmd.expression.empty() && !cmd.help) cmd.error = "calc needs an expression, for example: " HYDROXL_COMMAND " calc \"387218647 * 23324\"";
        return cmd;
    }

    // Optional subcommand as next non-flag token for grouped commands
    if (i < args.size() && !args[i].empty() && args[i][0] != '-') {
        if (cmd.command == "models" || cmd.command == "storage" || cmd.command == "devices" ||
            cmd.command == "speed" || cmd.command == "memory" || cmd.command == "help") {
            cmd.subcommand = toLower(args[i]);
            ++i;
        }
    }

    for (; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto needVal = [&](const char* flag) -> const std::string* {
            if (i + 1 >= args.size()) {
                cmd.error = std::string("Missing value for ") + flag;
                return nullptr;
            }
            return &args[++i];
        };

        if (a == "--help" || a == "-h") cmd.help = true;
        else if (a == "--json") cmd.json = true;
        else if (a == "--all") cmd.all = true;
        else if (a == "--all-backends") cmd.all_backends = true;
        else if (a == "--check") cmd.check = true;
        else if (a == "--report") cmd.report = true;
        else if (a == "--standard") cmd.standard = true;
        else if (a == "--verbose" || a == "-V") cmd.verbose = true;
        else if (a == "--detail" || a == "--details") cmd.detail = true;
        else if (a == "--memory") cmd.memory = true;
        else if (a == "--backends") cmd.backends = true;
        else if (a == "--detect") cmd.detect = true;
        else if (a == "--bandwidth") cmd.bandwidth = true;
        else if (a == "--live") cmd.live = true;
        else if (a == "--history") cmd.history = true;
        else if (a == "--pressure") cmd.pressure = true;
        else if (a == "--yes" || a == "-y") cmd.yes = true;
        else if (cmd.command == "update" && a == "--rollback") cmd.rollback = true;
        else if (cmd.command == "update" && a == "--version") {
            if (auto* v = needVal("--version")) cmd.version = *v;
            else return cmd;
        } else if (cmd.command == "update" && a == "--channel") {
            if (auto* v = needVal("--channel")) cmd.channel = *v;
            else return cmd;
        } else if (a == "--speculate") {
            cmd.speculate = true;
        } else if (a == "--backend") {
            if (auto* v = needVal("--backend")) cmd.backend = *v;
            else return cmd;
        } else if (a == "--model") {
            if (auto* v = needVal("--model")) cmd.model = *v;
            else return cmd;
            if (cmd.model.empty()) {
                cmd.error = "The value of --model is empty.";
                return cmd;
            }
        } else if (a == "--json-file") {
            if (auto* v = needVal("--json-file")) cmd.json_file = *v;
            else return cmd;
        } else if (a == "--prompt") {
            if (auto* v = needVal("--prompt")) cmd.prompt = *v;
            else return cmd;
        } else if (a == "--max-tokens" || a == "-n") {
            if (auto* v = needVal("--max-tokens")) {
                if (!agr::generation::parseTokenLimit(*v, cmd.max_tokens)) {
                    cmd.error = "--max-tokens takes a positive number or \"unlimited\", not: " + *v;
                    return cmd;
                }
            } else return cmd;
        } else if (a == "--ctx" || a == "--n-ctx" || a == "-c") {
            if (auto* v = needVal("--n-ctx")) {
                try { cmd.n_ctx = *v == "auto" ? 0 : std::stoi(*v); }
                catch (...) { cmd.error = "Invalid integer for --n-ctx: " + *v; return cmd; }
            } else return cmd;
        } else if (a == "--temp" || a == "--temperature") {
            if (auto* v = needVal("--temp")) {
                try { cmd.temperature = std::stof(*v); }
                catch (...) { cmd.error = "Invalid number for --temp: " + *v; return cmd; }
            } else return cmd;
        } else if (a == "--new-prompts") {
            cmd.new_prompts = true;
        } else if (a == "--same-prompt") {
            cmd.same_prompt = true;
        } else if (a == "--warmup") {
            if (auto* v = needVal("--warmup")) {
                try { cmd.warmup = std::stoi(*v); }
                catch (...) { cmd.error = "Invalid integer for --warmup: " + *v; return cmd; }
            } else return cmd;
        } else if (a == "--runs") {
            if (auto* v = needVal("--runs")) {
                try { cmd.runs = std::stoi(*v); }
                catch (...) { cmd.error = "Invalid integer for --runs: " + *v; return cmd; }
            } else return cmd;
        } else if (!a.empty() && a[0] == '-') {
            cmd.error = "Unknown option '" + a + "' for command '" + cmd.command + "'.";
            return cmd;
        } else {
            if (a.empty()) {
                cmd.error = "An argument of '" + cmd.command + "' is empty.";
                return cmd;
            }
            cmd.positional.push_back(a);
        }
    }

    const bool names_model = !cmd.model.empty() || !cmd.positional.empty();
    if (cmd.command == "bench" && cmd.all && names_model) {
        cmd.error = "--all benchmarks every installed model. For one model on every backend: bench <model> --all-backends";
    } else if (cmd.command == "bench" && cmd.all && (cmd.all_backends || cmd.check || cmd.report)) {
        cmd.error = "--all cannot be combined with --all-backends, --check or --report.";
    } else if (cmd.new_prompts && cmd.same_prompt) {
        cmd.error = "--new-prompts and --same-prompt exclude each other.";
    } else if (cmd.command == "bench" && cmd.max_tokens == agr::generation::kUntilDone) {
        cmd.error = "A benchmark needs a fixed amount of work, so bench --max-tokens takes a number.";
    }
    return cmd;
}

SlashCommand parseSlashCommand(const std::string& line) {
    SlashCommand sc;
    size_t start = 0;
    while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) ++start;
    if (start >= line.size() || line[start] != '/') return sc;

    sc.is_slash = true;
    std::string body = line.substr(start);
    std::istringstream iss(body);
    std::string tok;
    if (iss >> tok) {
        sc.name = toLower(tok);
    }
    std::string rest;
    std::getline(iss, rest);
    size_t rstart = rest.find_first_not_of(" \t\r\n");
    if (rstart != std::string::npos) {
        sc.raw_arg = rest.substr(rstart);
        size_t rend = sc.raw_arg.find_last_not_of(" \t\r\n");
        if (rend != std::string::npos) sc.raw_arg.resize(rend + 1);
    }
    std::istringstream args_ss(sc.raw_arg);
    while (args_ss >> tok) {
        sc.args.push_back(tok);
    }
    return sc;
}

void printCliHelp(const std::string& topic) {
    std::string t = toLower(topic);
    if (t == "bench") {
        std::cout << "Usage: " HYDROXL_COMMAND " bench [model] [options]\n\n"
                  << "Measures how fast a model runs. Without a model, lists the installed ones to choose from and\n"
                  << "then shows the settings. A model can be given by name or path:\n"
                  << "  " HYDROXL_COMMAND " bench Qwen3-30B-A3B\n"
                  << "  " HYDROXL_COMMAND " bench coder-next --runs 3\n"
                  << "  " HYDROXL_COMMAND " bench \"/path/to/model.gguf\"\n\n"
                  << "Options:\n"
                  << "  --all                                        Every installed model in turn, then a comparison\n"
                  << "  --backend <auto|metal|cpu|llama.cpp|vulkan|cuda>  Run one verified backend\n"
                  << "  --all-backends                               One model on every backend that can run it\n"
                  << "  --model <name|path.gguf>                     The model, as an option\n"
                  << "  --prompt <text>                              Override prompt\n"
                  << "  --n-ctx <N>                                  Context length (default: 2048)\n"
                  << "  --max-tokens <N>                             Output token limit (default: 256)\n"
                  << "  --warmup <N>                                 Warmup runs (default: 1)\n"
                  << "  --speculate                                  Guess repeated text and check several tokens at once\n"
                  << "  --new-prompts                                A different built-in prompt in every run, as in real use;\n"
                  << "                                               the default for models larger than memory\n"
                  << "  --same-prompt                                The same prompt in every run\n"
                  << "  --runs <N>                                   Measured runs (default: 5)\n"
                  << "  --standard                                   Prompt (pp) and decode (tg) speed as llama-bench measures them\n"
                  << "  --report                                     Every local model against its speed objective, from stored results\n"
                  << "  --check                                      Repeat the stored baselines; exit code 3 if 10% slower\n"
                  << "  --json                                       Emit machine-readable JSON\n"
                  << "  --json-file <path>                           Also write the JSON report to this file\n"
                  << "  --help                                       Show this help\n\n"
                  << "Without a terminal (scripts, pipes) nobody can be asked: with several models installed, name one.\n";
        return;
    }
    if (t == "chat") {
        std::cout << "Usage: " HYDROXL_COMMAND " chat [model] [options]\n\n"
                  << "Starts a chat. Without a model, lists the installed ones to choose from. A model can be given\n"
                  << "by name or path:\n"
                  << "  " HYDROXL_COMMAND " chat Qwen3-30B-A3B\n"
                  << "  " HYDROXL_COMMAND " chat coder-next\n"
                  << "  " HYDROXL_COMMAND " chat \"/path/to/model.gguf\"\n\n"
                  << "Options:\n"
                  << "  --backend <auto|metal|cpu|llama.cpp|vulkan|cuda>  Backend (default: from the configuration)\n"
                  << "  --model <name|path.gguf>   The model, as an option\n"
                  << "  --n-ctx <N|auto>           Context length (default: auto, by the model and the free memory)\n"
                  << "  --max-tokens <N|unlimited> Longest answer (default: unlimited, the model ends its answers itself)\n"
                  << "  --temp <T>                 Temperature\n"
                  << "  --speculate                Guess repeated text and check several tokens at once\n\n";
        printChatHelp();
        return;
    }
    if (t == "calc") {
        std::cout << "Usage: " HYDROXL_COMMAND " calc \"<expression>\" [--json]\n\n"
                  << "Exact arithmetic of any size, fractions, powers, roots, logarithms, trigonometry\n"
                  << "(radians, or degrees with °), factorials, statistics, equations up to degree 2\n"
                  << "in one unknown, and unit conversion. No model is used.\n\n"
                  << "Examples:\n"
                  << "  " HYDROXL_COMMAND " calc \"387218647 * 23324\"\n"
                  << "  " HYDROXL_COMMAND " calc \"sqrt(144) + 5!\"\n"
                  << "  " HYDROXL_COMMAND " calc \"x^2 - 5x + 6 = 0\"\n"
                  << "  " HYDROXL_COMMAND " calc \"60 mph to km/h\"\n";
        return;
    }
    if (t == "models") {
        std::cout << "Usage: " HYDROXL_COMMAND " models <command> [--json]\n\n"
                  << "Local files:\n"
                  << "  scan                        List the GGUF models that chat and bench can use. In a terminal, first look\n"
                  << "                              for models of LM Studio, in the Hugging Face cache and in Downloads,\n"
                  << "                              and ask before using them\n"
                  << "  scan <folder>               Look in this folder instead\n"
                  << "  info | inspect <path>       GGUF metadata\n"
                  << "  compatibility <path>        What each backend can do with this file, and why not\n"
                  << "  compare <m1> <m2>           Two models side by side\n"
                  << "  loaded                      The model in use\n\n"
                  << "Hugging Face (metadata only, no weights are downloaded):\n"
                  << "  search <words>              Find GGUF repositories\n"
                  << "  discover <owner/name>       Architecture, formats, quantizations and backend support\n"
                  << "                              (inspect and compatibility accept a repository too)\n";
        return;
    }
    if (t == "devices") {
        std::cout << "Usage: " HYDROXL_COMMAND " devices [--detail] [--memory] [--backends] [--detect] [--bandwidth] [--json]\n";
        return;
    }
    if (t == "update") {
        std::cout << "Usage: " HYDROXL_COMMAND " update [options]\n\n"
                  << "Update HydroXL. Packaged installations download the official release; source\n"
                  << "checkouts fast-forward, rebuild and test. The previous version is kept.\n\n"
                  << "Options:\n"
                  << "  --check                     Show what is available without changing anything\n"
                  << "  --yes                       Do not ask for confirmation\n"
                  << "  --rollback                  Return to the previous version\n"
                  << "  --version <X.Y.Z>           Install this release (packaged installations)\n"
                  << "  --channel <stable|nightly>  Release channel (packaged installations; default: stable)\n\n"
                  << "Models, configuration, logs and uncommitted changes are never modified.\n";
        return;
    }

#if defined(HYDROXL_PACKAGED)
    const bool packaged = true;
#else
    const bool packaged = false;
#endif
    std::cout << term::bold() << "hydroxl" << term::reset()
              << " - Native HydroXL CLI for HeteroAccel\n\n"
              << term::bold() << "Usage:" << term::reset() << "\n"
              << "  " HYDROXL_COMMAND " [command] [options]\n"
              << "  " HYDROXL_COMMAND "                          Choose a model and chat (default)\n\n"
              << term::bold() << "Core Commands:" << term::reset() << "\n"
              << "  chat [model] [--backend B] [--speculate]     Chat with a model; asks which if none is named\n"
              << "  bench [model] [--backend B] [--json]         Measure a model; asks which if none is named\n"
              << "  bench --all                                  Measure every installed model and compare\n"
              << "  update [--check|--rollback] [--yes]          Update HydroXL or undo the last update\n"
              << "  calc \"<expression>\"                          Exact calculator (no model needed)\n"
              << "  help [command]                               Show help\n"
              << "  version | --version                          Show runtime & build version\n\n"
              << term::bold() << "Model Discovery:" << term::reset() << "\n"
              << "  models [scan|info|loaded] [--json]           Discover & inspect GGUF models\n"
              << "  models inspect <path> [--json]               Inspect GGUF metadata & tensors\n"
              << "  models compare <m1> <m2> [--json]            Compare two GGUF models\n"
              << "  models compatibility <path|owner/name>       Backend support, with the missing operations\n"
              << "  models search <words> | discover <owner/name>  Look up Hugging Face models\n\n"
              << term::bold() << "Performance & Telemetry:" << term::reset() << "\n"
              << "  speed [--live|--history] [--json]            Decode/prefill throughput summary\n"
              << "  perf [--json]                                Latest benchmark & perf profile\n"
              << "  latency [--json]                             TTFT & per-token latency stats\n"
              << "  telemetry [--json]                           Full runtime telemetry snapshot\n\n"
              << term::bold() << "Devices, Resources & Storage:" << term::reset() << "\n"
              << "  devices [--detail|--memory|--backends|--detect|--bandwidth] [--json]\n"
              << "  memory [--pressure] [--json]                 Process RSS, system RAM & pressure\n"
              << "  cache [--json]                               Runtime cache & profile status\n"
              << "  diagnostics [--json]                         Full runtime & backend diagnostics\n"
              << "  logs [--json]                                Show recent benchmark/runtime logs\n"
              << "  storage [scan|verify] [--json]               Verify model directories & GGUF integrity\n\n"
              << "Backends: metal (HydroXL Metal), cpu (HydroXL CPU), llama.cpp (ggml on Metal, whole model in GPU memory), vulkan, cuda\n"
              << "Settings: " << (std::filesystem::path(findRoot(packaged)) / ".hydroxl" / "config.toml").string() << "\n";
}

void printChatHelp() {
    std::cout << term::bold() << "Interactive Chat Commands:" << term::reset() << "\n"
              << "  /help                                  Show this help\n"
              << "  /exit, /quit                           Exit chat safely\n"
              << "  /clear                                 Clear terminal (keep history)\n"
              << "  /reset                                 Reset conversation history & context\n"
              << "  /info                                  Show model, backend, device & runtime info\n"
              << "  /status                                Show runtime status & memory usage\n"
              << "  /bench [--runs N]                      Benchmark current model & backend\n"
              << "  /models [scan|loaded|info]             List / inspect configured models\n"
              << "  /model [inspect [path]|switch [model]] Show the active model, or switch by name, path or list\n"
              << "  /backend [<auto|metal|cpu|...>]         Show or switch active backend\n"
              << "  /history                               Show conversation history\n"
              << "  /save <file>                           Save conversation history to file\n"
              << "  /load <file>                           Load saved conversation history\n"
              << "  /think [on|off]                        Show or toggle reasoning output display\n"
              << "  /mode [auto|chat|raw]                  Show or switch prompt template mode\n"
              << "  /system [show|reset|<prompt>]          Show, reset, or set system prompt\n"
              << "  /speed [live|history]                  Show live/rolling/historical throughput\n"
              << "  /perf                                  Show latest performance metrics\n"
              << "  /latency                               Show TTFT & per-token latency\n"
              << "  /telemetry                             Show runtime telemetry summary\n"
              << "  /device [list|detail|memory|backends|bandwidth]\n"
              << "  /memory [pressure]                     Show process/system memory & pressure\n"
              << "  /cache                                 Show cache usage & status\n"
              << "  /threads                               Show configured CPU thread count\n"
              << "  /context                               Show context window utilization\n"
              << "  /queue                                 Show active execution queue status\n"
              << "  /diagnostics                           Run runtime diagnostics\n"
              << "  /logs                                  Show recent runtime logs\n"
              << "  /storage [scan|verify]                 Scan & verify model storage integrity\n"
              << "  /update [--check|--rollback]           Update HydroXL (takes effect on restart)\n"
              << "  /version                               Show runtime version\n\n"
              << "Multiline input: end a line with '\\' or wrap with \"\"\" delimiters.\n"
              << "Ctrl+C cancels active generation; Ctrl+C/Ctrl+D at empty prompt exits.\n";
}

} // namespace hydroxl_cli
