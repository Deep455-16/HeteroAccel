// apps/hydroxl-cli/src/main.cpp
// Native HydroXL CLI entry point.
#include "benchmark.h"
#include "backend_choice.h"
#include "chat.h"
#include "commands.h"
#include "config.h"
#include "home.h"
#include "model_library.h"
#include "monitor.h"
#include "terminal.h"
#include "update.h"

#include "generation/Calculator.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <iostream>
#include <string>
#include <vector>

namespace {

/// Before `chat`, `bench` and `models scan`: a first start offers to look for models that are already on this computer,
/// and so does every start as long as there is none. Only somebody at a terminal is asked.
void offerSearch(hydroxl_cli::HydroXLConfig& cfg, const hydroxl_cli::ParsedCommand& cmd) {
    using namespace hydroxl_cli;
    if (cmd.json || !term::isInteractive()) return;
    if (cmd.command == "models") {
        if (!cmd.subcommand.empty() && cmd.subcommand != "scan") return;
        if (!cmd.positional.empty()) searchForModels(cfg, {{"This folder", absolutePath(cmd.positional[0])}}, "", std::cin, std::cout);
        else searchForModels(cfg, knownModelPlaces(), downloadsFolder(), std::cin, std::cout);
        std::cout << "\n";
        (void)cfg.searchOffered();
        return;
    }
    if ((cmd.command != "chat" && cmd.command != "bench") || !cmd.model.empty() || !cmd.positional.empty() || cmd.report || cmd.check) return;
    const bool none = modelFiles(cfg).empty();
    if (!none && !cfg.ask_to_search) return;
    std::cerr << (none ? "HydroXL has no model yet. " : "") << "Looking for models that are already on this computer.\n";
    searchForModels(cfg, knownModelPlaces(), downloadsFolder(), std::cin, std::cerr);
    (void)cfg.searchOffered();
}

} // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif
    using namespace hydroxl_cli;

    std::vector<std::string> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0);
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);

    ParsedCommand cmd = parseCliArgs(args);
    if (!cmd.error.empty()) {
        std::cerr << term::red() << "Error: " << cmd.error << term::reset() << "\n";
        return 1;
    }

    if (cmd.command == "help") {
        printCliHelp(cmd.subcommand);
        return 0;
    }
    if (cmd.help) {
        printCliHelp(cmd.command);
        return 0;
    }
    if (cmd.command == "version") {
        if (cmd.json) {
            std::cout << "{\"name\": \"hydroxl\", \"version\": \"" << HYDROXL_CLI_VERSION
                      << "\", \"commit\": \"" << HYDROXL_GIT_COMMIT << "\"}\n";
        } else {
            std::cout << "hydroxl " << HYDROXL_CLI_VERSION << " (HeteroAccel commit " << HYDROXL_GIT_COMMIT << ")\n";
        }
        return 0;
    }

    if (cmd.command == "calc") {
        using namespace agr::generation;
        try {
            const MathResult r = calculate(cmd.expression);
            if (cmd.json) {
                std::cout << "{\"expression\": \"" << term::jsonEscape(r.expression) << "\", \"result\": \"" << term::jsonEscape(r.value)
                          << "\", \"exact\": " << (r.exact ? "true" : "false") << "}\n";
            } else {
                std::cout << r.line() << "\n";
            }
            return 0;
        } catch (const MathError& e) {
            if (cmd.json) std::cout << "{\"error\": \"" << term::jsonEscape(e.what()) << "\"}\n";
            else std::cerr << "Cannot calculate this: " << e.what() << ".\n";
            return 1;
        }
    }

    HydroXLConfig cfg;
#if defined(HYDROXL_PACKAGED)
    setPackageDefaults(cfg);
    if (!cfg.load(findRoot(true)) && cmd.command != "update") {
        std::string error;
        if (!createSettings(cfg, error)) std::cerr << term::yellow() << error << ". Continuing with the standard settings.\n" << term::reset();
    }
#else
    cfg.load(findRoot(false));
#endif
    if (cmd.verbose) cfg.verbose = true;

    SessionTelemetry tel;

    offerSearch(cfg, cmd);
    if (cmd.backend.empty() && (cmd.command == "chat" || (cmd.command == "bench" && !cmd.report && !cmd.check && !cmd.all_backends)))
        replaceMissingBackend(cfg, std::cerr);

    if (cmd.command == "chat")        return runChatSession(cfg, cmd, tel);
    if (cmd.command == "bench")       return runBenchCommand(cfg, cmd, tel);
    if (cmd.command == "update")      return runUpdate(cfg, cmd);
    if (cmd.command == "models")      return runModelsCommand(cfg, cmd, tel);
    if (cmd.command == "devices")     return runDevicesCommand(cfg, cmd);
    if (cmd.command == "memory")      return runMemoryCommand(cfg, cmd, tel);
    if (cmd.command == "cache")       return runCacheCommand(cfg, cmd, tel);
    if (cmd.command == "diagnostics") return runDiagnosticsCommand(cfg, cmd, tel);
    if (cmd.command == "logs")        return runLogsCommand(cfg, cmd);
    if (cmd.command == "storage")     return runStorageCommand(cfg, cmd);
    if (cmd.command == "speed")       return runSpeedCommand(cfg, cmd, tel);
    if (cmd.command == "perf")        return runPerfCommand(cfg, cmd, tel);
    if (cmd.command == "latency")     return runLatencyCommand(cfg, cmd, tel);
    if (cmd.command == "telemetry")   return runTelemetryCommand(cfg, cmd, tel);

    printCliHelp();
    return 1;
}
