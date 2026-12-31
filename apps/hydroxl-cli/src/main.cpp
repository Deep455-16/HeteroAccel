// apps/hydroxl-cli/src/main.cpp
// Native HydroXL CLI entry point.
#include "benchmark.h"
#include "chat.h"
#include "commands.h"
#include "config.h"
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
    cfg.load(detectRepoRoot());
    if (cmd.verbose) cfg.verbose = true;

    SessionTelemetry tel;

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
