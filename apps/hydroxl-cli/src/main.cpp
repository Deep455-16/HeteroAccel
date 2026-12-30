// apps/hydroxl-cli/src/main.cpp
// Native HydroXL CLI entry point.
#include "benchmark.h"
#include "chat.h"
#include "commands.h"
#include "config.h"
#include "monitor.h"
#include "terminal.h"
#include "update.h"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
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

    HydroXLConfig cfg;
    cfg.load(detectRepoRoot());
    if (cmd.verbose) cfg.verbose = true;

    SessionTelemetry tel;

    if (cmd.command == "chat")        return runChatSession(cfg, cmd, tel);
    if (cmd.command == "bench")       return runBenchCommand(cfg, cmd, tel);
    if (cmd.command == "update")      return runUpdate(cfg, cmd.check, cmd.yes);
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
