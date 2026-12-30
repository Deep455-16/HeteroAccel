// apps/hydroxl-cli/src/benchmark.h
// Normalized benchmark runner for ./hydroxl bench (delegating to adaptive-gpu / scripts).
#pragma once

#include "commands.h"
#include "config.h"
#include "monitor.h"

namespace hydroxl_cli {

/// Run normalized benchmark for one backend or --all. Never silently switches backend.
int runBenchCommand(const HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel);

} // namespace hydroxl_cli
