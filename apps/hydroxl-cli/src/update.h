// apps/hydroxl-cli/src/update.h
// `hydroxl update`: connects the command line to the update engine in updater.h.
#pragma once

#include "commands.h"
#include "config.h"

namespace hydroxl_cli {

/// Check for, install or roll back an update. Returns a process exit code.
int runUpdate(const HydroXLConfig& cfg, const ParsedCommand& cmd);

} // namespace hydroxl_cli
