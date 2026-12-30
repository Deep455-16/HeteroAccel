// apps/hydroxl-cli/src/update.h
// Safe Git update workflow for HydroXL / HeteroAccel.
#pragma once

#include "config.h"

namespace hydroxl_cli {

/// Run safe update check/apply workflow.
/// Never discards uncommitted changes and never runs destructive git commands.
int runUpdate(const HydroXLConfig& cfg, bool check_only, bool auto_yes);

} // namespace hydroxl_cli
