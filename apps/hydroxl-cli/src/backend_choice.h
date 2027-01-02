// apps/hydroxl-cli/src/backend_choice.h
// `--backend auto`: pick the HydroXL backend by model, memory and the speeds measured on this machine.
#pragma once

#include "config.h"
#include "orchestration/EngineOrchestrator.h"

#include <iosfwd>
#include <string>

namespace hydroxl_cli {

/// Chooses among HydroXL's own backends (never another engine) for `model_path` at `n_ctx`.
/// The backends must be registered. Returns "" with the reason if none can run the model.
std::string chooseBackend(const HydroXLConfig& cfg, agr::orchestration::EngineOrchestrator& orch,
                          const std::string& model_path, int n_ctx, std::string& reason);

/// The settings may name a backend that this computer or this build does not have, such as Metal on Windows. Then the CPU
/// is used instead, with a message, and `cfg.missing_backend` keeps the old value for the record of a benchmark. Not for
/// a backend that was asked for with --backend: that one is used or refused.
void replaceMissingBackend(HydroXLConfig& cfg, std::ostream& out);

/// Remembers a measured decode speed for later choices. Losing one is harmless, so failures are ignored.
void rememberSpeed(const HydroXLConfig& cfg, const std::string& backend_id, const std::string& model_path, double tokens_per_second);

} // namespace hydroxl_cli
