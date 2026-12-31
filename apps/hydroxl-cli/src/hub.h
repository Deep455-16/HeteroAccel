// apps/hydroxl-cli/src/hub.h
// `hydroxl models search|discover|inspect REPO|compatibility`: what a model is, and what
// each HydroXL backend can really do with it. Reads metadata only, never weights.
#pragma once

#include "commands.h"
#include "config.h"

#include <string>

namespace hydroxl_cli {

/// "owner/name", and not an existing local path.
bool looksLikeRepository(const std::string& target);

int runModelSearch(const ParsedCommand& cmd);
int runRepositoryReport(const std::string& repository, bool json);
int runModelCompatibility(const HydroXLConfig& cfg, const ParsedCommand& cmd);

/// Quantization named by a GGUF file ("Q4_K_M"), or "".
std::string quantizationFromFileName(const std::string& file);

} // namespace hydroxl_cli
