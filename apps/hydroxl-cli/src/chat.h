// apps/hydroxl-cli/src/chat.h
// Interactive terminal chat session for ./hydroxl chat.
#pragma once

#include "commands.h"
#include "config.h"
#include "monitor.h"

namespace hydroxl_cli {

int runChatSession(HydroXLConfig& cfg, const ParsedCommand& cmd, SessionTelemetry& tel);

} // namespace hydroxl_cli
