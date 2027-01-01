// apps/hydroxl-cli/src/commands.h
// Unified CLI argument and interactive slash-command parser + help documentation.
#pragma once

#include <string>
#include <vector>

namespace hydroxl_cli {

struct ParsedCommand {
    std::string command;     // e.g. "chat", "bench", "models", "devices", ...
    std::string subcommand;  // e.g. "scan", "info", "inspect", "compare", ...
    std::vector<std::string> positional;
    bool json = false;
    bool help = false;
    bool all = false;          ///< bench: every installed model, one after the other
    bool all_backends = false; ///< bench: one model on every backend
    bool check = false;
    bool standard = false;     ///< bench: prompt and decode speed as llama-bench measures them
    bool report = false;       ///< bench: models against their performance objectives
    bool verbose = false;
    bool detail = false;
    bool memory = false;
    bool backends = false;
    bool detect = false;
    bool bandwidth = false;
    bool live = false;
    bool history = false;
    bool pressure = false;
    bool yes = false;
    bool rollback = false;
    std::string version;     // update --version
    std::string channel;     // update --channel
    std::string expression;  // calc <expression>
    std::string backend;
    std::string model;
    std::string prompt;
    int max_tokens = 0;      // 0 = not given; kUntilDone = "unlimited"
    int n_ctx = -1;          // -1 = not given; 0 = "auto"
    float temperature = -1.0f;
    int warmup = -1;
    int runs = -1;
    bool speculate = false;       ///< Check guessed tokens several at a time where that is faster
    bool new_prompts = false;  // bench: a different prompt in every run
    bool same_prompt = false;  // bench: the same prompt even if the model is larger than memory
    std::string json_file;     // bench: also write the JSON report here
    std::string error;
};

struct SlashCommand {
    bool is_slash = false;
    std::string name; // e.g. "/help", "/models", "/speed"
    std::vector<std::string> args;
    std::string raw_arg;
};

/// Normalize user-facing backend aliases to canonical HeteroAccel backend IDs.
/// Returns "" for unrecognized names so callers fail explicitly rather than guessing.
std::string normalizeBackendName(const std::string& name);

/// The name that stands for a backend ID on the command line: normalizeBackendName(backendArgument(id)) == id.
/// An ID itself does not: "metal" is llama.cpp on Metal as an ID, and HydroXL's own Metal backend as an argument.
std::string backendArgument(const std::string& backend_id);

/// Parse top-level CLI arguments (argv[1..argc-1]).
ParsedCommand parseCliArgs(const std::vector<std::string>& args);

/// Parse a chat input line to detect slash commands.
SlashCommand parseSlashCommand(const std::string& line);

/// Print comprehensive CLI help (or help for a specific command group).
void printCliHelp(const std::string& topic = "");

/// Print interactive chat /help reference documenting every slash command.
void printChatHelp();

} // namespace hydroxl_cli
