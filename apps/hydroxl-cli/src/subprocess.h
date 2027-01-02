// apps/hydroxl-cli/src/subprocess.h
// Child processes started from an argument list. No shell is ever involved, so
// paths and remote strings cannot be interpreted as commands.
#pragma once

#include <atomic>
#include <string>
#include <vector>

namespace hydroxl_cli {

struct ProcessResult {
    bool started = false;
    bool timed_out = false;
    int exit_code = -1;       ///< -1 when killed, timed out or not started
    std::string out;          ///< captured stdout (and stderr when merged)

    bool ok() const { return started && !timed_out && exit_code == 0; }
};

enum class Output {
    CAPTURE,         ///< stdout captured, stderr shown
    CAPTURE_MERGED,  ///< stdout and stderr captured together
    INHERIT,         ///< both shown
};

/// Run argv[0] (searched on PATH if it has no separator) and wait.
/// timeout_seconds <= 0 waits forever. Setting `cancel` from another thread ends the program like a timeout.
ProcessResult runProcess(const std::vector<std::string>& argv, Output mode, int timeout_seconds = 0, const std::atomic<bool>* cancel = nullptr);

/// "curl" or "tar" as a program for runProcess; on Windows the copy shipped with the system.
std::string systemTool(const char* name);

/// Absolute path of the running executable with symlinks resolved, or "".
std::string currentExecutablePath();

} // namespace hydroxl_cli
