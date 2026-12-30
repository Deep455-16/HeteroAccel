// apps/hydroxl-cli/src/update.cpp
#include "update.h"
#include "terminal.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#define popen _popen
#define pclose _pclose
#endif

namespace hydroxl_cli {

namespace {

int runCapture(const std::string& cmd, std::string& out) {
    out.clear();
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return -1;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    return pclose(pipe);
}

std::string trim(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t')) ++a;
    return s.substr(a);
}

} // namespace

int runUpdate(const HydroXLConfig& cfg, bool check_only, bool auto_yes) {
    const std::string root = cfg.repo_root;
    const std::string git_prefix = "git -C \"" + root + "\" ";

    std::string branch, head_hash, status_out;
    if (runCapture(git_prefix + "rev-parse --abbrev-ref HEAD 2>&1", branch) != 0) {
        std::cerr << term::red() << "Error: '" << root << "' is not a valid Git repository.\n" << term::reset();
        return 1;
    }
    branch = trim(branch);
    runCapture(git_prefix + "rev-parse --short HEAD 2>&1", head_hash);
    head_hash = trim(head_hash);

    runCapture(git_prefix + "status --porcelain 2>&1", status_out);
    const bool dirty = !trim(status_out).empty();

    std::cout << term::bold() << "HydroXL Safe Update Workflow" << term::reset() << "\n";
    std::cout << "  Repository : " << root << "\n";
    std::cout << "  Branch     : " << branch << "\n";
    std::cout << "  Commit     : " << head_hash << "\n";
    std::cout << "  Version    : " << HYDROXL_CLI_VERSION << "\n";
    std::cout << "  Tree state : " << (dirty ? (std::string(term::yellow()) + "DIRTY (uncommitted changes)" + term::reset())
                                             : (std::string(term::green()) + "CLEAN" + term::reset())) << "\n\n";

    if (dirty) {
        std::cout << term::yellow() << "Uncommitted changes detected:\n" << term::reset() << status_out << "\n";
        std::cout << "Stopping update to preserve your local modifications.\n"
                  << "Commit or stash your changes first, then re-run './hydroxl update'.\n";
        return check_only ? 0 : 1;
    }

    // Check upstream (read-only fetch)
    std::cout << "Checking upstream remote for branch '" << branch << "'...\n";
    std::string fetch_out;
    int fetch_rc = runCapture(git_prefix + "fetch --quiet origin " + branch + " 2>&1", fetch_out);
    if (fetch_rc != 0) {
        std::cout << term::yellow() << "Could not reach remote 'origin': " << trim(fetch_out) << term::reset() << "\n";
        std::cout << "No changes were made.\n";
        return check_only ? 0 : 1;
    }

    std::string ahead_behind;
    runCapture(git_prefix + "rev-list --left-right --count HEAD...origin/" + branch + " 2>&1", ahead_behind);
    int ahead = 0, behind = 0;
    {
        std::istringstream iss(ahead_behind);
        iss >> ahead >> behind;
    }
    std::cout << "  Local ahead  : " << ahead << " commit(s)\n";
    std::cout << "  Remote ahead : " << behind << " commit(s)\n\n";

    if (behind == 0) {
        std::cout << term::green() << "Already up to date with origin/" << branch << "." << term::reset() << "\n";
        return 0;
    }

    std::string log_preview;
    runCapture(git_prefix + "log --oneline HEAD..origin/" + branch + " 2>&1", log_preview);
    std::cout << term::bold() << "Proposed incoming commits:\n" << term::reset() << log_preview << "\n";

    if (check_only) {
        std::cout << "Preview only (--check). Run './hydroxl update' to apply.\n";
        return 0;
    }

    if (ahead > 0) {
        std::cerr << term::yellow()
                  << "Local branch has diverged (" << ahead << " local commit(s) ahead). "
                  << "Please resolve manually (fast-forward only update refused).\n"
                  << term::reset();
        return 1;
    }

    if (!auto_yes) {
        std::cout << "Apply fast-forward pull, rebuild, and run tests? [y/N]: " << std::flush;
        std::string ans;
        if (!std::getline(std::cin, ans) || (ans != "y" && ans != "Y" && ans != "yes" && ans != "YES")) {
            std::cout << "Update cancelled. No changes were made.\n";
            return 0;
        }
    }

    std::string pull_out;
    if (runCapture(git_prefix + "pull --ff-only origin " + branch + " 2>&1", pull_out) != 0) {
        std::cerr << term::red() << "Fast-forward pull failed:\n" << pull_out << term::reset() << "\n";
        return 1;
    }
    std::cout << pull_out << "\n";

    std::cout << "Rebuilding affected targets...\n";
    std::string build_cmd = "cmake --build \"" + root + "/build\" --target adaptive-gpu hydroxl-cli -j";
    if (std::system(build_cmd.c_str()) != 0) {
        std::cerr << term::red() << "Build failed after update.\n" << term::reset();
        return 1;
    }

    std::cout << "Running verification tests...\n";
    std::string test_cmd = "ctest --test-dir \"" + root + "/build\" --output-on-failure";
    if (std::system(test_cmd.c_str()) != 0) {
        std::cerr << term::red() << "Tests reported failures after update.\n" << term::reset();
        return 1;
    }

    std::string new_hash;
    runCapture(git_prefix + "rev-parse --short HEAD 2>&1", new_hash);
    std::cout << term::green() << "Update complete.\n" << term::reset()
              << "  Installed commit  : " << trim(new_hash) << "\n"
              << "  Installed version : " << HYDROXL_CLI_VERSION << "\n";
    return 0;
}

} // namespace hydroxl_cli
