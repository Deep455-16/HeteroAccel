// apps/hydroxl-cli/src/updater.h
// Self-update engine. Free of CLI configuration and global state so tests can run it
// against local fixtures. See docs/development/RELEASING.md for the release format and trust model.
#pragma once

#include <atomic>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace hydroxl_cli {

struct UpdateContext {
    bool        packaged = false;  ///< built by the release workflow, else built from a checkout
    std::string version;
    std::string commit;
    std::string executable;        ///< the installed file, symlinks resolved
    std::string source_root;       ///< Git checkout (source builds only)
    std::string base_url;          ///< ".../releases"
    std::string os, arch;          ///< platform of this build
    std::vector<std::string> trusted_keys;
};

struct UpdateRequest {
    bool check = false;
    bool rollback = false;
    bool yes = false;
    std::string version;  ///< install exactly this version
    std::string channel;  ///< "stable" (default) or "nightly"
};

/// Returns a process exit code. Writes only the executable, its ".previous" copy and a
/// ".hydroxl-update" work directory next to it, plus Git and build state for source checkouts.
int runUpdater(const UpdateContext& ctx, const UpdateRequest& req, std::istream& in);

/// The newest stable release, or "" if there is none, it cannot be authenticated or anything else goes wrong. Prints
/// nothing and gives up after a few seconds, or as soon as `cancel` is set.
std::string latestStableVersion(const UpdateContext& ctx, const std::atomic<bool>& cancel);

/// Operating system and CPU this binary was compiled for ("macos"/"arm64", ...).
const char* buildOs();
const char* buildArch();

/// Semantic version precedence: <0, 0 or >0.
int compareVersions(const std::string& a, const std::string& b);

/// X.Y.Z with an optional -prerelease; the only form accepted in URLs and manifests.
bool isValidVersion(const std::string& v);

/// Whether an executable's header matches the platform.
bool executableMatches(const std::string& path, const std::string& os, const std::string& arch);

/// Throws std::runtime_error when the folder's disk has less free space than this.
void requireSpace(const std::string& dir, uint64_t bytes);

} // namespace hydroxl_cli
