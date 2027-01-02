// apps/hydroxl-cli/src/updater.cpp
#include "updater.h"

#include "crypto.h"
#include "subprocess.h"
#include "terminal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

constexpr uint64_t kMaxManifestBytes = 1u << 20;
constexpr uint64_t kMaxArchiveBytes  = 2ull << 30;

/// Expected failure: reported to the user, nothing installed.
struct UpdateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    return s.substr(a);
}

/// Renames a file. Windows refuses this while another program, such as a virus scanner, has the file open. Scanners do that
/// with every new program for a moment, so wait up to ten seconds for them.
void moveFile(const fs::path& from, const fs::path& to, std::error_code& ec) {
    fs::rename(from, to, ec);
#if defined(_WIN32)
    for (int i = 0; i < 100 && (ec.value() == ERROR_SHARING_VIOLATION || ec.value() == ERROR_LOCK_VIOLATION ||
                                ec.value() == ERROR_ACCESS_DENIED); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        fs::rename(from, to, ec);
    }
#endif
}

/// Remote text shown on a terminal must not carry escape sequences.
std::string printable(const std::string& s) {
    std::string out;
    for (char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '\n' || (u >= 0x20 && u != 0x7f)) out += c;
    }
    return out;
}

std::string readFile(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool confirm(const UpdateRequest& req, std::istream& in, const std::string& question) {
    if (req.yes) return true;
    std::cout << question << " [y/N]: " << std::flush;
    std::string ans;
    if (std::getline(in, ans)) {
        ans = trim(ans);
        if (ans == "y" || ans == "Y" || ans == "yes" || ans == "YES") return true;
    }
    std::cout << "Update cancelled. No changes were made.\n";
    return false;
}

// ---------------------------------------------------------------------------
// Private directories and locking
// ---------------------------------------------------------------------------
class TempDir {
public:
    TempDir() {
        std::random_device rd;
        std::error_code ec;
        const fs::path base = fs::temp_directory_path(ec);
        for (int i = 0; i < 16 && !ec; ++i) {
            const fs::path p = base / ("hydroxl-update-" + std::to_string(rd()) + std::to_string(rd()));
            if (fs::create_directory(p, ec) && !ec) {
                fs::permissions(p, fs::perms::owner_all, ec);
                path = p;
                return;
            }
        }
        throw UpdateError("Cannot create a temporary directory.");
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    fs::path path;
};

/// Work directory beside the executable, so the final rename stays on one filesystem.
/// Holds an exclusive lock that the OS drops if the process dies.
class WorkDir {
public:
    WorkDir(const fs::path& executable, const fs::path& previous) : path(executable.parent_path() / ".hydroxl-update") {
        std::error_code ec;
        fs::create_directory(path, ec);
        if (!fs::is_directory(path, ec)) denied(executable);
        const fs::path lock = path / "lock";
#if defined(_WIN32)
        lock_ = CreateFileW(lock.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (lock_ == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_SHARING_VIOLATION) throw UpdateError("Another HydroXL update is already running.");
            denied(executable);
        }
#else
        lock_ = open(lock.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (lock_ < 0) denied(executable);
        // The path must still name the locked file: a finishing update removes it.
        struct stat held {}, named {};
        if (flock(lock_, LOCK_EX | LOCK_NB) != 0 || fstat(lock_, &held) != 0 || stat(lock.c_str(), &named) != 0 ||
            held.st_ino != named.st_ino) {
            close(lock_);
            throw UpdateError("Another HydroXL update is already running.");
        }
#endif
        // An earlier run may have been killed. If it had already set the old executable aside, keep that copy.
        if (fs::exists(path / "old", ec)) moveFile(path / "old", previous, ec);
        clean();
    }
    ~WorkDir() {
        clean();
        std::error_code ec;
#if defined(_WIN32)
        CloseHandle(lock_);
        fs::remove(path / "lock", ec);
#else
        fs::remove(path / "lock", ec);
        close(lock_);
#endif
        fs::remove(path, ec);  // only succeeds when empty
    }
    WorkDir(const WorkDir&) = delete;
    WorkDir& operator=(const WorkDir&) = delete;
    fs::path path;

private:
    void clean() {
        std::error_code ec;
        for (const char* n : {"download", "extract", "incoming"}) fs::remove_all(path / n, ec);
    }
    [[noreturn]] static void denied(const fs::path& exe) {
        throw UpdateError("No permission to write to " + exe.parent_path().u8string() +
                          ". Run the update as the user who installed HydroXL, or move HydroXL to a folder you own.");
    }
#if defined(_WIN32)
    HANDLE lock_;
#else
    int lock_;
#endif
};

// ---------------------------------------------------------------------------
// Installing and rolling back an executable
// ---------------------------------------------------------------------------
fs::path previousPath(const fs::path& exe) {
    fs::path p = exe;
    p.replace_filename(exe.stem().u8string() + ".previous" + exe.extension().u8string());
    return p;
}

struct Identity {
    std::string version, commit;
};

/// Start an executable and read back what it says it is.
bool identify(const fs::path& exe, Identity& id) {
    const auto r = runProcess({exe.u8string(), "version", "--json"}, Output::CAPTURE_MERGED, 60);
    if (!r.ok()) return false;
    const auto j = nlohmann::json::parse(r.out, nullptr, false);
    if (!j.is_object() || j.value("name", "") != "hydroxl") return false;
    id.version = j.value("version", "");
    id.commit = j.value("commit", "");
    return !id.version.empty();
}

/// Replace `target` with `incoming`, keep the replaced file as `previous`, and prove the
/// result starts. On any failure `target` is what it was before.
void swapIn(const fs::path& target, const fs::path& incoming, const fs::path& previous, const fs::path& work,
            const std::string& expected_version) {
    const fs::path old = work / "old";
    std::error_code ec;
#if defined(_WIN32)
    // A running .exe cannot be replaced but can be renamed.
    moveFile(target, old, ec);
    if (ec) throw UpdateError("Cannot set the current executable aside: " + ec.message());
    moveFile(incoming, target, ec);
    if (ec) {
        const std::string why = ec.message();
        moveFile(old, target, ec);
        throw UpdateError("Cannot install the new executable: " + why);
    }
#else
    // Keep a second name for the current file, then replace it in one atomic rename.
    fs::create_hard_link(target, old, ec);
    if (ec) {
        ec.clear();
        fs::copy_file(target, old, ec);
    }
    if (ec) throw UpdateError("Cannot back up the current executable: " + ec.message());
    moveFile(incoming, target, ec);
    if (ec) {
        const std::string why = ec.message();
        fs::remove(old, ec);
        throw UpdateError("Cannot install the new executable: " + why);
    }
#endif
    Identity id;
    if (!identify(target, id) || id.version != expected_version) {
#if defined(_WIN32)
        fs::remove(target, ec);
#endif
        moveFile(old, target, ec);
        if (ec) {
            throw UpdateError("The new executable does not start and restoring failed (" + ec.message() +
                              "). The working copy is at " + old.u8string());
        }
        throw UpdateError("The new executable does not start. The previous version was restored.");
    }
    moveFile(old, previous, ec);
    if (ec) std::cerr << term::yellow() << "Warning: could not keep a copy for rollback: " << ec.message() << term::reset() << "\n";
}

int rollback(const UpdateContext& ctx) {
    const fs::path exe = fs::u8path(ctx.executable), previous = previousPath(exe);
    WorkDir work(exe, previous);
    std::error_code ec;
    if (!fs::exists(previous, ec)) {
        throw UpdateError("No previous version to roll back to (" + previous.u8string() + " does not exist).");
    }
    Identity id;
    if (!identify(previous, id)) throw UpdateError("The previous version does not start. Nothing was changed.");
    std::cout << "Rolling back " << ctx.version << " (" << ctx.commit << ") -> " << id.version << " (" << id.commit << ")\n";
    const fs::path incoming = work.path / "incoming";
    moveFile(previous, incoming, ec);
    if (ec) throw UpdateError("Cannot move the previous version: " + ec.message());
    try {
        swapIn(exe, incoming, previous, work.path, id.version);
    } catch (...) {
        if (fs::exists(incoming, ec)) moveFile(incoming, previous, ec);
        throw;
    }
    std::cout << term::green() << "Rolled back to " << id.version << " (" << id.commit << ")." << term::reset()
              << " Run the same command again to undo.\n";
    if (!ctx.packaged) std::cout << "Source files were not changed; './hydroxl update' will rebuild from them.\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------
enum class Fetch { OK, NOT_FOUND };

/// Fetch a URL with the system curl. Throws with a specific reason on failure.
/// With `cancel` it is a lookup in the background: silent, short, and tried once.
Fetch download(const std::string& url, const fs::path& to, uint64_t max_bytes, bool progress, const std::atomic<bool>* cancel = nullptr) {
    const std::string scheme = url.substr(0, url.find("://"));
    // Releases come over HTTPS only. Loopback HTTP exists for the test suite and never leaves the machine.
    if (scheme != "https" && url.rfind("http://127.0.0.1:", 0) != 0) throw UpdateError("Refusing non-HTTPS update source " + url);

    std::vector<std::string> args = {
        systemTool("curl"), "-q",  // ignore ~/.curlrc, which could disable certificate checks
        "--proto", "=" + scheme, "--proto-redir", "=" + scheme, "--location", "--max-redirs", "10",
        "--connect-timeout", cancel ? "5" : "15", "--speed-limit", "1024", "--speed-time", "30",
        "--retry", cancel ? "0" : "2", "--retry-max-time", "20", "--max-filesize", std::to_string(max_bytes),
        "--write-out", "%{http_code}", "--output", to.u8string()};
    if (progress && term::isTty()) args.push_back("--progress-bar");
    else args.push_back("--silent");
    if (!progress && !cancel) args.push_back("--show-error");
    args.push_back(url);

    ProcessResult r;
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::error_code ec;
        fs::remove(to, ec);
        r = runProcess(args, Output::CAPTURE, cancel ? 20 : 0, cancel);
        if (!r.started) throw UpdateError("The 'curl' program is required to download updates and was not found.");
        if (cancel || (r.exit_code != 18 && r.exit_code != 56)) break;  // connection dropped part-way: try once more
    }
    switch (r.exit_code) {
        case 0: break;
        case 5: case 6: case 7: throw UpdateError("Cannot reach the release server. Check your internet connection.");
        case 28: throw UpdateError("The download timed out.");
        case 18: case 56: throw UpdateError("The download was interrupted.");
        case 23: throw UpdateError("Cannot write the download (disk full or no permission).");
        case 35: case 51: case 58: case 60: case 77: throw UpdateError("The release server's TLS certificate could not be verified.");
        case 63: throw UpdateError("The download is larger than expected.");
        default: throw UpdateError("Download failed (curl exit code " + std::to_string(r.exit_code) + ").");
    }
    const std::string code = trim(r.out);
    if (code == "200") return Fetch::OK;
    if (code == "404") return Fetch::NOT_FOUND;
    if (code == "403" || code == "429") throw UpdateError("GitHub is rate-limiting this address (HTTP " + code + "). Try again later.");
    throw UpdateError("The release server answered HTTP " + code + ".");
}

// ---------------------------------------------------------------------------
// Release manifest
// ---------------------------------------------------------------------------
struct Release {
    std::string version, channel, commit, date, notes;
    std::string file, sha256;
    uint64_t size = 0, installed_size = 0;
    std::string platforms;  ///< every platform in the release, for messages
    bool has_asset = false;
    bool is_signed = false;
};

bool isSafeFileName(const std::string& s) {
    if (s.empty() || s.size() > 128 || s[0] == '.' || s[0] == '-') return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return c < 128 && (std::isalnum(c) || c == '.' || c == '_' || c == '-'); });
}

Release parseManifest(const std::string& text, const UpdateContext& ctx) {
    const auto bad = [](const char* what) { return UpdateError(std::string("The release manifest is invalid (") + what + ")."); };
    const auto j = nlohmann::json::parse(text, nullptr, false);
    if (!j.is_object()) throw bad("not JSON");
    Release r;
    try {
        if (j.at("schema").get<int>() != 1) {
            throw UpdateError("This release uses a newer update format. Download it manually from the releases page.");
        }
        if (j.at("product").get<std::string>() != "hydroxl") throw bad("wrong product");
        r.version = j.at("version").get<std::string>();
        r.channel = j.at("channel").get<std::string>();
        r.commit  = printable(j.at("commit").get<std::string>());
        r.date    = printable(j.value("date", ""));
        r.notes   = printable(j.value("notes", ""));
        if (!isValidVersion(r.version)) throw bad("version");
        for (const auto& a : j.at("assets")) {
            const auto os = a.at("os").get<std::string>(), arch = a.at("arch").get<std::string>();
            r.platforms += (r.platforms.empty() ? "" : ", ") + printable(os) + "-" + printable(arch);
            if (os != ctx.os || arch != ctx.arch) continue;
            r.file = a.at("file").get<std::string>();
            r.sha256 = a.at("sha256").get<std::string>();
            r.size = a.at("size").get<uint64_t>();
            r.installed_size = a.at("installed_size").get<uint64_t>();
            if (!isSafeFileName(r.file) || r.file.size() < 8 || r.file.substr(r.file.size() - 7) != ".tar.gz") throw bad("file name");
            if (r.sha256.size() != 64 || r.sha256.find_first_not_of("0123456789abcdef") != std::string::npos) throw bad("checksum");
            if (r.size == 0 || r.size > kMaxArchiveBytes || r.installed_size > kMaxArchiveBytes) throw bad("size");
            r.has_asset = true;
        }
    } catch (const nlohmann::json::exception&) {
        throw bad("missing or mistyped field");
    }
    return r;
}

/// Download and authenticate a manifest. False when the release does not exist.
bool fetchRelease(const UpdateContext& ctx, const std::string& url, Release& out, const std::atomic<bool>* cancel = nullptr) {
    TempDir tmp;
    const fs::path manifest = tmp.path / "manifest.json", sig = tmp.path / "manifest.json.sig";
    if (download(url + "/manifest.json", manifest, kMaxManifestBytes, false, cancel) == Fetch::NOT_FOUND) return false;
    const std::string text = readFile(manifest);
    if (!ctx.trusted_keys.empty()) {
        if (download(url + "/manifest.json.sig", sig, 4096, false, cancel) == Fetch::NOT_FOUND) {
            throw UpdateError("This release is not signed. Refusing to install it.");
        }
        const std::string s = trim(readFile(sig));
        if (!std::any_of(ctx.trusted_keys.begin(), ctx.trusted_keys.end(),
                         [&](const std::string& k) { return ed25519Verify(k, s, text); })) {
            throw UpdateError("The release signature is not valid. Refusing to install it.");
        }
    }
    out = parseManifest(text, ctx);
    out.is_signed = !ctx.trusted_keys.empty();
    return true;
}

/// Unpack a verified archive and return the executable inside.
fs::path unpack(const fs::path& archive, const fs::path& dir, const std::string& top, const std::string& os) {
    const std::string tar = systemTool("tar");
    const auto list = runProcess({tar, "-tzf", archive.u8string()}, Output::CAPTURE, 300);
    if (!list.started) throw UpdateError("The 'tar' program is required to unpack updates and was not found.");
    if (!list.ok()) throw UpdateError("The downloaded archive is corrupted.");
    std::istringstream lines(list.out);
    for (std::string l; std::getline(lines, l);) {
        l = trim(l);
        if (l.rfind(top + "/", 0) != 0 || ("/" + l + "/").find("/../") != std::string::npos || l.find('\\') != std::string::npos) {
            throw UpdateError("The archive contains an unexpected path. Refusing to unpack it.");
        }
    }
    std::error_code ec;
    fs::create_directory(dir, ec);
    if (!runProcess({tar, "-xzf", archive.u8string(), "-C", dir.u8string()}, Output::CAPTURE_MERGED, 300).ok()) {
        throw UpdateError("The archive could not be unpacked.");
    }
    const fs::path exe = dir / top / (os == "windows" ? "hydroxl.exe" : "hydroxl");
    if (fs::symlink_status(exe, ec).type() != fs::file_type::regular) throw UpdateError("The archive does not contain the HydroXL executable.");
    return exe;
}

// ---------------------------------------------------------------------------
// Packaged installations
// ---------------------------------------------------------------------------
int updatePackage(const UpdateContext& ctx, const UpdateRequest& req, std::istream& in) {
    const std::string channel = req.channel.empty() ? "stable" : req.channel;
    std::string wanted = req.version;
    if (!wanted.empty() && wanted[0] == 'v') wanted.erase(0, 1);
    if (!wanted.empty() && !isValidVersion(wanted)) throw UpdateError("'" + req.version + "' is not a version number (expected for example 0.37.0).");

    std::cout << term::bold() << "HydroXL Update" << term::reset() << "\n"
              << "  Installed : " << ctx.version << " (" << ctx.commit << "), packaged release\n"
              << "  Platform  : " << ctx.os << "-" << ctx.arch << "\n"
              << "  Channel   : " << (wanted.empty() ? channel : "version " + wanted) << "\n\n";

    const std::string url = ctx.base_url + (!wanted.empty()        ? "/download/v" + wanted
                                            : channel == "nightly" ? "/download/nightly"
                                                                   : "/latest/download");
    Release r;
    if (!fetchRelease(ctx, url, r)) {
        throw UpdateError(wanted.empty() ? "No " + channel + " release has been published yet."
                                         : "Version " + wanted + " does not exist or has no update package.");
    }
    if (!wanted.empty() ? r.version != wanted : r.channel != channel) {
        throw UpdateError("The release manifest describes " + r.version + " (" + printable(r.channel) + "), not what was requested.");
    }

    const int cmp = compareVersions(r.version, ctx.version);
    // Moving to another channel or naming a version is an explicit choice, so it may go backwards.
    const bool ctx_nightly = ctx.version.find("-nightly") != std::string::npos;
    const bool explicit_choice = !wanted.empty() || (channel == "nightly" && !ctx_nightly);
    if (cmp == 0) {
        std::cout << term::green() << "HydroXL " << ctx.version << " is already installed and up to date." << term::reset() << "\n";
        return 0;
    }
    if (cmp < 0 && !explicit_choice) {
        std::cout << "The installed version is newer than the latest " << channel << " release (" << r.version << "). Nothing to do.\n";
        return 0;
    }
    std::cout << "Available : " << term::bold() << r.version << term::reset() << " (" << r.commit << ")"
              << (r.date.empty() ? "" : ", released " + r.date) << (cmp < 0 ? "  [older than installed]" : "") << "\n";
    if (!r.has_asset) {
        throw UpdateError("Release " + r.version + " has no package for " + ctx.os + "-" + ctx.arch + ". Available: " + r.platforms + ".");
    }
    std::cout << "Download  : " << r.file << " (" << term::formatBytes(r.size) << ")\n"
              << "Integrity : SHA-256" << (r.is_signed ? " + Ed25519 signature" : "; this build has no release key, so signatures are not checked")
              << "\n";
    if (!r.notes.empty()) std::cout << "\nRelease notes:\n" << r.notes << "\n";
    std::cout << "\n";
    if (req.check) {
        std::cout << "Run 'hydroxl update" << (wanted.empty() ? "" : " --version " + wanted)
                  << (channel == "nightly" ? " --channel nightly" : "") << "' to install it.\n";
        return 0;
    }
    if (!confirm(req, in, "Install HydroXL " + r.version + "?")) return 0;

    const fs::path exe = fs::u8path(ctx.executable), previous = previousPath(exe);
    WorkDir work(exe, previous);
    requireSpace(work.path.u8string(), r.size + 2 * r.installed_size + (16u << 20));

    const fs::path archive = work.path / "download";
    // Use the version's own address: "latest" may have moved on since the manifest was read.
    const std::string files = r.channel == "nightly" ? url : ctx.base_url + "/download/v" + r.version;
    if (download(files + "/" + r.file, archive, r.size, true) == Fetch::NOT_FOUND) throw UpdateError("The release package " + r.file + " is missing.");
    std::error_code ec;
    if (fs::file_size(archive, ec) != r.size || ec || sha256FileHex(archive.u8string()) != r.sha256) {
        throw UpdateError("The download does not match its published checksum. It was discarded.");
    }
    std::cout << "Checksum verified.\n";

    const fs::path fresh = unpack(archive, work.path / "extract", r.file.substr(0, r.file.size() - 7), ctx.os);
    if (!executableMatches(fresh.u8string(), ctx.os, ctx.arch)) throw UpdateError("The package is not built for " + ctx.os + "-" + ctx.arch + ".");
    Identity id;
    if (!identify(fresh, id)) throw UpdateError("The downloaded executable does not start on this computer. Nothing was changed.");
    if (id.version != r.version) throw UpdateError("The downloaded executable reports version " + printable(id.version) + ", expected " + r.version + ".");

    swapIn(exe, fresh, previous, work.path, r.version);
    std::cout << term::green() << "Updated " << ctx.version << " -> " << r.version << "." << term::reset() << "\n"
              << "Previous version kept at " << previous.u8string() << " (restore with 'hydroxl update --rollback').\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Git checkouts
// ---------------------------------------------------------------------------
class Git {
public:
    explicit Git(std::string root) : root_(std::move(root)) {}

    ProcessResult run(std::vector<std::string> args) const {
        std::vector<std::string> argv = {"git", "-C", root_};
        argv.insert(argv.end(), args.begin(), args.end());
        return runProcess(argv, Output::CAPTURE_MERGED);
    }
    std::string get(std::vector<std::string> args) const {
        const std::string cmd = args[0];
        const auto r = run(std::move(args));
        if (!r.started) throw UpdateError("The 'git' program was not found.");
        if (!r.ok()) throw UpdateError("git " + cmd + " failed: " + trim(r.out));
        return trim(r.out);
    }

private:
    std::string root_;
};

/// Value of a CMakeCache.txt entry, or "".
std::string cacheValue(const fs::path& build, const std::string& key) {
    std::ifstream in(build / "CMakeCache.txt");
    for (std::string l; std::getline(in, l);) {
        if (l.rfind(key + ":", 0) == 0) return trim(l.substr(l.find('=') + 1));
    }
    return "";
}

/// Incoming files that would land on something Git does not track, including ignored files.
std::vector<std::string> untrackedConflicts(const Git& git, const fs::path& root, const std::string& target) {
    std::vector<std::string> out;
    const std::string added = git.get({"-c", "core.quotePath=false", "diff", "--no-renames", "--name-only", "--diff-filter=A", "HEAD", target});
    std::istringstream lines(added);
    std::error_code ec;
    for (std::string l; std::getline(lines, l);) {
        l = trim(l);
        if (l.empty()) continue;
        fs::path at = root;
        const fs::path rel = fs::u8path(l);
        for (auto it = rel.begin(); it != rel.end(); ++it) {
            at /= *it;
            const auto st = fs::symlink_status(at, ec);
            if (!fs::exists(st)) break;
            if (std::next(it) == rel.end() || !fs::is_directory(st)) {
                out.push_back(l);
                break;
            }
        }
    }
    return out;
}

int updateSource(const UpdateContext& ctx, const UpdateRequest& req, std::istream& in) {
    if (!req.version.empty() || !req.channel.empty()) {
        throw UpdateError("--version and --channel apply to packaged installations. This HydroXL was built from the Git checkout at " +
                          ctx.source_root + "; switch branches or tags with git instead.");
    }
    const fs::path root = fs::u8path(ctx.source_root), exe = fs::u8path(ctx.executable);
    const Git git(ctx.source_root);
    if (git.run({"rev-parse", "--is-inside-work-tree"}).exit_code != 0) throw UpdateError("'" + ctx.source_root + "' is not a Git checkout.");
    const std::string branch = git.get({"rev-parse", "--abbrev-ref", "HEAD"});
    std::string head = git.get({"rev-parse", "HEAD"});
    const std::string changes = git.get({"status", "--porcelain", "--untracked-files=no"});

    std::cout << term::bold() << "HydroXL Update" << term::reset() << "\n"
              << "  Installed : " << ctx.version << " (" << ctx.commit << "), built from source\n"
              << "  Checkout  : " << ctx.source_root << "\n"
              << "  Branch    : " << branch << " @ " << head.substr(0, 9) << "\n"
              << "  Tree      : " << (changes.empty() ? "clean" : "uncommitted changes") << "\n\n";
    if (branch == "HEAD") throw UpdateError("The checkout is not on a branch. Run 'git switch main' first.");
    if (!changes.empty()) {
        std::cout << term::yellow() << "Uncommitted changes:\n" << term::reset() << printable(changes) << "\n\n"
                  << "Stopping to preserve them. Commit or stash your changes, then run './hydroxl update' again.\n";
        return req.check ? 0 : 1;
    }

    const auto fetched = git.run({"fetch", "--quiet", "origin", branch});
    if (!fetched.ok()) {
        std::cout << term::yellow() << "Could not fetch '" << branch << "' from origin: " << printable(trim(fetched.out)) << term::reset()
                  << "\nNo changes were made.\n";
        return req.check ? 0 : 1;
    }
    const std::string target = git.get({"rev-parse", "FETCH_HEAD"});
    int ahead = 0, behind = 0;
    std::istringstream(git.get({"rev-list", "--left-right", "--count", "HEAD..." + target})) >> ahead >> behind;

    // A pull changes the sources, not the program built from them.
    const bool stale = ctx.commit.size() < 7 || head.compare(0, ctx.commit.size(), ctx.commit) != 0;
    if (behind == 0 && !stale) {
        std::cout << term::green() << "Already up to date with origin/" << branch << "." << term::reset() << "\n";
        return 0;
    }
    if (behind > 0) {
        std::cout << term::bold() << behind << " new commit(s) on origin/" << branch << ":" << term::reset() << "\n"
                  << printable(git.get({"log", "--oneline", "--no-decorate", "-n", "20", "HEAD.." + target})) << "\n\n";
        if (ahead > 0) {
            throw UpdateError("The branch has " + std::to_string(ahead) + " local commit(s) that origin does not. Merge or rebase it yourself; "
                              "this command only fast-forwards.");
        }
        const auto conflicts = untrackedConflicts(git, root, target);
        if (!conflicts.empty()) {
            std::cout << "The update adds files that already exist here untracked:\n";
            for (const auto& c : conflicts) std::cout << "  " << printable(c) << "\n";
            throw UpdateError("Move or rename them first; they were not touched.");
        }
    } else {
        std::cout << "The sources are current, but this executable was built from " << ctx.commit << " and needs a rebuild.\n\n";
    }

    // The build directory this executable came from (multi-config generators add a level).
    fs::path build = exe.parent_path();
    std::error_code ec;
    if (!fs::exists(build / "CMakeCache.txt", ec)) build = build.parent_path();
    if (!fs::exists(build / "CMakeCache.txt", ec)) build = root / "build";
    const std::string home = cacheValue(build, "CMAKE_HOME_DIRECTORY");
    if (home.empty() || !fs::equivalent(fs::u8path(home), root, ec)) {
        throw UpdateError("No configured build directory for this checkout. Run: cmake -B build -DCMAKE_BUILD_TYPE=Release");
    }
    if (req.check) {
        std::cout << "Run './hydroxl update' to " << (behind > 0 ? "fast-forward and rebuild" : "rebuild") << ".\n";
        return 0;
    }
    if (!confirm(req, in, behind > 0 ? "Fast-forward, rebuild and test?" : "Rebuild and test?")) return 0;

    const fs::path previous = previousPath(exe);
    WorkDir work(exe, previous);
    requireSpace(build.u8string(), 1ull << 30);

    // Some make versions compare whole seconds. Without this pause a build that ended in the
    // same second would hide the changes made below, and nothing would be rebuilt.
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));

    if (behind > 0) {
        git.get({"merge", "--ff-only", target});
        head = git.get({"rev-parse", "HEAD"});
        std::cout << "Sources updated to " << head.substr(0, 9) << ".\n";
    }

    const auto failed = [&](const std::string& what) {
        return UpdateError(what + " The installed executable was not changed. The sources are at " + head.substr(0, 9) +
                           "; fix the problem and run './hydroxl update' again to retry the build.");
    };
    const std::string cmake = cacheValue(build, "CMAKE_COMMAND").empty() ? "cmake" : cacheValue(build, "CMAKE_COMMAND");
    std::string config = cacheValue(build, "CMAKE_BUILD_TYPE");
    if (config.empty()) config = "Release";
    const std::string jobs = std::to_string(std::max(1u, std::thread::hardware_concurrency()));
    const bool tests = cacheValue(build, "BUILD_TESTING") == "ON";

    // Reconfigure with the cached options: picks up new files and records the new commit.
    std::cout << "Configuring...\n" << std::flush;
    const auto conf = runProcess({cmake, "-S", root.u8string(), "-B", build.u8string()}, Output::CAPTURE_MERGED);
    if (!conf.ok()) {
        std::cout << conf.out;
        throw failed("Configuring failed.");
    }
    // The new CLI is linked under another name and only replaces the installed one after it passes.
    std::vector<std::string> cmd = {cmake, "--build", build.u8string(), "--config", config, "--parallel", jobs,
                                    "--target", "hydroxl-cli-staged", "adaptive-gpu"};
    if (tests) cmd.push_back("test_hydroxl_cli");
    std::cout << "Building...\n" << std::flush;
    if (!runProcess(cmd, Output::INHERIT).ok()) throw failed("The build failed.");

    const fs::path staged = build / "update-staging" / (std::string("hydroxl-cli-staged") + exe.extension().u8string());
    std::cout << "Testing...\n" << std::flush;
    Identity id;
    if (!identify(staged, id)) throw failed("The new executable does not start.");
    if (id.commit.size() < 7 || head.compare(0, id.commit.size(), id.commit) != 0) throw failed("The new executable reports commit " + printable(id.commit) + ".");
    if (tests) {
        const std::string ctest = cacheValue(build, "CMAKE_CTEST_COMMAND");
        const auto t = runProcess({ctest.empty() ? "ctest" : ctest, "--test-dir", build.u8string(), "-C", config,
                                   "-R", "^test_hydroxl_cli$", "--output-on-failure"}, Output::CAPTURE_MERGED, 600);
        if (!t.ok()) {
            std::cout << t.out;
            throw failed("The smoke tests failed.");
        }
    }
    swapIn(exe, staged, previous, work.path, id.version);
    std::cout << term::green() << "Updated to " << id.version << " (" << id.commit << ")." << term::reset() << "\n"
              << "Previous executable kept at " << previous.u8string() << " (restore with './hydroxl update --rollback').\n";
    return 0;
}

} // namespace

std::string latestStableVersion(const UpdateContext& ctx, const std::atomic<bool>& cancel) {
    try {
        Release r;
        if (!fetchRelease(ctx, ctx.base_url + "/latest/download", r, &cancel)) return "";
        return r.channel == "stable" && r.has_asset ? r.version : "";
    } catch (const std::exception&) {
        return "";
    }
}

const char* buildOs() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

const char* buildArch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

bool isValidVersion(const std::string& v) {
    if (v.empty() || v.size() > 64) return false;
    const size_t dash = v.find('-');
    int parts = 0;
    std::istringstream core(v.substr(0, dash));
    for (std::string p; std::getline(core, p, '.'); ++parts) {
        if (p.empty() || p.size() > 9 || (p.size() > 1 && p[0] == '0') || p.find_first_not_of("0123456789") != std::string::npos) return false;
    }
    if (parts != 3 || v[(dash == std::string::npos ? v.size() : dash) - 1] == '.') return false;
    if (dash == std::string::npos) return true;
    const std::string pre = v.substr(dash + 1);
    if (pre.empty() || pre.front() == '.' || pre.back() == '.' || pre.find("..") != std::string::npos) return false;
    return pre.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-") == std::string::npos;
}

int compareVersions(const std::string& a, const std::string& b) {
    const auto split = [](const std::string& s) {
        std::vector<std::string> out;
        std::istringstream ss(s);
        for (std::string p; std::getline(ss, p, '.');) out.push_back(p);
        return out;
    };
    const auto numeric = [](const std::string& s) { return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos; };
    const auto cmpIds = [&](const std::vector<std::string>& x, const std::vector<std::string>& y) {
        for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
            const bool nx = numeric(x[i]), ny = numeric(y[i]);
            int c;
            if (nx && ny) c = x[i].size() != y[i].size() ? (x[i].size() < y[i].size() ? -1 : 1) : x[i].compare(y[i]);
            else if (nx != ny) c = nx ? -1 : 1;
            else c = x[i].compare(y[i]);
            if (c != 0) return c < 0 ? -1 : 1;
        }
        return x.size() == y.size() ? 0 : (x.size() < y.size() ? -1 : 1);
    };
    const size_t da = a.find('-'), db = b.find('-');
    if (const int c = cmpIds(split(a.substr(0, da)), split(b.substr(0, db)))) return c;
    if (da == std::string::npos || db == std::string::npos) return da == db ? 0 : (da == std::string::npos ? 1 : -1);
    return cmpIds(split(a.substr(da + 1)), split(b.substr(db + 1)));
}

bool executableMatches(const std::string& path, const std::string& os, const std::string& arch) {
    std::ifstream in(fs::u8path(path), std::ios::binary);
    std::string b(4096, '\0');
    in.read(&b[0], static_cast<std::streamsize>(b.size()));
    b.resize(static_cast<size_t>(in.gcount()));
    const auto le = [&](size_t at, size_t n) {
        uint32_t v = 0;
        for (size_t i = 0; i < n && at + i < b.size(); ++i) v |= uint32_t(static_cast<unsigned char>(b[at + i])) << (8 * i);
        return v;
    };
    const bool arm = arch == "arm64";
    if (!arm && arch != "x86_64") return false;
    if (b.size() < 64) return false;
    if (os == "macos") return le(0, 4) == 0xfeedfacfu && le(4, 4) == (arm ? 0x0100000cu : 0x01000007u);
    if (os == "linux") return le(0, 4) == 0x464c457fu && b[4] == 2 && le(18, 2) == (arm ? 0xb7u : 0x3eu);
    if (os == "windows") {
        const uint32_t pe = le(0x3c, 4);
        return le(0, 2) == 0x5a4du && pe < b.size() - 6 && le(pe, 4) == 0x4550u && le(pe + 4, 2) == (arm ? 0xaa64u : 0x8664u);
    }
    return false;
}

void requireSpace(const std::string& dir, uint64_t bytes) {
    std::error_code ec;
    const auto s = fs::space(fs::u8path(dir), ec);
    if (!ec && s.available < bytes) {
        throw UpdateError("Not enough disk space in " + dir + ": need " + term::formatBytes(bytes) + ", " +
                          term::formatBytes(s.available) + " available.");
    }
}

int runUpdater(const UpdateContext& ctx, const UpdateRequest& req, std::istream& in) {
    try {
        if (!req.channel.empty() && req.channel != "stable" && req.channel != "nightly") {
            throw UpdateError("Unknown channel '" + req.channel + "' (expected stable or nightly).");
        }
        if (!req.version.empty() && !req.channel.empty()) throw UpdateError("Use either --version or --channel, not both.");
        if (req.rollback && (req.check || !req.version.empty() || !req.channel.empty())) {
            throw UpdateError("--rollback cannot be combined with --check, --version or --channel.");
        }
        if (ctx.executable.empty()) throw UpdateError("Cannot determine where HydroXL is installed.");
        if (req.rollback) return rollback(ctx);
        return ctx.packaged ? updatePackage(ctx, req, in) : updateSource(ctx, req, in);
    } catch (const UpdateError& e) {
        std::cerr << term::red() << "Error: " << e.what() << term::reset() << "\n";
    } catch (const std::exception& e) {
        std::cerr << term::red() << "Unexpected update error: " << e.what() << term::reset() << "\n";
    }
    return 1;
}

} // namespace hydroxl_cli
