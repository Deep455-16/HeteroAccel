// apps/hydroxl-cli/src/home.cpp
#include "home.h"

#include "monitor.h"
#include "terminal.h"

#include "orchestration/HardwareDetector.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#endif

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

std::string variable(const char* name) {
    const char* v = std::getenv(name);
    return v ? v : "";
}

fs::path homeFolder() {
#if defined(_WIN32)
    return variable("USERPROFILE");
#else
    return variable("HOME");
#endif
}

/// "$HOME/x", "~/x" and plain paths, as they stand in settings of other programs.
fs::path expanded(std::string path) {
    for (const std::string home : {"$HOME", "~"}) {
        if (path.rfind(home, 0) == 0 && (path.size() == home.size() || path[home.size()] == '/' || path[home.size()] == '\\'))
            return homeFolder() / fs::path(path.substr(std::min(path.size(), home.size() + 1)));
    }
    return path;
}

std::string firstLine(const fs::path& file) {
    std::ifstream in(file);
    std::string line;
    std::getline(in, line);
    while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
    return line;
}

/// Projectors and similar companions of a model are no models.
bool isCompanion(const std::string& path) {
    std::string name = fs::path(path).filename().string();
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return name.find("mmproj") != std::string::npos || name.find("imatrix") != std::string::npos;
}

bool yes(const std::string& question, bool by_default, std::istream& in, std::ostream& out) {
    out << question << (by_default ? " [Y/n]: " : " [y/N]: ") << std::flush;
    std::string a;
    if (!std::getline(in, a)) {
        out << "\n";
        return false;
    }
    a.erase(std::remove_if(a.begin(), a.end(), [](unsigned char c) { return std::isspace(c); }), a.end());
    return a.empty() ? by_default : a[0] == 'y' || a[0] == 'Y';
}

bool isConfigured(const HydroXLConfig& cfg, const std::string& folder) {
    for (const auto* list : {&cfg.model_dirs, &cfg.external_dirs}) {
        for (const auto& d : *list) {
            std::error_code ec;
            if (fs::equivalent(cfg.resolvePath(d), folder, ec) && !ec) return true;
        }
    }
    return false;
}

} // namespace

std::string userDataFolder() {
#if defined(_WIN32)
    const std::string base = variable("LOCALAPPDATA");
    return base.empty() ? "" : (fs::path(base) / "HydroXL").string();
#else
    const fs::path home = homeFolder();
    return home.empty() ? "" : (home / ".local/share/hydroxl/data").string();
#endif
}

std::string findRoot(bool packaged) {
    if (!packaged) return detectRepoRoot();
    if (const std::string set = variable("HYDROXL_ROOT"); !set.empty()) return set;
    std::error_code ec;
    fs::path p = fs::current_path(ec);
    for (int depth = 0; !ec && depth < 6; ++depth) {
        std::error_code no_access;
        if (fs::exists(p / ".hydroxl" / "config.toml", no_access)) return p.string();
        if (!p.has_parent_path() || p.parent_path() == p) break;
        p = p.parent_path();
    }
    const std::string own = userDataFolder();
    return own.empty() ? "." : own;
}

void setPackageDefaults(HydroXLConfig& cfg) {
    cfg.default_model.clear();
    cfg.bench_output_dir = "benchmarks";
}

bool createSettings(HydroXLConfig& cfg, std::string& error) {
    std::error_code ec;
    if (fs::exists(cfg.config_path, ec)) return true;
    auto& hw = agr::orchestration::HardwareDetector::instance();
    hw.detect();
    cfg.default_backend = agr::orchestration::HardwareDetector::metal_inference_compiled() && hw.has_metal() ? "metal" : "cpu";
    cfg.ask_to_search = true;
    if (!cfg.save(&error)) return false;
    for (const auto& d : cfg.model_dirs) fs::create_directories(cfg.resolvePath(d), ec);
    return true;
}

std::vector<ModelPlace> knownModelPlaces() {
    const fs::path home = homeFolder();
    std::vector<ModelPlace> out;
    const auto add = [&](const char* name, const fs::path& path) {
        std::error_code ec;
        if (!path.is_absolute() || !fs::is_directory(path, ec)) return;
        for (const auto& p : out) {
            if (fs::equivalent(p.path, path, ec) && !ec) return;
        }
        out.push_back({name, path.lexically_normal().string()});
    };
    if (!home.empty()) {
        // LM Studio writes the folder it uses into this file; the other two are its defaults, the new one first.
        const std::string named = firstLine(home / ".lmstudio-home-pointer");
        if (!named.empty()) add("LM Studio", fs::path(named) / "models");
        add("LM Studio", home / ".lmstudio" / "models");
        add("LM Studio", home / ".cache" / "lm-studio" / "models");
    }
    // The order of huggingface_hub
    fs::path hub;
    if (const auto v = variable("HF_HUB_CACHE"); !v.empty()) hub = expanded(v);
    else if (const auto old = variable("HUGGINGFACE_HUB_CACHE"); !old.empty()) hub = expanded(old);
    else if (const auto hf = variable("HF_HOME"); !hf.empty()) hub = expanded(hf) / "hub";
    else if (const auto xdg = variable("XDG_CACHE_HOME"); !xdg.empty()) hub = expanded(xdg) / "huggingface" / "hub";
    else if (!home.empty()) hub = home / ".cache" / "huggingface" / "hub";
    add("Hugging Face cache", hub);
    return out;
}

std::string downloadsFolder() {
#if defined(_WIN32)
    PWSTR p = nullptr;  // it may have been moved to another drive
    std::string out;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Downloads, 0, nullptr, &p))) out = fs::path(p).string();
    CoTaskMemFree(p);
    return out;
#else
    const fs::path home = homeFolder();
    if (home.empty()) return "";
#if defined(__linux__)
    // Named in the language of the user on many systems: XDG_DOWNLOAD_DIR="$HOME/Téléchargements"
    const std::string config = variable("XDG_CONFIG_HOME");
    std::ifstream dirs((config.empty() ? home / ".config" : fs::path(config)) / "user-dirs.dirs");
    for (std::string line; std::getline(dirs, line);) {
        const std::string key = "XDG_DOWNLOAD_DIR=\"";
        if (line.rfind(key, 0) == 0 && line.size() > key.size() && line.back() == '"')
            return expanded(line.substr(key.size(), line.size() - key.size() - 1)).string();
    }
#endif
    return (home / "Downloads").string();
#endif
}

int levelsFor(const std::string& folder) {
    const std::string downloads = downloadsFolder();
    std::error_code ec;
    return !downloads.empty() && fs::equivalent(folder, downloads, ec) && !ec ? 2 : -1;
}

std::string absolutePath(const std::string& given) {
    std::error_code ec;
    const fs::path p = expanded(given), full = fs::absolute(p, ec);
    return (ec ? p : full).lexically_normal().string();
}

int searchForModels(HydroXLConfig& cfg, const std::vector<ModelPlace>& places, const std::string& downloads, std::istream& in, std::ostream& out) {
    std::vector<ModelPlace> look;
    for (const auto& p : places) {
        if (!isConfigured(cfg, p.path)) look.push_back(p);
    }
    if (!downloads.empty() && !isConfigured(cfg, downloads) &&
        yes("Look for models in your Downloads folder too?" + std::string(
#if defined(__APPLE__)
                " macOS may ask you to allow this."
#endif
                ), false, in, out))
        look.push_back({"Downloads", downloads});

    std::vector<std::string> accepted;
    for (const auto& p : look) {
        auto files = modelFilesIn(p.path, levelsFor(p.path));  // empty if the system refuses access
        files.erase(std::remove_if(files.begin(), files.end(), isCompanion), files.end());
        if (files.empty()) {
            out << "  " << p.name << ": no GGUF models in " << term::printable(p.path) << "\n";
            continue;
        }
        out << term::bold() << p.name << term::reset() << ": " << files.size() << " GGUF model" << (files.size() == 1 ? "" : "s") << " in "
            << term::printable(p.path) << "\n";
        constexpr size_t kShown = 8;
        for (size_t i = 0; i < std::min(files.size(), kShown); ++i) out << "    " << term::printable(fs::path(files[i]).filename().string()) << "\n";
        if (files.size() > kShown) out << "    and " << files.size() - kShown << " more\n";
        if (yes("Use these from where they are? Nothing is moved or copied.", true, in, out)) accepted.push_back(p.path);
    }
    if (accepted.empty()) return 0;
    std::string error;
    if (!cfg.addExternalDirs(accepted, &error)) out << term::yellow() << error << ". The folders are used this time only.\n" << term::reset();
    return static_cast<int>(accepted.size());
}

std::string howToGetAModel(const HydroXLConfig& cfg) {
    const std::string folder = cfg.resolvePath(cfg.model_dirs.empty() ? "models" : cfg.model_dirs.front());
    const std::string name = "Qwen3-0.6B-Q8_0.gguf";
#if defined(_WIN32)
    const std::string curl = "curl.exe";  // "curl" is another command in Windows PowerShell
#else
    const std::string curl = "curl";
#endif
    return "A small one to start with (0.6 GB, Apache 2.0 licence):\n  " + curl + " -L --create-dirs -o \"" + (fs::path(folder) / name).string() +
           "\" https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/" + name +
           "\nA model that is already on this computer:\n  " HYDROXL_COMMAND " chat \"path to the file.gguf\"\n  " HYDROXL_COMMAND
           " models scan            looks in LM Studio, the Hugging Face cache and, if you allow it, Downloads\n  " HYDROXL_COMMAND
           " models scan \"folder\"   looks in a folder of your choice\n";
}

} // namespace hydroxl_cli
