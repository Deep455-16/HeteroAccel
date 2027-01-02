// apps/hydroxl-cli/src/config.cpp
#include "config.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace hydroxl_cli {

namespace {

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

/// The text between double quotes. `\\` and `\"` stand for one character, as quoted() writes them. Older files, and people,
/// write Windows paths with single backslashes: text with any other backslash is taken as it is.
std::string unescaped(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '\\') { out += s[i]; continue; }
        if (i + 1 == s.size() || (s[i + 1] != '\\' && s[i + 1] != '"')) return s;
        out += s[++i];
    }
    return out;
}

std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out + "\"";
}

std::string stripQuotes(std::string s) {
    s = trim(s);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') return unescaped(s.substr(1, s.size() - 2));
    if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') return s.substr(1, s.size() - 2);
    return s;
}

std::string stripComment(const std::string& line) {
    bool in_str = false;
    char q = 0;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_str) {
            if (c == '\\' && i + 1 < line.size()) { ++i; continue; }
            if (c == q) in_str = false;
        } else {
            if (c == '"' || c == '\'') { in_str = true; q = c; }
            else if (c == '#') return line.substr(0, i);
        }
    }
    return line;
}

std::vector<std::string> parseStringArray(const std::string& val) {
    std::vector<std::string> out;
    std::string t = trim(val);
    if (t.size() < 2 || t.front() != '[' || t.back() != ']') return out;
    t = t.substr(1, t.size() - 2);
    for (size_t i = 0; i < t.size();) {
        if (t[i] == ',' || std::isspace(static_cast<unsigned char>(t[i]))) { ++i; continue; }
        size_t end = i + 1;
        if (t[i] == '"' || t[i] == '\'') {
            for (; end < t.size() && t[end] != t[i]; ++end) {
                if (t[i] != '"' || t[end] != '\\' || end + 1 == t.size()) continue;
                // `"D:\models\"`: a folder that ends with a single backslash, not an escaped quote
                const size_t next = t.find_first_not_of(" \t", end + 2);
                if (t[end + 1] == '"' && (next == std::string::npos || t[next] == ',')) continue;
                ++end;
            }
            end = std::min(end + 1, t.size());
        } else {
            while (end < t.size() && t[end] != ',') ++end;
        }
        if (std::string item = stripQuotes(t.substr(i, end - i)); !item.empty()) out.push_back(std::move(item));
        i = end;
    }
    return out;
}

bool parseBool(const std::string& v, bool def) {
    std::string t = trim(v);
    std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (t == "true" || t == "1" || t == "yes") return true;
    if (t == "false" || t == "0" || t == "no") return false;
    return def;
}

std::string formatArray(const std::vector<std::string>& v) {
    std::ostringstream o;
    o << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o << ", ";
        o << quoted(v[i]);
    }
    o << "]";
    return o.str();
}

/// Sets one value in a settings file and leaves all other lines alone.
bool setInFile(const fs::path& file, const std::string& section, const std::string& key, const std::string& value, std::string* err_out) {
    std::vector<std::string> lines;
    {
        std::ifstream in(file, std::ios::binary);
        for (std::string l; std::getline(in, l);) lines.push_back(l);
    }
    const std::string end = !lines.empty() && !lines[0].empty() && lines[0].back() == '\r' ? "\r" : "";
    const std::string line = key + " = " + value + end;
    size_t at = lines.size();  // where the line goes if the key is not there
    bool inside = false, done = false;
    for (size_t i = 0; i < lines.size() && !done; ++i) {
        const std::string l = trim(stripComment(lines[i]));
        if (!l.empty() && l.front() == '[' && l.back() == ']') {
            inside = trim(l.substr(1, l.size() - 2)) == section;
            if (inside) at = i + 1;
        } else if (inside && trim(l.substr(0, l.find('='))) == key) {
            lines[i] = line;
            done = true;
        }
    }
    if (!done) {
        if (at == lines.size()) {
            lines.push_back("[" + section + "]" + end);
            at = lines.size();
        }
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(at), line);
    }
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    const fs::path fresh = file.string() + ".new";
    {
        std::ofstream out(fresh, std::ios::binary);
        for (const auto& l : lines) out << l << "\n";
        if (!out.flush()) ec = std::make_error_code(std::errc::io_error);
    }
    if (!ec) fs::rename(fresh, file, ec);
    if (!ec) return true;
    std::error_code ignored;
    fs::remove(fresh, ignored);
    if (err_out) *err_out = "Unable to write config file: " + file.string();
    return false;
}

} // namespace

std::string detectRepoRoot() {
    if (const char* env = std::getenv("HYDROXL_ROOT"); env && env[0] != '\0') {
        return std::string(env);
    }
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    if (!ec) {
        // Walk up looking for .hydroxl/config.toml or CMakeLists.txt + hydroxl launcher
        fs::path p = cur;
        for (int depth = 0; depth < 6; ++depth) {
            if (fs::exists(p / ".hydroxl" / "config.toml", ec) ||
                (fs::exists(p / "CMakeLists.txt", ec) && fs::exists(p / "hydroxl", ec))) {
                return p.string();
            }
            if (!p.has_parent_path() || p.parent_path() == p) break;
            p = p.parent_path();
        }
        return cur.string();
    }
    return ".";
}

std::string HydroXLConfig::resolvePath(const std::string& p) const {
    if (p.empty()) return p;
    fs::path fp(p);
    if (fp.is_absolute()) return fp.string();
    return (fs::path(repo_root) / fp).lexically_normal().string();
}

bool HydroXLConfig::load(const std::string& root_dir, std::string* err_out) {
    repo_root = root_dir.empty() ? detectRepoRoot() : root_dir;
    config_path = (fs::path(repo_root) / ".hydroxl" / "config.toml").string();

    std::ifstream in(config_path);
    if (!in) {
        if (err_out) *err_out = "Config file not found: " + config_path + " (using defaults)";
        return false;
    }

    read(in);
    const std::vector<std::string> shared = external_dirs;
    if (std::ifstream local(fs::path(repo_root) / ".hydroxl" / "local.toml"); local) {
        external_dirs.clear();
        read(local);
        external_dirs.insert(external_dirs.begin(), shared.begin(), shared.end());
    }
    return true;
}

void HydroXLConfig::read(std::istream& in) {
    std::string section;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(stripComment(line));
        if (line.empty()) continue;
        if (line.front() == '[' && line.back() == ']') {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = trim(line.substr(0, eq));
        std::string val = trim(line.substr(eq + 1));

        try {
            if (section == "model") {
                if (key == "default_path") default_model = stripQuotes(val);
                else if (key == "directories") model_dirs = parseStringArray(val);
                else if (key == "external_directories") external_dirs = parseStringArray(val);
                else if (key == "ask_to_search") ask_to_search = parseBool(val, false);
            } else if (section == "runtime") {
                if (key == "default_backend") default_backend = stripQuotes(val);
                else if (key == "context_length" || key == "max_tokens") {
                    // A limit that somebody set must not get lost without a word.
                    const bool context = key == "context_length";
                    const std::string v = stripQuotes(val);
                    int n = 0;
                    if (!agr::generation::parseTokenLimit(v, n)) {
                        std::cerr << "Warning: " << config_path << ": " << key << " = " << val << " is neither a positive number nor "
                                  << (context ? "\"auto\"" : "\"unlimited\"") << " and is ignored.\n";
                    } else {
                        (context ? context_length : max_tokens) = context ? std::max(n, 0) : n;
                    }
                }
                else if (key == "temperature") temperature = std::stof(val);
                else if (key == "top_p") top_p = std::stof(val);
                else if (key == "top_k") top_k = std::stoi(val);
                else if (key == "repeat_penalty") repeat_penalty = std::stof(val);
                else if (key == "seed") seed = static_cast<uint32_t>(std::stoul(val));
                else if (key == "threads") threads = std::stoi(val);
                else if (key == "chat_mode") chat_mode = stripQuotes(val);
                else if (key == "think") think = parseBool(val, false);
                else if (key == "runtime_identity") runtime_identity = parseBool(val, true);
                else if (key == "math_assist") math_assist = parseBool(val, true);
                else if (key == "reuse_kv_prefix") reuse_kv_prefix = parseBool(val, true);
                else if (key == "system_prompt") system_prompt = stripQuotes(val);
                else if (key == "verbose") verbose = parseBool(val, false);
            } else if (section == "benchmark") {
                if (key == "prompt") bench_prompt = stripQuotes(val);
                else if (key == "context_length") bench_context_length = std::stoi(val);
                else if (key == "max_tokens") bench_max_tokens = std::stoi(val);
                else if (key == "warmup_runs") bench_warmup_runs = std::stoi(val);
                else if (key == "measured_runs") bench_measured_runs = std::stoi(val);
                else if (key == "output_dir") bench_output_dir = stripQuotes(val);
                else if (key == "log_dir") bench_log_dir = stripQuotes(val);
            } else if (section == "updates") {
                if (key == "check") update_check = parseBool(val, true);
            } else if (section == "paths") {
                if (key == "history_dir") history_dir = stripQuotes(val);
                else if (key == "log_dir") log_dir = stripQuotes(val);
                else if (key == "cache_dir") cache_dir = stripQuotes(val);
            }
        } catch (...) {
            // Keep default value on malformed numeric field rather than crashing.
        }
    }
}

bool HydroXLConfig::addExternalDirs(const std::vector<std::string>& dirs, std::string* err_out) {
    external_dirs.insert(external_dirs.end(), dirs.begin(), dirs.end());
#if defined(HYDROXL_PACKAGED)
    return setInFile(config_path, "model", "external_directories", formatArray(external_dirs), err_out);
#else
    const fs::path file = fs::path(repo_root) / ".hydroxl" / "local.toml";
    HydroXLConfig local;
    if (std::ifstream in(file); in) local.read(in);
    local.external_dirs.insert(local.external_dirs.end(), dirs.begin(), dirs.end());
    return setInFile(file, "model", "external_directories", formatArray(local.external_dirs), err_out);
#endif
}

bool HydroXLConfig::searchOffered() {
    if (!ask_to_search) return true;
    ask_to_search = false;
    return setInFile(config_path, "model", "ask_to_search", "false", nullptr);
}

bool HydroXLConfig::save(std::string* err_out) const {
    std::error_code ec;
    fs::path p(config_path.empty() ? (fs::path(repo_root) / ".hydroxl" / "config.toml") : fs::path(config_path));
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p);
    if (!out) {
        if (err_out) *err_out = "Unable to write config file: " + p.string();
        return false;
    }
    out << "# HydroXL Runtime Configuration\n\n"
        << "[model]\n"
        << "default_path = " << quoted(default_model) << "\n"
        << "directories = " << formatArray(model_dirs) << "\n"
        << "external_directories = " << formatArray(external_dirs) << "\n"
        << "ask_to_search = " << (ask_to_search ? "true" : "false") << "\n\n"
        << "[runtime]\n"
        << "default_backend = " << quoted(default_backend) << "\n"
        << "context_length = " << (context_length > 0 ? std::to_string(context_length) : "\"auto\"") << "\n"
        << "max_tokens = " << (max_tokens > 0 ? std::to_string(max_tokens) : "\"unlimited\"") << "\n"
        << "temperature = " << temperature << "\n"
        << "top_p = " << top_p << "\n"
        << "top_k = " << top_k << "\n"
        << "repeat_penalty = " << repeat_penalty << "\n"
        << "seed = " << seed << "\n"
        << "threads = " << threads << "\n"
        << "chat_mode = " << quoted(chat_mode) << "\n"
        << "think = " << (think ? "true" : "false") << "\n"
        << "runtime_identity = " << (runtime_identity ? "true" : "false") << "\n"
        << "math_assist = " << (math_assist ? "true" : "false") << "\n"
        << "reuse_kv_prefix = " << (reuse_kv_prefix ? "true" : "false") << "\n"
        << "system_prompt = " << quoted(system_prompt) << "\n"
        << "verbose = " << (verbose ? "true" : "false") << "\n\n"
        << "[benchmark]\n"
        << "prompt = " << quoted(bench_prompt) << "\n"
        << "context_length = " << bench_context_length << "\n"
        << "max_tokens = " << bench_max_tokens << "\n"
        << "warmup_runs = " << bench_warmup_runs << "\n"
        << "measured_runs = " << bench_measured_runs << "\n"
        << "output_dir = " << quoted(bench_output_dir) << "\n"
        << "log_dir = " << quoted(bench_log_dir) << "\n\n"
        << "[updates]\n"
        << "check = " << (update_check ? "true" : "false") << "\n\n"
        << "[paths]\n"
        << "history_dir = " << quoted(history_dir) << "\n"
        << "log_dir = " << quoted(log_dir) << "\n"
        << "cache_dir = " << quoted(cache_dir) << "\n";
    return out.good();
}

} // namespace hydroxl_cli
