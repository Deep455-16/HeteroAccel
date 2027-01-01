// apps/hydroxl-cli/src/terminal.cpp
#include "terminal.h"

#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>

#if defined(_WIN32)
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

namespace hydroxl_cli {
namespace term {

namespace {
bool g_color_override_set = false;
bool g_color_enabled = false;
} // namespace

bool isTty() {
    return isatty(fileno(stdout)) != 0;
}

bool isInteractive() {
    return isatty(fileno(stdin)) != 0 && (isTty() || isatty(fileno(stderr)) != 0);
}

void setColorEnabled(bool enabled) {
    g_color_override_set = true;
    g_color_enabled = enabled;
}

bool colorEnabled() {
    return g_color_override_set ? g_color_enabled : isTty();
}

const char* reset()  { return colorEnabled() ? "\033[0m" : ""; }
const char* bold()   { return colorEnabled() ? "\033[1m" : ""; }
const char* dim()    { return colorEnabled() ? "\033[2m" : ""; }
const char* green()  { return colorEnabled() ? "\033[32m" : ""; }
const char* cyan()   { return colorEnabled() ? "\033[36m" : ""; }
const char* yellow() { return colorEnabled() ? "\033[33m" : ""; }
const char* red()    { return colorEnabled() ? "\033[31m" : ""; }

void clearScreen() {
    if (isTty()) {
        std::cout << "\033[2J\033[H" << std::flush;
    }
}

void printBanner(const std::string& model_label,
                 const std::string& backend_label,
                 const std::string& device_label,
                 const std::string& status_label) {
    std::cout << cyan() << bold()
              << "╭──────────────────────────────────────────────╮\n"
              << "│             HYDROXL LOCAL AI                 │\n"
              << "│        Heterogeneous Inference Runtime       │\n"
              << "╰──────────────────────────────────────────────╯\n"
              << reset() << "\n"
              << bold() << "Model:   " << reset() << model_label << "\n"
              << bold() << "Backend: " << reset() << backend_label << "\n"
              << bold() << "Device:  " << reset() << device_label << "\n"
              << bold() << "Status:  " << reset() << green() << status_label << reset() << "\n\n";
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string printable(std::string s) {
    for (char& c : s) {
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7f) c = '?';
    }
    return s;
}

std::string formatBytes(uint64_t bytes) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    if (bytes >= static_cast<uint64_t>(kGiB)) {
        o << (static_cast<double>(bytes) / kGiB) << " GiB";
    } else if (bytes >= static_cast<uint64_t>(kMiB)) {
        o << (static_cast<double>(bytes) / kMiB) << " MiB";
    } else if (bytes >= static_cast<uint64_t>(kKiB)) {
        o << (static_cast<double>(bytes) / kKiB) << " KiB";
    } else {
        o << bytes << " B";
    }
    return o.str();
}

} // namespace term
} // namespace hydroxl_cli
