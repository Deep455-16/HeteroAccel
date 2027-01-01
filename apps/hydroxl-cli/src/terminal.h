// apps/hydroxl-cli/src/terminal.h
// Portable terminal formatting, ANSI TTY detection, banners, and JSON escaping.
#pragma once

#include <cstdint>
#include <string>

namespace hydroxl_cli {

namespace term {

bool isTty();
/// Someone can be asked: the keyboard and at least one output are a terminal.
bool isInteractive();
void setColorEnabled(bool enabled);
bool colorEnabled();

const char* reset();
const char* bold();
const char* dim();
const char* green();
const char* cyan();
const char* yellow();
const char* red();

void clearScreen();
void printBanner(const std::string& model_label,
                 const std::string& backend_label,
                 const std::string& device_label,
                 const std::string& status_label);

std::string jsonEscape(const std::string& s);
std::string formatBytes(uint64_t bytes);
/// Text from a file name or a model file, without control characters that the terminal would obey.
std::string printable(std::string s);

} // namespace term

} // namespace hydroxl_cli
