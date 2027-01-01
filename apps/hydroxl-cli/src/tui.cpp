// apps/hydroxl-cli/src/tui.cpp
#include "tui.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace hydroxl_cli {
namespace tui {

namespace {

// Alternate screen, hidden cursor, mouse buttons (1000) with coordinates as text (1006); and back.
constexpr char kOpen[] = "\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h";
constexpr char kClose[] = "\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l";

Event click(int button, bool released, int column, int row) {
    Event e;
    const int b = button & ~(4 | 8 | 16);  // without Shift, Alt and Ctrl
    if (b == 64) e.key = Key::UP;          // wheel
    else if (b == 65) e.key = Key::DOWN;
    else if (b == 0 && released) {
        e.key = Key::CLICK;
        e.row = row;
        e.column = column;
    }
    return e;
}

Key arrow(char c) {
    switch (c) {
        case 'A': return Key::UP;
        case 'B': return Key::DOWN;
        case 'C': return Key::RIGHT;
        case 'D': return Key::LEFT;
        case 'H': return Key::HOME;
        case 'F': return Key::END;
        case 'Z': return Key::UP;  // Shift+Tab
        default:  return Key::NONE;
    }
}

} // namespace

bool InputDecoder::next(Event& e) {
    e = Event{};
    if (buf_.empty()) return false;
    const unsigned char c = static_cast<unsigned char>(buf_[0]);
    if (c != 0x1b) {
        buf_.erase(0, 1);
        if (c == '\r' || c == '\n') e.key = Key::ENTER;
        else if (c == 0x03 || c == 0x04) e.key = Key::INTERRUPT;
        else if (c == 0x7f || c == 0x08) e.key = Key::BACKSPACE;
        else if (c == '\t') e.key = Key::DOWN;
        else if (c >= 0x20) {
            e.key = Key::TEXT;
            e.text = static_cast<char>(c);
        }
        return true;
    }
    if (buf_.size() < 2) return false;
    if (buf_[1] == 'O') {  // cursor keys in application mode
        if (buf_.size() < 3) return false;
        e.key = buf_[2] == 'M' ? Key::ENTER : arrow(buf_[2]);
        buf_.erase(0, 3);
        return true;
    }
    if (buf_[1] != '[') {
        buf_.erase(0, 1);
        e.key = Key::ESCAPE;
        return true;
    }
    size_t end = 2;
    while (end < buf_.size() && (buf_[end] < 0x40 || buf_[end] > 0x7e)) ++end;
    if (end == buf_.size()) {
        if (buf_.size() < 64) return false;
        buf_.clear();  // no terminal sends this
        return true;
    }
    const std::string arguments = buf_.substr(2, end - 2);
    const char kind = buf_[end];
    if (kind == 'M' && arguments.empty()) {  // mouse report of old terminals: three bytes follow
        if (buf_.size() < end + 4) return false;
        const auto value = [&](size_t i) { return static_cast<unsigned char>(buf_[end + i]) - 32; };
        const bool released = (value(1) & 3) == 3;
        e = click(released ? value(1) & ~3 : value(1), released, value(2), value(3));
        buf_.erase(0, end + 4);
        return true;
    }
    buf_.erase(0, end + 1);
    if ((kind == 'M' || kind == 'm') && arguments[0] == '<') {
        int v[3] = {0, 0, 0};
        size_t at = 0;
        for (size_t i = 1; i < arguments.size() && at < 3; ++i) {
            if (arguments[i] == ';') ++at;
            else if (arguments[i] >= '0' && arguments[i] <= '9' && v[at] < 100000) v[at] = 10 * v[at] + (arguments[i] - '0');
        }
        e = click(v[0], kind == 'm', v[1], v[2]);
    } else if (kind == '~') {
        const int n = std::atoi(arguments.c_str());
        e.key = n == 1 || n == 7 ? Key::HOME : n == 4 || n == 8 ? Key::END : n == 5 ? Key::PAGE_UP : n == 6 ? Key::PAGE_DOWN : Key::NONE;
    } else {
        e.key = arrow(kind);
    }
    return true;
}

bool InputDecoder::timeout(Event& e) {
    e = Event{};
    if (buf_.empty()) return false;
    if (buf_.size() == 1) e.key = Key::ESCAPE;  // more is a sequence whose end was lost: never take that for Escape
    buf_.clear();
    return true;
}

int width(const std::string& s) {
    return static_cast<int>(std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

std::string fit(const std::string& s, int columns) {
    if (width(s) <= columns) return s;
    if (columns <= 0) return "";
    size_t i = 0;
    for (int n = 0; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) continue;
        if (++n == columns) break;
    }
    return s.substr(0, i) + "\xE2\x80\xA6";  // …
}

#if defined(_WIN32)

namespace {
HANDLE g_in = INVALID_HANDLE_VALUE, g_out = INVALID_HANDLE_VALUE;
DWORD g_in_mode = 0, g_out_mode = 0;

HANDLE outputConsole() {
    DWORD mode = 0;
    for (DWORD id : {STD_OUTPUT_HANDLE, STD_ERROR_HANDLE}) {
        const HANDLE h = GetStdHandle(id);
        if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) return h;
    }
    return INVALID_HANDLE_VALUE;
}

void put(const std::string& s) {
    DWORD n = 0;
    WriteFile(g_out, s.data(), static_cast<DWORD>(s.size()), &n, nullptr);
}
} // namespace

bool Screen::available() {
    DWORD mode = 0;
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    return in != INVALID_HANDLE_VALUE && GetConsoleMode(in, &mode) && outputConsole() != INVALID_HANDLE_VALUE;
}

Screen::Screen() {
    if (!available()) return;
    g_in = GetStdHandle(STD_INPUT_HANDLE);
    g_out = outputConsole();
    if (!GetConsoleMode(g_in, &g_in_mode) || !GetConsoleMode(g_out, &g_out_mode)) return;
    // Without ENABLE_QUICK_EDIT_MODE the window passes clicks on.
    if (!SetConsoleMode(g_in, ENABLE_VIRTUAL_TERMINAL_INPUT | ENABLE_EXTENDED_FLAGS)) return;
    if (!SetConsoleMode(g_out, g_out_mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
        SetConsoleMode(g_in, g_in_mode);
        return;
    }
    ok_ = true;
    put(kOpen);
    updateSize();
}

Screen::~Screen() {
    if (!ok_) return;
    put(kClose);
    SetConsoleMode(g_out, g_out_mode);
    FlushConsoleInputBuffer(g_in);
    SetConsoleMode(g_in, g_in_mode);
}

void Screen::updateSize() {
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (!GetConsoleScreenBufferInfo(g_out, &info)) return;
    rows_ = info.srWindow.Bottom - info.srWindow.Top + 1;
    columns_ = info.srWindow.Right - info.srWindow.Left + 1;
}

Event Screen::read() {
    Event e;
    while (true) {
        if (decoder_.next(e)) return e;
        const DWORD ready = WaitForSingleObject(g_in, decoder_.waiting() ? 60 : 250);
        if (ready == WAIT_TIMEOUT) {
            if (decoder_.timeout(e)) return e;
            const int r = rows_, c = columns_;
            updateSize();
            if (r != rows_ || c != columns_) return e;
            continue;
        }
        INPUT_RECORD rec{};
        DWORD n = 0;
        if (ready != WAIT_OBJECT_0 || !ReadConsoleInputW(g_in, &rec, 1, &n)) {
            e.key = Key::CLOSED;
            return e;
        }
        if (n == 0 || rec.EventType != KEY_EVENT || !rec.Event.KeyEvent.bKeyDown) continue;
        const wchar_t ch = rec.Event.KeyEvent.uChar.UnicodeChar;
        if (ch > 0 && ch < 128) {
            const char c = static_cast<char>(ch);
            decoder_.feed(&c, 1);
        }
    }
}

#else

namespace {

int g_out = -1;
termios g_before{};
volatile std::sig_atomic_t g_active = 0;
constexpr int kSignals[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT};
struct sigaction g_old[4];

void put(const char* s, size_t n) {
    while (n > 0) {
        const ssize_t w = ::write(g_out, s, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        s += w;
        n -= static_cast<size_t>(w);
    }
}

// Only calls that are allowed in a signal handler.
void onSignal(int sig) {
    if (g_active) {
        put(kClose, sizeof(kClose) - 1);
        tcsetattr(STDIN_FILENO, TCSANOW, &g_before);
        g_active = 0;
    }
    std::signal(sig, SIG_DFL);
    ::raise(sig);
}

int outputTerminal() { return isatty(STDOUT_FILENO) ? STDOUT_FILENO : isatty(STDERR_FILENO) ? STDERR_FILENO : -1; }

} // namespace

bool Screen::available() {
    const char* type = std::getenv("TERM");
    return isatty(STDIN_FILENO) && outputTerminal() >= 0 && type && *type && std::strcmp(type, "dumb") != 0;
}

Screen::Screen() {
    if (!available() || tcgetattr(STDIN_FILENO, &g_before) != 0) return;
    g_out = outputTerminal();
    struct sigaction sa{};
    sa.sa_handler = onSignal;
    sigemptyset(&sa.sa_mask);
    for (size_t i = 0; i < 4; ++i) sigaction(kSignals[i], &sa, &g_old[i]);
    termios raw = g_before;
    raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO | ISIG | IEXTEN);
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON | ICRNL | INLCR);
    raw.c_cc[VMIN] = 1;
    raw.c_cc[VTIME] = 0;
    g_active = 1;
    if (tcsetattr(STDIN_FILENO, TCSADRAIN, &raw) != 0) {
        g_active = 0;
        for (size_t i = 0; i < 4; ++i) sigaction(kSignals[i], &g_old[i], nullptr);
        return;
    }
    ok_ = true;
    put(kOpen, sizeof(kOpen) - 1);
    updateSize();
}

Screen::~Screen() {
    if (!ok_) return;
    put(kClose, sizeof(kClose) - 1);
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_before);  // also drops mouse reports that are still on their way
    g_active = 0;
    for (size_t i = 0; i < 4; ++i) sigaction(kSignals[i], &g_old[i], nullptr);
}

void Screen::updateSize() {
    winsize w{};
    if (ioctl(g_out, TIOCGWINSZ, &w) != 0 || w.ws_row == 0 || w.ws_col == 0) return;
    rows_ = w.ws_row;
    columns_ = w.ws_col;
}

Event Screen::read() {
    Event e;
    while (true) {
        if (decoder_.next(e)) return e;
        // select, because poll does not work with terminals given as /dev/tty on macOS
        fd_set set;
        FD_ZERO(&set);
        FD_SET(STDIN_FILENO, &set);
        timeval wait{0, decoder_.waiting() ? 60000 : 250000};
        const int ready = ::select(STDIN_FILENO + 1, &set, nullptr, nullptr, &wait);
        if (ready < 0 && errno == EINTR) continue;
        if (ready == 0) {
            if (decoder_.timeout(e)) return e;
            const int r = rows_, c = columns_;
            updateSize();
            if (r != rows_ || c != columns_) return e;
            continue;
        }
        char buf[256];
        const ssize_t n = ready > 0 ? ::read(STDIN_FILENO, buf, sizeof(buf)) : -1;
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            e.key = Key::CLOSED;
            return e;
        }
        decoder_.feed(buf, static_cast<size_t>(n));
    }
}

namespace {
void put(const std::string& s) { put(s.data(), s.size()); }
} // namespace

#endif

void Screen::draw(const std::vector<Row>& rows) {
    static const bool color = std::getenv("NO_COLOR") == nullptr;
    std::string out = "\x1b[H";
    const size_t n = std::min(rows.size(), static_cast<size_t>(std::max(1, rows_)));
    for (size_t i = 0; i < n; ++i) {
        const Row& r = rows[i];
        const char* style = r.style == Style::TITLE ? (color ? "\x1b[1;36m" : "\x1b[1m")
                          : r.style == Style::CURRENT ? (color ? "\x1b[1;32m" : "\x1b[1m")
                          : r.style == Style::DIM ? "\x1b[2m"
                          : r.style == Style::WARNING ? (color ? "\x1b[33m" : "") : "";
        out += std::string(i ? "\r\n" : "") + style + fit(r.text, columns_ - 1) + "\x1b[0m\x1b[K";
    }
    put(out + "\x1b[J");
}

} // namespace tui
} // namespace hydroxl_cli
