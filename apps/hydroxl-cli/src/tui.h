// apps/hydroxl-cli/src/tui.h
// Full-screen menus in the terminal: keys and mouse clicks in, lines of text out.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace hydroxl_cli {
namespace tui {

enum class Key {
    NONE,  ///< Nothing of interest, or the window changed its size: draw again
    UP, DOWN, LEFT, RIGHT, HOME, END, PAGE_UP, PAGE_DOWN,
    ENTER, ESCAPE, BACKSPACE, TEXT, CLICK,
    INTERRUPT,  ///< Ctrl+C or Ctrl+D
    CLOSED,     ///< The terminal is gone
};

struct Event {
    Key  key = Key::NONE;
    char text = 0;           ///< TEXT
    int  row = 0, column = 0;  ///< CLICK, counted from 1
};

/// Turns what a terminal sends into events. A click counts when the left button is released, so that nothing of it is
/// left over for the program that reads next.
class InputDecoder {
public:
    void feed(const char* data, size_t n) { buf_.append(data, n); }
    /// False if there is no complete event.
    bool next(Event& e);
    /// Something incomplete is waiting. An Escape key looks like the start of an arrow key until nothing follows it.
    bool waiting() const { return !buf_.empty(); }
    /// Nothing followed.
    bool timeout(Event& e);

private:
    std::string buf_;
};

enum class Style { PLAIN, TITLE, CURRENT, DIM, WARNING };

struct Row {
    std::string text;
    Style       style = Style::PLAIN;
    int         item = -1;                ///< What a click on this row means to the menu
    int         less = 0, more = 0;       ///< Columns of its "‹" and "›", if any
};

/// Columns a text takes up, and its beginning that fits into `columns`. One column per character.
int width(const std::string& s);
std::string fit(const std::string& s, int columns);

/// Takes over the terminal while it exists and gives it back as it was, also when the program is terminated.
class Screen {
public:
    /// Keyboard input and text output both belong to a terminal that understands cursor movement.
    static bool available();

    Screen();
    ~Screen();
    Screen(const Screen&) = delete;
    Screen& operator=(const Screen&) = delete;

    bool ok() const { return ok_; }
    int  rows() const { return rows_; }
    int  columns() const { return columns_; }
    void draw(const std::vector<Row>& rows);
    Event read();

private:
    void updateSize();

    bool ok_ = false;
    int  rows_ = 24, columns_ = 80;
    InputDecoder decoder_;
};

} // namespace tui
} // namespace hydroxl_cli
