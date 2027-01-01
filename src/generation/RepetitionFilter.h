// src/generation/RepetitionFilter.h
// Keeps repeated text out of a reply while it is being written, for any model: it sees text, not tokens.
//
// The reply is split into units: a sentence, a line, or a whole fenced code block. A unit that begins like an earlier
// one is held back until it turns out to be different, which usually takes a word or two. Units that are the same are
// left out once they add up to a passage:
//   - a code block;
//   - whole paragraphs or lists with 20 words or more, in the same order as before (a section, the whole answer);
//   - a sentence or a few that directly follow what they repeat.
// Anything less is shown: terms, headings, short phrases, verse, table rows, lines within a code block, and a paragraph
// or list that only has some sentences or items in common with an earlier one.
// So may whole paragraphs in a section that began with something new: letters to several people share most of their text.
// ListLoop and LoopGuard watch what is shown for loops of other shapes.
//
// One repeat is only left out. looping() means that nothing new comes any more, so the caller should stop.
#pragma once

#include "generation/LoopGuard.h"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace agr {
namespace generation {

/// Recognizes a list that goes round in circles although its items come with new numbers or in another order.
///
/// Items that were in the same list before are held back. A new item, or anything else, brings them back: steps may be
/// repeated. Only when the same ones come yet again is it a loop, and then none of the repeats has been shown.
class ListLoop {
public:
    /// Returns what can be shown. `replay`: the text was shown before, so nothing is held back.
    std::string feed(const std::string& text, bool replay);
    /// What is still held back.
    std::string finish();
    bool looping() const { return looping_; }

private:
    struct Item { std::string text; size_t indent = 0; bool may_repeat = false; };
    enum class Line { BEGINS, NUMBER, ITEM, OTHER };

    void take(char c, bool replay);
    void endLine();
    void show();
    void endsList();

    std::vector<Item> items_;            ///< Of the list so far
    std::string out_, held_;
    std::string line_;                   ///< Of the current line, what is held back
    std::string start_, text_, fence_;   ///< Its number, and what follows
    std::map<std::string, int> repeats_; ///< Held back, and how often
    size_t held_items_ = 0, indent_ = 0;
    Line kind_ = Line::BEGINS;
    bool open_ = false;                  ///< The line is shown as it comes
    bool looping_ = false;
};

class RepetitionFilter {
public:
    using Emit = std::function<void(const std::string&)>;

    /// `repetition_requested`: the user asked for repeated text, so nothing is held back or left out.
    explicit RepetitionFilter(Emit emit = nullptr, bool repetition_requested = false)
        : emit_(std::move(emit)), off_(repetition_requested), guard_(repetition_requested) {}

    /// Called with "code" or "text" when something is left out where the text before it has announced it.
    void onLeftOut(std::function<void(const char*)> f) { on_left_out_ = std::move(f); }

    /// Takes text as the model produces it. True once the text is looping.
    bool feed(const std::string& chunk);

    /// Call when the reply is over: shows what is still held back, unless it is a repeat.
    void finish();

    /// Starts again from text that was shown before, without showing it again. The next text continues it.
    void resume(const std::string& shown);

    bool looping() const { return looping_; }
    /// False if the user has already seen part of a loop, so that the reply cannot just go on after text().
    bool clean() const { return keep_ >= shown_.size(); }
    const char* reason() const { return reason_; }
    /// Exactly what was shown.
    const std::string& text() const { return shown_; }
    /// What belongs into the conversation: text() without the part of a loop that was shown.
    std::string worthKeeping() const { return shown_.substr(0, keep_); }
    int passagesLeftOut() const { return passages_; }
    int codeBlocksLeftOut() const { return code_blocks_; }

private:
    struct Unit {
        std::string norm;   ///< Whitespace collapsed; the exact lines of a code block
        size_t words = 0;   ///< 0 if it may repeat
        bool code = false;
        bool large = false; ///< A code block worth leaving out on its own
        bool fresh = true;  ///< Was not there before
        bool title = false; ///< A heading or a line across: begins a section, but says nothing itself
        bool label = false; ///< "Dear Ms. Smith,": begins a section and is something new
    };

    void take(char c);
    void add(char c);
    void endUnit(bool newline);
    void repeated(Unit u, const std::vector<size_t>& same);
    void endParagraph();
    bool inNewSection(size_t earlier) const;
    void differs();
    void leaveOut();
    void show(bool last = false);
    Unit current(bool newline) const;
    bool closesCode() const;

    Emit emit_;
    std::function<void(const char*)> on_left_out_;
    bool off_ = false, replay_ = false, looping_ = false;
    ListLoop lists_;
    LoopGuard guard_;
    const char* reason_ = "";
    std::string shown_, out_, waiting_;
    size_t keep_ = std::string::npos;
    int passages_ = 0, code_blocks_ = 0;

    std::vector<Unit> units_;                  ///< Shown so far
    // The unit being received
    std::string raw_, norm_, line_, spaces_;
    std::vector<size_t> like_;                 ///< Units that begin like it
    bool open_ = false;                        ///< It is new, so it is shown as it comes
    bool code_ = false, info_line_ = false, space_ = false, blank_before_ = true, line_start_ = true;
    size_t fence_ = 0;
    // Units before it that are repeats
    std::vector<Unit> held_;
    std::string held_raw_;
    std::vector<size_t> run_;                  ///< Units that the last one repeats, as the end of a run
    size_t run_words_ = 0;
    bool whole_paragraph_ = false;             ///< The run began at the start of a paragraph
    bool leaving_out_ = false;
    std::map<std::string, int> again_;         ///< Left out since the last new text
    size_t again_words_ = 0;
};

} // namespace generation
} // namespace agr
