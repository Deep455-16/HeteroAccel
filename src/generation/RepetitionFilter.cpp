// src/generation/RepetitionFilter.cpp
#include "generation/RepetitionFilter.h"

#include <algorithm>
#include <utility>

namespace agr {
namespace generation {

namespace {

constexpr size_t kPassage = 20;        // words that make a passage
constexpr size_t kFollowing = 5;       // the same, for a unit that directly follows itself
constexpr size_t kFollowingRun = 8;    // ... and for several units
constexpr size_t kVerseLine = 12;      // lines up to this length may be verse
constexpr size_t kCodeLines = 4, kCodeBytes = 100;
constexpr size_t kNothingNew = 400;    // words left out in a row before the reply counts as looping
constexpr size_t kLabel = 12;          // words in a line that may begin a section
constexpr size_t kUnits = 4000;        // units remembered
constexpr size_t kItemWords = 6;       // words that make a list item more than "Yes" or "Easy to read"
constexpr size_t kLoopItems = 4;       // so many of them, and so many of these once more, are a loop
constexpr size_t kFewItems = 8, kManyItems = 32;  // repeats held back: without enough different ones, and at most

bool isSpace(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

bool endsWith(const std::string& s, const char* end) {
    const std::string e(end);
    return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

size_t countWords(const std::string& s) {
    size_t words = 0, wide = 0;
    bool letters = false;
    for (char ch : s + ' ') {
        const auto c = static_cast<unsigned char>(ch);
        if (c == ' ') {
            words += letters;
            letters = false;
        } else {
            letters = letters || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
            wide += c >= 0xE3 && c <= 0xED;  // Chinese, Japanese and Korean: about two characters to a word
        }
    }
    return std::max(words, wide / 2);
}

bool endsSentence(const std::string& norm) {
    const size_t i = norm.find_last_not_of("*_\"')]");
    if (i == std::string::npos || (norm[i] != '.' && norm[i] != '!' && norm[i] != '?')) return false;
    return countWords(norm) > 0;  // "1." begins a list item
}

} // namespace

std::string ListLoop::feed(const std::string& text, bool replay) {
    for (char c : text) {
        take(c, replay);
        if (looping_) break;
    }
    return replay ? finish() : std::exchange(out_, {});
}

std::string ListLoop::finish() {
    if (!looping_) show();
    open_ = kind_ == Line::ITEM;
    return std::exchange(out_, {});
}

void ListLoop::show() {
    out_ += held_ + line_;
    held_.clear();
    line_.clear();
    repeats_.clear();
    held_items_ = 0;
}

void ListLoop::endsList() {
    items_.clear();
    show();
}

void ListLoop::take(char c, bool replay) {
    line_ += c;
    if (c == '\n') return endLine();
    if (!fence_.empty()) {
        text_ += c;
        return show();
    }
    if (kind_ == Line::BEGINS || kind_ == Line::NUMBER) {
        if (start_.empty() && (c == ' ' || c == '\t')) {
            ++indent_;
            return;
        }
        start_ += c;
        if (kind_ == Line::NUMBER) {
            kind_ = c == ' ' ? Line::ITEM : Line::OTHER;  // other than "- " or "3. ": "**bold", "3.14", "---"
        } else {
            static const std::string bullet = "\xE2\x80\xA2";  // •
            const bool digits = start_.find_first_not_of("0123456789") == std::string::npos;
            const bool numbered = start_.size() > 1 && start_.find_first_not_of("0123456789") == start_.size() - 1 && (c == '.' || c == ')');
            if (start_ == "-" || start_ == "*" || start_ == "+" || start_ == bullet || numbered) kind_ = Line::NUMBER;
            else if (!digits && bullet.compare(0, start_.size(), start_) != 0) kind_ = Line::OTHER;
        }
        if (kind_ != Line::OTHER) return;
        text_ = start_;
        if (indent_ == 0) endsList();
        return show();
    }
    text_ += c;
    if (kind_ == Line::ITEM && !open_) {
        open_ = replay || std::none_of(items_.begin(), items_.end(), [&](const Item& i) { return !i.may_repeat && i.text.compare(0, text_.size(), text_) == 0; });
    }
    if (kind_ != Line::ITEM || open_) show();
}

void ListLoop::endLine() {
    if (!fence_.empty()) {
        const size_t a = text_.find_first_not_of(" \t");
        if (a != std::string::npos && text_.compare(a, fence_.size(), fence_) == 0) fence_.clear();
        show();
    } else if (kind_ == Line::ITEM) {
        text_.erase(text_.find_last_not_of(" \t\r") + 1);
        const auto item = std::find_if(items_.begin(), items_.end(), [&](const Item& i) { return i.text == text_; });
        const bool known = item != items_.end();
        if (!known || open_ || item->may_repeat) {
            show();
            if (!known) {
                // What was below the item before may come below this one as well.
                items_.erase(std::remove_if(items_.begin(), items_.end(), [&](const Item& i) { return i.indent > indent_; }), items_.end());
                items_.push_back({text_, indent_, false});
            }
        } else {
            held_ += line_;
            line_.clear();
            ++held_items_;
            ++repeats_[text_];
            size_t different = 0, again = 0;
            for (const auto& [text, times] : repeats_) {
                if (countWords(text) < kItemWords) continue;
                ++different;
                again += static_cast<size_t>(times - 1);
            }
            if (different >= kLoopItems && again >= kLoopItems) {
                looping_ = true;
                held_.clear();
            } else if (held_items_ >= (different < kLoopItems ? kFewItems : kManyItems)) {
                // A few answers to many questions: these may come as often as they like.
                for (Item& i : items_) i.may_repeat = i.may_repeat || repeats_.count(i.text) > 0;
                show();
            }
        }
    } else if (kind_ == Line::OTHER) {
        if (text_.compare(0, 3, "```") == 0 || text_.compare(0, 3, "~~~") == 0) fence_ = text_.substr(0, 3);
        show();
    } else if (line_.find_first_not_of(" \t\r\n") != std::string::npos || held_.empty()) {
        show();  // "12", or a blank line with nothing held back before it
    } else {
        held_ += line_;
        line_.clear();
    }
    text_.clear();
    start_.clear();
    indent_ = 0;
    kind_ = Line::BEGINS;
    open_ = false;
}

bool RepetitionFilter::feed(const std::string& chunk) {
    if (looping_ || chunk.empty()) return looping_;
    if (off_) {
        shown_ += chunk;
        if (emit_) emit_(chunk);
        return false;
    }
    for (char c : chunk) {
        take(c);
        if (looping_) break;
    }
    show();
    return looping_;
}

void RepetitionFilter::take(char c) {
    raw_ += c;
    if (code_) {
        if (c == '\n') {
            if (!info_line_ && closesCode()) return endUnit(true);
            if (info_line_) fence_ = std::min(line_.find_first_not_of(line_[0]), line_.size());
            info_line_ = false;
            line_.clear();
            spaces_.clear();
            add('\n');
        } else {
            line_ += c;
            if (info_line_) {
                // The name of the language is no difference.
            } else if (isSpace(c)) {
                spaces_ += c;
            } else {
                for (char s : spaces_) add(s);
                spaces_.clear();
                add(c);
            }
        }
    } else if (isSpace(c)) {
        if (norm_.empty()) {
            if (c == '\n') {
                blank_before_ = true;
                endParagraph();
            }
        } else if (c == '\n' || endsSentence(norm_)) {
            return endUnit(c == '\n');
        } else {
            space_ = true;
        }
    } else {
        if (space_) add(' ');
        space_ = false;
        add(c);
        if (line_start_ && (norm_ == "```" || norm_ == "~~~")) {
            code_ = info_line_ = true;
            line_ = norm_;
        } else if (endsWith(norm_, "\xE3\x80\x82") || endsWith(norm_, "\xEF\xBC\x81") || endsWith(norm_, "\xEF\xBC\x9F")) {
            return endUnit(false);  // 。！？ have no space after them
        }
    }
    if (open_) {
        out_ += raw_;
        raw_.clear();
    }
}

void RepetitionFilter::add(char c) {
    const size_t at = norm_.size();
    norm_ += c;
    if (open_) return;
    const auto other = [&](size_t i) { return units_[i].norm.size() <= at || units_[i].norm[at] != c; };
    if (at == 0) {
        like_.clear();
        for (size_t i = 0; i < units_.size() && !replay_; ++i) {
            if (!other(i)) like_.push_back(i);
        }
    } else {
        like_.erase(std::remove_if(like_.begin(), like_.end(), other), like_.end());
    }
    if (like_.empty()) differs();
}

bool RepetitionFilter::closesCode() const {
    const size_t a = line_.find_first_not_of(" \t"), b = line_.find_last_not_of(" \t\r");
    return a != std::string::npos && b - a + 1 >= fence_ && line_.find_first_not_of(norm_[0], a) >= b + 1;
}

RepetitionFilter::Unit RepetitionFilter::current(bool newline) const {
    Unit u;
    u.norm = norm_;
    u.code = code_;
    if (code_) {
        u.large = norm_.size() >= kCodeBytes && static_cast<size_t>(std::count(norm_.begin(), norm_.end(), '\n')) > kCodeLines;
        return u;
    }
    const bool list = line_start_ && (norm_[0] == '#' || norm_[0] == '-' || norm_[0] == '*' || (norm_[0] >= '0' && norm_[0] <= '9'));
    const size_t words = norm_[0] == '|' ? 0 : countWords(norm_);
    const bool verse = newline && line_start_ && !blank_before_ && !list && words < kVerseLine;
    u.words = verse ? 0 : words;
    if (newline && line_start_) {
        const bool bold = norm_.size() > 4 && norm_.compare(0, 2, "**") == 0 && (endsWith(norm_, "**") || endsWith(norm_, "**:") || endsWith(norm_, ":**"));
        u.title = norm_[0] == '#' || (bold && words <= kLabel) || (norm_.size() >= 3 && norm_.find_first_not_of("-*_=") == std::string::npos);
        u.label = !u.title && words > 0 && words <= kLabel && !list &&
                  (endsWith(norm_, ",") || endsWith(norm_, ":") || endsWith(norm_, "\xEF\xBC\x8C") || endsWith(norm_, "\xEF\xBC\x9A"));
    }
    return u;
}

void RepetitionFilter::endUnit(bool newline) {
    Unit u = current(newline);
    std::vector<size_t> same;
    if (!open_) {
        for (size_t i : like_) {
            if (units_[i].norm.size() == norm_.size()) same.push_back(i);
        }
        if (same.empty()) differs();
    }
    if (open_) {
        out_ += raw_;
        if (u.words >= 3 || u.code) {
            again_.clear();
            again_words_ = 0;
        }
        if (units_.size() >= kUnits) units_.erase(units_.begin(), units_.begin() + kUnits / 2);
        units_.push_back(std::move(u));
    } else {
        repeated(std::move(u), same);
    }
    const bool block = code_ || (newline && line_start_ && norm_[0] == '#');  // no blank line needed after these
    raw_.clear();
    norm_.clear();
    line_.clear();
    spaces_.clear();
    open_ = code_ = info_line_ = space_ = false;
    blank_before_ = block;
    line_start_ = newline;
    if (block) endParagraph();
}

/// The unit is none of the earlier ones, so what was held back before it was no passage either.
void RepetitionFilter::differs() {
    out_ += held_raw_;
    held_raw_.clear();
    for (Unit& h : held_) {
        h.fresh = false;
        units_.push_back(std::move(h));
    }
    held_.clear();
    run_.clear();
    leaving_out_ = false;
    open_ = true;
}

void RepetitionFilter::repeated(Unit u, const std::vector<size_t>& same) {
    std::vector<size_t> next;
    for (size_t i : same) {
        if (i > 0 && std::find(run_.begin(), run_.end(), i - 1) != run_.end()) next.push_back(i);
    }
    // A code block is left out by itself, so that the line that announces it stays.
    if (next.empty() || (u.large && !leaving_out_ && run_words_ < kPassage)) {
        if (next.empty()) next = same;
        differs();
        open_ = false;
        run_words_ = 0;
        whole_paragraph_ = blank_before_;
    }
    run_ = std::move(next);
    run_words_ += u.words;
    const bool large = u.large;
    held_.push_back(std::move(u));
    held_raw_ += raw_;
    const bool follows = std::find(run_.begin(), run_.end(), units_.size() - 1) != run_.end();
    if (large || (follows && run_words_ >= (held_.size() == 1 ? kFollowing : kFollowingRun))) leaveOut();
}

/// Only now it is clear whether a paragraph is the same or merely begins or ends like an earlier one.
void RepetitionFilter::endParagraph() {
    if (held_.empty()) return;
    const bool passage = leaving_out_ || run_words_ >= kPassage;
    if (!whole_paragraph_ || (passage && !leaving_out_ && inNewSection(run_.back()))) {
        const auto run = std::move(run_);
        differs();
        open_ = false;
        run_ = run;
        run_words_ = 0;
        whole_paragraph_ = true;  // what follows may still be
    } else if (passage) {
        leaveOut();
    }
}

/// Whether the section that the text has reached began after the unit `earlier`, and with something new.
bool RepetitionFilter::inNewSection(size_t earlier) const {
    bool something_new = false;
    for (size_t i = units_.size(); --i > earlier;) {
        const Unit& u = units_[i];
        if (u.title) return something_new;
        if (u.fresh && u.label) return true;
        something_new = something_new || (u.fresh && !u.title && (u.words > 0 || u.code));
    }
    return false;
}

void RepetitionFilter::leaveOut() {
    bool words = false;
    for (const Unit& h : held_) {
        if (h.code) {
            ++code_blocks_;
            show(true);
            if (on_left_out_) on_left_out_("code");
        }
        words = words || h.words > 0;
        again_words_ += h.words;
        if ((h.words >= 3 || h.large) && ++again_[h.norm] >= 2) looping_ = true;
    }
    if (words && !leaving_out_) {
        ++passages_;
        show(true);
        if (on_left_out_ && !units_.empty() && (units_.back().title || units_.back().label)) on_left_out_("text");
    }
    if (again_words_ >= kNothingNew) looping_ = true;
    if (looping_) reason_ = "the same text kept repeating";
    leaving_out_ = true;
    held_.clear();
    held_raw_.clear();
}

void RepetitionFilter::show(bool last) {
    std::string s = lists_.feed(std::exchange(out_, {}), replay_);
    if (last) s += lists_.finish();
    if (lists_.looping()) {
        looping_ = true;
        reason_ = "the same list items kept repeating";
    }
    if (s.empty()) return;
    if (guard_.feed(s)) {
        looping_ = true;
        reason_ = guard_.reason();
        keep_ = guard_.keep();
        waiting_.clear();
        return;
    }
    waiting_ += s;
    if (guard_.suspects()) return;
    shown_ += waiting_;
    if (emit_ && !replay_) emit_(waiting_);
    waiting_.clear();
}

void RepetitionFilter::finish() {
    if (off_ || looping_) return;
    if (!norm_.empty()) {
        const bool whole = open_ || (code_ ? !info_line_ && closesCode() : std::any_of(like_.begin(), like_.end(), [&](size_t i) {
            return units_[i].norm.size() == norm_.size();
        }));
        const Unit u = current(true);
        if (whole) {
            endUnit(true);
        } else if (u.large || ((held_.empty() ? blank_before_ : whole_paragraph_) && (leaving_out_ || run_words_ + u.words >= kPassage))) {
            held_raw_.clear();  // cut off in the middle of a repeat
            raw_.clear();
        } else {
            differs();
            endUnit(true);
        }
    }
    if (!looping_) endParagraph();
    if (!looping_) {
        out_ += held_raw_;
        if (!leaving_out_) out_ += raw_;
    }
    held_raw_.clear();
    held_.clear();
    raw_.clear();
    show(true);
    if (looping_ || waiting_.empty()) return;
    shown_ += waiting_;
    if (emit_) emit_(waiting_);
    waiting_.clear();
}

void RepetitionFilter::resume(const std::string& shown) {
    RepetitionFilter f(std::move(emit_), off_);
    f.on_left_out_ = std::move(on_left_out_);
    f.passages_ = passages_;
    f.code_blocks_ = code_blocks_;
    f.replay_ = true;
    f.feed(shown);
    f.out_ += std::exchange(f.raw_, {});  // spaces at the end, which the user has seen as well
    f.show();
    f.replay_ = false;
    f.shown_ = shown;
    f.waiting_.clear();
    *this = std::move(f);
}

} // namespace generation
} // namespace agr
