// src/generation/ConversationRecall.cpp
#include "generation/ConversationRecall.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <set>

namespace agr {
namespace generation {

namespace {

constexpr size_t kPassage = 240;     // characters of a passage; longer lines are divided between sentences
constexpr size_t kPassages = 6;
constexpr double kUserWeight = 1.5;  // what the user said weighs more than how it was answered

/// Words that say nothing about a topic. Only the most frequent ones: the rest is a matter of counting.
const std::set<std::string>& commonWords() {
    static const std::set<std::string> words = {
        "a", "about", "again", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been", "but", "by", "can", "continue", "could", "did", "do",
        "does", "explain", "for", "from", "give", "go", "had", "has", "have", "he", "her", "here", "his", "how", "i", "if", "in", "is", "it", "its", "just",
        "know", "let", "like", "make", "me", "more", "my", "no", "not", "now", "of", "ok", "on", "or", "our", "please", "say", "said", "she", "should",
        "show", "so", "some", "tell", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "us", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "write", "yes", "you", "your"};
    return words;
}

size_t letters(const std::string& s) {
    return static_cast<size_t>(std::count_if(s.begin(), s.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

/// Chinese and Japanese, which have no spaces between words
bool ideographic(const std::string& s) { return static_cast<unsigned char>(s[0]) >= 0xE3 && static_cast<unsigned char>(s[0]) <= 0xE9; }

/// Words in lower case; of a name_like_this the whole and its parts; of text without spaces, every two neighbouring characters.
std::set<std::string> wordsOf(const std::string& text) {
    std::set<std::string> out;
    std::string word, before;
    const auto add = [&](const std::string& w) {
        if (w.find_first_not_of('_') != std::string::npos && !commonWords().count(w)) out.insert(w);
    };
    const auto end = [&] {
        add(word);
        if (word.find('_') != std::string::npos) {
            for (size_t at = 0, to; at < word.size(); at = to + 1) {
                to = std::min(word.find('_', at), word.size());
                add(word.substr(at, to - at));
            }
        }
        word.clear();
    };
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        const size_t n = std::min<size_t>(text.size() - i, c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4);
        const std::string letter = text.substr(i, n);
        i += n;
        const unsigned char second = n > 1 ? static_cast<unsigned char>(letter[1]) : 0;
        const bool punctuation = (c == 0xE2 && second == 0x80) || (c == 0xE3 && second == 0x80) || (c == 0xEF && second == 0xBC) || c == 0xC2;
        if (n == 3 && ideographic(letter) && !punctuation) {
            end();
            if (!before.empty()) out.insert(before + letter);
            before = letter;
            continue;
        }
        before.clear();
        if (n > 1 && !punctuation) {
            word += letter;
            if (c == 0xC3 && second >= 0x80 && second <= 0x9E) word.back() = static_cast<char>(second + 0x20);  // À to Þ
        } else if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || c == '_') {
            word += letter;
        } else if (c >= 'A' && c <= 'Z') {
            word += static_cast<char>(c - 'A' + 'a');
        } else {
            end();
        }
    }
    end();
    return out;
}

/// The same word, or another form of it: "deploy" and "deployment", "cable" and "cables"
bool alike(const std::string& a, const std::string& b) {
    if (a == b) return true;
    if (a[0] != b[0] || ideographic(a) || ideographic(b)) return false;
    size_t same = 0;
    while (same < a.size() && same < b.size() && a[same] == b[same]) ++same;
    if (same < 4) return false;
    const size_t common = letters(a.substr(0, same));
    return common >= 4 && 3 * common >= 2 * std::max(letters(a), letters(b));
}

struct Passage {
    std::string text;
    bool user = false, code = false;
    std::set<std::string> words;
    double score = 0;
};

std::string flat(const std::string& s) {
    std::string out;
    for (char c : s) {
        const bool space = c == '\n' || c == '\r' || c == '\t' || c == ' ';
        if (!space) out += c;
        else if (!out.empty() && out.back() != ' ') out += ' ';
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

/// Code blocks as they are, other text by lines; long lines by sentences.
std::vector<Passage> passagesOf(const ChatMessage& m) {
    std::vector<Passage> out;
    const auto add = [&](const std::string& text, bool code) {
        if (!text.empty()) out.push_back({text, m.role != "assistant", code, {}, 0});
    };
    std::string code;
    for (size_t at = 0; at < m.content.size();) {
        const size_t end = std::min(m.content.find('\n', at), m.content.size());
        const std::string raw = m.content.substr(at, end - at);
        at = end + 1;
        const bool fence = raw.compare(0, 3, "```") == 0;
        if (!code.empty() || fence) {
            const bool closes = !code.empty() && fence;
            code += raw + '\n';
            if (!closes) continue;
            code.pop_back();
            add(code, true);
            code.clear();
            continue;
        }
        std::string line = flat(raw);
        while (line.size() > kPassage) {
            size_t cut = std::string::npos;
            for (size_t i = kPassage; i > 40 && cut == std::string::npos; --i) {
                if (line[i] == ' ' && (line[i - 1] == '.' || line[i - 1] == '!' || line[i - 1] == '?')) cut = i;
            }
            if (cut == std::string::npos) cut = line.rfind(' ', kPassage);
            if (cut == std::string::npos || cut == 0) {
                cut = kPassage;
                while (cut > 1 && (static_cast<unsigned char>(line[cut]) & 0xC0) == 0x80) --cut;
            }
            add(line.substr(0, cut), false);
            line.erase(0, line[cut] == ' ' ? cut + 1 : cut);
        }
        add(line, false);
    }
    add(code, true);  // never closed
    return out;
}

} // namespace

std::string recallPassages(const std::vector<ChatMessage>& earlier, const std::string& question, size_t max_chars, const std::string& known) {
    const auto asked = wordsOf(question);
    if (asked.empty() || earlier.empty()) return "";
    std::vector<Passage> all;
    for (const auto& m : earlier) {
        auto part = passagesOf(m);
        all.insert(all.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    }
    for (Passage& p : all) p.words = wordsOf(p.text);

    // How much a word says: the fewer passages have it, the more.
    const auto weightOf = [n = static_cast<double>(all.size())](size_t passages) {
        const double with = std::min(static_cast<double>(passages), n);
        return std::log(1 + (n - with + 0.5) / (with + 0.5));
    };
    double total = 0;
    for (const auto& word : asked) {
        std::vector<Passage*> with;
        for (Passage& p : all) {
            if (p.words.count(word) || std::any_of(p.words.begin(), p.words.end(), [&](const std::string& w) { return alike(w, word); })) with.push_back(&p);
        }
        const double weight = weightOf(with.size());
        // Nobody has said it before: a word of the language, or two characters that are no word, more likely than the topic.
        const bool filler = with.empty() && (ideographic(word) || letters(word) <= 3);
        total += filler ? weight / 4 : weight;
        for (Passage* p : with) p->score += weight;
    }
    // Half of what the question is about, or two rare words of a long one
    const double enough = std::min(0.5 * total, 2 * weightOf(2)) - 1e-9;
    std::vector<size_t> best;
    for (size_t i = 0; i < all.size(); ++i) {
        if (all[i].score >= enough && all[i].score > 0) best.push_back(i);
    }
    const auto rank = [&](size_t i) { return all[i].score * (all[i].user ? kUserWeight : 1.0); };
    std::stable_sort(best.begin(), best.end(), [&](size_t a, size_t b) { return rank(a) != rank(b) ? rank(a) > rank(b) : a > b; });

    std::vector<size_t> chosen;
    std::set<std::string> taken;
    size_t used = 0;
    for (size_t i : best) {
        if (chosen.size() == kPassages) break;
        const std::string plain = flat(all[i].text);
        const size_t size = all[i].text.size() + 16;
        if (used + size > max_chars || known.find(plain) != std::string::npos || !taken.insert(plain).second) continue;
        used += size;
        chosen.push_back(i);
    }
    std::sort(chosen.begin(), chosen.end());
    std::string out;
    for (size_t i : chosen) {
        out += std::string(out.empty() ? "" : "\n") + (all[i].user ? "- User:" : "- Assistant:") + (all[i].code ? "\n" : " ") + all[i].text;
    }
    return out;
}

} // namespace generation
} // namespace agr
