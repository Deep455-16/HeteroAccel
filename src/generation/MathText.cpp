// src/generation/MathText.cpp
#include "generation/MathText.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <vector>

namespace agr {
namespace generation {

namespace {

constexpr size_t kMaxHeld = 8000;  // give up waiting for a closing delimiter

bool alpha(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; }
bool digit(char c) { return c >= '0' && c <= '9'; }

const std::map<std::string, std::string>& symbols() {
    static const std::map<std::string, std::string> m = {
        {"alpha", "α"}, {"beta", "β"}, {"gamma", "γ"}, {"delta", "δ"}, {"epsilon", "ε"}, {"varepsilon", "ε"}, {"zeta", "ζ"},
        {"eta", "η"}, {"theta", "θ"}, {"vartheta", "ϑ"}, {"iota", "ι"}, {"kappa", "κ"}, {"lambda", "λ"}, {"mu", "μ"}, {"nu", "ν"},
        {"xi", "ξ"}, {"pi", "π"}, {"rho", "ρ"}, {"sigma", "σ"}, {"tau", "τ"}, {"upsilon", "υ"}, {"phi", "φ"}, {"varphi", "φ"},
        {"chi", "χ"}, {"psi", "ψ"}, {"omega", "ω"}, {"Gamma", "Γ"}, {"Delta", "Δ"}, {"Theta", "Θ"}, {"Lambda", "Λ"}, {"Xi", "Ξ"},
        {"Pi", "Π"}, {"Sigma", "Σ"}, {"Phi", "Φ"}, {"Psi", "Ψ"}, {"Omega", "Ω"},
        {"times", " × "}, {"div", " ÷ "}, {"pm", " ± "}, {"mp", " ∓ "}, {"ast", " ∗ "}, {"star", "⋆"}, {"circ", "∘"}, {"bullet", "•"},
        {"leq", " ≤ "}, {"le", " ≤ "}, {"geq", " ≥ "}, {"ge", " ≥ "}, {"neq", " ≠ "}, {"ne", " ≠ "}, {"approx", " ≈ "}, {"equiv", " ≡ "},
        {"sim", " ∼ "}, {"simeq", " ≃ "}, {"cong", " ≅ "}, {"propto", " ∝ "}, {"ll", " ≪ "}, {"gg", " ≫ "}, {"mid", " | "},
        {"infty", "∞"}, {"partial", "∂"}, {"nabla", "∇"}, {"hbar", "ℏ"}, {"ell", "ℓ"}, {"degree", "°"}, {"angle", "∠"}, {"prime", "′"},
        {"sum", "∑"}, {"prod", "∏"}, {"int", "∫"}, {"iint", "∬"}, {"oint", "∮"},
        {"in", " ∈ "}, {"notin", " ∉ "}, {"subset", " ⊂ "}, {"subseteq", " ⊆ "}, {"cup", " ∪ "}, {"cap", " ∩ "}, {"emptyset", "∅"},
        {"forall", "∀"}, {"exists", "∃"}, {"neg", "¬"}, {"land", " ∧ "}, {"wedge", " ∧ "}, {"lor", " ∨ "}, {"vee", " ∨ "},
        {"to", " → "}, {"rightarrow", " → "}, {"longrightarrow", " → "}, {"leftarrow", " ← "}, {"leftrightarrow", " ↔ "},
        {"Rightarrow", " ⇒ "}, {"implies", " ⇒ "}, {"Leftarrow", " ⇐ "}, {"Leftrightarrow", " ⇔ "}, {"iff", " ⇔ "}, {"mapsto", " ↦ "},
        {"ldots", "…"}, {"dots", "…"}, {"cdots", "⋯"}, {"vdots", "⋮"}, {"ddots", "⋱"}, {"therefore", "∴"}, {"because", "∵"},
        {"langle", "⟨"}, {"rangle", "⟩"}, {"lfloor", "⌊"}, {"rfloor", "⌋"}, {"lceil", "⌈"}, {"rceil", "⌉"}, {"vert", "|"}, {"Vert", "‖"},
        {"quad", "  "}, {"qquad", "    "}, {"otimes", " ⊗ "}, {"oplus", " ⊕ "}, {"perp", " ⊥ "}, {"parallel", " ∥ "}, {"bmod", " mod "},
        {"sin", "sin"}, {"cos", "cos"}, {"tan", "tan"}, {"cot", "cot"}, {"sec", "sec"}, {"csc", "csc"}, {"arcsin", "arcsin"},
        {"arccos", "arccos"}, {"arctan", "arctan"}, {"sinh", "sinh"}, {"cosh", "cosh"}, {"tanh", "tanh"}, {"log", "log"}, {"ln", "ln"},
        {"exp", "exp"}, {"lim", "lim"}, {"max", "max"}, {"min", "min"}, {"det", "det"}, {"gcd", "gcd"}, {"deg", "deg"},
        // Presentation only
        {"left", ""}, {"right", ""}, {"big", ""}, {"Big", ""}, {"bigg", ""}, {"Bigg", ""}, {"bigl", ""}, {"bigr", ""}, {"displaystyle", ""},
        {"textstyle", ""}, {"limits", ""}, {"nolimits", ""}, {"hline", ""}, {"nonumber", ""}};
    return m;
}

const std::map<std::string, std::string>& scripts(bool super) {
    static const std::map<std::string, std::string> up = {
        {"0", "⁰"}, {"1", "¹"}, {"2", "²"}, {"3", "³"}, {"4", "⁴"}, {"5", "⁵"}, {"6", "⁶"}, {"7", "⁷"}, {"8", "⁸"}, {"9", "⁹"},
        {"+", "⁺"}, {"-", "⁻"}, {"−", "⁻"}, {"=", "⁼"}, {"(", "⁽"}, {")", "⁾"}, {"a", "ᵃ"}, {"b", "ᵇ"}, {"c", "ᶜ"}, {"d", "ᵈ"}, {"e", "ᵉ"},
        {"f", "ᶠ"}, {"g", "ᵍ"}, {"h", "ʰ"}, {"i", "ⁱ"}, {"j", "ʲ"}, {"k", "ᵏ"}, {"l", "ˡ"}, {"m", "ᵐ"}, {"n", "ⁿ"}, {"o", "ᵒ"}, {"p", "ᵖ"},
        {"r", "ʳ"}, {"s", "ˢ"}, {"t", "ᵗ"}, {"u", "ᵘ"}, {"v", "ᵛ"}, {"w", "ʷ"}, {"x", "ˣ"}, {"y", "ʸ"}, {"z", "ᶻ"}, {"T", "ᵀ"},
        {"′", "′"}, {"∘", "°"}, {"°", "°"}, {" ", ""}, {"/", "ᐟ"}};
    static const std::map<std::string, std::string> down = {
        {"0", "₀"}, {"1", "₁"}, {"2", "₂"}, {"3", "₃"}, {"4", "₄"}, {"5", "₅"}, {"6", "₆"}, {"7", "₇"}, {"8", "₈"}, {"9", "₉"},
        {"+", "₊"}, {"-", "₋"}, {"−", "₋"}, {"=", "₌"}, {"(", "₍"}, {")", "₎"}, {"a", "ₐ"}, {"e", "ₑ"}, {"h", "ₕ"}, {"i", "ᵢ"}, {"j", "ⱼ"},
        {"k", "ₖ"}, {"l", "ₗ"}, {"m", "ₘ"}, {"n", "ₙ"}, {"o", "ₒ"}, {"p", "ₚ"}, {"r", "ᵣ"}, {"s", "ₛ"}, {"t", "ₜ"}, {"u", "ᵤ"}, {"v", "ᵥ"},
        {"x", "ₓ"}, {" ", ""}};
    return super ? up : down;
}

std::vector<std::string> utf8Chars(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t n = 1;
        while (i + n < s.size() && (static_cast<unsigned char>(s[i + n]) & 0xC0) == 0x80) ++n;
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\n"), b = s.find_last_not_of(" \t\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

std::string collapseSpaces(const std::string& s) {
    std::string out;
    for (char c : s) if (c != ' ' || (!out.empty() && out.back() != ' ' && out.back() != '\n')) out += c;
    return out;
}

std::string script(const std::string& converted, bool super) {
    const std::string body = trimmed(converted);
    std::string out;
    for (const auto& c : utf8Chars(body)) {
        const auto it = scripts(super).find(c);
        if (it == scripts(super).end()) return (super ? "^" : "_") + (utf8Chars(body).size() == 1 ? body : "(" + body + ")");
        out += it->second;
    }
    return out;
}

/// Parentheses when a part of a fraction or root is more than one term.
std::string grouped(const std::string& s) {
    const std::string t = trimmed(s);
    bool simple = true;
    int depth = 0;
    const auto chars = utf8Chars(t);
    for (size_t i = 0; i < chars.size(); ++i) {
        const std::string& c = chars[i];
        if (c == "(") ++depth;
        if (c == ")" && --depth == 0 && i + 1 < chars.size() && chars[0] == "(") simple = false;
        if (depth == 0 && (c == " " || c == "+" || c == "/" || (i > 0 && (c == "-" || c == "−")))) simple = false;
    }
    return simple ? t : "(" + t + ")";
}

class Latex {
public:
    explicit Latex(const std::string& s) : s_(s) {
        vectors_ = s.find("\\vec") != std::string::npos || s.find("\\mathbf") != std::string::npos || s.find("\\nabla") != std::string::npos;
    }
    std::string run() { return trimLines(body(false)); }

private:
    const std::string& s_;
    size_t i_ = 0;
    int depth_ = 0;
    bool vectors_ = false;
    bool unit_ = false;  ///< the previous item was a unit or other upright text

    static std::string trimLines(const std::string& s) {
        std::string out;
        size_t a = 0;
        while (a <= s.size()) {
            size_t b = s.find('\n', a);
            if (b == std::string::npos) b = s.size();
            const std::string l = s.substr(a, b - a);
            const std::string t = trimmed(l);
            // Matrix rows keep their inner alignment; everything else has single spaces.
            const bool row = t.find("⎡") != std::string::npos || t.find("⎢") != std::string::npos || t.find("⎣") != std::string::npos;
            if (!t.empty()) out += (out.empty() ? "" : "\n") + (row ? l : collapseSpaces(t));
            a = b + 1;
        }
        return out;
    }

    std::string body(bool until_brace) {
        std::string out;
        if (++depth_ > 60) { i_ = s_.size(); --depth_; return out; }
        while (i_ < s_.size()) {
            const char c = s_[i_];
            if (c == '}') {
                ++i_;
                if (until_brace) break;
                continue;
            }
            if (c == '{') { ++i_; out += body(true); continue; }
            if (c == '\\') {
                const std::string piece = command(out);
                if (piece == "·") {  // N·m
                    while (!out.empty() && out.back() == ' ') out.pop_back();
                    while (i_ < s_.size() && s_[i_] == ' ') ++i_;
                }
                out += piece;
                continue;
            }
            if (c == '^' || c == '_') {
                ++i_;
                // Spaces before a script would detach it from its base.
                while (!out.empty() && out.back() == ' ') out.pop_back();
                out += script(argument(), c == '^');
                continue;
            }
            ++i_;
            if (c == '&') { out += out.empty() || out.back() == ' ' ? "" : " "; continue; }
            if (c == '~' || c == '\n' || c == '\t') { out += ' '; continue; }
            if (c == '*') { out += " × "; continue; }
            if (c == '\'') { out += "′"; continue; }
            if (c == '-') { out += "−"; continue; }
            if (c == '=' || c == '<' || c == '>') { out += std::string(" ") + c + " "; continue; }
            if (c != ' ') unit_ = false;
            out += c;
        }
        --depth_;
        return out;
    }

    std::string argument() {
        while (i_ < s_.size() && s_[i_] == ' ') ++i_;
        if (i_ >= s_.size()) return "";
        if (s_[i_] == '{') { ++i_; return body(true); }
        if (s_[i_] == '\\') return command("");
        size_t n = 1;
        while (i_ + n < s_.size() && (static_cast<unsigned char>(s_[i_ + n]) & 0xC0) == 0x80) ++n;
        i_ += n;
        return s_.substr(i_ - n, n);
    }

    std::string rawArgument() {
        while (i_ < s_.size() && s_[i_] == ' ') ++i_;
        if (i_ >= s_.size() || s_[i_] != '{') return argument();
        int d = 0;
        const size_t a = i_ + 1;
        for (; i_ < s_.size(); ++i_) {
            if (s_[i_] == '{') ++d;
            if (s_[i_] == '}' && --d == 0) { ++i_; return s_.substr(a, i_ - 1 - a); }
        }
        return s_.substr(a);
    }

    std::string name() {
        size_t j = i_;
        while (j < s_.size() && alpha(s_[j])) ++j;
        const std::string n = s_.substr(i_, j - i_);
        i_ = j;
        return n;
    }

    bool unitFollows() const {
        size_t j = i_;
        while (j < s_.size() && (s_[j] == ' ')) ++j;
        return s_.compare(j, 5, "\\text") == 0 || s_.compare(j, 7, "\\mathrm") == 0;
    }

    std::string command(const std::string& before) {
        ++i_;  // backslash
        if (i_ >= s_.size()) return "";
        if (!alpha(s_[i_])) {
            const char c = s_[i_++];
            if (c == '\\') {
                if (i_ < s_.size() && s_[i_] == '[') { const size_t e = s_.find(']', i_); if (e != std::string::npos) i_ = e + 1; }
                return "\n";
            }
            if (c == ',' || c == ';' || c == ':' || c == ' ') return " ";
            if (c == '!' ) return "";
            if (c == '|') return "‖";
            if (c == '(' || c == ')' || c == '[' || c == ']') return "";
            return std::string(1, c);  // \% \$ \{ \} \_ \&
        }
        const std::string n = name();
        if (n == "frac" || n == "dfrac" || n == "tfrac" || n == "cfrac") {
            const std::string a = grouped(collapseSpaces(argument())), b = grouped(collapseSpaces(argument()));
            unit_ = false;
            const bool tight = utf8Chars(a).size() <= 2 && utf8Chars(b).size() <= 2 && a.size() == utf8Chars(a).size() && b.size() == utf8Chars(b).size();
            // A single symbol in front multiplies the fraction; "sin" or "2½" does not.
            const std::string lead = trimmed(before);
            const bool factor = !lead.empty() && alpha(lead.back()) && (lead.size() == 1 || !alpha(lead[lead.size() - 2])) && lead.back() != 'd';
            const bool apart = !before.empty() && before.back() != ' ' && before.back() != '(';
            return (factor ? (apart ? " × " : "× ") : apart ? " " : "") + (tight ? a + "/" + b : a + " / " + b) + (i_ < s_.size() && (alpha(s_[i_]) || s_[i_] == '\\') ? " " : "");
        }
        if (n == "sqrt") {
            std::string index;
            if (i_ < s_.size() && s_[i_] == '[') {
                const size_t e = s_.find(']', i_);
                if (e != std::string::npos) { index = latexToUnicode(s_.substr(i_ + 1, e - i_ - 1)); i_ = e + 1; }
            }
            const std::string sign = index.empty() || index == "2" ? "√" : index == "3" ? "∛" : index == "4" ? "∜" : script(index, true) + "√";
            return sign + grouped(collapseSpaces(argument()));
        }
        if (n == "cdot") {
            // Multiplication, except between units (N·m) and in vector expressions, where it is a dot.
            const bool dot = vectors_ || unit_ || unitFollows();
            return dot ? "·" : " × ";
        }
        if (n == "text" || n == "mathrm" || n == "textbf" || n == "textit" || n == "operatorname" || n == "mbox" || n == "rm" || n == "textrm") {
            if (n == "rm") return "";
            const std::string a = rawArgument();
            unit_ = true;
            // Upright text may still contain scripts, as in \mathrm{m^2}.
            return a.find_first_of("\\^_") == std::string::npos ? a : latexToUnicode(a);
        }
        if (n == "mathbf" || n == "boldsymbol" || n == "mathit" || n == "mathcal" || n == "mathsf" || n == "boxed" || n == "underline" ||
            n == "mathbb" || n == "bm" || n == "vec" || n == "hat" || n == "bar" || n == "overline" || n == "dot" || n == "ddot" || n == "tilde" ||
            n == "underbrace" || n == "overbrace" || n == "widehat" || n == "cancel") {
            const std::string a = argument();
            static const std::map<std::string, std::string> bb = {{"R", "ℝ"}, {"N", "ℕ"}, {"Z", "ℤ"}, {"Q", "ℚ"}, {"C", "ℂ"}, {"P", "ℙ"}};
            static const std::map<std::string, std::string> accents = {{"vec", "\u20D7"}, {"hat", "\u0302"}, {"bar", "\u0304"}, {"overline", "\u0304"},
                                                                       {"dot", "\u0307"}, {"ddot", "\u0308"}, {"tilde", "\u0303"}, {"widehat", "\u0302"}};
            if (n == "mathbb") { const auto it = bb.find(a); return it == bb.end() ? a : it->second; }
            const auto acc = accents.find(n);
            return acc != accents.end() && utf8Chars(a).size() == 1 ? a + acc->second : a;
        }
        if (n == "binom") { const std::string a = argument(), b = argument(); return "C(" + a + ", " + b + ")"; }
        if (n == "pmod") return " (mod " + argument() + ")";
        if (n == "tag" || n == "label" || n == "color") { rawArgument(); return ""; }
        if (n == "begin") return environment();
        if (n == "end") { rawArgument(); return ""; }
        const auto it = symbols().find(n);
        if (it == symbols().end()) return n;
        if (n != "times" && n != "quad") unit_ = false;
        // \sin x and \log x need their space even when LaTeX leaves it out.
        const bool word = it->second.size() == n.size() && it->second == n;
        const bool delimiter = n == "left" || n == "right";
        if (delimiter && i_ < s_.size() && s_[i_] == '.') ++i_;
        return (word && !before.empty() && alpha(before.back()) ? " " : "") + it->second + (word && i_ < s_.size() && alpha(s_[i_]) ? " " : "");
    }

    std::string environment() {
        const std::string env = rawArgument();
        if (env == "array") rawArgument();  // column specification
        const std::string stop = "\\end{" + env + "}";
        size_t e = s_.find(stop, i_);
        const std::string inner = s_.substr(i_, e == std::string::npos ? std::string::npos : e - i_);
        i_ = e == std::string::npos ? s_.size() : e + stop.size();
        const bool matrix = env.find("matrix") != std::string::npos || env == "array";
        std::vector<std::vector<std::string>> rows(1);
        std::string cell;
        int d = 0;
        for (size_t k = 0; k <= inner.size(); ++k) {
            const bool end = k == inner.size();
            const bool newline = !end && inner[k] == '\\' && k + 1 < inner.size() && inner[k + 1] == '\\' && d == 0;
            if (end || newline || (inner[k] == '&' && d == 0)) {
                rows.back().push_back(latexToUnicode(cell));
                cell.clear();
                if (newline) { rows.emplace_back(); ++k; }
                continue;
            }
            if (inner[k] == '{') ++d;
            if (inner[k] == '}') --d;
            cell += inner[k];
            if (inner[k] == '\\' && k + 1 < inner.size()) cell += inner[++k];
        }
        if (rows.back().size() == 1 && rows.back()[0].empty()) rows.pop_back();
        std::vector<size_t> width;
        for (const auto& r : rows)
            for (size_t c = 0; c < r.size(); ++c) {
                if (width.size() <= c) width.push_back(0);
                width[c] = std::max(width[c], utf8Chars(r[c]).size());
            }
        std::string out = "\n";
        for (size_t r = 0; r < rows.size(); ++r) {
            std::string l;
            for (size_t c = 0; c < rows[r].size(); ++c) {
                if (!matrix) { l += (l.empty() ? "" : " ") + rows[r][c]; continue; }
                l += (c ? "  " : "") + std::string(width[c] - utf8Chars(rows[r][c]).size(), ' ') + rows[r][c];
            }
            if (!matrix) out += (env == "cases" ? "  " : "") + l + "\n";
            else if (rows.size() == 1) out += "⎡ " + l + " ⎤\n";
            else out += (r == 0 ? "⎡ " : r + 1 == rows.size() ? "⎣ " : "⎢ ") + l + (r == 0 ? " ⎤" : r + 1 == rows.size() ? " ⎦" : " ⎥") + "\n";
        }
        return out;
    }
};

/// Whether $...$ holds a formula rather than prices: "$5 and $10".
bool looksLikeMath(const std::string& s) {
    const std::string t = trimmed(s);
    if (t.empty()) return false;
    if (t.find_first_of("\\^_{=") != std::string::npos) return true;
    int run = 0, longest = 0;
    bool any_alpha = false, op = false;
    for (char c : t) {
        run = alpha(c) ? run + 1 : 0;
        longest = std::max(longest, run);
        any_alpha = any_alpha || alpha(c);
        op = op || std::string("+-*/<>()|").find(c) != std::string::npos;
    }
    if (longest >= 3) return false;
    return op || (any_alpha && t.size() <= 4) || (!any_alpha && t.find(' ') == std::string::npos);
}

} // namespace

std::string latexToUnicode(const std::string& latex) { return Latex(latex).run(); }

MathTextStream::MathTextStream(Sink sink, std::string bold_on, std::string bold_off)
    : sink_(std::move(sink)), bold_on_(std::move(bold_on)), bold_off_(std::move(bold_off)) {}

void MathTextStream::feed(const std::string& chunk) {
    buf_ += chunk;
    const std::string out = convert(buf_.size() > kMaxHeld);
    if (!out.empty() && sink_) sink_(out);
}

void MathTextStream::finish() {
    const std::string out = convert(true);
    if (!out.empty() && sink_) sink_(out);
}

std::string MathTextStream::convert(bool final) {
    std::string out;
    size_t i = 0;
    const std::string& b = buf_;
    const auto at = [&](size_t k, const char* lit) { return b.compare(k, std::char_traits<char>::length(lit), lit) == 0; };
    const auto consumed = [&](char last, char solid) { prev_ = last; if (solid) prev_solid_ = solid; line_start_ = last == '\n'; };
    const auto literal = [&](size_t n) {
        for (size_t k = 0; k < n; ++k, ++i) {
            const char c = b[i];
            out += c;
            const bool space = c == ' ' || c == '\t';
            prev_ = c;
            if (!space) prev_solid_ = c;
            line_start_ = c == '\n' || (line_start_ && space);
        }
    };
    /// Convert a stretch of ordinary text found inside emphasis.
    const auto nested = [](const std::string& s) { return renderMathText(s); };
    const auto eol = [&](size_t k) { const size_t e = b.find('\n', k); return e == std::string::npos ? b.size() : e; };

    while (i < b.size()) {
        const char c = b[i];
        const size_t left = b.size() - i;
        if (c == '`') {
            if (left < 3 && !final && b.find_first_not_of('`', i) == std::string::npos) break;
            if (at(i, "```")) { in_fence_ = !in_fence_; literal(3); continue; }
            if (in_fence_) { literal(1); continue; }
            const size_t e = b.find_first_of("`\n", i + 1);
            if (e == std::string::npos && !final) break;
            literal(e != std::string::npos && b[e] == '`' ? e - i + 1 : 1);
            continue;
        }
        if (in_fence_) { literal(1); continue; }

        // $$...$$, \[...\] and \(...\)
        const bool dollars = c == '$' && left >= 2 && b[i + 1] == '$';
        if ((c == '$' || c == '\\') && left < 2 && !final) break;
        const bool bracket = c == '\\' && left >= 2 && b[i + 1] == '[', paren = c == '\\' && left >= 2 && b[i + 1] == '(';
        if (dollars || bracket || paren) {
            const char* close = dollars ? "$$" : bracket ? "\\]" : "\\)";
            const size_t e = b.find(close, i + 2);
            if (e == std::string::npos && !final) break;
            const std::string f = latexToUnicode(b.substr(i + 2, e == std::string::npos ? std::string::npos : e - i - 2));
            out += f;
            i = e == std::string::npos ? b.size() : e + 2;
            consumed(')', ')');
            continue;
        }
        if (c == '$') {
            const size_t e = b.find_first_of("$\n", i + 1);
            if (e == std::string::npos && !final) break;
            if (e != std::string::npos && b[e] == '$' && looksLikeMath(b.substr(i + 1, e - i - 1))) {
                out += latexToUnicode(b.substr(i + 1, e - i - 1));
                i = e + 1;
                consumed(')', ')');
            } else {
                literal(1);
            }
            continue;
        }
        if (c == '\\') {
            size_t j = i + 1;
            while (j < b.size() && alpha(b[j])) ++j;
            if (j == b.size() && !final) break;
            const std::string n = b.substr(i + 1, j - i - 1);
            const bool path = std::isalnum(static_cast<unsigned char>(prev_)) || prev_ == ':' || prev_ == '\\';
            const bool known = n == "frac" || n == "sqrt" || n == "cdot" || n == "text" || n == "boxed" || n == "begin" || n == "mathbf" ||
                               n == "vec" || n == "dfrac" || (symbols().count(n) && n.size() > 1);
            if (known && (!path || prev_solid_ == ')' || digit(prev_))) {
                // LaTeX without delimiters: the rest of the line, or the whole environment.
                size_t e = eol(i);
                if (n == "begin") {
                    e = b.find("\\end{", i);
                    if (e != std::string::npos) e = b.find('}', e);
                    if (e == std::string::npos) { if (!final) break; e = b.size(); } else ++e;
                } else if (e == b.size() && !final) {
                    break;
                }
                out += latexToUnicode(b.substr(i, e - i));
                i = e;
                consumed(')', ')');
            } else {
                literal(1);
            }
            continue;
        }
        if (c == '*') {
            size_t n = 0;
            while (i + n < b.size() && b[i + n] == '*') ++n;
            size_t next = i + n;
            while (next < b.size() && b[next] == ' ') ++next;
            if (next == b.size() && !final) break;
            const char after = next < b.size() ? b[next] : '\n';
            if (line_start_ && n == 1 && next > i + 1) {  // list item
                out += "•";
                ++i;
                consumed('*', '*');
                continue;
            }
            const bool operand = digit(prev_solid_) || prev_solid_ == ')';
            if (n == 1 && operand && (digit(after) || after == '(' || after == '-' || after == '$')) {
                const bool spaced = prev_ == ' ';
                out += spaced ? "×" : " ×";
                ++i;
                if (i < b.size() && b[i] != ' ') out += " ";
                consumed(' ', '*');
                continue;
            }
            if (n >= 3 && line_start_ && next < b.size() && b[next] == '\n') { literal(n); continue; }  // horizontal rule
            if (n <= 3 && next == i + n && after != '\n') {
                const std::string mark(n, '*');
                size_t e = i + n;
                const size_t stop = eol(i);
                for (;; ++e) {
                    e = b.find(mark, e);
                    if (e == std::string::npos || e >= stop) { e = std::string::npos; break; }
                    if (b[e - 1] != ' ' && b[e - 1] != '*' && (e + n >= b.size() || b[e + n] != '*' || n == 3)) break;
                }
                if (e == std::string::npos && stop == b.size() && !final) break;
                if (e != std::string::npos && !(n == 1 && std::isalnum(static_cast<unsigned char>(prev_)))) {
                    const std::string inner = nested(b.substr(i + n, e - i - n));
                    out += n >= 2 ? bold_on_ + inner + bold_off_ : inner;
                    const char last = b[e - 1];
                    i = e + n;
                    consumed(last, last);
                    continue;
                }
            }
            literal(n);
            continue;
        }
        if (c == '^' && (std::isalnum(static_cast<unsigned char>(prev_)) || prev_ == ')')) {
            size_t j = i + 1;
            std::string e;
            if (j < b.size() && (b[j] == '{' || b[j] == '(')) {
                const size_t close = b.find(b[j] == '{' ? '}' : ')', j);
                if (close == std::string::npos && eol(j) == b.size() && !final) break;
                if (close != std::string::npos && close < eol(j)) { e = b.substr(j + 1, close - j - 1); j = close + 1; }
            } else {
                if (j < b.size() && b[j] == '-') ++j;
                while (j < b.size() && digit(b[j])) ++j;
                if (j == i + 1 && j < b.size() && alpha(b[j]) && (j + 1 >= b.size() || !alpha(b[j + 1]))) ++j;
                if (j == b.size() && !final) break;
                e = b.substr(i + 1, j - i - 1);
            }
            const std::string s = e.empty() || e == "-" ? "^" : script(e, true);
            if (s[0] != '^') {
                out += s;
                i = j;
                consumed(')', ')');
                continue;
            }
        }
        literal(1);
    }
    buf_.erase(0, i);
    return out;
}

std::string renderMathText(const std::string& text) {
    std::string out;
    MathTextStream s([&](const std::string& t) { out += t; });
    s.feed(text);
    s.finish();
    return out;
}

} // namespace generation
} // namespace agr
