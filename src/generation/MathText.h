// src/generation/MathText.h
// Streaming conversion of model output for plain-text displays: LaTeX and Markdown emphasis
// become readable Unicode ("$$F = G \frac{m_1 m_2}{r^2}$$" -> "F = G × (m₁ m₂) / r²").
// Code blocks and inline code pass through unchanged.
#pragma once

#include <functional>
#include <string>

namespace agr {
namespace generation {

/// Convert the inside of a LaTeX formula, without its delimiters.
std::string latexToUnicode(const std::string& latex);

class MathTextStream {
public:
    using Sink = std::function<void(const std::string& text)>;

    /// bold_on/bold_off replace the markers around **strong** text, e.g. terminal codes.
    explicit MathTextStream(Sink sink, std::string bold_on = "", std::string bold_off = "");

    /// Emits everything that can no longer change; holds back only unfinished constructs.
    void feed(const std::string& chunk);
    void finish();

private:
    std::string convert(bool final);

    Sink sink_;
    std::string bold_on_, bold_off_;
    std::string buf_;
    bool in_fence_ = false;
    char prev_ = '\n';        ///< last character consumed
    char prev_solid_ = '\n';  ///< last one that was not a space
    bool line_start_ = true;
};

/// Convert a complete text.
std::string renderMathText(const std::string& text);

} // namespace generation
} // namespace agr
