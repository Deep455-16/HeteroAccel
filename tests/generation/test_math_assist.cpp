// Calculator, formula rendering and loop detection used by the chat (no model needed).
#include "generation/Calculator.h"
#include "generation/LoopGuard.h"
#include "generation/MathText.h"

#include <iostream>
#include <string>
#include <vector>

using namespace agr::generation;

static int g_failed = 0;

static void expectEq(const std::string& got, const std::string& want, const std::string& what) {
    const bool ok = got == want;
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
    if (!ok) {
        std::cout << "       got:  " << got << "\n       want: " << want << "\n";
        ++g_failed;
    }
}
static void check(bool ok, const std::string& what) { expectEq(ok ? "yes" : "no", "yes", what); }

static std::string value(const std::string& e) {
    try {
        return calculate(e).value;
    } catch (const MathError& x) {
        return std::string("error: ") + x.what();
    }
}

static void testCalculator() {
    const std::vector<std::pair<const char*, const char*>> cases = {
        {"180 × 200", "36,000"},
        {"387218647 * 23324", "9,031,487,722,628"},
        {"(1250 + 750) x 32", "64,000"},
        {"999999999999999999 × 999999999999999999", "999,999,999,999,999,998,000,000,000,000,000,001"},
        {"-7 * 8 - -3", "−53"}, {"-2^2", "−4"}, {"2^3^2", "512"}, {"2^-2", "0.25"},
        {"0.1 + 0.2", "0.3"}, {"1/3 + 1/6", "0.5"}, {"1/3", "1/3 ≈ 0.333333333333333"},
        {"1,234,567.89 + 0.11", "1,234,568"}, {"6.67430 × 10^-11 * 2", "1.33486 × 10⁻¹⁰"},
        {"2^100", "1,267,650,600,228,229,401,496,703,205,376"},
        {"25!/23!", "600"}, {"17 % 5", "2"}, {"-7 mod 3", "2"}, {"15% of 80", "12"}, {"200 + 15%", "230"},
        {"((2+3)*(4-1))^2 / 5", "45"}, {"√144", "12"}, {"sqrt(2)", "1.4142135623731"}, {"27^(1/3)", "3"}, {"(1/4)^0.5", "0.5"},
        {"log(1000)", "3"}, {"log2(8)", "3"}, {"log(81, 3)", "4"}, {"ln(1)", "0"}, {"sin(30°)", "0.5"}, {"sin(pi)", "0"}, {"cos(π)", "−1"},
        {"average of 3, 4 and 5", "4"}, {"median(1, 9, 3, 5)", "4"}, {"product of 12 and 13", "156"}, {"gcd(48, 36)", "12"},
        {"round(-2.5)", "−3"}, {"round(3.14159, 2)", "3.14"}, {"floor(-1/2)", "−1"},
        {"5 km to m", "5,000 m"}, {"100 C to F", "212 °F"}, {"-40 F to C", "−40 °C"}, {"60 mph to km/h", "96.56064 km/h"},
        {"2x + 3 = 7", "x = 2"}, {"x^2 - 5x + 6 = 0", "x = 2 or x = 3"}, {"x^2 + 1 = 0", "no real solution"}, {"(x+1)^2", "x² + 2x + 1"},
        {"1/0", "error: division by zero"}, {"5 mod 0", "error: division by zero"}, {"0^-1", "error: division by zero"},
        {"sqrt(-4)", "error: the root of a negative number is not a real number"},
        {"ln(0)", "error: the logarithm of zero or a negative number is undefined"},
        {"2 +", "error: the expression is incomplete"}, {"(2 + 3", "error: a closing parenthesis is missing"},
        {"99^9999999", "error: the exponent is too large"}, {"system(1)", "error: the expression is not valid near 'system'"},
        {"", "error: there is nothing to calculate"}};
    for (const auto& [in, want] : cases) expectEq(value(in), want, std::string("calculate: ") + in);
    check(value(std::string(5000, '(') + "1").rfind("error", 0) == 0, "deep nesting is refused, not a crash");
    check(value("9^40000 * 9^40000").rfind("error", 0) == 0, "oversized results are refused");
    check(!calculate("sqrt(2)").exact && calculate("sqrt(4)").exact, "approximate results are marked");
}

static void testDetection() {
    const auto direct = [](const char* m) { return findCalculations(m).complete; };
    const auto count = [](const char* m) { return findCalculations(m).results.size(); };
    for (const char* m : {"what is 387218647 * 23324", "calculate 180 x 200 please", "What is 15% of 80?", "what is the square root of 144",
                          "2 to the power of 10?", "solve 2x + 3 = 7", "convert 5 km to miles", "What is 7 times 8 plus 2?"})
        check(direct(m), std::string("answered directly: ") + m);
    for (const char* m : {"Explain how to compute 48 × 52 step by step", "why is 2 + 2 = 4?"})
        check(!direct(m) && count(m) == 1, std::string("explained by the model with the result: ") + m);
    for (const char* m : {"What happened on 2024-12-31?", "Is the shop open 24/7?", "Call me at 555-1234", "write a function that returns a*b in C++",
                          "what does `x = 3*4` do?", "Python 3.13 vs 3.12", "I need 3 - 5 examples", "Read pages 10-20", "what is utf-8",
                          "explain e = mc^2", "hello", "Qwen3-30B-A3B at 100 tok/s", "see https://a.b/1+2"})
        check(count(m) == 0, std::string("not a calculation: ") + m);
}

static void testEquationCheck() {
    for (const char* ok : {"387,218,647 × 23,324 = 9,031,487,722,628", "- 387,218,647 × 2 = 774,437,294", "2. 4 + 5 = 9", "10 / 3 = 3.33", "2/3 = 0.66",
                           "10 / 3 = 3 remainder 1", "x − 3 + 5 = 20", "2x + 3 × 4 = 20", "f(2) + 1 = 5", "1 + 1 = 10 in binary", "a = 5 * 3 = 15",
                           "12 × 3 = 36, then 36 + 4 = 40", "0.1 + 0.2 = 0.30000000000000004", "`2 + 2 = 5`", "3 × 10⁸ = 300,000,000", "-2 + 5 = 3"})
        check(checkEquations(ok).empty(), std::string("accepted: ") + ok);
    const auto fix = [](const char* l) { const auto r = checkEquations(l); return r.empty() ? std::string() : r[0]; };
    expectEq(fix("387218647 × 23324 = 9031487722620"), "387,218,647 × 23,324 = 9,031,487,722,628", "last digit wrong");
    expectEq(fix("- 17 × 23 = 401."), "17 × 23 = 391", "wrong product in a list");
    expectEq(fix("12 × 3 = 36, then 36 + 4 = 41"), "36 + 4 = 40", "second equation wrong");
}

static void testRendering() {
    const std::vector<std::pair<const char*, const char*>> cases = {
        {"$$\nF = G \\cdot \\frac{m_1 \\cdot m_2}{r^2}\n$$", "F = G × (m₁ × m₂) / r²"},
        {"$6.67430 \\times 10^{-11} \\, \\text{N} \\cdot \\text{m}^2/\\text{kg}^2$", "6.67430 × 10⁻¹¹ N·m²/kg²"},
        {"\\[ \\sum_{i=1}^{n} i = \\frac{n(n+1)}{2} \\]", "∑ᵢ₌₁ⁿ i = n(n+1) / 2"},
        {"\\(\\sqrt{144} = 12\\)", "√144 = 12"}, {"$\\alpha + \\beta \\leq \\pi$", "α + β ≤ π"}, {"$x_{ij}^2$", "xᵢⱼ²"},
        {"$$A = \\begin{bmatrix} 1 & 2 \\\\ 30 & 4 \\end{bmatrix}$$", "A =\n⎡  1  2 ⎤\n⎣ 30  4 ⎦"},
        {"$\\int_0^1 x^2 dx = \\frac{1}{3}$", "∫₀¹ x² dx = 1/3"}, {"x^2 + y^2 = z^2", "x² + y² = z²"}, {"180 * 200 = 36,000", "180 × 200 = 36,000"},
        {"**Answer:** *yes*", "Answer: yes"}, {"* item", "• item"}, {"$ G $ is constant", "G is constant"},
        // Left alone
        {"It costs $5 and $10.", "It costs $5 and $10."}, {"`a * b ** c`", "`a * b ** c`"}, {"```\nx = 2 * 3 # $y$\n```", "```\nx = 2 * 3 # $y$\n```"},
        {"snake_case_name C:\\temp\\times a ^ b", "snake_case_name C:\\temp\\times a ^ b"}, {"f(*args, **kw)", "f(*args, **kw)"}, {"\\n", "\\n"}};
    std::string all;
    for (const auto& [in, want] : cases) {
        expectEq(renderMathText(in), want, std::string("render: ") + in);
        all += std::string(in) + "\n\n";
    }
    const std::string whole = renderMathText(all);
    for (size_t step : {size_t(1), size_t(2), size_t(5), size_t(11)}) {
        std::string out;
        MathTextStream s([&](const std::string& t) { out += t; });
        for (size_t i = 0; i < all.size(); i += step) s.feed(all.substr(i, step));
        s.finish();
        check(out == whole, "streaming in pieces of " + std::to_string(step) + " bytes gives the same text");
    }
    size_t shown = 0;
    MathTextStream s([&](const std::string& t) { shown += t.size(); });
    s.feed("Ordinary words are shown at once ");
    check(shown == 33, "ordinary text is not held back");
    check(renderMathText("$$ \\frac{1}{").find('$') == std::string::npos, "an unfinished formula still renders");
}

static bool loops(const std::string& text) {
    LoopGuard g;
    for (size_t i = 0; i < text.size() && !g.looping(); i += 3) g.feed(text.substr(i, 3));
    return g.looping();
}

static void testLoops() {
    std::string restated, phrase, tokens, paragraph, list, code, steps;
    for (int i = 0; i < 12; ++i) {
        restated += "Let me calculate that precisely.\n\nActually, the exact result is " + std::to_string(9031487722628LL + i * 1117) + ".\n\n";
        phrase += "and then the result is ";
        paragraph += "The product is computed by multiplying each digit in turn. We then add the partial results together, "
                     "taking care of the carries. This gives the final value of the multiplication.\n\n";
        list += std::to_string(i + 1) + ". Multiply " + std::to_string(i) + " by 7 to get " + std::to_string(i * 7) + ".\n";
        code += "    for (int i = 0; i < n; ++i) {\n        a[i] = b[i] * 2;\n    }\n";
        steps += "Step " + std::to_string(i + 1) + ": add the next digit, which is " + std::to_string(i * 3 % 10) + ".\n";
    }
    for (int i = 0; i < 80; ++i) tokens += "the ";
    check(loops(restated), "restated answer is stopped");
    check(loops(phrase), "repeated phrase is stopped");
    check(loops(tokens), "repeated token is stopped");
    check(loops(paragraph), "repeated paragraph is stopped");
    check(!loops(list), "numbered list continues");
    check(!loops("```cpp\n" + code + "```\n"), "similar code blocks continue");
    check(!loops(steps), "step-by-step explanation continues");
    check(!loops("| 0 | 0 | 0 | 0 |\n| 0 | 0 | 0 | 0 |\n| 0 | 0 | 0 | 0 |\n"), "table of zeros continues");

    LoopGuard g;
    const std::string intro = "The answer follows. ";
    g.feed(intro + restated);
    check(g.looping() && g.keep() >= intro.size() && g.keep() < 200, "the history keeps the first occurrence only");
    LoopGuard asked(LoopGuard::asksForRepetition("Write hello 100 times"));
    check(!asked.feed(tokens), "requested repetition is allowed");
}

int main() {
    testCalculator();
    testDetection();
    testEquationCheck();
    testRendering();
    testLoops();
    std::cout << (g_failed ? "FAILED: " + std::to_string(g_failed) : std::string("ALL PASSED")) << "\n";
    return g_failed ? 1 : 0;
}
