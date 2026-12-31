// src/generation/Calculator.h
// Deterministic mathematics for the chat pipeline: exact rational arithmetic of any size,
// real functions, polynomials in one variable, equations and unit conversion.
// Expressions are parsed, never executed as code.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace agr {
namespace generation {

/// Undefined or unsupported mathematics; what() is suitable for users.
struct MathError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct MathResult {
    std::string expression;  ///< the input as understood, e.g. "180 × 200"
    std::string value;       ///< "36,000", "x = 2 or x = 3", ...
    bool exact = true;       ///< false when rounded
    std::string error;       ///< set instead of value, e.g. "division by zero"

    /// "180 × 200 = 36,000", "√2 ≈ 1.41421356237310", "1 / 0: division by zero"
    std::string line() const;
};

/// Evaluate an expression, equation ("2x + 3 = 7") or conversion ("5 km to miles").
/// Throws MathError.
MathResult calculate(const std::string& expression);

struct MathRequest {
    std::vector<MathResult> results;
    /// The message asks for nothing except these results, so no model is needed.
    bool complete = false;
};

/// Find the calculations written in a natural-language message. Dates, versions, ranges
/// and code are left alone.
MathRequest findCalculations(const std::string& message);

/// Check "expression = number" statements in one line of text. Returns a corrected line for
/// every statement that is certainly wrong; anything ambiguous is ignored.
std::vector<std::string> checkEquations(const std::string& line);

} // namespace generation
} // namespace agr
