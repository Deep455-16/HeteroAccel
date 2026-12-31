// src/generation/Calculator.cpp
#include "generation/Calculator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <utility>

namespace agr {
namespace generation {

namespace {

constexpr size_t kMaxLimbs = 1200;  // about 10,800 digits
constexpr int kMaxDepth = 64;

// ---------------------------------------------------------------------------
// Integers of any size: sign and magnitude, base 10^9, least significant first
// ---------------------------------------------------------------------------
class BigInt {
public:
    BigInt(long long v = 0) : neg_(v < 0) {
        unsigned long long u = v < 0 ? 0ULL - static_cast<unsigned long long>(v) : static_cast<unsigned long long>(v);
        for (; u; u /= kBase) d_.push_back(static_cast<uint32_t>(u % kBase));
    }
    static BigInt fromDigits(const std::string& s) {
        BigInt r;
        for (size_t end = s.size(); end > 0;) {
            const size_t n = std::min<size_t>(9, end);
            r.d_.push_back(static_cast<uint32_t>(std::stoul(s.substr(end - n, n))));
            end -= n;
        }
        r.trim();
        return r;
    }
    static BigInt pow10(size_t n) { return fromDigits("1" + std::string(n, '0')); }

    bool zero() const { return d_.empty(); }
    bool negative() const { return neg_; }
    bool odd() const { return !d_.empty() && (d_[0] & 1); }
    bool isOne() const { return !neg_ && d_.size() == 1 && d_[0] == 1; }
    BigInt abs() const { BigInt r = *this; r.neg_ = false; return r; }
    BigInt operator-() const { BigInt r = *this; if (!r.zero()) r.neg_ = !r.neg_; return r; }

    std::string str() const {
        if (zero()) return "0";
        std::string s = (neg_ ? "-" : "") + std::to_string(d_.back());
        for (size_t i = d_.size() - 1; i-- > 0;) {
            const std::string p = std::to_string(d_[i]);
            s += std::string(9 - p.size(), '0') + p;
        }
        return s;
    }
    bool fitsInt(int limit) const { return d_.empty() || (d_.size() == 1 && d_[0] <= static_cast<uint32_t>(limit)); }
    int toInt() const { return d_.empty() ? 0 : (neg_ ? -static_cast<int>(d_[0]) : static_cast<int>(d_[0])); }

    static int cmpAbs(const BigInt& a, const BigInt& b) {
        if (a.d_.size() != b.d_.size()) return a.d_.size() < b.d_.size() ? -1 : 1;
        for (size_t i = a.d_.size(); i-- > 0;) {
            if (a.d_[i] != b.d_[i]) return a.d_[i] < b.d_[i] ? -1 : 1;
        }
        return 0;
    }
    friend bool operator==(const BigInt& a, const BigInt& b) { return a.neg_ == b.neg_ && a.d_ == b.d_; }
    friend BigInt operator+(const BigInt& a, const BigInt& b) {
        if (a.neg_ == b.neg_) {
            BigInt r = addAbs(a, b);
            r.neg_ = a.neg_ && !r.zero();
            return r;
        }
        const int c = cmpAbs(a, b);
        if (c == 0) return BigInt();
        BigInt r = c > 0 ? subAbs(a, b) : subAbs(b, a);
        r.neg_ = c > 0 ? a.neg_ : b.neg_;
        return r;
    }
    friend BigInt operator-(const BigInt& a, const BigInt& b) { return a + (-b); }
    friend BigInt operator*(const BigInt& a, const BigInt& b) {
        if (a.zero() || b.zero()) return BigInt();
        if (a.d_.size() + b.d_.size() > kMaxLimbs + 1) throw MathError("the result has more than 10,000 digits");
        BigInt r;
        r.d_.assign(a.d_.size() + b.d_.size(), 0);
        for (size_t i = 0; i < a.d_.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.d_.size() || carry; ++j) {
                const uint64_t t = r.d_[i + j] + carry + (j < b.d_.size() ? uint64_t(a.d_[i]) * b.d_[j] : 0);
                r.d_[i + j] = static_cast<uint32_t>(t % kBase);
                carry = t / kBase;
            }
        }
        r.neg_ = a.neg_ != b.neg_;
        r.trim();
        return r;
    }
    /// Division truncating towards zero (Knuth's algorithm D).
    static std::pair<BigInt, BigInt> divmod(const BigInt& a, const BigInt& b) {
        if (b.zero()) throw MathError("division by zero");
        if (cmpAbs(a, b) < 0) return {BigInt(), a};
        BigInt q, r;
        if (b.d_.size() == 1) {
            q.d_.assign(a.d_.size(), 0);
            uint64_t rem = 0;
            for (size_t i = a.d_.size(); i-- > 0;) {
                const uint64_t cur = rem * kBase + a.d_[i];
                q.d_[i] = static_cast<uint32_t>(cur / b.d_[0]);
                rem = cur % b.d_[0];
            }
            r = BigInt(static_cast<long long>(rem));
        } else {
            const uint32_t norm = static_cast<uint32_t>(kBase / (b.d_.back() + 1ULL));
            std::vector<uint32_t> u = scaled(a.d_, norm), v = scaled(b.d_, norm);
            v.resize(b.d_.size());
            const size_t n = v.size(), m = a.d_.size() - n;
            q.d_.assign(m + 1, 0);
            for (size_t j = m + 1; j-- > 0;) {
                const uint64_t num = u[j + n] * kBase + u[j + n - 1];
                uint64_t qh = num / v[n - 1], rh = num % v[n - 1];
                while (qh >= kBase || qh * v[n - 2] > rh * kBase + u[j + n - 2]) {
                    --qh;
                    rh += v[n - 1];
                    if (rh >= kBase) break;
                }
                int64_t borrow = 0;
                uint64_t carry = 0;
                for (size_t i = 0; i <= n; ++i) {
                    const uint64_t p = carry + (i < n ? qh * v[i] : 0);
                    carry = p / kBase;
                    int64_t t = int64_t(u[i + j]) - int64_t(p % kBase) - borrow;
                    borrow = t < 0;
                    u[i + j] = static_cast<uint32_t>(t < 0 ? t + int64_t(kBase) : t);
                }
                if (borrow) {
                    --qh;
                    uint64_t c = 0;
                    for (size_t i = 0; i <= n; ++i) {
                        const uint64_t t = u[i + j] + c + (i < n ? v[i] : 0);
                        u[i + j] = static_cast<uint32_t>(t % kBase);
                        c = t / kBase;
                    }
                }
                q.d_[j] = static_cast<uint32_t>(qh);
            }
            u.resize(n);
            uint64_t rem = 0;
            for (size_t i = n; i-- > 0;) {
                const uint64_t cur = rem * kBase + u[i];
                u[i] = static_cast<uint32_t>(cur / norm);
                rem = cur % norm;
            }
            r.d_ = u;
        }
        q.trim();
        r.trim();
        q.neg_ = !q.zero() && a.neg_ != b.neg_;
        r.neg_ = !r.zero() && a.neg_;
        return {q, r};
    }
    static BigInt gcd(BigInt a, BigInt b) {
        a.neg_ = b.neg_ = false;
        while (!b.zero()) {
            BigInt r = divmod(a, b).second;
            a = std::move(b);
            b = std::move(r);
        }
        return a;
    }
    static BigInt pow(BigInt b, unsigned e) {
        BigInt r(1);
        for (; e; e >>= 1) {
            if (e & 1) r = r * b;
            if (e > 1) b = b * b;
        }
        return r;
    }
    /// Integer n-th root if exact. Newton's method from above.
    static bool exactRoot(const BigInt& a, unsigned n, BigInt& out) {
        if (a.neg_) return false;
        if (a.zero()) { out = a; return true; }
        const size_t digits = a.str().size();
        BigInt x = pow10(digits / n + 1);
        for (;;) {
            BigInt y = divmod(BigInt(n - 1) * x + divmod(a, pow(x, n - 1)).first, BigInt(n)).first;
            if (cmpAbs(y, x) >= 0) break;
            x = std::move(y);
        }
        out = x;
        return pow(x, n) == a;
    }
    /// Mantissa and decimal exponent: value = m * 10^e.
    double mantissa(long& e) const {
        double m = 0;
        const size_t n = d_.size(), k = std::min<size_t>(3, n);
        for (size_t i = 0; i < k; ++i) m = m * double(kBase) + d_[n - 1 - i];
        e = static_cast<long>(9 * (n - k));
        return neg_ ? -m : m;
    }

private:
    static constexpr uint64_t kBase = 1000000000ULL;
    void trim() {
        while (!d_.empty() && d_.back() == 0) d_.pop_back();
        if (d_.empty()) neg_ = false;
    }
    static std::vector<uint32_t> scaled(const std::vector<uint32_t>& a, uint32_t k) {
        std::vector<uint32_t> r;
        uint64_t carry = 0;
        for (uint32_t x : a) {
            const uint64_t t = uint64_t(x) * k + carry;
            r.push_back(static_cast<uint32_t>(t % kBase));
            carry = t / kBase;
        }
        r.push_back(static_cast<uint32_t>(carry));
        return r;
    }
    static BigInt addAbs(const BigInt& a, const BigInt& b) {
        BigInt r;
        uint64_t c = 0;
        for (size_t i = 0; i < std::max(a.d_.size(), b.d_.size()) || c; ++i) {
            c += (i < a.d_.size() ? a.d_[i] : 0ULL) + (i < b.d_.size() ? b.d_[i] : 0ULL);
            r.d_.push_back(static_cast<uint32_t>(c % kBase));
            c /= kBase;
        }
        return r;
    }
    static BigInt subAbs(const BigInt& a, const BigInt& b) {
        BigInt r = a;
        int64_t borrow = 0;
        for (size_t i = 0; i < a.d_.size(); ++i) {
            int64_t t = int64_t(a.d_[i]) - borrow - (i < b.d_.size() ? int64_t(b.d_[i]) : 0);
            borrow = t < 0;
            r.d_[i] = static_cast<uint32_t>(t < 0 ? t + int64_t(kBase) : t);
        }
        r.trim();
        return r;
    }
    std::vector<uint32_t> d_;
    bool neg_ = false;
};

// ---------------------------------------------------------------------------
// Exact fractions
// ---------------------------------------------------------------------------
struct Rational {
    BigInt n, d{1};
    Rational(BigInt num = BigInt(), BigInt den = BigInt(1)) : n(std::move(num)), d(std::move(den)) {
        if (d.zero()) throw MathError("division by zero");
        if (d.isOne()) return;
        const BigInt g = BigInt::gcd(n, d);
        if (!g.isOne()) {
            n = BigInt::divmod(n, g).first;
            d = BigInt::divmod(d, g).first;
        }
        if (d.negative()) { n = -n; d = -d; }
    }
    bool integer() const { return d.isOne(); }
    bool zero() const { return n.zero(); }
    double approx() const {
        long en = 0, ed = 0;
        const double m = n.mantissa(en) / d.mantissa(ed);
        return m * std::pow(10.0, double(en - ed));
    }
    friend Rational operator+(const Rational& a, const Rational& b) { return {a.n * b.d + b.n * a.d, a.d * b.d}; }
    friend Rational operator-(const Rational& a, const Rational& b) { return {a.n * b.d - b.n * a.d, a.d * b.d}; }
    friend Rational operator*(const Rational& a, const Rational& b) { return {a.n * b.n, a.d * b.d}; }
    friend Rational operator/(const Rational& a, const Rational& b) { return {a.n * b.d, a.d * b.n}; }
    friend bool operator==(const Rational& a, const Rational& b) { return a.n == b.n && a.d == b.d; }
    bool less(const Rational& b) const { return (n * b.d - b.n * d).negative(); }
    BigInt floor() const {
        auto [q, r] = BigInt::divmod(n, d);
        return r.negative() ? q - BigInt(1) : q;
    }
};

Rational parseDecimal(const std::string& digits, long exponent) {
    // digits may contain one '.'
    std::string s = digits;
    const size_t dot = s.find('.');
    if (dot != std::string::npos) {
        exponent -= static_cast<long>(s.size() - dot - 1);
        s.erase(dot, 1);
    }
    if (std::labs(exponent) > 5000 || s.size() > 5000) throw MathError("the number is too large");
    const BigInt m = BigInt::fromDigits(s), p = BigInt::pow10(static_cast<size_t>(std::labs(exponent)));
    return exponent >= 0 ? Rational(m * p) : Rational(m, p);
}

// ---------------------------------------------------------------------------
// A value is an exact polynomial (usually just a constant) or an approximation
// ---------------------------------------------------------------------------
struct Value {
    std::vector<Rational> c{Rational()};  ///< coefficients, constant first
    bool exact = true;
    double a = 0;

    Value() = default;
    Value(Rational r) : c{std::move(r)} {}
    static Value approx(double v) {
        if (std::isnan(v)) throw MathError("undefined for real numbers");
        if (std::isinf(v)) throw MathError("the result is too large");
        Value r;
        r.exact = false;
        r.a = v;
        return r;
    }
    bool constant() const { return c.size() == 1; }
    const Rational& rational() const { return c[0]; }
    double number() const {
        if (!constant()) throw MathError("a number is needed here, not an unknown");
        return exact ? c[0].approx() : a;
    }
    bool isZero() const { return constant() && (exact ? c[0].zero() : a == 0); }
    void trim() { while (c.size() > 1 && c.back().zero()) c.pop_back(); }
};

Value addSub(const Value& x, const Value& y, bool sub) {
    if (!x.exact || !y.exact) return Value::approx(sub ? x.number() - y.number() : x.number() + y.number());
    Value r = x;
    r.c.resize(std::max(x.c.size(), y.c.size()));
    for (size_t i = 0; i < y.c.size(); ++i) r.c[i] = sub ? r.c[i] - y.c[i] : r.c[i] + y.c[i];
    r.trim();
    return r;
}

Value multiply(const Value& x, const Value& y) {
    if (!x.exact || !y.exact) return Value::approx(x.number() * y.number());
    if (x.c.size() + y.c.size() > 18) throw MathError("the polynomial degree is too high");
    Value r;
    r.c.assign(x.c.size() + y.c.size() - 1, Rational());
    for (size_t i = 0; i < x.c.size(); ++i)
        for (size_t j = 0; j < y.c.size(); ++j) r.c[i + j] = r.c[i + j] + x.c[i] * y.c[j];
    r.trim();
    return r;
}

Value divide(const Value& x, const Value& y) {
    if (y.isZero()) throw MathError("division by zero");
    if (!x.exact || !y.exact) return Value::approx(x.number() / y.number());
    if (!y.constant()) throw MathError("division by an expression with an unknown is not supported");
    Value r = x;
    for (auto& k : r.c) k = k / y.rational();
    return r;
}

Value root(const Value& x, unsigned n) {
    if (x.exact && x.constant()) {
        const Rational& r = x.rational();
        if (r.n.negative() && n % 2 == 0) throw MathError("the root of a negative number is not a real number");
        BigInt p, q;
        if (BigInt::exactRoot(r.n.abs(), n, p) && BigInt::exactRoot(r.d, n, q)) return Rational(r.n.negative() ? -p : p, q);
    }
    const double v = x.number();
    if (v < 0 && n % 2 == 0) throw MathError("the root of a negative number is not a real number");
    return Value::approx(n == 2 ? std::sqrt(v) : n == 3 ? std::cbrt(v) : std::copysign(std::pow(std::fabs(v), 1.0 / n), v));
}

Value power(const Value& b, const Value& e) {
    if (e.exact && e.constant()) {
        const Rational& r = e.rational();
        if (r.integer() && b.exact) {
            if (b.isZero() && r.zero()) throw MathError("0 to the power 0 is undefined");
            if (b.isZero() && r.n.negative()) throw MathError("division by zero");
            if (b.constant() && (b.rational().n.abs().isOne() || b.isZero()) && b.rational().integer()) {
                return b.rational().n.negative() && !r.n.odd() ? Value(Rational(BigInt(1))) : r.zero() ? Value(Rational(BigInt(1))) : b;
            }
            if (!r.n.fitsInt(40000)) throw MathError("the exponent is too large");
            const unsigned k = static_cast<unsigned>(std::abs(r.n.toInt()));
            if (b.constant()) {
                const BigInt n = BigInt::pow(b.rational().n, k), d = BigInt::pow(b.rational().d, k);
                return r.n.negative() ? Rational(d, n) : Rational(n, d);
            }
            if (r.n.negative() || k > 16) throw MathError("this power of an unknown is not supported");
            Value out{Rational(BigInt(1))};
            for (unsigned i = 0; i < k; ++i) out = multiply(out, b);
            return out;
        }
        // Fractional powers with a small denominator are roots, exact where possible.
        if (b.exact && b.constant() && r.d.fitsInt(9) && r.n.fitsInt(1000)) {
            return power(root(b, static_cast<unsigned>(r.d.toInt())), Value(Rational(r.n)));
        }
    }
    if (b.isZero() && e.number() < 0) throw MathError("division by zero");
    return Value::approx(std::pow(b.number(), e.number()));
}

BigInt toInteger(const Value& v, const char* what) {
    if (!v.exact || !v.constant() || !v.rational().integer()) throw MathError(std::string(what) + " needs whole numbers");
    return v.rational().n;
}

Value modulo(const Value& x, const Value& y) {
    if (y.isZero()) throw MathError("division by zero");
    if (!x.exact || !y.exact || !x.constant() || !y.constant()) throw MathError("modulo needs exact numbers");
    const Rational q((x.rational() / y.rational()).floor());
    return x.rational() - q * y.rational();
}

Value factorial(const Value& v) {
    const BigInt n = toInteger(v, "factorial");
    if (n.negative()) throw MathError("the factorial of a negative number is undefined");
    if (!n.fitsInt(3000)) throw MathError("the factorial is too large");
    BigInt r(1);
    for (int i = 2; i <= n.toInt(); ++i) r = r * BigInt(i);
    return Rational(r);
}

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------
enum class T { NUM, OP, FUNC, CONST, VAR, OTHER, END };

struct Token {
    T type;
    std::string text;       ///< canonical: "*" for ×, "-" for −, ...
    size_t begin, end;      ///< byte range in the source
    Rational value;         ///< NUM
    bool space_before = false;
    int decimals = -1;      ///< NUM: digits after the point
    int significant = 0;    ///< NUM
    bool scientific = false;
};

const std::array<std::pair<const char*, const char*>, 10> kSuper = {{{"⁰", "0"}, {"¹", "1"}, {"²", "2"}, {"³", "3"}, {"⁴", "4"},
    {"⁵", "5"}, {"⁶", "6"}, {"⁷", "7"}, {"⁸", "8"}, {"⁹", "9"}}};

bool isFunction(const std::string& w) {
    static const std::vector<std::string> f = {"sqrt", "cbrt", "ln", "log", "log2", "log10", "exp", "sin", "cos", "tan", "asin",
        "acos", "atan", "sinh", "cosh", "tanh", "abs", "floor", "ceil", "round", "gcd", "lcm", "min", "max", "sum", "product", "mean",
        "average", "median", "stdev", "variance"};
    return std::find(f.begin(), f.end(), w) != f.end();
}

/// Phrases that stand for symbols; longest first where one contains another.
const std::vector<std::pair<const char*, const char*>>& phrases() {
    static const std::vector<std::pair<const char*, const char*>> p = {
        {"multiplied by", "*"}, {"to the power of", "^"}, {"raised to", "^"}, {"divided by", "/"}, {"the square root of", "sqrt"},
        {"square root of", "sqrt"}, {"the cube root of", "cbrt"}, {"cube root of", "cbrt"}, {"standard deviation of", "stdev"},
        {"the factorial of", "fact"}, {"factorial of", "fact"}, {"percent of", "%of"}, {"average of", "average"},
        {"mean of", "mean"}, {"median of", "median"}, {"variance of", "variance"}, {"sum of", "sum"}, {"product of", "product"},
        {"times", "*"}, {"plus", "+"}, {"minus", "-"}, {"modulo", "mod"}, {"mod", "mod"}, {"squared", "^2"}, {"cubed", "^3"},
        {"factorial", "!"}};
    return p;
}

std::vector<Token> tokenize(const std::string& s) {
    std::vector<Token> out;
    size_t i = 0;
    bool space = false;
    const auto starts = [&](const char* lit) { return s.compare(i, std::char_traits<char>::length(lit), lit) == 0; };
    const auto digit = [&](size_t k) { return k < s.size() && s[k] >= '0' && s[k] <= '9'; };
    const auto push = [&](T t, const std::string& text, size_t len) {
        out.push_back({t, text, i, i + len, Rational(), space, -1, 0, false});
        i += len;
        space = false;
    };
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) { ++i; space = true; continue; }
        if (starts("\xC2\xA0") || starts("\xE2\x80\xAF")) { i += starts("\xC2\xA0") ? 2 : 3; space = true; continue; }
        if (digit(i) || (c == '.' && digit(i + 1))) {
            size_t j = i;
            std::string num;
            while (digit(j)) num += s[j++];
            // Thousands separators: groups of exactly three digits.
            if (!num.empty() && num.size() <= 3) {
                while (j < s.size() && s[j] == ',' && digit(j + 1) && digit(j + 2) && digit(j + 3) && !digit(j + 4)) {
                    num += s.substr(j + 1, 3);
                    j += 4;
                }
            }
            int decimals = 0;
            if (j < s.size() && s[j] == '.' && digit(j + 1)) {
                num += '.';
                for (++j; digit(j); ++j, ++decimals) num += s[j];
            }
            long exp = 0;
            bool sci = false;
            if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
                size_t k = j + 1;
                if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
                if (digit(k)) {
                    size_t e = k;
                    while (digit(e)) ++e;
                    if (e - k <= 5) {
                        exp = std::stol(s.substr(j + 1, e - j - 1));
                        j = e;
                        sci = true;
                    }
                }
            }
            Token t{T::NUM, num, i, j, parseDecimal(num[0] == '.' ? "0" + num : num, exp), space, decimals, 0, sci};
            bool lead = true;
            for (char d : num) if (d != '.' && !(lead && d == '0')) { lead = false; ++t.significant; }
            out.push_back(t);
            i = j;
            space = false;
            continue;
        }
        static const std::vector<std::pair<const char*, const char*>> symbols = {
            {"**", "^"}, {"×", "*"}, {"·", "*"}, {"⋅", "*"}, {"∙", "*"}, {"÷", "/"}, {"−", "-"}, {"–", "-"}, {"⁄", "/"}, {"≈", "≈"}, {"°", "deg"}};
        bool done = false;
        for (const auto& [lit, op] : symbols) {
            if (starts(lit)) { push(T::OP, op, std::char_traits<char>::length(lit)); done = true; break; }
        }
        if (done) continue;
        if (starts("√")) { push(T::FUNC, "sqrt", 3); continue; }
        if (starts("∛")) { push(T::FUNC, "cbrt", 3); continue; }
        if (starts("π")) { push(T::CONST, "pi", 2); continue; }
        // Superscript exponents become ^(…)
        {
            size_t j = i;
            std::string e;
            for (bool more = true; more;) {
                more = false;
                if (s.compare(j, 3, "⁻") == 0 && e.empty()) { e = "-"; j += 3; more = true; continue; }
                for (const auto& [lit, d] : kSuper) {
                    const size_t n = std::char_traits<char>::length(lit);
                    if (s.compare(j, n, lit) == 0) { e += d; j += n; more = true; break; }
                }
            }
            if (!e.empty() && e != "-" && e.size() < 7) {
                Token t{T::OP, "sup", i, j, Rational(BigInt(std::stol(e))), false, 0, 0, false};
                out.push_back(t);
                i = j;
                space = false;
                continue;
            }
        }
        if (std::isalpha(c)) {
            size_t j = i;
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            std::string low = s.substr(i);
            low.resize(std::min<size_t>(low.size(), 32));
            std::transform(low.begin(), low.end(), low.begin(), [](unsigned char x) { return static_cast<char>(std::tolower(x)); });
            for (const auto& [lit, op] : phrases()) {
                const size_t n = std::char_traits<char>::length(lit);
                if (low.compare(0, n, lit) == 0 && (n >= low.size() || !std::isalnum(static_cast<unsigned char>(low[n])))) {
                    const std::string o = op;
                    push(isFunction(o) || o == "fact" ? T::FUNC : T::OP, o, n);
                    done = true;
                    break;
                }
            }
            if (done) continue;
            const std::string w = low.substr(0, j - i), raw = s.substr(i, j - i);
            if (isFunction(w)) push(T::FUNC, w, j - i);
            else if (w == "pi" || w == "tau") push(T::CONST, w, j - i);
            else if (raw == "e") push(T::CONST, "e", 1);
            else if (raw == "x" || raw == "y" || raw == "z" || raw == "n" || raw == "t") push(T::VAR, raw, 1);
            // "2x" style products reach here as separate tokens; "2x3" is multiplication.
            else if (raw[0] == 'x' && raw.size() > 1 && raw.find_first_not_of("0123456789", 1) == std::string::npos &&
                     !out.empty() && out.back().type == T::NUM && !space) push(T::OP, "*", 1);
            else push(T::OTHER, w, j - i);
            continue;
        }
        if (c < 0x80) {
            const std::string one(1, s[i]);
            push(std::string("+-*/^%!(),=").find(s[i]) != std::string::npos ? T::OP : T::OTHER, one, 1);
        } else {
            size_t n = 1;
            while (i + n < s.size() && (static_cast<unsigned char>(s[i + n]) & 0xC0) == 0x80) ++n;
            push(T::OTHER, s.substr(i, n), n);
        }
    }
    // "3 x 4": a letter x between two numbers is multiplication unless something else says otherwise.
    for (size_t k = 1; k + 1 < out.size(); ++k) {
        if (out[k].type == T::VAR && out[k].text == "x" && out[k].space_before && out[k + 1].space_before &&
            (out[k - 1].type == T::NUM || out[k - 1].text == ")") && (out[k + 1].type == T::NUM || out[k + 1].text == "(")) {
            out[k].type = T::OP;
            out[k].text = "*";
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Recursive-descent parser
// ---------------------------------------------------------------------------
class Parser {
public:
    Parser(const std::vector<Token>& t, size_t begin, size_t end) : t_(t), i_(begin), end_(end) {}

    Value parse() {
        Value v = sum();
        if (i_ != end_) throw MathError("the expression is not valid near '" + t_[i_].text + "'");
        return v;
    }
    std::string variable;

private:
    const std::vector<Token>& t_;
    size_t i_, end_;
    int depth_ = 0;

    bool op(const char* s) const { return i_ < end_ && t_[i_].type == T::OP && t_[i_].text == s; }
    bool take(const char* s) { return op(s) && (++i_, true); }

    Value sum() {
        if (++depth_ > kMaxDepth) throw MathError("the expression is nested too deeply");
        Value v = product();
        for (;;) {
            if (take("+")) v = addSub(v, percentOf(v), false);
            else if (take("-")) v = addSub(v, percentOf(v), true);
            else break;
        }
        --depth_;
        return v;
    }
    /// "200 + 15%" means 15% of 200.
    Value percentOf(const Value& base) {
        const size_t start = i_;
        Value v = product();
        return i_ == start + 2 && t_[i_ - 1].text == "%" ? multiply(base, v) : v;
    }
    bool factorFollows() const {
        if (i_ >= end_) return false;
        const Token& k = t_[i_];
        return k.type == T::CONST || k.type == T::VAR || k.type == T::FUNC || op("(");
    }
    Value product() {
        Value v = unary();
        for (;;) {
            if (take("*")) v = multiply(v, unary());
            else if (take("/")) v = divide(v, unary());
            else if (take("%of")) v = divide(multiply(v, unary()), Value(Rational(BigInt(100))));
            else if (take("mod")) v = modulo(v, unary());
            else if (op("%")) {
                ++i_;
                if (i_ < end_ && t_[i_].type == T::OTHER && t_[i_].text == "of") {
                    ++i_;
                    v = divide(multiply(v, unary()), Value(Rational(BigInt(100))));
                } else if (i_ < end_ && (t_[i_].type == T::NUM || op("("))) {
                    v = modulo(v, unary());
                } else {
                    v = divide(v, Value(Rational(BigInt(100))));
                }
            } else if (factorFollows()) v = multiply(v, unary());  // 2π, 3x, 2(4 + 1)
            else return v;
        }
    }
    Value unary() {
        if (++depth_ > kMaxDepth) throw MathError("the expression is nested too deeply");
        Value v;
        if (take("-")) v = addSub(Value(), unary(), true);
        else if (take("+")) v = unary();
        else v = powers();
        --depth_;
        return v;
    }
    Value powers() {
        Value v = postfix();
        if (take("^")) return power(v, unary());
        return v;
    }
    Value postfix() {
        Value v = atom();
        for (;;) {
            if (take("!")) v = factorial(v);
            else if (op("sup")) v = power(v, Value(t_[i_++].value));
            else if (take("^2")) v = power(v, Value(Rational(BigInt(2))));
            else if (take("^3")) v = power(v, Value(Rational(BigInt(3))));
            else if (take("deg")) v = Value::approx(v.number() * M_PI_ / 180.0);
            else return v;
        }
    }
    static constexpr double M_PI_ = 3.14159265358979323846;

    Value atom() {
        if (i_ >= end_) throw MathError("the expression is incomplete");
        const Token& k = t_[i_];
        if (k.type == T::NUM) { ++i_; return k.value; }
        if (k.type == T::CONST) {
            ++i_;
            return Value::approx(k.text == "pi" ? M_PI_ : k.text == "tau" ? 2 * M_PI_ : 2.71828182845904523536);
        }
        if (k.type == T::VAR) {
            if (!variable.empty() && variable != k.text) throw MathError("only one unknown is supported");
            variable = k.text;
            ++i_;
            Value v;
            v.c = {Rational(), Rational(BigInt(1))};
            return v;
        }
        if (take("(")) {
            Value v = sum();
            if (!take(")")) throw MathError("a closing parenthesis is missing");
            return v;
        }
        if (k.type == T::FUNC) { ++i_; return function(k.text); }
        throw MathError("the expression is not valid near '" + k.text + "'");
    }

    std::vector<Value> arguments(bool many) {
        std::vector<Value> a;
        if (take("(")) {
            do a.push_back(sum()); while (take(","));
            if (!take(")")) throw MathError("a closing parenthesis is missing");
        } else if (many) {  // "average of 3, 4 and 5"
            do {
                if (i_ < end_ && t_[i_].type == T::OTHER && t_[i_].text == "and") ++i_;
                a.push_back(sum());
            } while (take(",") || (i_ < end_ && t_[i_].type == T::OTHER && t_[i_].text == "and"));
        } else {
            a.push_back(powers());
        }
        return a;
    }

    Value function(const std::string& f) {
        static const std::vector<std::string> lists = {"gcd", "lcm", "min", "max", "sum", "product", "mean", "average", "median", "stdev", "variance"};
        const bool list = std::find(lists.begin(), lists.end(), f) != lists.end();
        // log base: log2 8 is a token of its own; log(x, b) takes two arguments.
        std::vector<Value> a = arguments(list);
        if (!list && a.size() != 1 && !((f == "log" || f == "round") && a.size() == 2)) throw MathError(f + " takes one argument");
        const Value& x = a[0];
        if (f == "sqrt") return root(x, 2);
        if (f == "cbrt") return root(x, 3);
        if (f == "fact") return factorial(x);
        if (f == "abs") {
            if (x.exact && x.constant()) return Rational(x.rational().n.abs(), x.rational().d);
            return Value::approx(std::fabs(x.number()));
        }
        if (f == "floor" || f == "ceil" || f == "round") {
            Rational scale(BigInt(1));
            if (a.size() == 2) {
                const BigInt k = toInteger(a[1], "round");
                if (!k.fitsInt(1000) || k.negative()) throw MathError("the number of decimals is not valid");
                scale = Rational(BigInt::pow10(static_cast<size_t>(k.toInt())));
            }
            if (!x.exact) {
                const double s = scale.approx();
                return Value::approx(f == "floor" ? std::floor(x.a) : f == "ceil" ? std::ceil(x.a) : std::round(x.a * s) / s);
            }
            if (!x.constant()) throw MathError("a number is needed here, not an unknown");
            const Rational v = x.rational() * scale;
            if (f == "floor") return Rational(v.floor());
            if (f == "ceil") return Rational(-Rational(-v.n, v.d).floor());
            const bool neg = v.n.negative();
            const BigInt r = (Rational(v.n.abs(), v.d) + Rational(BigInt(1), BigInt(2))).floor();
            return Rational(neg ? -r : r) / scale;
        }
        if (list) return listFunction(f, a);
        const double v = x.number();
        if (f == "ln" || f == "log" || f == "log2" || f == "log10") {
            if (v <= 0) throw MathError("the logarithm of zero or a negative number is undefined");
            double base = f == "ln" ? 0 : f == "log2" ? 2 : 10;
            if (a.size() == 2) base = a[1].number();
            if (base != 0 && (base <= 0 || base == 1)) throw MathError("the logarithm base is not valid");
            if (base == 0) return x.exact && x.rational() == Rational(BigInt(1)) ? Value() : Value::approx(std::log(v));
            const double r = base == 10 ? std::log10(v) : base == 2 ? std::log2(v) : std::log(v) / std::log(base);
            // Exact when the base raised to a whole number gives the argument.
            const double k = std::round(r);
            if (x.exact && std::fabs(r - k) < 1e-9 && std::fabs(k) < 5000) {
                const Value b = a.size() == 2 ? a[1] : Value(Rational(BigInt(static_cast<long long>(base))));
                const Value whole{Rational(BigInt(static_cast<long long>(k)))};
                if (b.exact && power(b, whole).rational() == x.rational()) return whole;
            }
            return Value::approx(r);
        }
        if (f == "exp") return Value::approx(std::exp(v));
        if (f == "sinh") return Value::approx(std::sinh(v));
        if (f == "cosh") return Value::approx(std::cosh(v));
        if (f == "tanh") return Value::approx(std::tanh(v));
        if (f == "asin" || f == "acos") {
            if (v < -1 || v > 1) throw MathError(f + " is only defined between -1 and 1");
            return Value::approx(f == "asin" ? std::asin(v) : std::acos(v));
        }
        if (f == "atan") return Value::approx(std::atan(v));
        // sin, cos, tan: clean up the rounding noise around exact zeros such as sin(π).
        const double s = std::sin(v), c = std::cos(v);
        const auto tidy = [&](double r) { return Value::approx(std::fabs(r) < 1e-15 * std::max(1.0, std::fabs(v)) * 2 ? 0.0 : r); };
        if (f == "sin") return tidy(s);
        if (f == "cos") return tidy(c);
        if (std::fabs(c) < 1e-15 * std::max(1.0, std::fabs(v)) * 2) throw MathError("the tangent is undefined here");
        return tidy(s / c);
    }

    Value listFunction(const std::string& f, std::vector<Value> a) {
        const Value n{Rational(BigInt(static_cast<long long>(a.size())))};
        const auto less = [](const Value& p, const Value& q) {
            return p.exact && q.exact && p.constant() && q.constant() ? p.rational().less(q.rational()) : p.number() < q.number();
        };
        if (f == "gcd" || f == "lcm") {
            BigInt r = toInteger(a[0], f.c_str()).abs();
            for (size_t i = 1; i < a.size(); ++i) {
                const BigInt b = toInteger(a[i], f.c_str()).abs(), g = BigInt::gcd(r, b);
                r = f == "gcd" ? g : g.zero() ? BigInt() : BigInt::divmod(r, g).first * b;
            }
            return Rational(r);
        }
        if (f == "min") return *std::min_element(a.begin(), a.end(), less);
        if (f == "max") return *std::max_element(a.begin(), a.end(), less);
        if (f == "median") {
            std::sort(a.begin(), a.end(), less);
            const size_t m = a.size() / 2;
            return a.size() % 2 ? a[m] : divide(addSub(a[m - 1], a[m], false), Value(Rational(BigInt(2))));
        }
        if (f == "product") {
            Value p{Rational(BigInt(1))};
            for (const auto& v : a) p = multiply(p, v);
            return p;
        }
        Value total;
        for (const auto& v : a) total = addSub(total, v, false);
        if (f == "sum") return total;
        const Value mean = divide(total, n);
        if (f == "mean" || f == "average") return mean;
        if (a.size() < 2) throw MathError(f + " needs at least two numbers");
        Value sq;
        for (const auto& v : a) {
            const Value d = addSub(v, mean, true);
            sq = addSub(sq, multiply(d, d), false);
        }
        const Value var = divide(sq, addSub(n, Value(Rational(BigInt(1))), true));  // sample variance
        return f == "variance" ? var : root(var, 2);
    }
};

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
std::string grouped(std::string digits) {
    const size_t start = !digits.empty() && digits[0] == '-' ? 1 : 0;
    for (size_t p = digits.size(); p > start + 3;) {
        p -= 3;
        digits.insert(p, ",");
    }
    return digits;
}

std::string superscript(const std::string& s) {
    std::string out;
    for (char c : s) out += c == '-' ? "⁻" : kSuper[static_cast<size_t>(c - '0')].first;
    return out;
}

std::string minus(std::string s) { return !s.empty() && s[0] == '-' ? "−" + s.substr(1) : s; }

std::string formatApprox(double v) {
    if (v == 0) return "0";
    char buf[64];
    const double m = std::fabs(v);
    if (m >= 1e15 || m < 1e-6) {
        std::snprintf(buf, sizeof buf, "%.14e", v);
        std::string s = buf;
        const size_t e = s.find('e');
        std::string mant = s.substr(0, e);
        while (mant.back() == '0') mant.pop_back();
        if (mant.back() == '.') mant.pop_back();
        return minus(mant) + " × 10" + superscript(std::to_string(std::stoi(s.substr(e + 1))));
    }
    std::snprintf(buf, sizeof buf, "%.*f", std::max(0, 14 - static_cast<int>(std::floor(std::log10(m)))), v);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    const size_t dot = s.find('.');
    return minus(grouped(s.substr(0, dot)) + (dot == std::string::npos ? "" : s.substr(dot)));
}

/// Terminating decimals are written out, other fractions as a/b with an approximation.
std::string formatRational(const Rational& r, bool in_polynomial = false) {
    if (r.integer()) return minus(grouped(r.n.str()));
    BigInt d = r.d;
    size_t places = 0;
    for (; places < 60; ++places) {
        const BigInt g = BigInt::gcd(d, BigInt(10));
        if (g.isOne()) break;
        d = BigInt::divmod(d, g).first;
    }
    if (d.isOne()) {
        const BigInt scaled = BigInt::divmod(r.n.abs() * BigInt::pow10(places), r.d).first;
        std::string s = scaled.str();
        if (s.size() <= places) s = std::string(places + 1 - s.size(), '0') + s;
        const std::string frac = s.substr(s.size() - places);
        const size_t last = frac.find_last_not_of('0');
        // Very small numbers read better in scientific notation.
        const size_t first = frac.find_first_not_of('0');
        if (s.size() == places + 1 && s[0] == '0' && first >= 6) {
            const std::string digits = frac.substr(first, last - first + 1);
            return (r.n.negative() ? "−" : "") + digits.substr(0, 1) + (digits.size() > 1 ? "." + digits.substr(1) : "") + " × 10" +
                   superscript("-" + std::to_string(first + 1));
        }
        return (r.n.negative() ? "−" : "") + grouped(s.substr(0, s.size() - places)) + "." + frac.substr(0, last + 1);
    }
    const std::string f = minus(grouped(r.n.str())) + "/" + grouped(r.d.str());
    return in_polynomial ? f : f + " ≈ " + formatApprox(r.approx());
}

std::string formatPolynomial(const Value& v, const std::string& x) {
    std::string out;
    for (size_t i = v.c.size(); i-- > 0;) {
        const Rational& k = v.c[i];
        if (k.zero() && v.c.size() > 1) continue;
        const Rational m(k.n.abs(), k.d);
        out += out.empty() ? (k.n.negative() ? "−" : "") : (k.n.negative() ? " − " : " + ");
        const bool one = m == Rational(BigInt(1));
        if (i == 0) out += formatRational(m, true);
        else out += (one ? "" : m.integer() ? formatRational(m, true) : "(" + formatRational(m, true) + ")") + x + (i > 1 ? superscript(std::to_string(i)) : "");
    }
    return out;
}

std::string format(const Value& v, const std::string& var, bool& exact) {
    exact = v.exact;
    if (!v.exact) return formatApprox(v.a);
    return v.constant() ? formatRational(v.rational()) : formatPolynomial(v, var);
}

/// "6.02e23" as "6.02 × 10²³"; short values are written out.
std::string scientific(const Token& k) {
    const double v = std::fabs(k.value.approx());
    if (v == 0 || (v >= 1e-4 && v < 1e9)) return formatRational(k.value, true);
    std::string m;
    for (char c : k.text) if (c != '.') m += c;
    const size_t first = m.find_first_not_of('0');
    m = m.substr(first);
    while (m.size() > 1 && m.back() == '0') m.pop_back();
    // The exponent from the exact value, not from a rounded logarithm.
    const long e = k.value.integer() ? static_cast<long>(k.value.n.str().size()) - 1
                 : static_cast<long>(std::floor(std::log10(k.value.approx()) + 1e-12));
    return m.substr(0, 1) + (m.size() > 1 ? "." + m.substr(1) : "") + " × 10" + superscript(std::to_string(e));
}

/// The source text with typographic operators.
std::string pretty(const std::vector<Token>& t, size_t b, size_t e) {
    std::string out;
    bool operand = false;  // the previous token ended an operand
    for (size_t i = b; i < e; ++i) {
        const Token& k = t[i];
        const bool binary = k.type == T::OP && operand &&
            (k.text == "+" || k.text == "-" || k.text == "*" || k.text == "/" || k.text == "=" || k.text == "mod" || k.text == "%of" ||
             (k.text == "%" && i + 1 < e && (t[i + 1].type == T::NUM || t[i + 1].text == "(")));
        if (binary) {
            const std::string s = k.text == "*" ? "×" : k.text == "-" ? "−" : k.text == "%of" ? "% of" : k.text == "%" ? "mod" : k.text;
            out += (k.text == "%of" ? "" : " ") + s + " ";
            operand = false;
            continue;
        }
        if (k.type == T::NUM) {
            if (!out.empty() && operand) out += " ";
            // Keep the value as written, with separators in long whole parts.
            const size_t dot = k.text.find('.');
            out += k.scientific ? scientific(k) : grouped(k.text.substr(0, dot)) + (dot == std::string::npos ? "" : k.text.substr(dot));
            operand = true;
        } else if (k.type == T::OP && k.text == "^") {
            // A plain integer exponent becomes a superscript.
            size_t j = i + 1;
            std::string sign;
            if (j < e && t[j].text == "-") { sign = "-"; ++j; }
            if (j < e && t[j].type == T::NUM && t[j].value.integer() && !(j + 1 < e && (t[j + 1].text == "^" || t[j + 1].text == "!")) && t[j].value.n.fitsInt(999999)) {
                out += superscript(sign + t[j].value.n.str());
                i = j;
            } else {
                out += "^";
                operand = false;
                continue;
            }
            operand = true;
        } else if (k.type == T::OP && k.text == "sup") {
            out += superscript(k.value.n.str());
        } else if (k.type == T::OP && (k.text == "^2" || k.text == "^3")) {
            out += k.text == "^2" ? "²" : "³";
        } else if (k.type == T::OP && k.text == "deg") {
            out += "°";
        } else if (k.type == T::FUNC) {
            out += k.text == "sqrt" ? "√" : k.text == "cbrt" ? "∛" : k.text == "fact" ? "factorial " : k.text;
            if (k.text != "sqrt" && k.text != "cbrt" && k.text != "fact" && i + 1 < e && t[i + 1].text != "(") out += t[i + 1].type == T::NUM && k.end - k.begin > k.text.size() ? " of " : " ";
            operand = false;
        } else if (k.type == T::CONST) {
            out += k.text == "pi" ? "π" : k.text == "tau" ? "τ" : "e";
            operand = true;
        } else if (k.type == T::OP && k.text == "-") {
            out += "−";
        } else if (k.text == ",") {
            out += ", ";
            operand = false;
        } else if (k.type == T::OTHER) {
            out += " " + k.text + " ";
            operand = false;
        } else {
            out += k.text;
            operand = k.text != "(";
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Units: value_in_base = value * factor + offset
// ---------------------------------------------------------------------------
struct Unit {
    const char* dimension;
    const char* symbol;
    const char* factor;  ///< decimal, or "a/b"
    const char* offset;
    std::vector<const char*> names;
};

const std::vector<Unit>& units() {
    static const std::vector<Unit> u = {
        {"length", "m", "1", "0", {"m", "meter", "meters", "metre", "metres"}},
        {"length", "km", "1000", "0", {"km", "kilometer", "kilometers", "kilometre", "kilometres"}},
        {"length", "cm", "0.01", "0", {"cm", "centimeter", "centimeters", "centimetre", "centimetres"}},
        {"length", "mm", "0.001", "0", {"mm", "millimeter", "millimeters", "millimetre", "millimetres"}},
        {"length", "mi", "1609.344", "0", {"mi", "mile", "miles"}},
        {"length", "yd", "0.9144", "0", {"yd", "yard", "yards"}},
        {"length", "ft", "0.3048", "0", {"ft", "foot", "feet"}},
        {"length", "in", "0.0254", "0", {"inch", "inches"}},
        {"mass", "kg", "1", "0", {"kg", "kilogram", "kilograms"}},
        {"mass", "g", "0.001", "0", {"g", "gram", "grams"}},
        {"mass", "mg", "0.000001", "0", {"mg", "milligram", "milligrams"}},
        {"mass", "t", "1000", "0", {"tonne", "tonnes"}},
        {"mass", "lb", "0.45359237", "0", {"lb", "lbs", "pound", "pounds"}},
        {"mass", "oz", "0.028349523125", "0", {"oz", "ounce", "ounces"}},
        {"time", "s", "1", "0", {"s", "sec", "second", "seconds"}},
        {"time", "ms", "0.001", "0", {"ms", "millisecond", "milliseconds"}},
        {"time", "min", "60", "0", {"minute", "minutes"}},
        {"time", "h", "3600", "0", {"h", "hr", "hour", "hours"}},
        {"time", "days", "86400", "0", {"day", "days"}},
        {"time", "weeks", "604800", "0", {"week", "weeks"}},
        {"volume", "L", "1", "0", {"l", "liter", "liters", "litre", "litres"}},
        {"volume", "mL", "0.001", "0", {"ml", "milliliter", "milliliters", "millilitre", "millilitres"}},
        {"volume", "US gal", "3.785411784", "0", {"gallon", "gallons", "gal"}},
        {"speed", "m/s", "1", "0", {"m/s", "mps"}},
        {"speed", "km/h", "5/18", "0", {"km/h", "kmh", "kph"}},
        {"speed", "mph", "0.44704", "0", {"mph"}},
        {"energy", "J", "1", "0", {"j", "joule", "joules"}},
        {"energy", "kJ", "1000", "0", {"kj", "kilojoule", "kilojoules"}},
        {"energy", "kcal", "4184", "0", {"kcal", "kilocalorie", "kilocalories"}},
        {"energy", "kWh", "3600000", "0", {"kwh"}},
        {"data", "B", "1", "0", {"byte", "bytes"}},
        {"data", "kB", "1000", "0", {"kb", "kilobyte", "kilobytes"}},
        {"data", "MB", "1000000", "0", {"mb", "megabyte", "megabytes"}},
        {"data", "GB", "1000000000", "0", {"gb", "gigabyte", "gigabytes"}},
        {"data", "KiB", "1024", "0", {"kib"}},
        {"data", "MiB", "1048576", "0", {"mib"}},
        {"data", "GiB", "1073741824", "0", {"gib"}},
        {"temperature", "K", "1", "0", {"k", "kelvin"}},
        {"temperature", "°C", "1", "273.15", {"c", "celsius"}},
        {"temperature", "°F", "5/9", "45967/180", {"f", "fahrenheit"}},
    };
    return u;
}

Rational unitNumber(const std::string& s) {
    const size_t slash = s.find('/');
    if (slash == std::string::npos) return parseDecimal(s, 0);
    return Rational(BigInt::fromDigits(s.substr(0, slash)), BigInt::fromDigits(s.substr(slash + 1)));
}

/// Longest unit name at token i; advances i.
const Unit* unitAt(const std::vector<Token>& t, size_t& i, const std::string& src) {
    size_t j = i;
    if (j < t.size() && t[j].text == "deg") ++j;
    for (size_t len = std::min<size_t>(3, t.size() - std::min(j, t.size())); len > 0; --len) {
        std::string name = src.substr(t[j].begin, t[j + len - 1].end - t[j].begin);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        for (const auto& u : units()) {
            for (const char* n : u.names) {
                if (name == n) { i = j + len; return &u; }
            }
        }
    }
    return nullptr;
}

/// "<number> <unit> to|in|into <unit>" starting at token i.
bool conversionAt(const std::vector<Token>& t, size_t i, const std::string& src, size_t& end, MathResult& out) {
    const size_t start = i;
    const bool neg = t[i].text == "-" && i + 1 < t.size();
    if (neg) ++i;
    if (t[i].type != T::NUM) return false;
    const Rational v = neg ? Rational(BigInt()) - t[i].value : t[i].value;
    ++i;
    const Unit* from = unitAt(t, i, src);
    if (!from || i >= t.size() || (t[i].text != "to" && t[i].text != "in" && t[i].text != "into")) return false;
    ++i;
    const Unit* to = i < t.size() ? unitAt(t, i, src) : nullptr;
    if (!to || std::string(from->dimension) != to->dimension) return false;
    end = i;
    const Rational base = v * unitNumber(from->factor) + unitNumber(from->offset);
    const Rational r = (base - unitNumber(to->offset)) / unitNumber(to->factor);
    out.expression = minus(pretty(t, start + (neg ? 1 : 0), start + (neg ? 2 : 1)));
    if (neg) out.expression = "−" + out.expression;
    out.expression += std::string(" ") + from->symbol;
    const std::string s = formatRational(r);
    out.exact = s.find("≈") == std::string::npos;
    out.value = (out.exact ? s : formatApprox(r.approx())) + " " + to->symbol;
    return true;
}

MathResult evaluateRange(const std::vector<Token>& t, size_t b, size_t e) {
    MathResult r;
    r.expression = pretty(t, b, e);
    size_t eq = e;
    for (size_t i = b; i < e; ++i) {
        if (t[i].type == T::OP && t[i].text == "=") {
            if (eq != e) throw MathError("only one equals sign is supported");
            eq = i;
        }
    }
    if (eq == e) {
        Parser p(t, b, e);
        const Value v = p.parse();
        r.value = format(v, p.variable, r.exact);
        return r;
    }
    Parser left(t, b, eq);
    const Value l = left.parse();
    Parser right(t, eq + 1, e);
    right.variable = left.variable;
    const Value f = addSub(l, right.parse(), true);
    const std::string x = left.variable.empty() ? right.variable : left.variable;
    if (x.empty()) {
        r.value = f.isZero() ? "true" : "false";
        return r;
    }
    if (!f.exact) throw MathError("this equation is not supported");
    if (f.constant()) {
        r.value = f.isZero() ? "true for every " + x : "no solution";
    } else if (f.c.size() == 2) {
        r.value = x + " = " + formatRational((Rational() - f.c[0]) / f.c[1]);
        r.exact = r.value.find("≈") == std::string::npos;
    } else if (f.c.size() == 3) {
        const Rational &c = f.c[0], &m = f.c[1], &a = f.c[2];
        const Rational disc = m * m - Rational(BigInt(4)) * a * c, two = Rational(BigInt(2)) * a, neg = Rational() - m;
        if (disc.n.negative()) {
            r.value = "no real solution";
        } else if (disc.zero()) {
            r.value = x + " = " + formatRational(neg / two);
        } else {
            const Value s = root(Value(disc), 2);
            std::string lo, hi;
            if (s.exact) {
                Rational p = (neg - s.rational()) / two, q = (neg + s.rational()) / two;
                if (q.less(p)) std::swap(p, q);
                lo = formatRational(p);
                hi = formatRational(q);
                r.value = x + " = " + lo + " or " + x + " = " + hi;
            } else {
                double p = (neg.approx() - s.a) / two.approx(), q = (neg.approx() + s.a) / two.approx();
                r.exact = false;
                r.value = x + " ≈ " + formatApprox(std::min(p, q)) + " or " + x + " ≈ " + formatApprox(std::max(p, q));
            }
        }
    } else {
        throw MathError("equations above degree 2 are not supported");
    }
    return r;
}

/// Text outside code: `inline`, ``` fences ``` and URLs are blanked, offsets kept.
std::string withoutCode(const std::string& s) {
    std::string out = s;
    for (const std::string fence : {"```", "`"}) {
        for (size_t a = out.find(fence); a != std::string::npos; a = out.find(fence, a)) {
            size_t b = out.find(fence, a + fence.size());
            b = b == std::string::npos ? out.size() : b + fence.size();
            std::fill(out.begin() + static_cast<long>(a), out.begin() + static_cast<long>(b), '`');
            for (size_t i = a; i < b; ++i) out[i] = '~';
        }
    }
    for (size_t a = out.find("://"); a != std::string::npos; a = out.find("://", a)) {
        size_t b = a;
        while (b > 0 && !std::isspace(static_cast<unsigned char>(out[b - 1]))) --b;
        while (b < out.size() && !std::isspace(static_cast<unsigned char>(out[b]))) out[b++] = '~';
    }
    return out;
}

bool partOfExpression(const Token& k) { return k.type != T::OTHER; }

/// Whether tokens [b, e) contain a real calculation rather than a lone number.
bool hasOperation(const std::vector<Token>& t, size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
        if (t[i].type == T::FUNC) return true;
        if (t[i].type != T::OP) continue;
        const std::string& o = t[i].text;
        if (o == "!" || o == "sup" || o == "^2" || o == "^3" || o == "%of") return true;
        if (i > b && (o == "+" || o == "-" || o == "*" || o == "/" || o == "^" || o == "mod" || o == "%")) return true;
    }
    return false;
}

bool isOneOf(const std::string& w, std::initializer_list<const char*> l) {
    return std::any_of(l.begin(), l.end(), [&](const char* x) { return w == x; });
}

} // namespace

std::string MathResult::line() const {
    if (!error.empty()) return expression + ": " + error;
    if (expression.find('=') != std::string::npos) return expression + "  →  " + value;
    return expression + (exact ? " = " : " ≈ ") + value;
}

MathResult calculate(const std::string& expression) {
    if (expression.size() > 20000) throw MathError("the expression is too long");
    const auto t = tokenize(expression);
    if (t.empty()) throw MathError("there is nothing to calculate");
    MathResult r;
    size_t end = 0;
    if (conversionAt(t, 0, expression, end, r) && end == t.size()) return r;
    // A trailing "=" or "?" is how people write questions.
    size_t e = t.size();
    while (e > 1 && (t[e - 1].text == "=" || t[e - 1].text == "?")) --e;
    return evaluateRange(t, 0, e);
}

MathRequest findCalculations(const std::string& message) {
    MathRequest req;
    if (message.size() > 4000) return req;
    const std::string src = withoutCode(message);
    std::vector<Token> t;
    try {
        t = tokenize(src);
    } catch (const MathError&) {
        return req;
    }
    // Words that ask for a value, and words that add nothing to such a request.
    bool cue = false, only_cues = true;
    std::vector<bool> used(t.size(), false);
    for (const auto& k : t) {
        if (k.type == T::OTHER && isOneOf(k.text, {"calculate", "compute", "evaluate", "solve", "convert", "simplify", "expand", "result", "equals", "equal",
                                                   "what", "whats", "find", "value", "much"})) cue = true;
    }
    for (size_t i = 0; i < t.size() && req.results.size() < 8;) {
        MathResult r;
        size_t e = i;
        if (conversionAt(t, i, src, e, r)) {
            for (size_t k = i; k < e; ++k) used[k] = true;
            req.results.push_back(r);
            i = e;
            continue;
        }
        if (!partOfExpression(t[i]) || t[i].text == "," || t[i].text == "=") { ++i; continue; }
        // The longest run of mathematical tokens; "of" after % and "and" in lists belong to it.
        const bool list = t[i].type == T::FUNC && isOneOf(t[i].text, {"sum", "product", "mean", "average", "median", "stdev", "variance"});
        e = i;
        while (e < t.size() && (partOfExpression(t[e]) || (t[e].text == "of" && e > i && t[e - 1].text == "%") ||
                                (list && t[e].text == "and"))) ++e;
        size_t b = i;
        i = e;
        while (e > b && (t[e - 1].text == "=" || t[e - 1].text == "," || t[e - 1].text == "and" || t[e - 1].text == "≈")) --e;
        // Commas outside a function separate calculations; only the simple case is handled.
        if (!hasOperation(t, b, e)) continue;
        // Letters glued to the run mean it is a name or code, e.g. "utf-8", "v1.2-3", "C++".
        const auto glued = [&](size_t at) { return at < src.size() && (std::isalnum(static_cast<unsigned char>(src[at])) || src[at] == '_'); };
        if ((t[b].begin > 0 && glued(t[b].begin - 1)) || glued(t[e - 1].end)) continue;
        if (b > 0 && t[b].type == T::OP && t[b].text != "(" ) continue;
        // 2024-12-31, 24/7, 10-20 written tightly are usually not calculations.
        bool range_like = true, tight_plain = true, has_var = false, has_equals = false;
        int numbers = 0;
        for (size_t k = b; k < e; ++k) {
            if (t[k].type == T::VAR) has_var = true;
            if (t[k].text == "=") has_equals = true;
            if (t[k].type == T::NUM) ++numbers;
            else if (!(t[k].type == T::OP && (t[k].text == "-" || t[k].text == "/"))) range_like = tight_plain = false;
            if (k > b && t[k].space_before) tight_plain = false;
        }
        const bool whole = b == 0 && e == t.size();
        if (range_like && !cue && !whole) continue;  // "I need 3 - 5 examples"
        if (tight_plain && numbers > 2) continue;
        if (numbers == 0 && !whole) continue;
        // Expressions with an unknown need an explicit request.
        if (has_var && !(cue && (has_equals || t.size() <= e + 3)) && !(whole && has_equals)) continue;
        try {
            r = evaluateRange(t, b, e);
        } catch (const MathError& ex) {
            const std::string why = ex.what();
            // Only report undefined mathematics; a parse failure means this was not a calculation.
            if (why.find("not valid near") != std::string::npos || why.find("incomplete") != std::string::npos ||
                why.find("parenthesis") != std::string::npos || why.find("supported") != std::string::npos ||
                why.find("argument") != std::string::npos || why.find("unknown") != std::string::npos) continue;
            r.expression = pretty(t, b, e);
            r.error = why;
        }
        for (size_t k = b; k < i; ++k) used[k] = true;
        req.results.push_back(r);
    }
    if (req.results.empty()) return req;
    for (size_t k = 0; k < t.size(); ++k) {
        if (used[k]) continue;
        if (!isOneOf(t[k].text, {"what", "whats", "is", "the", "of", "a", "calculate", "compute", "evaluate", "solve", "convert", "simplify", "expand",
                                 "result", "value", "equals", "equal", "to", "please", "exactly", "precisely", "exact", "precise", "answer", "only",
                                 "just", "give", "tell", "me", "can", "could", "you", "for", "find", "how", "much", "s", "'", "?", ".", "!", ":",
                                 ",", "=", "and", "also", "now", "then", "hey", "hi", "bro", "x"})) only_cues = false;
    }
    req.complete = only_cues && src.find('~') == std::string::npos;
    return req;
}

std::vector<std::string> checkEquations(const std::string& line) {
    std::vector<std::string> out;
    if (line.size() > 4000 || line.find('=') == std::string::npos) return out;
    std::string text = withoutCode(line);
    // "- 4 × 2 = 8" is a list item, not a negative number; "2. " is its number.
    size_t a = text.find_first_not_of(" \t");
    if (a != std::string::npos) {
        size_t m = a;
        if (text[m] == '-' || text[m] == '+' || text[m] == '*') ++m;
        else while (m < text.size() && std::isdigit(static_cast<unsigned char>(text[m]))) ++m;
        if (m > a && std::isdigit(static_cast<unsigned char>(text[a])) && m < text.size() && (text[m] == '.' || text[m] == ')')) ++m;
        else if (m > a && std::isdigit(static_cast<unsigned char>(text[a]))) m = a;
        if (m > a && m < text.size() && text[m] == ' ') text.erase(0, m);
    }
    std::vector<Token> t;
    try {
        t = tokenize(text);
    } catch (const MathError&) {
        return out;
    }
    const auto plain = [](const Token& k) {  // unambiguous notation only: no logs, angles or constants
        if (k.type == T::NUM) return true;
        if (k.type == T::FUNC) return k.text == "sqrt" || k.text == "cbrt";
        return k.type == T::OP && isOneOf(k.text, {"+", "-", "*", "/", "^", "sup", "(", ")", "!", "mod"});
    };
    for (size_t q = 1; q + 1 < t.size(); ++q) {
        if (t[q].text != "=" ) continue;
        size_t b = q, e = q + 1;
        while (b > 0 && plain(t[b - 1])) --b;
        while (e < t.size() && plain(t[e])) ++e;
        // A list number or bullet before the calculation: "3. 4 + 5 = 9" keeps its dot as OTHER.
        if (b == q || e == q + 1 || !hasOperation(t, b, q)) continue;
        if (t[b].type == T::OP && t[b].text != "(" && b > 0) continue;               // continues something unknown
        if (b > 0 && (t[b - 1].type == T::VAR || t[b - 1].type == T::CONST || t[b - 1].type == T::FUNC ||
                      (t[b - 1].type == T::OP && t[b - 1].text != "=" && t[b - 1].text != ",") ||
                      (!t[b].space_before && t[b - 1].type == T::OTHER && std::isalnum(static_cast<unsigned char>(t[b - 1].text[0]))))) continue;
        if (e < t.size()) {
            const Token& n = t[e];
            if (n.type == T::VAR || n.type == T::CONST || n.type == T::FUNC || (n.type == T::OP && n.text != "=" && n.text != "," && n.text != "≈")) continue;
            if (n.type == T::OTHER && ((!n.space_before && std::isalnum(static_cast<unsigned char>(n.text[0]))) ||
                                       isOneOf(n.text, {"remainder", "r", "mod", "in", "base", "or", "…"}))) continue;
        }
        try {
            const Value l = Parser(t, b, q).parse(), r = Parser(t, q + 1, e).parse();
            const Token& first = t[q + 1].type == T::NUM ? t[q + 1] : t[e - 1];
            const bool literal = e == q + 2 || (e == q + 3 && t[q + 1].text == "-");
            bool ok;
            if (literal && l.exact && r.exact && first.type == T::NUM && !first.scientific && first.significant <= 15 && first.decimals > 0) {
                // Written with decimals: rounding or truncation in the last place is fine.
                const Rational diff = l.rational() - r.rational();
                ok = !Rational(BigInt(1), BigInt::pow10(static_cast<size_t>(first.decimals))).less(Rational(diff.n.abs(), diff.d));
            } else if (l.exact && r.exact && (literal ? first.decimals == 0 && !first.scientific : true) && l.rational().integer() && r.rational().integer()) {
                ok = l.rational() == r.rational();
                // "= 9.03 × 10¹²" is a rounded value.
                if (!ok && !literal) ok = std::fabs(l.number() - r.number()) <= std::fabs(l.number()) * std::pow(10.0, 1 - std::max(1, first.significant));
            } else {
                const double a = l.number(), c = r.number();
                ok = std::fabs(a - c) <= std::max(std::fabs(a), std::fabs(c)) * std::pow(10.0, 1 - std::min(15, std::max(1, first.significant))) ||
                     (literal && std::fabs(a - c) <= std::pow(10.0, -std::max(0, first.decimals)));
            }
            if (ok) continue;
            MathResult m;
            m.expression = pretty(t, b, q);
            m.value = format(l, "", m.exact);
            out.push_back(m.line());
        } catch (const MathError&) {
        }
    }
    return out;
}

} // namespace generation
} // namespace agr
