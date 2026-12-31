// apps/hydroxl-cli/src/crypto.cpp
// SHA-256/SHA-512 follow FIPS 180-4. The Ed25519 field and group arithmetic follows
// TweetNaCl (public domain; Bernstein, van Gastel, Janssen, Lange, Schwabe, Smetsers),
// reduced to verification. Only public data is handled here, so nothing needs to be
// constant-time.
#include "crypto.h"

#include <array>
#include <cstring>
#include <fstream>

namespace hydroxl_cli {

namespace {

const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
const uint32_t H256[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
const uint64_t K512[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};
const uint64_t H512[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

class Sha256 {
public:
    Sha256() { std::memcpy(h_, H256, sizeof(h_)); }

    void update(const uint8_t* p, size_t n) {
        total_ += n;
        while (n > 0) {
            const size_t take = n < 64 - fill_ ? n : 64 - fill_;
            std::memcpy(buf_ + fill_, p, take);
            fill_ += take;
            p += take;
            n -= take;
            if (fill_ == 64) {
                block();
                fill_ = 0;
            }
        }
    }

    std::string hex() {
        const uint64_t bits = total_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(len, 8);
        static const char* d = "0123456789abcdef";
        std::string out;
        for (uint32_t w : h_) {
            for (int s = 28; s >= 0; s -= 4) out += d[(w >> s) & 15];
        }
        return out;
    }

private:
    void block() {
        uint32_t w[64], s[8];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(buf_[4 * i]) << 24) | (uint32_t(buf_[4 * i + 1]) << 16) |
                   (uint32_t(buf_[4 * i + 2]) << 8) | buf_[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t a = w[i - 15], b = w[i - 2];
            w[i] = w[i - 16] + w[i - 7] + (rotr32(a, 7) ^ rotr32(a, 18) ^ (a >> 3)) +
                   (rotr32(b, 17) ^ rotr32(b, 19) ^ (b >> 10));
        }
        std::memcpy(s, h_, sizeof(s));
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = s[7] + (rotr32(s[4], 6) ^ rotr32(s[4], 11) ^ rotr32(s[4], 25)) +
                                ((s[4] & s[5]) ^ (~s[4] & s[6])) + K256[i] + w[i];
            const uint32_t t2 = (rotr32(s[0], 2) ^ rotr32(s[0], 13) ^ rotr32(s[0], 22)) +
                                ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            for (int j = 7; j > 0; --j) s[j] = s[j - 1];
            s[4] += t1;
            s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h_[i] += s[i];
    }

    uint32_t h_[8];
    uint8_t  buf_[64] = {};
    size_t   fill_ = 0;
    uint64_t total_ = 0;
};

std::array<uint8_t, 64> sha512(std::string m) {
    const uint64_t bits = static_cast<uint64_t>(m.size()) * 8;
    m += static_cast<char>(0x80);
    while (m.size() % 128 != 112) m += '\0';
    m.append(8, '\0');  // high half of the 128-bit length
    for (int i = 0; i < 8; ++i) m += static_cast<char>(bits >> (56 - 8 * i));
    uint64_t h[8];
    std::memcpy(h, H512, sizeof(h));
    for (size_t off = 0; off < m.size(); off += 128) {
        uint64_t w[80], s[8];
        for (int i = 0; i < 16; ++i) {
            w[i] = 0;
            for (int j = 0; j < 8; ++j) w[i] = (w[i] << 8) | static_cast<uint8_t>(m[off + size_t(8 * i + j)]);
        }
        for (int i = 16; i < 80; ++i) {
            const uint64_t a = w[i - 15], b = w[i - 2];
            w[i] = w[i - 16] + w[i - 7] + (rotr64(a, 1) ^ rotr64(a, 8) ^ (a >> 7)) +
                   (rotr64(b, 19) ^ rotr64(b, 61) ^ (b >> 6));
        }
        std::memcpy(s, h, sizeof(s));
        for (int i = 0; i < 80; ++i) {
            const uint64_t t1 = s[7] + (rotr64(s[4], 14) ^ rotr64(s[4], 18) ^ rotr64(s[4], 41)) +
                                ((s[4] & s[5]) ^ (~s[4] & s[6])) + K512[i] + w[i];
            const uint64_t t2 = (rotr64(s[0], 28) ^ rotr64(s[0], 34) ^ rotr64(s[0], 39)) +
                                ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
            for (int j = 7; j > 0; --j) s[j] = s[j - 1];
            s[4] += t1;
            s[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += s[i];
    }
    std::array<uint8_t, 64> out{};
    for (int i = 0; i < 64; ++i) out[size_t(i)] = static_cast<uint8_t>(h[i / 8] >> (56 - 8 * (i % 8)));
    return out;
}

// --- Curve25519 field: 16 limbs of 16 bits ----------------------------------
using Fe = std::array<int64_t, 16>;
using Point = std::array<Fe, 4>;

const Fe kZero = {0};
const Fe kOne = {1};
const Fe kD = {0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
               0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203};
const Fe kD2 = {0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
                0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406};
const Fe kBx = {0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
                0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169};
const Fe kBy = {0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
                0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666};
const Fe kSqrtM1 = {0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
                    0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83};
// Group order, little-endian.
const uint8_t kL[32] = {0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7,
                        0xa2, 0xde, 0xf9, 0xde, 0x14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10};

void carry(Fe& o) {
    for (size_t i = 0; i < 16; ++i) {
        o[i] += int64_t(1) << 16;
        const int64_t c = o[i] >> 16;
        if (i < 15) o[i + 1] += c - 1;
        else o[0] += 38 * (c - 1);
        o[i] -= c * 65536;
    }
}

Fe add(const Fe& a, const Fe& b) { Fe o; for (size_t i = 0; i < 16; ++i) o[i] = a[i] + b[i]; return o; }
Fe sub(const Fe& a, const Fe& b) { Fe o; for (size_t i = 0; i < 16; ++i) o[i] = a[i] - b[i]; return o; }

Fe mul(const Fe& a, const Fe& b) {
    int64_t t[31] = {0};
    for (size_t i = 0; i < 16; ++i)
        for (size_t j = 0; j < 16; ++j) t[i + j] += a[i] * b[j];
    for (size_t i = 0; i < 15; ++i) t[i] += 38 * t[i + 16];
    Fe o;
    for (size_t i = 0; i < 16; ++i) o[i] = t[i];
    carry(o);
    carry(o);
    return o;
}

Fe invert(const Fe& x) {
    Fe c = x;
    for (int a = 253; a >= 0; --a) {
        c = mul(c, c);
        if (a != 2 && a != 4) c = mul(c, x);
    }
    return c;
}

Fe pow2523(const Fe& x) {
    Fe c = x;
    for (int a = 250; a >= 0; --a) {
        c = mul(c, c);
        if (a != 1) c = mul(c, x);
    }
    return c;
}

std::array<uint8_t, 32> pack(const Fe& n) {
    Fe t = n;
    carry(t);
    carry(t);
    carry(t);
    for (int j = 0; j < 2; ++j) {
        Fe m{};
        m[0] = t[0] - 0xffed;
        for (size_t i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        const bool borrow = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        if (!borrow) t = m;
    }
    std::array<uint8_t, 32> o{};
    for (size_t i = 0; i < 16; ++i) {
        o[2 * i] = static_cast<uint8_t>(t[i] & 0xff);
        o[2 * i + 1] = static_cast<uint8_t>((t[i] >> 8) & 0xff);
    }
    return o;
}

Point addPoints(const Point& p, const Point& q) {
    const Fe a = mul(sub(p[1], p[0]), sub(q[1], q[0]));
    const Fe b = mul(add(p[0], p[1]), add(q[0], q[1]));
    const Fe c = mul(mul(p[3], q[3]), kD2);
    Fe d = mul(p[2], q[2]);
    d = add(d, d);
    const Fe e = sub(b, a), f = sub(d, c), g = add(d, c), h = add(b, a);
    return {mul(e, f), mul(h, g), mul(g, f), mul(e, h)};
}

Point scalarMult(const Point& q, const uint8_t* s) {
    Point r = {kZero, kOne, kOne, kZero};
    for (int i = 255; i >= 0; --i) {
        r = addPoints(r, r);
        if ((s[i / 8] >> (i & 7)) & 1) r = addPoints(r, q);
    }
    return r;
}

/// Decompress a public key and negate it. False when it is not on the curve.
bool unpackNegated(Point& r, const uint8_t* p) {
    r[2] = kOne;
    for (size_t i = 0; i < 16; ++i) r[1][i] = p[2 * i] + (int64_t(p[2 * i + 1]) << 8);
    r[1][15] &= 0x7fff;
    const Fe y2 = mul(r[1], r[1]);
    const Fe num = sub(y2, kOne), den = add(kOne, mul(y2, kD));
    const Fe den2 = mul(den, den), den6 = mul(mul(den2, den2), den2);
    Fe t = pow2523(mul(mul(den6, num), den));
    r[0] = mul(mul(mul(mul(t, num), den), den), den);
    if (pack(mul(mul(r[0], r[0]), den)) != pack(num)) r[0] = mul(r[0], kSqrtM1);
    if (pack(mul(mul(r[0], r[0]), den)) != pack(num)) return false;
    if ((pack(r[0])[0] & 1) == (p[31] >> 7)) r[0] = sub(kZero, r[0]);
    r[3] = mul(r[0], r[1]);
    return true;
}

/// Reduce a 512-bit little-endian integer modulo the group order.
std::array<uint8_t, 32> reduceModL(const std::array<uint8_t, 64>& h) {
    std::array<uint8_t, 32> r{};
    for (int i = 511; i >= 0; --i) {
        int c = (h[size_t(i) / 8] >> (i & 7)) & 1;
        for (auto& b : r) {
            const int v = (b << 1) | c;
            b = static_cast<uint8_t>(v);
            c = v >> 8;
        }
        std::array<uint8_t, 32> d{};
        int borrow = 0;
        for (size_t j = 0; j < 32; ++j) {
            const int v = int(r[j]) - kL[j] - borrow;
            d[j] = static_cast<uint8_t>(v);
            borrow = v < 0;
        }
        if (!borrow) r = d;
    }
    return r;
}

bool fromHex(const std::string& hex, uint8_t* out, size_t n) {
    if (hex.size() != 2 * n) return false;
    for (size_t i = 0; i < 2 * n; ++i) {
        const char c = hex[i];
        int v;
        if (c >= '0' && c <= '9') v = c - '0';
        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
        else return false;
        out[i / 2] = static_cast<uint8_t>(i % 2 ? (out[i / 2] | v) : (v << 4));
    }
    return true;
}

} // namespace

std::string sha256Hex(const std::string& data) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(data.data()), data.size());
    return h.hex();
}

std::string sha512Hex(const std::string& data) {
    static const char* d = "0123456789abcdef";
    std::string out;
    for (uint8_t b : sha512(data)) {
        out += d[b >> 4];
        out += d[b & 15];
    }
    return out;
}

std::string sha256FileHex(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    Sha256 h;
    std::vector<char> buf(1 << 16);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        h.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(in.gcount()));
    }
    return in.bad() ? "" : h.hex();
}

bool ed25519Verify(const std::string& public_key_hex, const std::string& signature_hex, const std::string& message) {
    uint8_t pk[32], sig[64];
    if (!fromHex(public_key_hex, pk, 32) || !fromHex(signature_hex, sig, 64)) return false;
    // Require S < L so a signature cannot be altered into a second valid one.
    bool below = false;
    for (int i = 31; i >= 0; --i) {
        if (sig[32 + i] != kL[i]) {
            below = sig[32 + i] < kL[i];
            break;
        }
    }
    Point neg_a;
    if (!below || !unpackNegated(neg_a, pk)) return false;
    const std::string hashed = std::string(reinterpret_cast<const char*>(sig), 32) +
                               std::string(reinterpret_cast<const char*>(pk), 32) + message;
    const auto k = reduceModL(sha512(hashed));
    const Point base = {kBx, kBy, kOne, mul(kBx, kBy)};
    const Point r = addPoints(scalarMult(neg_a, k.data()), scalarMult(base, sig + 32));
    const Fe zi = invert(r[2]);
    auto enc = pack(mul(r[1], zi));
    enc[31] = static_cast<uint8_t>(enc[31] ^ ((pack(mul(r[0], zi))[0] & 1) << 7));
    return std::memcmp(enc.data(), sig, 32) == 0;
}

} // namespace hydroxl_cli
