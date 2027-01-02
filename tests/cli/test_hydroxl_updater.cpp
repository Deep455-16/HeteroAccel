// Pure logic of the self-updater: hashing, signatures, versions, executable formats.
#include "crypto.h"
#include "subprocess.h"
#include "updater.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace hydroxl_cli;

static int g_failed = 0;
#define CHECK(cond, what)                                                         \
    do {                                                                          \
        if (cond) std::cout << "[PASS] " << (what) << "\n";                       \
        else { std::cout << "[FAIL] " << (what) << "\n"; ++g_failed; }            \
    } while (0)

static void put(std::string& s, size_t at, uint32_t v, int n) {
    for (int i = 0; i < n; ++i) s[at + size_t(i)] = static_cast<char>(v >> (8 * i));
}

static bool matches(const std::string& bytes, const char* os, const char* arch) {
    const char* path = "updater_header.tmp";
    std::ofstream(path, std::ios::binary) << bytes;
    const bool r = executableMatches(path, os, arch);
    std::remove(path);
    return r;
}

int main(int, char** argv) {
    // FIPS 180-4 examples.
    CHECK(sha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of abc");
    CHECK(sha256Hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 of empty input");
    CHECK(sha256Hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "SHA-256 of a million a");
    CHECK(sha256FileHex("no-such-file").empty(), "unreadable file has no hash");

    // Every message length around the block boundaries; reference values from Python's hashlib.
    std::string all256, all512;
    for (size_t n = 0; n < 300; ++n) {
        all256 += sha256Hex(std::string(n, 'a'));
        all512 += sha512Hex(std::string(n, 'a'));
    }
    CHECK(sha256Hex(all256) == "dd21bb91165542678c760dec417a174580c2006e5105a25e373c77dd466cdf00", "SHA-256 of 0-299 bytes");
    CHECK(sha256Hex(all512) == "cf7a80f6b440f9b74250f2083b956a54132aec467071822872b0c593c77c1608", "SHA-512 of 0-299 bytes");

    // RFC 8032 section 7.1, tests 1 and 2.
    const std::string k1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    const std::string s1 = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
    const std::string k2 = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c";
    const std::string s2 = "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00";
    CHECK(ed25519Verify(k1, s1, ""), "Ed25519 RFC 8032 test 1");
    CHECK(ed25519Verify(k2, s2, "\x72"), "Ed25519 RFC 8032 test 2");
    CHECK(!ed25519Verify(k2, s2, "\x73"), "changed message rejected");
    CHECK(!ed25519Verify(k1, s2, "\x72"), "wrong key rejected");
    CHECK(!ed25519Verify(k1, "", "") && !ed25519Verify("zz", s1, ""), "malformed input rejected");

    CHECK(compareVersions("0.36.0", "0.36.0") == 0, "equal versions");
    CHECK(compareVersions("0.9.0", "0.10.0") < 0, "numeric, not alphabetical");
    CHECK(compareVersions("1.0.0-nightly.202701010000", "1.0.0") < 0, "pre-release before release");
    CHECK(compareVersions("1.0.0-nightly.202701020000", "1.0.0-nightly.202701010000") > 0, "nightlies ordered by date");
    for (const char* v : {"1.2.3", "0.36.0", "1.2.3-nightly.202701010000"}) CHECK(isValidVersion(v), std::string("valid: ") + v);
    for (const char* v : {"", "1.2", "1.2.3.4", "1.2.3.", "01.2.3", "v1.2.3", "1.2.3-", "1.2.3/../x", "1.2.3-a/b", "1.2.x", "-1.2.3"})
        CHECK(!isValidVersion(v), std::string("invalid: ") + v);

    // Every platform is recognised by its own header and by no other.
    std::string macho(64, '\0'), elf(64, '\0'), pe(256, '\0');
    put(macho, 0, 0xfeedfacfu, 4);
    put(elf, 0, 0x464c457fu, 4);
    elf[4] = 2;
    put(pe, 0, 0x5a4d, 2);
    put(pe, 0x3c, 128, 4);
    put(pe, 128, 0x4550, 4);
    struct { std::string* b; size_t at; uint32_t arm, x64; int n; const char* os; } fmts[] = {
        {&macho, 4, 0x0100000cu, 0x01000007u, 4, "macos"}, {&elf, 18, 0xb7, 0x3e, 2, "linux"}, {&pe, 132, 0xaa64, 0x8664, 2, "windows"}};
    for (auto& f : fmts) {
        for (const bool arm : {true, false}) {
            put(*f.b, f.at, arm ? f.arm : f.x64, f.n);
            bool ok = true;
            for (const char* os : {"macos", "linux", "windows"})
                for (const char* arch : {"arm64", "x86_64"})
                    ok = ok && matches(*f.b, os, arch) == (std::string(os) == f.os && (std::string(arch) == "arm64") == arm);
            CHECK(ok, std::string(f.os) + (arm ? "-arm64" : "-x86_64") + " header matches only itself");
        }
    }
    CHECK(executableMatches(currentExecutablePath(), buildOs(), buildArch()), "this program matches this platform");
    CHECK(!matches("#!/bin/sh\n" + std::string(100, 'x'), buildOs(), buildArch()), "script is not an executable image");

    const auto enough = [](uint64_t bytes) {
        try { requireSpace(".", bytes); return true; } catch (const std::runtime_error&) { return false; }
    };
    CHECK(enough(1) && !enough(uint64_t(1) << 60), "missing disk space is detected");

    // Arguments reach the child exactly; nothing is interpreted by a shell.
    if (argv[0]) {
        CHECK(!runProcess({"hydroxl-no-such-program"}, Output::CAPTURE).ok(), "missing program reported");
        const auto r = runProcess({"git", "check-ref-format", "a b;$(echo x)"}, Output::CAPTURE_MERGED);
        CHECK(r.started && r.exit_code != 0, "metacharacters are passed literally");
    }
    std::cout << (g_failed ? "FAILED\n" : "ALL PASSED\n");
    return g_failed ? 1 : 0;
}
