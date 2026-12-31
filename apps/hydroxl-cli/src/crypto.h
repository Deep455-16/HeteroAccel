// apps/hydroxl-cli/src/crypto.h
// SHA-256 and Ed25519 signature verification for release artifacts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hydroxl_cli {

std::string sha256Hex(const std::string& data);
std::string sha512Hex(const std::string& data);

/// SHA-256 of a file as lowercase hex, or "" if it cannot be read.
std::string sha256FileHex(const std::string& path);

/// Verify an Ed25519 signature (RFC 8032). All keys and signatures are hex.
/// Returns false for malformed input.
bool ed25519Verify(const std::string& public_key_hex, const std::string& signature_hex, const std::string& message);

} // namespace hydroxl_cli
