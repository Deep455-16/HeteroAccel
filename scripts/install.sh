#!/bin/sh
# Installs HydroXL for the current user on macOS and Linux. No sudo.
#
#   curl -fsSL https://raw.githubusercontent.com/Deep455-16/HeteroAccel/main/scripts/install.sh | sh
#
# Options follow "sh -s --", for example:  ... | sh -s -- --version 0.37.0
#   --version X.Y.Z   this version instead of the newest
#   --uninstall       remove the program; models, settings and results stay
#   --no-path         do not touch the settings of the shell
#
# Program:  ~/.local/share/hydroxl/app/hydroxl, linked as ~/.local/bin/hydroxl
# Data:     ~/.local/share/hydroxl/data  (never touched here)
#
# The download comes over HTTPS and must match the SHA-256 in the SHA256SUMS file of the same release. That shows damage,
# not a forged release: the signature of a release is checked by `hydroxl update`, not here.
#
# Everything is in functions, called on the last line: a broken download runs nothing.

set -eu

REPO="https://github.com/Deep455-16/HeteroAccel"
MARK="# added by the HydroXL installer"

say() { printf '%s\n' "$*"; }
fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}
from_source() { fail "$1
You can build HydroXL from source: $REPO#install"; }

# Sets PLATFORM, or explains why there is no package.
detect_platform() {
    os=$(uname -s)
    cpu=$(uname -m)
    case "$os" in
        Darwin)
            # A terminal running under Rosetta calls Apple silicon x86_64.
            [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ] && cpu=arm64
            major=$(sw_vers -productVersion | cut -d. -f1)
            [ "$major" -ge 14 ] || from_source "The package needs macOS 14 or newer. This is macOS $(sw_vers -productVersion)."
            case "$cpu" in
                arm64) PLATFORM=macos-arm64 ;;
                x86_64)
                    case " $(sysctl -n machdep.cpu.leaf7_features 2>/dev/null) " in
                        *" AVX2 "*) ;;
                        *) from_source "The package needs a processor with AVX2. This one does not have it." ;;
                    esac
                    PLATFORM=macos-x86_64
                    ;;
                *) from_source "There is no package for macOS on $cpu." ;;
            esac
            ;;
        Linux)
            glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2 || true)
            [ -n "$glibc" ] || from_source "The package needs glibc. This system uses another C library."
            lowest=$(printf '%s\n2.35\n' "$glibc" | sort -t. -k1,1n -k2,2n | head -n 1)
            [ "$lowest" = 2.35 ] || from_source "The package needs glibc 2.35 or newer (Ubuntu 22.04, Debian 12). This system has $glibc."
            flags=" $(grep -m1 -iE '^(flags|features)[[:space:]]*:' /proc/cpuinfo 2>/dev/null | cut -d: -f2) "
            case "$cpu" in
                x86_64 | amd64)
                    case "$flags" in
                        *" avx2 "*) ;;
                        *) from_source "The package needs a processor with AVX2. This one does not have it." ;;
                    esac
                    PLATFORM=linux-x86_64
                    ;;
                aarch64 | arm64)
                    case "$flags" in
                        *" asimdhp "*) ;;
                        *) from_source "The package needs an Armv8.2 processor with half precision. This one does not have it." ;;
                    esac
                    case "$flags" in
                        *" asimddp "*) ;;
                        *) from_source "The package needs an Armv8.2 processor with dot products. This one does not have it." ;;
                    esac
                    PLATFORM=linux-arm64
                    ;;
                *) from_source "There is no package for Linux on $cpu." ;;
            esac
            ;;
        *) from_source "There is no package for $os. On Windows use install.ps1." ;;
    esac
}

# download URL FILE: false if there is no such file
download() {
    case "$1" in
        https://*) proto="=https" ;;
        http://127.0.0.1:*) proto="=http" ;; # the tests
        *) fail "Refusing to download from $1" ;;
    esac
    # Connections break, and --retry does not try again after every such error.
    tries=1
    until code=$(curl -q --proto "$proto" --proto-redir "$proto" --location --silent --show-error --connect-timeout 15 \
        --retry 2 --write-out '%{http_code}' --output "$2" "$1"); do
        if [ "$tries" -ge 3 ]; then fail "The download failed. Check your internet connection and run the command again. Address: $1"; fi
        sleep "$tries"
        tries=$((tries + 1))
    done
    case "$code" in
        200) return 0 ;;
        404) return 1 ;;
        *) fail "The server answered HTTP $code for $1" ;;
    esac
}

sha256() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d' ' -f1
    else
        fail "Neither sha256sum nor shasum was found, so the download cannot be checked."
    fi
}

# The file that this user's shell reads for every new terminal. Sets RC, or RC="" for an unknown shell.
find_shell_file() {
    case "$(basename "${SHELL:-sh}")" in
        zsh) RC="${ZDOTDIR:-$HOME}/.zshrc" ;;
        bash)
            if [ "$(uname -s)" = Darwin ]; then
                # Terminal on macOS starts login shells, which read only the first of these that exists.
                RC="$HOME/.bash_profile"
                for f in "$HOME/.bash_profile" "$HOME/.bash_login" "$HOME/.profile"; do
                    if [ -f "$f" ]; then
                        RC="$f"
                        break
                    fi
                done
            else
                RC="$HOME/.bashrc"
            fi
            ;;
        fish) RC="${XDG_CONFIG_HOME:-$HOME/.config}/fish/config.fish" ;;
        sh | dash | ksh) RC="$HOME/.profile" ;;
        *) RC="" ;;
    esac
}

on_path() {
    case ":$PATH:" in
        *":$BIN:"*) return 0 ;;
        *) return 1 ;;
    esac
}

# Makes `hydroxl` available in new terminals, with one line that is added once.
add_to_path() {
    NEW_TERMINAL=""
    if on_path; then return 0; fi
    find_shell_file
    if [ -n "$RC" ] && grep -qF "$MARK" "$RC" 2>/dev/null; then
        NEW_TERMINAL=yes
        return 0
    fi
    # shellcheck disable=SC2016  # $HOME and $PATH are for the shell that reads the line
    case "$RC" in
        *.fish) line='fish_add_path "$HOME/.local/bin" '"$MARK" ;;
        *) line='export PATH="$HOME/.local/bin:$PATH" '"$MARK" ;;
    esac
    if [ -n "$RC" ] && mkdir -p "$(dirname "$RC")" && printf '\n%s\n' "$line" 2>/dev/null >>"$RC"; then
        say "Added $BIN to the PATH in $RC"
        NEW_TERMINAL=yes
    else
        say "Please add this folder to your PATH yourself: $BIN"
    fi
}

remove_from_path() {
    find_shell_file
    if [ -n "$RC" ] && grep -qF "$MARK" "$RC" 2>/dev/null; then
        tmp=$(mktemp)
        # Written back into the same file, which may be a link and keeps its permissions.
        grep -vF "$MARK" "$RC" >"$tmp" || true
        cat "$tmp" >"$RC"
        rm -f "$tmp"
        say "Removed the PATH line from $RC"
    fi
}

uninstall() {
    if [ "$(readlink "$BIN/hydroxl" 2>/dev/null || true)" = "$APP/hydroxl" ]; then rm -f "$BIN/hydroxl"; fi
    rm -f "$APP/hydroxl" "$APP/hydroxl.previous" "$APP/LICENSE" "$APP/LICENSE-llama.cpp"
    rm -rf "$APP/.hydroxl-update"
    rmdir "$APP" 2>/dev/null || true
    remove_from_path
    say "HydroXL was removed."
    if [ -d "$DATA" ]; then
        say "Your models, settings and results are still in $DATA"
        say "Delete that folder yourself if you no longer need them."
    fi
}

install() {
    if [ -e "$BIN/hydroxl" ] && [ ! -L "$BIN/hydroxl" ]; then
        fail "$BIN/hydroxl exists and was not made by this installer. Move it away and run the command again."
    fi
    detect_platform
    command -v curl >/dev/null 2>&1 || fail "This installer needs curl."
    command -v tar >/dev/null 2>&1 || fail "This installer needs tar."
    WORK=$(mktemp -d)
    trap 'rm -rf "$WORK"' EXIT
    trap 'exit 130' INT TERM

    if [ -n "$VERSION" ]; then
        download "$BASE/download/v$VERSION/SHA256SUMS" "$WORK/SHA256SUMS" || fail "There is no HydroXL $VERSION with packages."
    else
        download "$BASE/latest/download/SHA256SUMS" "$WORK/SHA256SUMS" ||
            from_source "No HydroXL release with packages has been published yet."
    fi
    # "<sha256>  hydroxl-<version>-<platform>.tar.gz"
    entry=$(grep -E "^[0-9a-f]{64}  hydroxl-[0-9A-Za-z.-]+-$PLATFORM\.tar\.gz\$" "$WORK/SHA256SUMS" | head -n 1) ||
        true
    [ -n "$entry" ] || from_source "This release has no package for $PLATFORM."
    want=${entry%% *}
    file=${entry##* }
    version=${file#hydroxl-}
    version=${version%"-$PLATFORM.tar.gz"}
    if [ -n "$VERSION" ] && [ "$version" != "$VERSION" ]; then fail "The release describes version $version, not $VERSION."; fi

    say "Downloading HydroXL $version for $PLATFORM ..."
    download "$BASE/download/v$version/$file" "$WORK/$file" || fail "The package $file is missing."
    [ "$(sha256 "$WORK/$file")" = "$want" ] || fail "The download does not match its published checksum. Nothing was installed."

    top="hydroxl-$version-$PLATFORM"
    mkdir "$WORK/new"
    tar -xzf "$WORK/$file" -C "$WORK/new" "$top"
    if [ ! -f "$WORK/new/$top/hydroxl" ] || [ -L "$WORK/new/$top/hydroxl" ]; then fail "The package does not contain the program."; fi
    chmod 755 "$WORK/new/$top/hydroxl"
    "$WORK/new/$top/hydroxl" version >/dev/null || from_source "The program does not start on this computer. Nothing was installed."

    mkdir -p "$APP" "$BIN"
    for f in LICENSE LICENSE-llama.cpp; do
        if [ -f "$WORK/new/$top/$f" ]; then cp "$WORK/new/$top/$f" "$APP/$f"; fi
    done
    # Copied next to its place first, then renamed: a HydroXL that is running is not disturbed.
    cp "$WORK/new/$top/hydroxl" "$APP/hydroxl.new"
    mv -f "$APP/hydroxl.new" "$APP/hydroxl"
    ln -sfn "$APP/hydroxl" "$BIN/hydroxl"

    say "Installed: $("$BIN/hydroxl" version)"
    if [ -n "$EDIT_PATH" ]; then add_to_path; else NEW_TERMINAL=""; fi
    say ""
    if [ -n "$NEW_TERMINAL" ]; then
        say "Open a new terminal, then start with:"
    else
        say "Start with:"
    fi
    say "  hydroxl chat"
}

main() {
    VERSION="${HYDROXL_VERSION:-}"
    BASE="${HYDROXL_INSTALL_BASE_URL:-$REPO/releases}"
    EDIT_PATH=yes
    action=install
    while [ $# -gt 0 ]; do
        case "$1" in
            --version)
                [ $# -ge 2 ] || fail "--version needs a number such as 0.37.0"
                VERSION=$2
                shift
                ;;
            --uninstall) action=uninstall ;;
            --no-path) EDIT_PATH="" ;;
            *) fail "Unknown option $1. There are --version X.Y.Z, --uninstall and --no-path." ;;
        esac
        shift
    done
    VERSION=${VERSION#v}
    case "$VERSION" in
        *[!0-9A-Za-z.-]*) fail "'$VERSION' is not a version number." ;;
    esac
    [ -n "${HOME:-}" ] || fail "HOME is not set."
    APP="$HOME/.local/share/hydroxl/app"
    DATA="$HOME/.local/share/hydroxl/data"
    BIN="$HOME/.local/bin"
    "$action"
}

main "$@"
