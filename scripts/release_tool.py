#!/usr/bin/env python3
"""Build the files of a HydroXL release. Format and procedure: docs/development/RELEASING.md.

  package   put a built CLI into hydroxl-<version>-<os>-<arch>.tar.gz
  manifest  write manifest.json and SHA256SUMS for a folder of packages, optionally signed
  keygen    create an Ed25519 signing key and print its public half
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ROOT / "apps/hydroxl-cli/src/release_keys.inc"


def host_platform():
    os_name = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}[platform.system()]
    arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "amd64": "x86_64"}[platform.machine().lower()]
    return os_name, arch


def remove_tree(path):
    """rmtree that copes with Git's read-only files on Windows."""
    def retry(func, name, _):
        os.chmod(name, stat.S_IWRITE)
        func(name)
    shutil.rmtree(str(path), onerror=retry)


def package(executable, version, os_name, arch, extra, out):
    top = f"hydroxl-{version}-{os_name}-{arch}"
    archive = out / (top + ".tar.gz")
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    with tarfile.open(str(archive), "w:gz") as t:
        for src, name, mode in [(executable, "hydroxl" + (".exe" if os_name == "windows" else ""), 0o755)] + [
                (Path(s), n, 0o644) for s, n in extra]:
            data = src.read_bytes()
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size, info.mode, info.mtime = len(data), mode, int(src.stat().st_mtime)
            t.addfile(info, io.BytesIO(data))
            total += len(data)
    data = archive.read_bytes()
    return {"os": os_name, "arch": arch, "file": archive.name, "size": len(data), "installed_size": total,
            "sha256": hashlib.sha256(data).hexdigest()}


def manifest(version, channel, commit, notes, assets, date):
    return (json.dumps({"schema": 1, "product": "hydroxl", "version": version, "channel": channel, "commit": commit,
                        "date": date, "notes": notes, "assets": assets}, indent=2) + "\n").encode()


def openssl(*args):
    return subprocess.run(["openssl", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout


def public_key(key):
    # The last 32 bytes of the DER encoding are the raw key.
    return openssl("pkey", "-in", str(key), "-pubout", "-outform", "DER")[-32:].hex()


def keygen(path):
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(openssl("genpkey", "-algorithm", "ed25519"))
    return public_key(path)


def sign(data, key):
    with tempfile.TemporaryDirectory() as d:
        message = Path(d) / "m"
        message.write_bytes(data)
        return (openssl("pkeyutl", "-sign", "-rawin", "-inkey", str(key), "-in", str(message)).hex() + "\n").encode()


def can_sign():
    with tempfile.TemporaryDirectory() as d:
        try:
            keygen(Path(d) / "k")
            return bool(sign(b"x", Path(d) / "k"))
        except (OSError, subprocess.CalledProcessError):
            return False


def trusted_keys():
    return re.findall(r'^\s*"([0-9a-f]{64})"', KEYS.read_text(), re.M)


def cmd_package(a):
    info = json.loads(subprocess.check_output([a.executable, "version", "--json"], universal_newlines=True))
    if a.version and info["version"] != a.version:
        sys.exit(f"The executable reports {info['version']}, expected {a.version}")
    os_name, arch = host_platform()
    extra = [(ROOT / "LICENSE", "LICENSE")]
    if a.llama:
        extra.append((Path(a.llama) / "LICENSE", "LICENSE-llama.cpp"))
    asset = package(Path(a.executable), info["version"], os_name, arch, extra, Path(a.out))
    (Path(a.out) / (asset["file"] + ".json")).write_text(json.dumps(asset))
    print(f"{asset['file']}  {asset['size']} bytes  {asset['sha256']}")


def cmd_manifest(a):
    folder = Path(a.dir)
    parts = sorted(folder.glob("*.tar.gz.json"))
    if not parts:
        sys.exit("No packages found")
    assets = [json.loads(p.read_text()) for p in parts]
    for x in assets:
        if hashlib.sha256((folder / x["file"]).read_bytes()).hexdigest() != x["sha256"]:
            sys.exit(f"{x['file']} changed after packaging")
        if x["file"] != f"hydroxl-{a.version}-{x['os']}-{x['arch']}.tar.gz":
            sys.exit(f"{x['file']} does not belong to version {a.version}")
    keys = trusted_keys()
    if keys and (not a.key or public_key(a.key) not in keys):
        sys.exit("release_keys.inc lists trusted keys, so the manifest must be signed with one of them")
    if a.key and not keys:
        sys.exit("A signing key was given but release_keys.inc is empty: clients would not check it")
    notes = Path(a.notes).read_text().strip() if a.notes else ""
    data = manifest(a.version, a.channel, a.commit, notes, assets, datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"))
    (folder / "manifest.json").write_bytes(data)
    if a.key:
        (folder / "manifest.json.sig").write_bytes(sign(data, a.key))
    names = [x["file"] for x in assets] + ["manifest.json"]
    (folder / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}\n" for n in names))
    for p in parts:
        p.unlink()
    print((folder / "SHA256SUMS").read_text(), end="")


def cmd_keygen(a):
    print(f'Private key written to {a.path}. Keep it secret; never commit it.\nAdd this line to {KEYS.relative_to(ROOT)}:\n"{keygen(a.path)}",')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("package")
    c.add_argument("--executable", required=True)
    c.add_argument("--version", help="fail unless the executable reports this version")
    c.add_argument("--llama", help="llama.cpp source folder, for its licence")
    c.add_argument("--out", required=True)
    c = s.add_parser("manifest")
    c.add_argument("--dir", required=True)
    c.add_argument("--version", required=True)
    c.add_argument("--channel", choices=["stable", "nightly"], required=True)
    c.add_argument("--commit", required=True)
    c.add_argument("--notes")
    c.add_argument("--key")
    c = s.add_parser("keygen")
    c.add_argument("path")
    a = p.parse_args()
    globals()["cmd_" + a.cmd](a)
