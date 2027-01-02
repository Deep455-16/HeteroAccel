#!/usr/bin/env python3
"""End-to-end update of the real HydroXL CLI, using real packages served on 127.0.0.1.

Needs a build directory configured with -DHYDROXL_PACKAGED=ON. The CLI is built twice, as
<version>-e2e.1 and as <version>; the first installs the second, rolls back and refuses a
damaged package and manifests without the right signature. Both trust a key made here, not
the one of the releases. The build directory's options are restored at the end, but the
hydroxl-cli left in it is a test build: package the release before running this.
"""
import argparse
import functools
import http.server
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import release_tool

EXE = ".exe" if os.name == "nt" else ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", required=True, type=Path)
    build = p.parse_args().build.resolve()
    tmp = Path(tempfile.mkdtemp(prefix="hydroxl-e2e-"))
    web = tmp / "web"

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    web.mkdir()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(web)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/releases"

    cache = (build / "CMakeCache.txt").read_text()
    if "HYDROXL_PACKAGED:BOOL=ON" not in cache:
        raise SystemExit("Configure the build with -DHYDROXL_PACKAGED=ON")
    suffix = next((x.split("=", 1)[1] for x in cache.splitlines() if x.startswith("HYDROXL_VERSION_SUFFIX:")), "")

    if not release_tool.can_sign():
        raise SystemExit("This test signs a release. It needs OpenSSL 1.1.1 or newer with Ed25519.")
    key, other = tmp / "test.key", tmp / "other.key"
    public = release_tool.keygen(key)
    release_tool.keygen(other)

    def configure(version_suffix, base, trusted):
        subprocess.run(["cmake", "-B", str(build), f"-DHYDROXL_VERSION_SUFFIX={version_suffix}",
                        f"-DHYDROXL_UPDATE_BASE_URL={base}", f"-DHYDROXL_UPDATE_TEST_KEY={trusted}"], check=True, stdout=subprocess.DEVNULL)

    def built(version_suffix):
        configure(version_suffix, url, public)
        subprocess.run(["cmake", "--build", str(build), "--config", "Release", "--target", "hydroxl-cli", "--parallel", "4"],
                       check=True, stdout=subprocess.DEVNULL)
        found = [q for q in (build / "Release" / f"hydroxl-cli{EXE}", build / f"hydroxl-cli{EXE}") if q.exists()]
        dest = tmp / f"cli{version_suffix or '-release'}{EXE}"
        shutil.copy2(str(found[0]), str(dest))
        return dest

    install = tmp / "install"
    install.mkdir()
    cli = install / f"hydroxl{EXE}"
    env = {**os.environ, "HYDROXL_ROOT": str(install)}

    def run(*args, ok=True, expect=""):
        r = subprocess.run([str(cli), *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, universal_newlines=True, timeout=300)
        print(f"$ hydroxl {' '.join(args)}\n{r.stdout}")
        if (r.returncode == 0) != ok or expect not in r.stdout:
            raise SystemExit(f"FAILED: exit code {r.returncode}, expected text: {expect!r}")
        return r.stdout

    def version():
        return json.loads(run("version", "--json"))["version"]

    try:
        old, new = built("-e2e.1"), built("")
        shutil.copy2(str(old), str(cli))
        (install / ".hydroxl").mkdir()
        (install / ".hydroxl" / "history").write_text("mine")
        old_version = version()
        new_version = old_version[: -len("-e2e.1")]

        os_name, arch = release_tool.host_platform()
        latest, tagged = web / "releases/latest/download", web / f"releases/download/v{new_version}"
        asset = release_tool.package(new, new_version, os_name, arch, [], tagged)
        latest.mkdir(parents=True)
        manifest = release_tool.manifest(new_version, "stable", "e2e", "End-to-end test", [asset], "2027-01-01")
        (latest / "manifest.json").write_bytes(manifest)

        archive = tagged / asset["file"]
        good = archive.read_bytes()
        archive.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        run("update", "--yes", ok=False, expect="not signed")
        (latest / "manifest.json.sig").write_bytes(release_tool.sign(manifest, other))
        run("update", "--yes", ok=False, expect="signature is not valid")
        assert version() == old_version
        (latest / "manifest.json.sig").write_bytes(release_tool.sign(manifest, key))
        run("update", "--check", expect=f"Available : {new_version}")
        run("update", "--yes", ok=False, expect="does not match its published checksum")
        assert version() == old_version
        archive.write_bytes(good)
        run("update", "--yes", expect=f"-> {new_version}")
        assert version() == new_version
        run("update", "--yes", expect="up to date")
        run("devices")
        run("update", "--rollback", expect="Rolled back")
        assert version() == old_version
        assert (install / ".hydroxl" / "history").read_text() == "mine"
        print("PASS")
    finally:
        server.shutdown()
        configure(suffix, "", "")
        release_tool.remove_tree(tmp)


if __name__ == "__main__":
    main()
