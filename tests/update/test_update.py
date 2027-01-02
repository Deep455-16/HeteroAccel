#!/usr/bin/env python3
"""Integration tests for `hydroxl update`.

A small program built from the real update engine is installed in a temporary folder and
updates itself: from releases served on 127.0.0.1 (Package) or from a local Git remote,
with real CMake builds (Source). Nothing outside the temporary folder is touched.
"""
import argparse
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import release_tool  # noqa: E402

ARGS = None
EXE = ".exe" if os.name == "nt" else ""
OS, ARCH = release_tool.host_platform()


class Server:
    """Release host. `files` maps URL paths to bytes; `status`, `truncate` and `hang_up` inject faults; the last is how
    many requests for a path get no answer before one does."""

    def __init__(self):
        self.files, self.status, self.truncate, self.hang_up, self.log = {}, {}, set(), {}, []
        self.closed = False
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.log.append(self.path)
                if outer.hang_up.get(self.path, 0) > 0:
                    outer.hang_up[self.path] -= 1
                    self.close_connection = True
                    return
                body = outer.files.get(self.path)
                code = outer.status.get(self.path, 200 if body is not None else 404)
                body = body if code == 200 else b"error"
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[: len(body) // 2] if self.path in outer.truncate else body)

            def log_message(self, *a):
                pass

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/releases"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.http.shutdown()
        self.http.server_close()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hydroxl test ")).resolve()  # the space is deliberate
        self.addCleanup(release_tool.remove_tree, self.tmp)
        self.env = dict(os.environ)

    def run_exe(self, *args, ok=True, answer=None):
        r = subprocess.run([str(self.exe), *args], env=self.env, input=answer or "", stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, timeout=500)
        self.assertEqual(r.returncode == 0, ok, r.stdout)
        return r.stdout

    def version(self, path=None):
        out = subprocess.check_output([str(path or self.exe), "version", "--json"], universal_newlines=True)
        return json.loads(out)["version"]


class Package(Base):
    def setUp(self):
        super().setUp()
        self.server = Server()
        self.addCleanup(self.server.close)
        self.env["FIXTURE_URL"] = self.server.url
        self.dir = self.tmp / "install"
        self.dir.mkdir()
        self.exe = self.dir / f"hydroxl{EXE}"
        self.previous = self.dir / f"hydroxl.previous{EXE}"
        shutil.copy2(ARGS.old, self.exe)
        # User data next to the executable must survive everything.
        for name in (".hydroxl/config.toml", ".hydroxl/logs/run.log", "models/m.gguf", "docs/benchmarks/b.json"):
            p = self.dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("user data " + name)
        self.user_data = self.snapshot()

    def tearDown(self):
        self.assertEqual(self.snapshot(), self.user_data, "user data changed")
        self.assertFalse((self.dir / ".hydroxl-update").exists(), "work directory left behind")

    def snapshot(self):
        return {str(p.relative_to(self.dir)): p.read_bytes() for p in self.dir.rglob("*")
                if p.is_file() and p not in (self.exe, self.previous)}

    def publish(self, version="1.1.0", binary=None, channel="stable", key=None, archive=None, **asset):
        """Package with the real release tool and put the result on the server."""
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        info = release_tool.package(Path(binary or ARGS.new), version, OS, ARCH, [], out)
        if archive is not None:
            (out / info["file"]).write_bytes(archive)
            info.update(size=len(archive), sha256=hashlib.sha256(archive).hexdigest())
        info.update(asset)
        manifest = release_tool.manifest(version, channel, "abc1234", "Notes \x1b[31mred", [info], "2027-01-01")
        tag = "nightly" if channel == "nightly" else "v" + version
        files = {"manifest.json": manifest, info["file"]: (out / info["file"]).read_bytes()
                 if (out / info["file"]).exists() else b""}
        if key:
            files["manifest.json.sig"] = release_tool.sign(manifest, key)
        for name, data in files.items():
            self.server.files[f"/releases/download/{tag}/{name}"] = data
            if channel == "stable":
                self.server.files[f"/releases/latest/download/{name}"] = data
        self.asset_url = f"/releases/download/{tag}/{info['file']}"
        return info

    def refuse(self, *args, expect):
        out = self.run_exe("update", "--yes", *args, ok=False)
        self.assertIn(expect, out)
        self.assertEqual(self.version(), "1.0.0")
        self.assertFalse(self.previous.exists())

    def test_fresh_install_runs_from_package(self):
        info = self.publish()
        dest = self.tmp / "fresh"
        with tarfile.open(fileobj=io.BytesIO(self.server.files[self.asset_url])) as t:
            t.extractall(dest)
        self.assertEqual(self.version(dest / info["file"][:-7] / f"hydroxl{EXE}"), "1.1.0")

    def test_check_changes_nothing(self):
        self.publish()
        before = self.exe.read_bytes()
        out = self.run_exe("update", "--check")
        self.assertIn("Available : 1.1.0", out)
        self.assertNotIn("\x1b[31m", out)
        self.assertEqual(self.exe.read_bytes(), before)
        self.assertNotIn(self.asset_url, self.server.log)

    def test_update_then_rollback_then_undo(self):
        self.publish()
        self.assertIn("Updated 1.0.0 -> 1.1.0", self.run_exe("update", "--yes"))
        self.assertEqual((self.version(), self.version(self.previous)), ("1.1.0", "1.0.0"))
        self.assertIn("already installed", self.run_exe("update", "--yes"))
        self.run_exe("update", "--rollback")
        self.assertEqual((self.version(), self.version(self.previous)), ("1.0.0", "1.1.0"))
        self.run_exe("update", "--rollback")
        self.assertEqual(self.version(), "1.1.0")

    def test_file_held_by_another_program(self):
        """A virus scanner opens new programs for a moment. Windows does not rename an open file, other systems do."""
        self.publish()
        self.run_exe("update", "--yes")
        scanner = open(self.previous, "rb")
        timer = threading.Timer(3, scanner.close)
        timer.start()
        try:
            self.run_exe("update", "--rollback")
        finally:
            timer.join()
        self.assertEqual((self.version(), self.version(self.previous)), ("1.0.0", "1.1.0"))

    def test_confirmation(self):
        self.publish()
        self.assertIn("cancelled", self.run_exe("update", answer="n\n"))
        self.assertEqual(self.version(), "1.0.0")
        self.run_exe("update", answer="y\n")
        self.assertEqual(self.version(), "1.1.0")

    def test_specific_version(self):
        self.publish("1.1.0")
        self.server.files = {k: v for k, v in self.server.files.items() if "/latest/" not in k}
        self.refuse("--version", "7.7.7", expect="does not exist")
        self.refuse("--version", "../../x", expect="not a version number")
        self.run_exe("update", "--yes", "--version", "v1.1.0")
        self.assertEqual(self.version(), "1.1.0")
        # Naming an older version is a deliberate downgrade.
        self.publish("1.0.0", ARGS.old)
        self.run_exe("update", "--yes", "--version", "1.0.0")
        self.assertEqual(self.version(), "1.0.0")

    def test_stable_never_downgrades(self):
        shutil.copy2(ARGS.new, self.exe)
        self.publish("1.0.0", ARGS.old)
        self.assertIn("newer than the latest", self.run_exe("update", "--yes"))
        self.assertEqual(self.version(), "1.1.0")

    def test_channels(self):
        self.refuse(expect="No stable release")
        self.refuse("--channel", "beta", expect="Unknown channel")
        self.publish(channel="nightly")
        self.run_exe("update", "--yes", "--channel", "nightly")
        self.assertEqual(self.version(), "1.1.0")

    # The line in `hydroxl chat`

    def notice(self, day, *args):
        start = time.monotonic()
        out = self.run_exe("notice", str(1_800_000_000 + int(day * 86400)), *args)
        self.assertLess(time.monotonic() - start, 15)
        return out.strip()

    def test_notice_of_a_new_version(self):
        self.env["FIXTURE_STATE"] = str(self.tmp / "cache" / "update_check")
        self.publish()
        line = "HydroXL 1.1.0 is available. Run: hydroxl update"
        self.assertEqual(line, self.notice(0))
        asked = len(self.server.log)
        self.assertEqual(["/releases/latest/download/manifest.json"], self.server.log, "only the public manifest is fetched")
        self.assertEqual(line, self.notice(0.9))
        self.assertEqual(asked, len(self.server.log), "asked twice within a day")
        self.assertEqual(line, self.notice(1.1))
        self.assertEqual(asked + 1, len(self.server.log))
        self.assertEqual("1.0.0", self.version(), "nothing is installed")
        self.run_exe("update", "--yes")
        self.assertEqual("", self.notice(1.2), "the new version is installed now")

    def test_no_notice(self):
        self.env["FIXTURE_STATE"] = str(self.tmp / "update_check")
        self.assertEqual("", self.notice(0), "no release at all")
        self.publish("1.0.0", ARGS.old)
        self.assertEqual("", self.notice(2), "the same version")
        self.publish("0.9.0", ARGS.old)
        self.assertEqual("", self.notice(4), "an older one")
        self.publish()
        self.server.files["/releases/latest/download/manifest.json"] = b"<html>"
        self.assertEqual("", self.notice(6), "nonsense")
        Path(self.env["FIXTURE_STATE"]).write_text("\x1b[31m not a number")
        self.server.close()
        self.assertEqual("", self.notice(8), "no internet")
        self.assertEqual("", self.notice(8.5))

    def test_notice_can_be_turned_off_and_interrupted(self):
        self.env["FIXTURE_STATE"] = str(self.tmp / "update_check")
        self.publish()
        self.notice(0, "leave at once")
        self.env["HYDROXL_NO_UPDATE_CHECK"] = "1"
        self.server.log.clear()
        self.assertEqual("", self.notice(3))
        self.assertEqual([], self.server.log)

    def test_rollback_without_previous(self):
        self.refuse("--rollback", expect="No previous version")

    def test_rollback_to_broken_previous(self):
        shutil.copy2(ARGS.fails, self.previous)
        self.assertIn("does not start", self.run_exe("update", "--rollback", ok=False))
        self.assertEqual(self.version(), "1.0.0")

    def test_offline(self):
        self.server.close()
        self.refuse(expect="Cannot reach the release server")

    def test_interrupted_download(self):
        self.publish()
        self.server.truncate.add(self.asset_url)
        self.refuse(expect="interrupted")
        self.server.truncate.clear()
        self.run_exe("update", "--yes")
        self.assertEqual(self.version(), "1.1.0")

    def test_leftovers_of_a_killed_update(self):
        self.publish()
        work = self.dir / ".hydroxl-update"
        (work / "extract").mkdir(parents=True)
        (work / "download").write_bytes(b"partial")
        self.run_exe("update", "--yes")
        self.assertEqual(self.version(), "1.1.0")

    def test_rate_limit_and_server_error(self):
        self.publish()
        path = "/releases/latest/download/manifest.json"
        self.server.status[path] = 403
        self.refuse(expect="rate-limiting")
        self.server.status[path] = 501
        self.refuse(expect="HTTP 501")

    def test_invalid_checksum(self):
        self.publish(sha256="0" * 64)
        self.refuse(expect="does not match its published checksum")

    def test_corrupted_archive(self):
        self.publish(archive=b"not an archive" * 100)
        self.refuse(expect="corrupted")

    def test_archive_escaping_its_folder(self):
        top = f"hydroxl-1.1.0-{OS}-{ARCH}"
        for name in ("../evil", f"{top}/../../evil", "/tmp/evil"):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as t:
                m = tarfile.TarInfo(name)
                m.size = 4
                t.addfile(m, io.BytesIO(b"evil"))
            self.publish(archive=buf.getvalue())
            self.refuse(expect="unexpected path")

    def test_wrong_platform(self):
        other = "arm64" if ARCH == "x86_64" else "x86_64"
        self.publish(arch=other)
        self.refuse(expect=f"no package for {OS}-{ARCH}")
        # A mislabelled package is caught by looking at the executable itself.
        self.publish()
        self.env["FIXTURE_ARCH"] = other
        self.publish(arch=other)
        self.refuse(expect="not built for")

    def test_asset_selection_on_every_platform(self):
        platforms = [("macos", "arm64"), ("macos", "x86_64"), ("linux", "x86_64"), ("linux", "arm64"), ("windows", "x86_64")]
        assets = [dict(os=o, arch=a, file=f"hydroxl-1.1.0-{o}-{a}.tar.gz", size=1, installed_size=1, sha256="0" * 64)
                  for o, a in platforms]
        self.server.files["/releases/latest/download/manifest.json"] = release_tool.manifest(
            "1.1.0", "stable", "abc", "", assets, "2027-01-01")
        for o, a in platforms:
            self.env.update(FIXTURE_OS=o, FIXTURE_ARCH=a)
            self.assertIn(f"hydroxl-1.1.0-{o}-{a}.tar.gz", self.run_exe("update", "--check"))

    def test_new_version_does_not_start(self):
        self.publish(binary=ARGS.fails)
        self.refuse(expect="does not start on this computer")

    def test_new_version_fails_after_install(self):
        self.publish(binary=ARGS.fails_when_installed)
        self.refuse(expect="previous version was restored")

    def test_binary_reports_another_version(self):
        self.publish("1.2.0")
        self.refuse(expect="reports version 1.1.0")

    @unittest.skipIf(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0), "needs POSIX permissions")
    def test_read_only_install_folder(self):
        self.publish()
        self.dir.chmod(0o555)
        try:
            self.refuse(expect="No permission")
        finally:
            self.dir.chmod(0o755)

    def test_bad_manifests(self):
        url = "/releases/latest/download/manifest.json"
        self.publish()
        good = json.loads(self.server.files[url])
        for change, expect in (({"schema": 2}, "newer update format"), ({"product": "x"}, "wrong product"),
                               ({"version": "1.1"}, "version"), ({"assets": 3}, "mistyped"), ({"channel": "nightly"}, "not what was requested")):
            self.server.files[url] = json.dumps({**good, **change}).encode()
            self.refuse(expect=expect)
        self.server.files[url] = b"<html>"
        self.refuse(expect="not JSON")
        self.publish(file="../x.tar.gz")
        self.refuse(expect="file name")

    def test_plain_http_refused(self):
        self.env["FIXTURE_URL"] = "http://example.invalid/releases"
        self.refuse(expect="Refusing non-HTTPS")

    @unittest.skipUnless(release_tool.can_sign(), "needs OpenSSL 1.1.1+ with Ed25519")
    def test_signatures(self):
        key, other = self.tmp / "a.key", self.tmp / "b.key"
        self.env["FIXTURE_KEY"] = release_tool.keygen(key)
        release_tool.keygen(other)
        self.publish()
        self.refuse(expect="not signed")
        self.publish(key=other)
        self.refuse(expect="signature is not valid")
        self.publish(key=key)
        for k in [k for k in self.server.files if k.endswith("manifest.json")]:
            self.server.files[k] += b" "
        self.refuse(expect="signature is not valid")
        self.publish(key=key)
        self.assertIn("Ed25519", self.run_exe("update", "--yes"))
        self.assertEqual(self.version(), "1.1.0")


PROJECT = r"""cmake_minimum_required(VERSION 3.20)
project(P CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Threads REQUIRED)
execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE C OUTPUT_STRIP_TRAILING_WHITESPACE)
set(A "@CLI@")
include(CTest)
add_library(engine STATIC ${A}/crypto.cpp ${A}/subprocess.cpp ${A}/terminal.cpp ${A}/updater.cpp ${A}/update_notice.cpp)
target_include_directories(engine PUBLIC ${A} "@JSON@")
target_link_libraries(engine PUBLIC Threads::Threads)
foreach(t hydroxl-cli hydroxl-cli-staged)
    add_executable(${t} "@REPO@/tests/update/fixture_main.cpp")
    target_link_libraries(${t} PRIVATE engine)
    file(STRINGS version.txt V)
    target_compile_definitions(${t} PRIVATE FIXTURE_VERSION="${V}" FIXTURE_COMMIT="${C}")
endforeach()
set_target_properties(hydroxl-cli PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set_target_properties(hydroxl-cli-staged PROPERTIES EXCLUDE_FROM_ALL ON
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/update-staging>")
add_executable(adaptive-gpu smoke.cpp)
add_executable(test_hydroxl_cli smoke.cpp)
add_test(NAME test_hydroxl_cli COMMAND test_hydroxl_cli)
"""


class Source(Base):
    """One checkout goes through all states in order; each build is a real one."""

    def git(self, *args, cwd=None):
        return subprocess.check_output(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
             "-c", "core.autocrlf=false", *args],
            cwd=str(cwd or self.work), universal_newlines=True, stderr=subprocess.STDOUT).strip()

    def upstream(self, **files):
        for name, text in files.items():
            (self.dev / name.replace("__", ".")).write_text(text)
        self.git("add", "-A", "-f", cwd=self.dev)
        self.git("commit", "-m", "upstream change", cwd=self.dev)
        self.git("push", "origin", "main", cwd=self.dev)
        return self.git("rev-parse", "HEAD", cwd=self.dev)

    def head(self):
        return self.git("rev-parse", "HEAD")

    def test_checkout_lifecycle(self):
        posix = lambda p: Path(p).as_posix()  # noqa: E731
        self.dev, self.work, origin = self.tmp / "dev", self.tmp / "work", self.tmp / "origin.git"
        subprocess.check_call(["git", "init", "-q", "--bare", str(origin)])
        self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=origin)
        subprocess.check_call(["git", "clone", "-q", str(origin), str(self.dev)], stderr=subprocess.DEVNULL)
        self.git("checkout", "-q", "-b", "main", cwd=self.dev)
        project = (PROJECT.replace("@CLI@", posix(ARGS.repo) + "/apps/hydroxl-cli/src")
                   .replace("@JSON@", posix(ARGS.json_include)).replace("@REPO@", posix(ARGS.repo)))
        good = "int main() { return 0; }\n"
        self.upstream(CMakeLists__txt=project, version__txt="1.0.0\n", smoke__cpp=good, __gitignore="build/\nmodels/\n")
        subprocess.check_call(["git", "clone", "-q", str(origin), str(self.work)])

        build = self.work / "build"
        subprocess.check_output([ARGS.cmake, "-S", str(self.work), "-B", str(build), "-G", ARGS.generator,
                                 "-DCMAKE_BUILD_TYPE=Release", *([] if "Visual Studio" in ARGS.generator else ["-DCMAKE_CXX_COMPILER=" + ARGS.cxx])])
        subprocess.check_output([ARGS.cmake, "--build", str(build), "--config", "Release", "--target", "hydroxl-cli"])
        self.exe = next(p for p in (build / f"hydroxl-cli{EXE}", build / "Release" / f"hydroxl-cli{EXE}") if p.exists())
        previous = self.exe.with_name(f"hydroxl-cli.previous{EXE}")
        self.env["FIXTURE_ROOT"] = str(self.work)
        (self.work / "models").mkdir()
        (self.work / "models" / "m.gguf").write_text("mine")
        (self.work / "notes.md").write_text("mine")

        self.assertIn("Already up to date", self.run_exe("update", "--yes"))
        self.assertIn("packaged installations", self.run_exe("update", "--version", "1.1.0", ok=False))

        # Dirty tree: refused, nothing lost.
        new = self.upstream(version__txt="1.1.0\n")
        start = self.head()
        (self.work / "smoke.cpp").write_text(good + "// my edit\n")
        self.assertIn("Stopping to preserve them", self.run_exe("update", "--yes", ok=False))
        self.run_exe("update", "--check")
        self.assertIn("my edit", (self.work / "smoke.cpp").read_text())
        self.assertEqual(self.head(), start)
        self.git("checkout", "--", "smoke.cpp")

        # Clean tree (with harmless untracked files): check, then update for real.
        self.assertIn("1 new commit", self.run_exe("update", "--check"))
        self.assertEqual((self.head(), self.version()), (start, "1.0.0"))
        self.run_exe("update", "--yes")
        self.assertEqual((self.head(), self.version(), self.version(previous)), (new, "1.1.0", "1.0.0"))
        self.assertIn("Already up to date", self.run_exe("update", "--yes"))

        # Rollback restores the program, not the sources; update then rebuilds.
        self.run_exe("update", "--rollback")
        self.assertEqual((self.head(), self.version()), (new, "1.0.0"))
        self.assertIn("needs a rebuild", self.run_exe("update", "--yes"))
        self.assertEqual(self.version(), "1.1.0")

        # An incoming file that exists here untracked, even an ignored one.
        self.upstream(notes__md="theirs", version__txt="1.2.0\n")
        self.assertIn("notes.md", self.run_exe("update", "--yes", ok=False))
        self.assertEqual((self.work / "notes.md").read_text(), "mine")
        (self.work / "notes.md").unlink()

        # Failed build, then failed smoke test: the old program stays; a fix recovers.
        self.upstream(smoke__cpp="this does not compile\n")
        self.assertIn("The build failed", self.run_exe("update", "--yes", ok=False))
        self.assertEqual(self.version(), "1.1.0")
        self.upstream(smoke__cpp="int main() { return 1; }\n")
        self.assertIn("smoke tests failed", self.run_exe("update", "--yes", ok=False))
        self.assertEqual(self.version(), "1.1.0")
        fixed = self.upstream(smoke__cpp=good)
        self.run_exe("update", "--yes")
        self.assertEqual((self.head(), self.version()), (fixed, "1.2.0"))

        # Diverged history, detached HEAD, unreachable remote.
        self.git("commit", "--allow-empty", "-m", "local work")
        local = self.head()
        self.upstream(version__txt="1.3.0\n")
        self.assertIn("only fast-forwards", self.run_exe("update", "--yes", ok=False))
        self.assertEqual(self.head(), local)
        self.git("checkout", "-q", "--detach")
        self.assertIn("not on a branch", self.run_exe("update", "--yes", ok=False))
        self.git("checkout", "-q", "main")
        origin.rename(self.tmp / "gone.git")
        self.assertIn("Could not fetch", self.run_exe("update", "--yes", ok=False))
        self.assertEqual(self.version(), "1.2.0")
        self.assertEqual((self.work / "models" / "m.gguf").read_text(), "mine")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["Package", "Source"])
    for name in ("old", "new", "fails", "fails_when_installed", "repo", "json-include", "cmake", "generator", "cxx"):
        p.add_argument("--" + name, required=True)
    p.add_argument("-k", action="append")
    ARGS = p.parse_args()
    unittest.main(argv=[sys.argv[0], "-v", ARGS.suite] + [a for k in ARGS.k or [] for a in ("-k", k)])
