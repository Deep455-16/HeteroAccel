#!/usr/bin/env python3
"""Tests of scripts/install.sh (macOS, Linux) and scripts/install.ps1 (Windows).

Each test has a user folder of its own and a release on 127.0.0.1, packed by the real release tool. The program in the
package is the small one of the update tests: it says its version and updates itself with the real update engine.

The PATH of a Windows user is in the registry and cannot be redirected, so it is only changed if CI is set, and put back.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests" / "update")]
import release_tool  # noqa: E402
from test_update import Server  # noqa: E402

ARGS = None
WINDOWS = os.name == "nt"
EXE = ".exe" if WINDOWS else ""
OS, ARCH = release_tool.host_platform()
MARK = "# added by the HydroXL installer"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hydroxl install ")).resolve()  # the space is deliberate
        self.addCleanup(release_tool.remove_tree, self.tmp)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.server = Server()
        self.addCleanup(self.server.close)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("HYDROXL_", "ZDOTDIR", "XDG_"))}
        self.env.update(HYDROXL_INSTALL_BASE_URL=self.server.url, FIXTURE_URL=self.server.url)

    def publish(self, version, binary, latest=True, os_name=OS, arch=ARCH):
        """A release as release.yml makes it: package, manifest.json, SHA256SUMS."""
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        licence = out / "LICENSE"
        licence.write_text("MIT")
        info = release_tool.package(Path(binary), version, os_name, arch, [(licence, "LICENSE")], out)
        files = {info["file"]: (out / info["file"]).read_bytes(),
                 "manifest.json": release_tool.manifest(version, "stable", "abc1234", "", [info], "2027-01-01")}
        files["SHA256SUMS"] = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()).encode()
        for name, data in files.items():
            self.server.files[f"/releases/download/v{version}/{name}"] = data
            if latest:
                self.server.files[f"/releases/latest/download/{name}"] = data
        return f"/releases/download/v{version}/{info['file']}"

    def run_program(self, *args, program=None):
        r = subprocess.run([str(program or self.program), *args], env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        self.assertEqual(0, r.returncode, r.stdout)
        return r.stdout

    def assert_version(self, version, program=None):
        self.assertIn(f'"version": "{version}"', self.run_program("version", program=program))

    def assert_nothing_installed(self):
        self.assertFalse(self.program.exists())
        left = [p for p in Path(self.env["TMPDIR"] if not WINDOWS else self.env["TEMP"]).iterdir()]
        self.assertEqual([], left, "temporary files left behind")

    def broken_connections(self, install, breaks=2):
        package, sums = self.both_releases(), "/releases/latest/download/SHA256SUMS"
        self.server.hang_up = {sums: breaks, package: 1}
        install()
        self.assert_version("1.1.0")
        install(uninstall=True)
        self.server.hang_up = {sums: 100}
        self.assertIn(sums, install(ok=False), "the message names the address")
        self.assert_nothing_installed()

    def user_data(self):
        """What a user has collected; installers must leave it alone."""
        files = {self.data / n: "mine " + n for n in (".hydroxl/config.toml", "models/a.gguf", "benchmarks/b.json")}
        for p, text in files.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return lambda: self.assertEqual(files, {p: p.read_text() for p in files})

    def both_releases(self):
        self.publish("1.0.0", ARGS.old, latest=False)
        return self.publish("1.1.0", ARGS.new)

    def life_of_an_installation(self, install):
        """Install an old version, install again, update, install over it, uninstall."""
        untouched = self.user_data()
        self.both_releases()
        self.assertIn("hydroxl chat", install(version="1.0.0"))
        self.assert_version("1.0.0")
        install(version="1.0.0")
        self.assert_version("1.0.0")
        self.assertIn("1.1.0", self.run_program("update", "--check"))
        self.assert_version("1.0.0")
        self.run_program("update", "--yes")
        self.assert_version("1.1.0")
        install(version="1.0.0")
        self.assert_version("1.0.0")
        install()
        self.assert_version("1.1.0")
        untouched()
        self.assertIn("are still in", install(uninstall=True))
        self.assertFalse(self.program.exists())
        self.assertFalse(self.app.exists())
        untouched()
        install(uninstall=True)  # twice does no harm

    def refusals(self, install):
        self.assertIn("published yet", install(ok=False))
        self.assertIn("There is no HydroXL 9.9.9", install(version="9.9.9", ok=False))
        self.assertIn("is not a version number", install(version="../../x", ok=False))
        package = self.both_releases()
        good = self.server.files[package]
        self.server.files[package] = good[:-1] + bytes([good[-1] ^ 1])
        self.assertIn("does not match its published checksum", install(ok=False))
        del self.server.files[package]
        self.assertIn("is missing", install(ok=False))
        self.publish("1.1.0", ARGS.fails)
        self.assertIn("does not start", install(ok=False))
        self.server.files.clear()
        self.publish("1.1.0", ARGS.new, os_name="plan9")
        self.assertIn("no package for", install(ok=False))
        self.server.close()
        self.assertIn("Check your internet connection", install(ok=False))
        self.assert_nothing_installed()


@unittest.skipIf(WINDOWS, "for macOS and Linux")
class Shell(Base):
    def setUp(self):
        super().setUp()
        (self.tmp / "tmp").mkdir()
        self.env.update(HOME=str(self.home), SHELL="/bin/zsh", TMPDIR=str(self.tmp / "tmp"), PATH="/usr/bin:/bin:/usr/sbin:/sbin")
        self.app = self.home / ".local/share/hydroxl/app"
        self.data = self.home / ".local/share/hydroxl/data"
        self.program = self.home / ".local/bin/hydroxl"
        self.script = (ROOT / "scripts/install.sh").read_text(encoding="utf-8")

    def install(self, version=None, uninstall=False, ok=True, extra=(), script=None):
        args = (["--version", version] if version else []) + (["--uninstall"] if uninstall else []) + list(extra)
        r = subprocess.run(["sh", "-s", "--", *args], input=script or self.script, env=self.env, cwd=self.tmp, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
        self.assertEqual(ok, r.returncode == 0, r.stdout)
        return r.stdout

    def test_life(self):
        self.life_of_an_installation(self.install)
        self.assertFalse(self.program.is_symlink())

    def test_refusals(self):
        self.refusals(self.install)

    def test_broken_connections(self):
        self.broken_connections(self.install)

    def test_link_survives_an_update(self):
        self.both_releases()
        self.install(version="1.0.0")
        self.run_program("update", "--yes")
        self.assertEqual(str(self.app / "hydroxl"), os.readlink(self.program))
        self.run_program("update", "--rollback")
        self.assert_version("1.0.0")

    def test_path_is_set_once(self):
        self.both_releases()
        bash_login = ".bash_profile" if sys.platform == "darwin" else ".bashrc"
        for shell, file in (("zsh", ".zshrc"), ("bash", bash_login), ("fish", ".config/fish/config.fish"), ("dash", ".profile")):
            with self.subTest(shell=shell):
                rc = self.home / file
                rc.parent.mkdir(parents=True, exist_ok=True)
                rc.write_text("# my settings\n")
                self.env["SHELL"] = "/bin/" + shell
                for _ in range(2):
                    self.assertIn("Open a new terminal", self.install())
                self.assertEqual(1, rc.read_text().count(MARK))
                if shell in ("zsh", "bash") and shutil.which(shell):
                    options = ["-l", "-i"] if sys.platform == "darwin" or shell == "zsh" else ["-i"]
                    out = subprocess.run([shell, *options, "-c", "hydroxl version"], env=self.env, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=60).stdout
                    self.assertIn('"version": "1.1.0"', out)
                self.install(uninstall=True)
                self.assertEqual("# my settings\n", rc.read_text().rstrip("\n") + "\n")
                rc.unlink()

    def test_bash_keeps_its_login_file(self):
        """A new .bash_profile would hide an existing .profile."""
        if sys.platform != "darwin":
            self.skipTest("macOS only")
        self.both_releases()
        self.env["SHELL"] = "/bin/bash"
        (self.home / ".profile").write_text("export MINE=1\n")
        self.install()
        self.assertIn(MARK, (self.home / ".profile").read_text())
        self.assertFalse((self.home / ".bash_profile").exists())

    def test_path_that_is_there_already(self):
        self.both_releases()
        self.env["PATH"] = f"{self.program.parent}:{self.env['PATH']}"
        self.assertNotIn("new terminal", self.install())
        self.assertFalse((self.home / ".zshrc").exists())

    def test_path_can_be_left_alone(self):
        self.both_releases()
        self.install(extra=["--no-path"])
        self.assertFalse((self.home / ".zshrc").exists())
        self.env["SHELL"] = "/opt/strange"
        self.assertIn("yourself", self.install())

    def test_another_program_of_that_name(self):
        self.both_releases()
        self.program.parent.mkdir(parents=True)
        self.program.write_text("#!/bin/sh\n")
        self.assertIn("was not made by this installer", self.install(ok=False))
        self.install(uninstall=True)
        self.assertEqual("#!/bin/sh\n", self.program.read_text())
        self.assertFalse(self.app.exists())

    def test_broken_download_of_the_script_runs_nothing(self):
        self.both_releases()
        whole = self.script.rstrip()
        self.assertTrue(whole.endswith('main "$@"'))
        for at in [len(whole) * i // 12 for i in range(1, 12)] + [len(whole) - 8]:
            subprocess.run(["sh"], input=whole[:at], env=self.env, cwd=self.tmp, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=60)
            self.assertEqual([], list(self.home.iterdir()), f"cut after {at} characters")
        self.assertEqual([], self.server.log)

    def test_computers_without_a_package(self):
        fake = self.tmp / "fake"
        fake.mkdir()
        self.env["PATH"] = f"{fake}:{self.env['PATH']}"

        def tool(name, text):
            (fake / name).write_text("#!/bin/sh\n" + text + "\n")
            (fake / name).chmod(0o755)

        def system(name, processor):
            tool("uname", f'[ "$1" = -m ] && echo {processor} || echo {name}')

        for name, processor, said in (("FreeBSD", "amd64", "no package for FreeBSD"), ("Linux", "riscv64", "no package for Linux on riscv64")):
            system(name, processor)
            tool("getconf", "echo glibc 2.39")
            out = self.install(ok=False)
            self.assertIn(said, out)
            self.assertIn("from source", out)
        tool("getconf", "echo glibc 2.31")
        self.assertIn("glibc 2.35 or newer", self.install(ok=False))
        tool("getconf", "exit 1")
        self.assertIn("another C library", self.install(ok=False))
        tool("getconf", "echo glibc 2.39")
        system("Linux", "x86_64")
        tool("grep", 'echo "flags : fpu sse2 avx"')
        self.assertIn("with AVX2", self.install(ok=False))
        (fake / "grep").unlink()
        system("Darwin", "arm64")
        tool("sysctl", "echo 0")
        tool("sw_vers", "echo 13.6")
        self.assertIn("macOS 14 or newer", self.install(ok=False))
        self.assertEqual([], self.server.log)


@unittest.skipUnless(WINDOWS, "for Windows")
class PowerShell(Base):
    def setUp(self):
        super().setUp()
        (self.tmp / "temp").mkdir()
        self.env.update(LOCALAPPDATA=str(self.home), TEMP=str(self.tmp / "temp"), TMP=str(self.tmp / "temp"))
        self.app = self.home / "Programs" / "HydroXL"
        self.data = self.home / "HydroXL"
        self.program = self.app / "hydroxl.exe"
        self.script = ROOT / "scripts/install.ps1"
        self.shell = "powershell"

    def powershell(self, command, ok=True):
        r = subprocess.run([self.shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command], env=self.env, cwd=str(self.tmp),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        out = r.stdout.decode("utf-8", "replace")
        self.assertEqual(ok, r.returncode == 0, out)
        return " ".join(out.split())  # messages of PowerShell are broken into lines

    def install(self, version=None, uninstall=False, ok=True, path=False):
        args = (f" -Version '{version}'" if version else "") + (" -Uninstall" if uninstall else "") + ("" if path or uninstall else " -NoPath")
        # Messages alone: PowerShell breaks the lines of an error that nobody catches.
        return self.powershell(f"try {{ & ([scriptblock]::Create((Get-Content -Raw -LiteralPath '{self.script}'))){args} }} "
                               "catch { Write-Output $_.Exception.Message; exit 1 }", ok)

    def test_life(self):
        for self.shell in filter(shutil.which, ("powershell", "pwsh")):
            with self.subTest(shell=self.shell):
                self.life_of_an_installation(self.install)

    def test_refusals(self):
        self.refusals(self.install)

    def test_broken_connections(self):
        for self.shell in filter(shutil.which, ("powershell", "pwsh")):
            with self.subTest(shell=self.shell):
                self.broken_connections(self.install, breaks=3)  # the last attempt is the one with curl

    def test_install_while_it_runs(self):
        self.both_releases()
        self.install(version="1.0.0")
        running = subprocess.Popen([str(self.program), "update"], env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            running.stdout.read(1)
            self.install()
            self.assert_version("1.1.0")
        finally:
            running.communicate(b"n\n", timeout=60)

    def test_broken_download_of_the_script_runs_nothing(self):
        self.both_releases()
        whole = self.script.read_text(encoding="utf-8").rstrip()
        self.assertTrue(whole.endswith("Install-HydroXL @args"))
        cut = self.tmp / "cut.txt"
        for at in [len(whole) * i // 5 for i in range(1, 5)] + [len(whole) - 10]:
            cut.write_text(whole[:at], encoding="utf-8")
            self.powershell(f"try {{ Get-Content -Raw -LiteralPath '{cut}' | Invoke-Expression }} catch {{ }}; exit 0")
            self.assertFalse(self.app.exists(), f"cut after {at} characters")
        self.assertEqual([], self.server.log)

    @unittest.skipUnless(os.environ.get("CI"), "changes the PATH of the user, so only in CI")
    def test_path(self):
        import winreg
        self.both_releases()
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
            def read():
                try:
                    return winreg.QueryValueEx(key, "Path")
                except FileNotFoundError:
                    return ("", winreg.REG_EXPAND_SZ)

            before = read()
            try:
                winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, r"%USERPROFILE%\mine;" + before[0])
                # As a user types it, and in the same window afterwards
                line = f"Get-Content -Raw -LiteralPath '{self.script}' | Invoke-Expression; hydroxl version"
                self.assertIn('"version": "1.1.0"', self.powershell(line))
                self.assertIn('"version": "1.1.0"', self.powershell(line))
                entries = read()[0].split(";")
                self.assertEqual(1, entries.count(str(self.app)))
                self.assertEqual(r"%USERPROFILE%\mine", entries[0], "variables in the PATH must stay variables")
                self.install(uninstall=True)
                self.assertNotIn(str(self.app), read()[0])
                self.assertTrue(read()[0].startswith(r"%USERPROFILE%\mine;"))
            finally:
                winreg.SetValueEx(key, "Path", 0, before[1], before[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("old", "new", "fails"):
        p.add_argument("--" + name, required=True)
    ARGS, rest = p.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
