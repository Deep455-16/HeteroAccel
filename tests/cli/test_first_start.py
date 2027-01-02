#!/usr/bin/env python3
"""A new installation, from the first `hydroxl chat` on.

The program is built as for a package. It gets a user folder of its own, small real models (random weights) in the places
of other programs, and a release server on 127.0.0.1. Questions are answered in a pseudo-terminal; Windows has no pty
module, so there only the tests without a terminal run.
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "cli"), str(ROOT / "tests" / "update"), str(ROOT / "scripts")]
import release_tool  # noqa: E402
from test_select import Terminal, pty  # noqa: E402
from test_update import Server  # noqa: E402

ARGS = None
WINDOWS = os.name == "nt"
MODEL = "Tiny-Chat-F32.gguf"


class Session(Terminal):
    """The program in a pseudo-terminal, with this environment and nothing else."""

    def __init__(self, env, cwd, *args):
        self.data, self.code = b"", None
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(cwd)
                os.execve(ARGS.cli, [ARGS.cli, *args], {**env, "TERM": "xterm-256color"})
            finally:
                os._exit(127)
        import fcntl
        import termios
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = Path(tempfile.mkdtemp(prefix="hydroxl model ")).resolve()
        cls.addClassCleanup(shutil.rmtree, cls.shared, True)
        subprocess.run([ARGS.fixtures, "--write", "qwen3moe", str(cls.shared / MODEL)], check=True, timeout=60)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hydroxl start ")).resolve()
        self.addCleanup(release_tool.remove_tree, self.tmp)
        self.home, self.cwd = self.tmp / "home", self.tmp / "somewhere"
        self.home.mkdir()
        self.cwd.mkdir()
        self.server = Server()
        self.addCleanup(self.server.close)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("HYDROXL_", "HF_", "HUGGINGFACE_", "XDG_"))}
        self.env.update(HOME=str(self.home), USERPROFILE=str(self.home), LOCALAPPDATA=str(self.home / "AppData"), HYDROXL_UPDATE_URL_FOR_TESTS=self.server.url)
        self.data = self.home / "AppData" / "HydroXL" if WINDOWS else self.home / ".local/share/hydroxl/data"
        self.config = self.data / ".hydroxl" / "config.toml"

    def model(self, folder):
        """Puts the model there, as another program would have."""
        to = self.home / folder / MODEL
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.shared / MODEL, to)
        return to

    def run_cli(self, *args, ok=True):
        r = subprocess.run([ARGS.cli, *map(str, args)], env=self.env, cwd=str(self.cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=120)
        out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
        self.assertEqual(ok, r.returncode == 0, out + err)
        return out, err

    def setting(self, key):
        return re.search(rf"^{key} = (.*)$", self.config.read_text(encoding="utf-8"), re.M).group(1)

    def settings(self, text):
        self.config.parent.mkdir(parents=True)
        self.config.write_text(text, encoding="utf-8")

    BENCH = "[benchmark]\ncontext_length = 128\nmax_tokens = 4\nwarmup_runs = 0\nmeasured_runs = 1\n"


class WithoutTerminal(Base):
    def test_nothing_is_asked_or_added(self):
        self.model(".lmstudio/models/a/b")
        out, err = self.run_cli("chat", ok=False)
        self.assertNotIn("[Y/n]", out + err)
        self.assertIn("no GGUF models are installed in " + str(self.data / "models"), err)
        self.assertIn("huggingface.co/Qwen/Qwen3-0.6B-GGUF", err)
        self.assertIn("hydroxl models scan", err)
        self.assertNotIn("./hydroxl", err)
        self.assertEqual("[]", self.setting("external_directories"))
        self.assertEqual("true", self.setting("ask_to_search"), "the first start in a terminal will ask")
        out, _ = self.run_cli("models", "scan", "--json")
        self.assertNotIn(MODEL, out)
        self.assertEqual([], self.server.log, "no lookup without a terminal")

    def test_path_to_a_model(self):
        path = self.model("anywhere else")
        self.settings('[runtime]\ndefault_backend = "cpu"\n' + self.BENCH)
        out, _ = self.run_cli("bench", path)
        self.assertIn(MODEL, out)
        reports = list((self.data / "docs" / "benchmarks").glob("*.json")) + list((self.data / "benchmarks").glob("*.json"))
        self.assertEqual(1, len(reports))

    def test_settings_of_the_current_folder(self):
        mine = self.cwd / ".hydroxl" / "config.toml"
        mine.parent.mkdir()
        mine.write_text('[model]\ndirectories = ["my models"]\n')
        _, err = self.run_cli("chat", ok=False)
        self.assertIn(str(self.cwd / "my models"), err)
        self.assertFalse(self.data.exists())

    def test_missing_backend(self):
        """The settings name CUDA, which needs a GPU of NVIDIA."""
        if "cuda" in self.run_cli("devices", "--backends", "--json")[0].lower() and shutil.which("nvidia-smi"):
            self.skipTest("this computer has CUDA")
        shutil.rmtree(self.data)
        path = self.model("x")
        self.settings('[runtime]\ndefault_backend = "cuda"\n' + self.BENCH)
        out, err = self.run_cli("bench", path)
        self.assertIn("Using the CPU instead", err)
        self.assertRegex(out, r"Backend +: CPU \(cuda in the settings does not exist here\)")
        out, err = self.run_cli("bench", path, "--json")
        report = json.loads(out)
        self.assertEqual(("hydroxl_cpu", "cuda"), (report["results"][0]["backend"], report["configured_backend_missing"]))
        # --standard reads up to 1,024 tokens, more than the small model says it can: 128, as a 32-bit number in its header
        key = b"qwen3moe.context_length" + struct.pack("<I", 4)
        header = Path(path).read_bytes()
        self.assertEqual(1, header.count(key + struct.pack("<I", 128)))
        Path(path).write_bytes(header.replace(key + struct.pack("<I", 128), key + struct.pack("<I", 2048)))
        out, err = self.run_cli("bench", path, "--standard", "--runs", "1")
        self.assertIn("Using the CPU instead", err)
        self.assertIn("on hydroxl_cpu", out)
        saved = [json.loads(f.read_text()) for f in self.data.rglob("hydroxl_standard_*.json")]
        self.assertEqual([("hydroxl_cpu", "cuda")], [(r["backend"], r["configured_backend_missing"]) for r in saved])
        # A backend that was asked for is never replaced.
        for command in ("bench", "chat"):
            out, err = self.run_cli(command, path, "--backend", "cuda", ok=False)
            self.assertNotIn("instead", out + err)
            self.assertNotIn("tok/s", out)
        self.assertEqual('"cuda"', self.setting("default_backend"), "the setting itself is not changed")


@unittest.skipIf(pty is None, "needs a pseudo-terminal")
class InTerminal(Base):
    def open(self, *args):
        return Session(self.env, self.cwd, *args)

    def release(self, version):
        info = {"os": release_tool.host_platform()[0], "arch": release_tool.host_platform()[1], "file": "x.tar.gz", "size": 1, "installed_size": 1,
                "sha256": "0" * 64}
        manifest = release_tool.manifest(version, "stable", "abc", "", [info], "2027-01-01")
        self.server.files["/releases/latest/download/manifest.json"] = manifest
        if release_tool.can_sign():
            key = self.tmp / f"{version}.key"
            self.env["HYDROXL_UPDATE_KEY_FOR_TESTS"] = release_tool.keygen(key)
            self.server.files["/releases/latest/download/manifest.json.sig"] = release_tool.sign(manifest, key)
        else:  # an OpenSSL without Ed25519
            self.env["HYDROXL_UPDATE_KEY_FOR_TESTS"] = "none"

    def leave(self, t):
        t.wait("You: ")
        t.send(b"/exit\n")
        self.assertEqual(0, t.finish()[0])

    def test_first_chat_then_bench(self):
        model = self.model(".lmstudio/models/publisher/Tiny")
        self.model("Downloads")
        before = model.read_bytes()
        t = self.open("chat")
        text = t.send(b"", "Downloads folder too?")
        self.assertIn("already on this computer", text)
        self.assertNotIn(MODEL, text)
        text = t.send(b"n\n", "Use these from where they are?")
        self.assertIn("LM Studio: 1 GGUF model in", text)
        self.assertNotIn("Downloads:", text)
        t.send(b"y\n")
        t.menu("HYDROXL MODEL SELECTOR", "Tiny-Chat")
        t.send(b"\r")
        self.leave(t)
        self.assertEqual(json.dumps([str(self.home / ".lmstudio/models")]), self.setting("external_directories"))
        self.assertIn(self.setting("default_backend"), ('"metal"', '"cpu"'))
        self.assertEqual(before, model.read_bytes())
        # Never again
        t = self.open("chat")
        self.assertNotIn("Downloads", t.menu("HYDROXL MODEL SELECTOR"))
        t.send(b"\x1b")
        self.assertNotIn("[y/N]", t.finish()[1])
        # The same model for a benchmark
        t = self.open("bench", "tiny", "--backend", "cpu", "--max-tokens", "4", "--runs", "1", "--n-ctx", "128")
        code, text = t.finish()
        self.assertEqual(0, code, text)
        self.assertEqual(1, len(list((self.data / "benchmarks").glob("hydroxl_bench_*.json"))))

    def test_no_model_anywhere(self):
        t = self.open("chat")
        self.assertIn("has no model yet", t.wait("Downloads folder too?"))
        t.send(b"n\n")
        code, text = t.finish()
        self.assertEqual(1, code)
        self.assertIn("Qwen3-0.6B-Q8_0.gguf", text)

    def test_scan_repeats_the_search(self):
        self.settings('# mine\n[runtime]\ndefault_backend = "cpu"\n')
        self.model("Downloads")
        t = self.open("models", "scan")
        t.wait("Downloads folder too?")
        t.send(b"y\n", "Use these from where they are?")
        t.send(b"y\n")
        code, text = t.finish()
        self.assertEqual(0, code)
        self.assertIn(MODEL, text)
        self.assertEqual(json.dumps([str(self.home / "Downloads")]), self.setting("external_directories"))
        self.assertTrue(self.config.read_text().startswith("# mine\n"))
        self.model("my own")
        t = self.open("models", "scan", "~/my own")
        t.wait("This folder")
        t.send(b"\n")
        self.assertEqual(0, t.finish()[0])
        self.assertIn(str(self.home / "my own"), self.setting("external_directories"))

    def test_downloads_without_access(self):
        self.settings('[runtime]\ndefault_backend = "cpu"\n')
        self.model("Downloads")
        (self.home / "Downloads").chmod(0)
        self.addCleanup((self.home / "Downloads").chmod, 0o700)
        t = self.open("models", "scan")
        t.wait("Downloads folder too?")
        t.send(b"y\n")
        code, text = t.finish()
        self.assertEqual(0, code, text)
        if os.getuid() != 0:
            self.assertIn("no GGUF models in", text)

    def test_no_notice_of_a_release_signed_by_others(self):
        path = self.model("x")
        self.settings('[runtime]\ndefault_backend = "cpu"\n')
        self.release("99.0.0")
        self.env.pop("HYDROXL_UPDATE_KEY_FOR_TESTS")  # leaves the real keys in the program
        signature = "/releases/latest/download/manifest.json.sig"
        self.server.files.setdefault(signature, b"0" * 128)
        t = self.open("chat", str(path))
        t.wait("You: ")
        for _ in range(100):
            if signature in self.server.log:
                break
            time.sleep(0.05)
        self.assertIn(signature, self.server.log)
        time.sleep(0.5)
        t.send(b"/version\n")
        self.leave(t)
        self.assertNotIn("99.0.0", t.text())

    def test_notice(self):
        path = self.model("x")
        self.settings('[runtime]\ndefault_backend = "cpu"\n')
        self.release("99.0.0")
        line = "HydroXL 99.0.0 is available. Run: hydroxl update"
        for start in range(2):  # from the server, then from what it remembers
            t = self.open("chat", str(path))
            t.wait("You: ")
            for _ in range(100):
                if line in t.text():
                    break
                t.send(b"/version\n")
                t.wait("You: ")
                time.sleep(0.05)
            self.assertIn(line, t.text())
            self.leave(t)
            self.assertEqual(1, self.server.log.count("/releases/latest/download/manifest.json"), f"start {start}")
        for name, off in (("setting", lambda: self.config.write_text(self.config.read_text() + "[updates]\ncheck = false\n")),
                          ("variable", lambda: self.env.update(HYDROXL_NO_UPDATE_CHECK="1"))):
            with self.subTest(name=name):
                saved = self.config.read_text()
                off()
                t = self.open("chat", str(path))
                self.assertNotIn("is available", t.wait("You: "))
                self.leave(t)
                self.config.write_text(saved)

    def test_chat_without_internet(self):
        path = self.model("x")
        self.settings('[runtime]\ndefault_backend = "cpu"\n')
        self.server.close()
        t = self.open("chat", str(path))
        t.wait("You: ")
        t.send(b"/exit\n")
        start = time.monotonic()
        code, text = t.finish()
        self.assertEqual(0, code)
        self.assertLess(time.monotonic() - start, 3)
        for word in ("curl", "rror", "release server"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cli", required=True)
    p.add_argument("--fixtures", required=True)
    ARGS, rest = p.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
