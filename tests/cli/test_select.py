#!/usr/bin/env python3
"""Integration tests for choosing a model in `hydroxl bench` and `hydroxl chat`.

The real program runs in a pseudo-terminal and loads small but real models (random weights) on the CPU backend. What
was loaded is taken from what the engine reports, never from what was asked for. On Windows, which has no pty module,
only the tests that need no terminal run.
"""
import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

try:
    import fcntl
    import pty
    import select
    import termios
except ImportError:
    pty = None

ARGS = None
QWEN = "Qwen_Qwen3-30B-A3B-F32.gguf"
CODER = "Qwen_Qwen3-Coder-Next-F32-00001-of-00002.gguf"
UP, DOWN, ENTER, ESC = b"\x1b[A", b"\x1b[B", b"\r", b"\x1b"
LIST, FORM = "HYDROXL MODEL SELECTOR", "HYDROXL BENCHMARK CONFIGURATION"
CONTROL = re.compile(r"\x1b\[[?\d;]*[A-Za-z]")


def write_root(root):
    """A HydroXL folder with two models, one of them split, and a file that is no model."""
    for args in (["qwen3moe", root / "models/Qwen3-30B-A3B" / QWEN],
                 ["qwen3next", root / "models/coder" / CODER.replace("-00001-of-00002.gguf", ""), "2"]):
        Path(args[1]).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ARGS.fixtures, "--write", *map(str, args)], check=True, timeout=60)
    (root / "models/broken.gguf").write_bytes(b"this is not a model")
    (root / ".hydroxl").mkdir()
    (root / ".hydroxl/config.toml").write_text(
        f'[model]\ndefault_path = "models/Qwen3-30B-A3B/{QWEN}"\ndirectories = ["models"]\n'
        '[runtime]\ndefault_backend = "cpu"\ncontext_length = 128\n'
        "[benchmark]\ncontext_length = 128\nmax_tokens = 6\nwarmup_runs = 0\nmeasured_runs = 2\n", encoding="utf-8")


class Terminal:
    """A program in a pseudo-terminal."""

    def __init__(self, root, *args, term="xterm-256color", rows=40, columns=120, program=None):
        self.data, self.code = b"", None
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(root)
                os.environ.update(HYDROXL_ROOT=str(root), TERM=term)
                program = program or [ARGS.cli]
                os.execv(program[0], [*program, *args])
            finally:
                os._exit(127)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))

    def text(self):
        return CONTROL.sub("", self.data.decode("utf-8", "replace")).replace("\r", "")

    def pump(self, seconds):
        """Reads for a moment; False when the program has closed the terminal."""
        if not select.select([self.fd], [], [], seconds)[0]:
            return True
        try:
            d = os.read(self.fd, 65536)
        except OSError:
            return False
        self.data += d
        return bool(d)

    def wait(self, text, seconds=60):
        """Waits until the text has appeared, and returns everything so far."""
        end = time.monotonic() + seconds
        while text not in self.text():
            if not self.pump(0.1) or time.monotonic() > end:
                raise AssertionError(f"'{text}' did not appear in:\n{self.text()}")
        return self.text()

    def screen(self):
        """The newest completely drawn menu."""
        frames = re.findall(rb"\x1b\[H(.*?)\x1b\[J", self.data, re.S)
        return CONTROL.sub("", frames[-1].decode("utf-8", "replace")).replace("\r", "") if frames else ""

    def menu(self, *texts, seconds=60):
        """Waits until the menu shows all the texts."""
        end = time.monotonic() + seconds
        while not all(t in self.screen() for t in texts):
            if not self.pump(0.1) or time.monotonic() > end:
                raise AssertionError(f"{texts} did not appear in:\n{self.text()}")
        return self.screen()

    def send(self, data, then=None):
        """Sends input; `then` must appear in what follows."""
        self.data = b""
        os.write(self.fd, data)
        return self.wait(then) if then else None

    def click(self, text, column=4):
        """Presses and releases the left button on the line of the menu that shows `text`."""
        row = next(i for i, line in enumerate(self.screen().split("\n"), 1) if text in line)
        self.send(f"\x1b[<0;{column};{row}M\x1b[<0;{column};{row}m".encode())

    def finish(self, seconds=60):
        end = time.monotonic() + seconds
        while self.pump(0.1):
            if time.monotonic() > end:
                os.kill(self.pid, signal.SIGKILL)
                raise AssertionError(f"still running:\n{self.text()}")
        status = os.waitpid(self.pid, 0)[1]
        os.close(self.fd)
        self.code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
        return self.code, self.text()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="hydroxl select ")).resolve()  # the space is deliberate
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls.template = cls.tmp / "template"
        write_root(cls.template)

    def setUp(self):
        self.root = self.tmp / self.id().rsplit(".", 1)[1]
        shutil.copytree(self.template, self.root)
        self.qwen = self.root / "models/Qwen3-30B-A3B" / QWEN
        self.coder = self.root / "models/coder" / CODER

    def run_cli(self, *args, typed=""):
        p = subprocess.run([ARGS.cli, *map(str, args)], cwd=self.root, env={**os.environ, "HYDROXL_ROOT": str(self.root)}, input=typed.encode(),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    def reports(self, kind="bench"):
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.root / "docs/benchmarks").glob(f"hydroxl_{kind}_*.json"))]

    def assert_measured(self, text, file, architecture):
        """Exactly one benchmark ran, and the engine had loaded this file."""
        self.assertIn("Loaded file      : " + file, text)
        self.assertEqual(1, text.count("HYDROXL BENCHMARK RESULTS"))
        reports = self.reports()
        self.assertEqual(1, len(reports))
        (result,) = reports[0]["results"]
        self.assertEqual((file, architecture, "hydroxl_cpu"), (result["loaded_model"], result["architecture"], result["backend"]))
        self.assertGreater(result["decode_tps_median"], 0)
        self.assertEqual(1, len(list((self.root / ".hydroxl/logs").glob("bench_*.log"))))
        return result

    def assert_nothing_ran(self, text):
        for word in ("Loading", "Loaded", "RESULTS"):
            self.assertNotIn(word, text)
        self.assertEqual([], self.reports())
        self.assertEqual([], list(self.root.glob(".hydroxl/logs/*")))


@unittest.skipIf(pty is None, "needs a pseudo-terminal")
class InTerminal(Base):
    def open(self, *args, **options):
        t = Terminal(self.root, *args, **options)
        t.menu(LIST)
        return t

    def key(self, t, data, *shown):
        t.send(data)
        return t.menu(*shown)

    def leave_chat(self, t):
        t.wait("You: ")
        t.send(b"/exit\n")
        self.assertEqual(0, t.finish()[0])

    def test_bench_shows_every_model_once(self):
        t = self.open("bench")
        text = t.screen()
        for line in ("1. Qwen3-30B-A3B", "2. Qwen3-Coder-Next", "Architecture: qwen3moe", "Architecture: qwen3next", "in 2 files", "3. broken", "Cannot be used: "):
            self.assertEqual(1, text.count(line), line)
        self.assertNotIn("-of-00002", text)
        t.send(ESC)
        code, text = t.finish()
        self.assertEqual(130, code)
        self.assertIn("No model was loaded", text)
        self.assert_nothing_ran(text)

    def test_arrow_keys_select_coder_next(self):
        t = self.open("bench")
        self.key(t, DOWN, "\u203a 2. Qwen3-Coder-Next")
        self.assertRegex(self.key(t, ENTER, FORM), r"Selected model: +Qwen3-Coder-Next")
        t.send(ENTER)
        code, text = t.finish()
        self.assertEqual(0, code, text)
        self.assertEqual(2, self.assert_measured(text, CODER, "qwen3next")["loaded_files"])

    def test_number_selects_qwen3_30b(self):
        t = self.open("bench")
        self.key(t, b"2", "\u203a 2.")
        self.key(t, b"1", "\u203a 1.")
        self.key(t, ENTER, FORM)
        t.send(ENTER)
        code, text = t.finish()
        self.assertEqual(0, code, text)
        self.assert_measured(text, QWEN, "qwen3moe")

    def test_mouse_selects_changes_and_starts(self):
        t = self.open("bench")
        t.click("2. Qwen3-Coder-Next")
        runs = next(line for line in t.menu(FORM, "\u2039 2 \u203a").split("\n") if "Runs:" in line)
        t.click("Runs:", column=runs.index("\u203a") + 1)
        t.menu("\u2039 3 \u203a")
        t.click("Start benchmark")
        code, text = t.finish()
        self.assertEqual(0, code, text)
        self.assert_measured(text, CODER, "qwen3next")
        self.assertEqual(3, self.reports()[0]["measured_runs"])

    def test_settings_are_used(self):
        t = self.open("bench", "--runs", "1")
        self.key(t, ENTER, FORM)
        self.key(t, UP + UP, "\u203a Generated tokens:")
        self.key(t, b"4", "\u2039 4_")
        t.send(ENTER)
        code, text = t.finish()
        self.assertEqual(0, code, text)
        self.assertEqual((4, 1), (self.reports()[0]["max_tokens"], self.reports()[0]["measured_runs"]))

    def test_cancelling_starts_nothing(self):
        for command, key in (("bench", ESC), ("bench", b"\x03"), ("bench", b"q"), ("chat", ESC), ("chat", b"\x04")):
            for settings in ((False, True) if command == "bench" else (False,)):
                with self.subTest(command=command, key=key, settings=settings):
                    t = self.open(command)
                    if settings:
                        self.key(t, ENTER, FORM)
                    t.send(key)
                    code, text = t.finish()
                    self.assertEqual(130, code)
                    self.assert_nothing_ran(text)

    def test_unusable_model_cannot_be_selected(self):
        t = self.open("bench")
        self.key(t, b"3", "\u203a 3. broken")
        self.key(t, ENTER, LIST, "broken cannot be used")
        t.send(ESC)
        self.assertEqual(130, t.finish()[0])

    def test_named_model_skips_the_list(self):
        for wanted, file, architecture in (("Qwen3-30B-A3B", QWEN, "qwen3moe"), ("coder-next", CODER, "qwen3next"), (str(self.coder), CODER, "qwen3next")):
            with self.subTest(wanted=wanted):
                shutil.rmtree(self.root / "docs", True)
                shutil.rmtree(self.root / ".hydroxl/logs", True)
                code, text = Terminal(self.root, "bench", wanted).finish()
                self.assertEqual(0, code, text)
                self.assertNotIn(LIST, text)
                self.assert_measured(text, file, architecture)

    def test_ambiguous_name_shows_only_the_matches(self):
        shutil.copy(self.qwen, self.root / "models/Llama-9B-F32.gguf")
        t = self.open("bench", "qwen3")
        self.assertIn("2. Qwen3-Coder-Next", t.screen())
        self.assertNotIn("Llama", t.screen())
        t.send(ESC)
        self.assertEqual(130, t.finish()[0])

    def test_chat_loads_the_selected_model(self):
        t = self.open("chat")
        self.key(t, DOWN, "\u203a 2.")
        t.send(ENTER)
        self.assertRegex(t.wait("You: "), r"Model: +Qwen3-Coder-Next")
        self.assertIn(CODER, t.send(b"/info\n", "Sampling"))
        t.wait("You: ")
        t.send(b"/model switch nonsense\n", "No installed model is called 'nonsense'")
        t.wait("You: ")
        t.send(b"/model switch\n")
        t.menu(LIST)
        self.key(t, b"1", "\u203a 1.")
        t.send(ENTER, "Switched model to Qwen3-30B-A3B")
        t.wait("You: ")
        self.assertIn(QWEN, t.send(b"/info\n", "Sampling"))
        self.leave_chat(t)

    def test_chat_with_a_name(self):
        t = Terminal(self.root, "chat", "coder-next")
        self.assertNotIn(LIST, t.wait("You: "))
        self.assertIn(CODER, t.send(b"/info\n", "Sampling"))
        self.leave_chat(t)

    def test_terminal_is_given_back(self):
        shell = ["/bin/sh", "-c", '"$0" bench; echo "code=$?"; stty -a', ARGS.cli]
        for how, code in (("key", 130), ("signal", 128 + signal.SIGTERM)):
            with self.subTest(how=how):
                t = self.open(program=shell)
                if how == "key":
                    os.write(t.fd, ESC)
                else:
                    child = subprocess.run(["pgrep", "-P", str(t.pid)], stdout=subprocess.PIPE, check=True).stdout.split()
                    os.kill(int(child[0]), signal.SIGTERM)
                text = t.finish()[1]
                self.assertIn(f"code={code}", text)
                settings = text[text.index("code="):].replace(";", " ").split()
                for name in ("echo", "icanon", "isig"):
                    self.assertIn(name, settings)
                self.assertGreater(t.data.rfind(b"\x1b[?1049l"), t.data.rfind(b"\x1b[?1049h"))
                self.assertGreater(t.data.rfind(b"\x1b[?1000l"), t.data.rfind(b"\x1b[?1000h"))

    def test_simple_terminal_asks_for_a_number(self):
        t = Terminal(self.root, "chat", term="dumb")
        t.wait("empty to cancel")
        t.send(b"7\n", "empty to cancel")
        t.send(b"2\n", "You: ")
        self.assertIn(CODER, t.send(b"/info\n", "Sampling"))
        self.leave_chat(t)


class WithoutTerminal(Base):
    def test_nothing_is_assumed(self):
        for command in ("bench", "chat"):
            code, out, err = self.run_cli(command)
            self.assertEqual(1, code)
            self.assertIn("no model was named", err)
            self.assertIn("Qwen3-Coder-Next", err)
            self.assert_nothing_ran(out + err)

    def test_wrong_names_are_not_replaced(self):
        for wanted in ("qwen3-4b", "qwen3-3", "qwen3", self.root / "models" / QWEN, self.root / "elsewhere" / QWEN, self.root / "models/broken.gguf"):
            with self.subTest(wanted=wanted):
                code, out, err = self.run_cli("bench", wanted)
                self.assertEqual(1, code)
                self.assert_nothing_ran(out + err)

    def test_paths(self):
        second = str(self.coder).replace("00001-of", "00002-of")
        for wanted, file, architecture in ((self.qwen, QWEN, "qwen3moe"), (self.coder.relative_to(self.root), CODER, "qwen3next"), (second, CODER, "qwen3next"),
                                           ("models/coder", CODER, "qwen3next")):
            with self.subTest(wanted=wanted):
                shutil.rmtree(self.root / "docs", True)
                shutil.rmtree(self.root / ".hydroxl/logs", True)
                code, out, err = self.run_cli("bench", wanted)
                self.assertEqual(0, code, err)
                self.assert_measured(out, file, architecture)

    def test_every_part_is_needed(self):
        Path(str(self.coder).replace("00001-of", "00002-of")).unlink()
        code, out, err = self.run_cli("bench", "coder-next")
        self.assertEqual(1, code)
        self.assertIn("Missing GGUF shard", err)
        self.assert_nothing_ran(out + err)

    def test_backend_is_never_replaced(self):
        # Gated DeltaNet models have no Vulkan graph, on any machine.
        code, out, err = self.run_cli("bench", "coder-next", "--backend", "vulkan")
        self.assertEqual(1, code)
        self.assertIn("does not run on Vulkan", err)
        self.assert_nothing_ran(out + err)

    def test_all(self):
        code, out, err = self.run_cli("bench", "--all")
        self.assertEqual(0, code, out + err)
        self.assertIn("Skipped: ", out)
        self.assertIn("2 measured, 1 skipped, 0 failed", out)
        self.assertEqual([QWEN, CODER], [r["results"][0]["loaded_model"] for r in self.reports()])
        (comparison,) = self.reports("comparison")
        self.assertEqual(["MEASURED", "MEASURED", "SKIPPED"], [m["status"] for m in comparison["models"]])
        for m, file in zip(comparison["models"], (QWEN, CODER)):
            self.assertEqual((file, file), (m["file"], m["result"]["loaded_model"]))
        self.assertTrue(comparison["models"][2]["reason"])

    def test_json(self):
        copy = self.root / "my report.json"
        code, out, err = self.run_cli("bench", "coder-next", "--json", "--json-file", copy)
        self.assertEqual(0, code, err)
        self.assertEqual(CODER, json.loads(out)["results"][0]["loaded_model"])
        self.assertEqual(json.loads(out), json.loads(copy.read_text(encoding="utf-8")))
        code, out, err = self.run_cli("bench", "--all", "--json")
        self.assertEqual(0, code, err)
        self.assertEqual(3, len(json.loads(out)["models"]))

    def answers(self, *args, typed):
        """What `hydroxl chat` prints for each message, and the status it reports for it. In the vocabulary of the small
        models the instructions alone have about 500 tokens, so they get more context than they were made for."""
        for path, key in ((self.qwen, b"qwen3moe.context_length"), (self.coder, b"qwen3next.context_length")):
            data = path.read_bytes()
            at = data.index(key) + len(key) + 4  # after the type
            path.write_bytes(data[:at] + struct.pack("<I", 1024) + data[at + 4:])
        messages = "".join(f"{m}\n/context\n" for m in typed)
        code, out, err = self.run_cli("chat", *args, "--n-ctx", 1024, typed=messages + "/exit\n")
        self.assertEqual(0, code, out + err)
        parts = re.split(r"Last answer   : (\w+), (\d+) tokens", CONTROL.sub("", out))
        self.assertEqual(3 * len(typed) + 1, len(parts), out)
        return [(parts[i], parts[i + 1], int(parts[i + 2])) for i in range(0, len(parts) - 1, 3)]

    def test_an_answer_ends_by_itself_or_says_why(self):
        ENDINGS = {"COMPLETED_EOS": None, "CONTEXT_EXHAUSTED": "[incomplete: the context of 1024 tokens is full", "REPETITION_STOPPED": "[incomplete: stopped because "}
        for model in ("qwen3-30b", "coder-next"):
            for text, status, tokens in self.answers(model, typed=["hello", "world", "hello world"]):
                with self.subTest(model=model, status=status):
                    self.assertIn(status, ENDINGS)
                    self.assertIn("unlimited, up to the context window", text)
                    self.assertNotIn("limit of", text)
                    if ENDINGS[status]:
                        self.assertIn(ENDINGS[status], text)
                    else:
                        self.assertNotIn("incomplete", text)

    def test_a_limit_is_kept_and_named(self):
        for limit in (3, 5):
            for text, status, tokens in self.answers("coder-next", "--max-tokens", limit, typed=["hello", "world"]):
                self.assertEqual(("USER_TOKEN_LIMIT_REACHED", limit), (status, tokens))
                self.assertIn(f"[incomplete: your limit of {limit} tokens is reached", text)
        config = self.root / ".hydroxl/config.toml"
        config.write_text(config.read_text(encoding="utf-8").replace("[runtime]", "[runtime]\nmax_tokens = 4"), encoding="utf-8")
        self.assertEqual(4, self.answers("coder-next", typed=["hello"])[0][2])
        self.assertGreater(self.answers("coder-next", "--max-tokens", "unlimited", typed=["hello"])[0][2], 4)

    def test_a_message_that_does_not_fit_is_not_sent(self):
        long, short = self.answers("coder-next", typed=["hello " * 300, "hello"])
        self.assertEqual(("CONTEXT_EXHAUSTED", 0), long[1:])
        self.assertIn("[not sent: ", long[0])
        self.assertNotIn("[not sent: ", short[0])
        self.assertGreater(short[2], 0)

    def test_bench_needs_a_number(self):
        code, out, err = self.run_cli("bench", "coder-next", "--max-tokens", "unlimited")
        self.assertNotEqual(0, code)
        self.assertIn("fixed amount of work", out + err)
        self.assert_nothing_ran(out + err)

    def test_scan_lists_a_split_model_once(self):
        code, out, _ = self.run_cli("models", "scan", "--json")
        self.assertEqual(0, code)
        self.assertEqual(sorted([QWEN, CODER, "broken.gguf"]), sorted(m["filename"] for m in json.loads(out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cli", required=True)
    p.add_argument("--fixtures", required=True)
    ARGS, rest = p.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
