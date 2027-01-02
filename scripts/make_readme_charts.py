#!/usr/bin/env python3
"""Draws the benchmark images and writes the benchmark tables, from the records in docs/benchmarks/.

    python3 scripts/make_readme_charts.py            write docs/assets/bench-*.svg and the tables
    python3 scripts/make_readme_charts.py --check    write nothing; fail if something no longer matches the records

No speed is typed in here. For every model and backend the newest `hydroxl_standard_*.json` counts, and for llama.cpp
`llama_cpp_reference.json`. A GPU is compared with a GPU only, a CPU with a CPU only.

Tables go between `<!-- NAME:begin -->` and `<!-- NAME:end -->` in README.md and docs/benchmarks/README.md.
"""
import argparse
import json
import re
import sys
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "docs" / "benchmarks"
ASSETS = ROOT / "docs" / "assets"
TESTS = ("pp32", "pp128", "pp512", "pp1024", "tg128")
TEST_NAMES = {"pp32": "Reading 32 tokens", "pp128": "Reading 128 tokens", "pp512": "Reading 512 tokens",
              "pp1024": "Reading 1,024 tokens", "tg128": "Writing 128 tokens"}
BIG, HUGE = "Qwen_Qwen3-30B-A3B-IQ4_XS.gguf", "Qwen_Qwen3-Coder-Next-Q4_1-00001-of-00002.gguf"
REFERENCE = "llama_cpp_reference.json"
INTEL = "p29_after_i5-1235U_IrisXe.json"
MONTHS = "January February March April May June July August September October November December".split()


class Result:
    def __init__(self, tests, day, runs, source):
        self.tests, self.day, self.runs, self.source = tests, day, runs, source


class Records:
    """All results: `ours` and `theirs` by (model file, "metal" or "cpu")."""

    def __init__(self):
        info = load("models.json")
        self.models, self.machines = info["models"], info["machines"]
        self.ours, self.theirs = {}, {}
        for path in sorted(BENCH.glob("hydroxl_standard_*.json")):     # the names contain the time: the newest is last
            r = json.loads(path.read_text(encoding="utf-8"))
            if r["machine"] not in self.machines:
                continue        # new hardware needs an entry in models.json, and images of its own
            t = r["timestamp"]
            self.ours[r["model_name"], r["backend"].replace("hydroxl_", "")] = Result(
                {x["test"]: x["tps_mean"] for x in r["tests"]}, date(int(t[:4]), int(t[4:6]), int(t[6:8])), r["runs"], path.name)
        for r in load(REFERENCE)["references"]:
            if r["machine"] in self.machines:
                self.theirs[r["model"], r["backend"]] = Result(r["tests"], date.fromisoformat(r["date"]), r["runs"], REFERENCE)
        known = {m["file"] for m in self.models}
        for file, _ in list(self.ours) + list(self.theirs):
            if file not in known:
                sys.exit(f"{file} has a result but no entry in docs/benchmarks/models.json")
        machine, = self.machines.values()
        self.device, self.system = machine["device"], machine["system"]

    def measured(self):
        """The models with a result of `bench --standard`, in the order of models.json."""
        return [m for m in self.models if (m["file"], "metal") in self.ours or (m["file"], "cpu") in self.ours]


def load(name):
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


# --- numbers and words

def speed(v):
    """Whole numbers from 100 on, one decimal below; a 5 is rounded up."""
    return f"{Decimal(str(v)).quantize(Decimal(1) if v >= 99.95 else Decimal('0.1'), ROUND_HALF_UP):,}"


def times(ours, theirs):
    return f"{ours / theirs:.2f}×"


def size(model):
    gib = model["bytes"] / 2**30
    return f"{gib:.1f} GiB" if gib >= 1 else f"{model['bytes'] / 2**20:.0f} MiB"


def title(model):
    return f"{model['name']} {model['format']}"


def days(results):
    """1 January 2027 / 1 and 2 January 2027"""
    d = sorted({r.day for r in results})
    parts = [f"{x.day}" if i + 1 < len(d) and (x.month, x.year) == (d[i + 1].month, d[i + 1].year)
             else f"{x.day} {MONTHS[x.month - 1]} {x.year}" for i, x in enumerate(d)]
    return " and ".join([", ".join(parts[:-1])] * (len(parts) > 1) + parts[-1:])


def runs(results):
    n = sorted({r.runs for r in results})
    return " or ".join(map(str, n)) + " runs"


# --- images

WIDTH, MARGIN, BAR, GAP = 600, 20, 19, 3
STYLE = """
  .card { fill: #ffffff; stroke: #d8dee4 }
  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif; fill: #1f2328 }
  .title { font-size: 22px; font-weight: 600 }
  .group { font-size: 17px; font-weight: 600 }
  .value { font-size: 16px; font-variant-numeric: tabular-nums }
  .times { font-size: 17px; font-weight: 600; text-anchor: end; font-variant-numeric: tabular-nums }
  .soft { font-size: 15px; fill: #59636e }
  .end { text-anchor: end }
  .axis { stroke: #b7bec6; stroke-width: 1 }
  .ours { fill: #1f6fd1 }
  .theirs { fill: #909090 }
  @media (prefers-color-scheme: dark) {
    .card { fill: #191919; stroke: #3d444d }
    text { fill: #f0f0f0 }
    .soft { fill: #a8b0b8 }
    .axis { stroke: #565d66 }
    .ours { fill: #4a9bf5 }
    .theirs { fill: #767676 }
  }
"""


def wrap(text, limit=76):
    lines = [""]
    for word in text.split(" "):
        if lines[-1] and len(lines[-1]) + 1 + len(word) > limit:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return lines


def chart(heading, subtitle, groups, notes, label_width, description):
    """Horizontal bars from zero.

    groups: (name, [(label, "ours" or "theirs", speed or None, text if there is no speed)], (row, row) to compare or None)
    """
    x0 = MARGIN + label_width
    longest = WIDTH - MARGIN - 64 - 70 - x0      # room for the speed-up and for the number behind the bar
    top = max(v for _, bars, _ in groups for _, _, v, _ in bars if v is not None)
    out, y = [], 40
    out.append(f'<text class="title" x="{MARGIN}" y="{y}">{escape(heading)}</text>')
    for line in wrap(subtitle):
        y += 22
        out.append(f'<text class="soft" x="{MARGIN}" y="{y}">{escape(line)}</text>')
    y += 30
    for i, (name, bars, compare) in enumerate(groups):
        out.append(f'<text class="group" x="{MARGIN}" y="{y + 6}">{escape(name)}</text>')
        if i == 0:
            out.append(f'<text class="soft end" x="{WIDTH - MARGIN}" y="{y + 6}">speed-up</text>')
        y += 16
        start = y
        for label, kind, value, text in bars:
            middle = y + BAR / 2 + 5.5
            out.append(f'<text class="soft" x="{MARGIN}" y="{middle}">{escape(label)}</text>')
            if value is None:
                out.append(f'<text class="soft" x="{x0 + 8}" y="{middle}">{escape(text)}</text>')
            else:
                w = max(value / top * longest, 2)
                r = min(4, w / 2)
                out.append(f'<path class="{kind}" d="M{x0} {y}h{w - r:.1f}a{r:g} {r:g} 0 0 1 {r:g} {r:g}v{BAR - 2 * r:g}'
                           f'a{r:g} {r:g} 0 0 1 -{r:g} {r:g}h-{w - r:.1f}z"/>')
                out.append(f'<text class="value" x="{x0 + w + 7:.1f}" y="{middle}">{speed(value)}</text>')
            y += BAR + GAP
        out.append(f'<path class="axis" d="M{x0} {start - 3}V{y}"/>')
        if compare:
            a, b = compare
            middle = start + (a + b + 1) / 2 * (BAR + GAP) - GAP / 2 + 6
            out.append(f'<text class="times" x="{WIDTH - MARGIN}" y="{middle}">{times(bars[a][2], bars[b][2])}</text>')
        y += 24
    y += 2
    for note in notes:
        for line in wrap(note):
            out.append(f'<text class="soft" x="{MARGIN}" y="{y}">{escape(line)}</text>')
            y += 20
    height = y + 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" '
            f'aria-labelledby="t d">\n<title id="t">{escape(heading)}</title>\n<desc id="d">{escape(description)}</desc>\n'
            f'<!-- Written by scripts/make_readme_charts.py from docs/benchmarks/. Do not edit. -->\n<style>{STYLE}</style>\n'
            f'<rect class="card" x=".5" y=".5" width="{WIDTH - 1}" height="{height - 1}" rx="10"/>\n' + "\n".join(out) + "\n</svg>\n")


def source_notes(rec, where, ours, theirs, extra=()):
    return [f"{rec.device} memory, {rec.system}. {where}.",
            f"HydroXL: {days(ours)}, {runs(ours)} per test.",
            f"llama.cpp 47c786924: {days(theirs)}, {runs(theirs)} per test.", *extra]


def pair(ours, theirs, test, missing=""):
    bars = [("HydroXL", "ours", ours.tests[test], ""), ("llama.cpp", "theirs", theirs.tests[test] if theirs else None, missing)]
    return bars, (0, 1) if theirs else None


TOO_BIG = "not measured: too big for the GPU's memory"


def images(rec):
    """name -> (svg, alternative text)"""
    out = {}

    # every model, writing, GPU
    groups, alt, a, b = [], [], [], []
    for m in rec.measured():
        o, t = rec.ours[m["file"], "metal"], rec.theirs.get((m["file"], "metal"))
        bars, compare = pair(o, t, "tg128", TOO_BIG)
        groups.append((f"{title(m)} · {size(m)}", bars, compare))
        alt.append(f"{title(m)}: HydroXL {speed(o.tests['tg128'])}, llama.cpp " +
                   (f"{speed(t.tests['tg128'])}, {times(o.tests['tg128'], t.tests['tg128'])}" if t else "not measured"))
        a.append(o)
        b += [t] if t else []
    text = "Writing speed on the GPU in tokens per second. " + "; ".join(alt) + "."
    out["bench-decode-gpu"] = chart("Writing speed on the GPU", "Tokens per second while answering (tg128). Longer is better.", groups,
                                    source_notes(rec, "GPU against GPU (Metal)", a, b), 84, text), text

    # the 30B model, reading, GPU
    o, t = rec.ours[BIG, "metal"], rec.theirs[BIG, "metal"]
    groups = [(TEST_NAMES[k], *pair(o, t, k)) for k in TESTS[:4]]
    text = "Reading speed of Qwen3 30B-A3B on the GPU in tokens per second. " + "; ".join(
        f"{TEST_NAMES[k][8:]}: HydroXL {speed(o.tests[k])}, llama.cpp {speed(t.tests[k])}, {times(o.tests[k], t.tests[k])}" for k in TESTS[:4]) + "."
    out["bench-prompt-gpu"] = chart("Reading a prompt on the GPU, 30B model",
                                    "Qwen3 30B-A3B IQ4_XS, tokens per second (pp32 to pp1024). Longer is better.", groups,
                                    source_notes(rec, "GPU against GPU (Metal)", [o], [t]), 84, text), text

    # the 30B model, CPU
    o, t = rec.ours[BIG, "cpu"], rec.theirs[BIG, "cpu"]
    groups = [(TEST_NAMES[k], *pair(o, t, k)) for k in TESTS]
    text = "Qwen3 30B-A3B on the CPU in tokens per second. " + "; ".join(
        f"{TEST_NAMES[k].lower()}: HydroXL {speed(o.tests[k])}, llama.cpp {speed(t.tests[k])}, {times(o.tests[k], t.tests[k])}" for k in TESTS) + "."
    out["bench-30b-cpu"] = chart("30B model, CPU against CPU", "Qwen3 30B-A3B IQ4_XS, tokens per second. Longer is better.", groups,
                                 source_notes(rec, "CPU against CPU", [o], [t], ["llama.cpp: the faster of 10 and 15 threads for every test."]),
                                 84, text), text

    # the 80B model
    g, o, t = rec.ours[HUGE, "metal"], rec.ours[HUGE, "cpu"], rec.theirs[HUGE, "cpu"]
    groups = [(TEST_NAMES[k], [("HydroXL · GPU", "ours", g.tests[k], ""), ("HydroXL · CPU", "ours", o.tests[k], ""),
                               ("llama.cpp · CPU", "theirs", t.tests[k], "")], (1, 2)) for k in TESTS]
    text = "Qwen3-Coder-Next 80B, tokens per second. " + "; ".join(
        f"{TEST_NAMES[k].lower()}: HydroXL GPU {speed(g.tests[k])}, HydroXL CPU {speed(o.tests[k])}, llama.cpp CPU {speed(t.tests[k])}, "
        f"CPU against CPU {times(o.tests[k], t.tests[k])}" for k in TESTS) + ". llama.cpp on the GPU was not measured."
    model = next(m for m in rec.models if m["file"] == HUGE)
    out["bench-80b"] = chart("80B model on a computer with 24 GB",
                             f"Qwen3-Coder-Next 80B Q4_1, {size(model)}, tokens per second. Longer is better. The speed-up compares CPU with CPU.",
                             groups, source_notes(rec, "GPU (Metal) and CPU", [g, o], [t], [
                                 "llama.cpp: 15 threads only. On the GPU not measured: the model is too big for the GPU's memory.",
                                 "Repeated random tokens. Real text is slower here."]), 126, text), text
    return out


# --- tables

def table(head, rows, right):
    """`right`: the columns with numbers"""
    line = lambda cells: "| " + " | ".join(cells) + " |"
    return "\n".join([line(head), "|" + "|".join("---:" if i in right else "---" for i in range(len(head))) + "|"] + [line(r) for r in rows])


def link(text, name, base):
    return f"[{text}]({base}{name})"


def decode_table(rec, backend, base):
    rows = []
    for m in rec.measured():
        o, t = rec.ours[m["file"], backend], rec.theirs.get((m["file"], backend))
        v = o.tests["tg128"]
        rows.append([title(m), link(speed(v), o.source, base), speed(t.tests["tg128"]) if t else "not measured",
                     times(v, t.tests["tg128"]) if t else "–"])
    return table(["Model", "HydroXL", f"[llama.cpp]({base}{REFERENCE})", "Speed-up"], rows, {1, 2, 3})


def test_table(o, t, base, tests=TESTS):
    return table(["Test", link("HydroXL", o.source, base), link("llama.cpp", t.source, base), "Speed-up"],
                 [[TEST_NAMES[k], speed(o.tests[k]), speed(t.tests[k]), times(o.tests[k], t.tests[k])] for k in tests], {1, 2, 3})


def huge_table(rec, base):
    g, o, t = rec.ours[HUGE, "metal"], rec.ours[HUGE, "cpu"], rec.theirs[HUGE, "cpu"]
    return table(["Test", link("HydroXL, GPU", g.source, base), link("HydroXL, CPU", o.source, base), link("llama.cpp, CPU", t.source, base),
                  "CPU against CPU"],
                 [[TEST_NAMES[k], speed(g.tests[k]), speed(o.tests[k]), speed(t.tests[k]), times(o.tests[k], t.tests[k])] for k in TESTS],
                 {1, 2, 3, 4})


def small_cpu_table(rec, base):
    rows = []
    for m in rec.measured():
        if m["file"] in (BIG, HUGE):
            continue
        o, t = rec.ours[m["file"], "cpu"], rec.theirs[m["file"], "cpu"]
        rows.append([link(title(m), o.source, base)] + [f"{speed(o.tests[k])} / {speed(t.tests[k])}, {times(o.tests[k], t.tests[k])}" for k in TESTS])
    return table(["Model", *TESTS], rows, set(range(1, 6)))


def short(d):
    return f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}"


def devices_table(rec, base):
    rows = []
    for m in rec.measured():
        for backend, name in (("metal", "GPU (Metal)"), ("cpu", "CPU")):
            o = rec.ours[m["file"], backend]
            rows.append([m["name"], f"`{m['format']}`", size(m), rec.device, rec.system, name, speed(o.tests["tg128"]),
                         short(o.day), link("record", o.source, base)])
    r = load(INTEL)
    m = next(x for x in rec.models if x["file"] == r["metadata"]["model"]["file"])
    for key, name in (("hydroxl_vulkan", "GPU (Vulkan) ¹"), ("hydroxl_cpu", "CPU ¹")):
        b = next(x for x in r["backends"] if x["id"] == key)
        rows.append([m["name"], f"`{m['format']}`", size(m), "Intel i5-1235U, Iris Xe, 16 GB", "Windows", name, speed(b["decode_tps"]),
                     short(date.fromisoformat(r["metadata"]["timestamp_utc"][:10])), link("record", INTEL, base)])
    return table(["Model", "Format", "Size", "Device", "System", "Backend", "Speed", "Date", "Record"], rows, {2, 6})


def highlights(rec, base):
    g, o, t = rec.ours[HUGE, "metal"], rec.ours[BIG, "metal"], rec.theirs[BIG, "metal"]
    oc, tc = rec.ours[BIG, "cpu"], rec.theirs[BIG, "cpu"]
    huge, k = next(m for m in rec.models if m["file"] == HUGE), "pp1024"
    return f"""- 📚 **Models larger than your memory.** An 80B model of {size(huge)} writes {link(speed(g.tests["tg128"]) + " tokens per second", g.source, base)} on a Mac
  with 24 GB. HydroXL keeps the parts in use in memory and reads the others from the disk ahead of time.
- ⚡ **Long prompts are read fast.** The 30B model reads 1,024 tokens at {link(speed(o.tests[k]) + " tokens per second", o.source, base)} on the GPU, {times(o.tests[k], t.tests[k])} the
  speed of llama.cpp on the same GPU. On the CPU it is {link(speed(oc.tests[k]), oc.source, base)}, {times(oc.tests[k], tc.tests[k])} llama.cpp on the same CPU."""


def model_tables(rec):
    """Every tested model: all tests, GPU and CPU, both programs."""
    parts = []
    for m in rec.measured():
        parts.append(f"### {title(m)}\n")
        g, c = rec.ours[m["file"], "metal"], rec.ours[m["file"], "cpu"]
        tg, tc = rec.theirs.get((m["file"], "metal")), rec.theirs.get((m["file"], "cpu"))
        cells = lambda o, t, k: [speed(o.tests[k]), speed(t.tests[k]) if t else "not measured", times(o.tests[k], t.tests[k]) if t else "–"]
        parts.append(table(["Test", link("HydroXL, GPU", g.source, ""), link("llama.cpp, GPU", REFERENCE, ""), "GPU speed-up",
                            link("HydroXL, CPU", c.source, ""), link("llama.cpp, CPU", REFERENCE, ""), "CPU speed-up"],
                           [[f"`{k}`", *cells(g, tg, k), *cells(c, tc, k)] for k in TESTS], set(range(1, 7))))
        told = f"\n{size(m)}. HydroXL: GPU {days([g])}, CPU {days([c])}, {runs([g, c])}."
        told += f" llama.cpp: GPU {days([tg])}, {runs([tg])};" if tg else " llama.cpp: GPU not measured, because the model is too big for the GPU's memory;"
        parts.append(told + f" CPU {days([tc])}, {runs([tc])}.\n")
    return "\n".join(parts).rstrip("\n")


def blocks(rec, alts):
    """file -> {name of the block: text}"""
    at = "docs/benchmarks/"
    image = lambda name: f'<img src="docs/assets/{name}.svg" alt="{escape(alts[name], quote=True)}" width="720">\n\n'
    fold = lambda text, inner: f"<details>\n<summary>{text}</summary>\n\n{inner}\n\n</details>"
    o, t = rec.ours[BIG, "metal"], rec.theirs[BIG, "metal"]
    oc, tc = rec.ours[BIG, "cpu"], rec.theirs[BIG, "cpu"]
    return {
        ROOT / "README.md": {
            "highlights": highlights(rec, at),
            "bench-decode-gpu": image("bench-decode-gpu") + fold("The same as a table", decode_table(rec, "metal", at)),
            "bench-prompt-gpu": image("bench-prompt-gpu") + fold("The same as a table", test_table(o, t, at, TESTS[:4])),
            "bench-30b-cpu": image("bench-30b-cpu") + fold("The same as a table", test_table(oc, tc, at)),
            "bench-80b": image("bench-80b") + fold("The same as a table", huge_table(rec, at)),
            "bench-small-cpu": small_cpu_table(rec, at),
            "tested-devices": devices_table(rec, at),
        },
        BENCH / "README.md": {"model-tables": model_tables(rec)},
    }


def fill(text, name, body, where):
    pattern = re.compile(rf"(<!-- {re.escape(name)}:begin[^>]*-->\n).*?(\n<!-- {re.escape(name)}:end -->)", re.S)
    new, n = pattern.subn(lambda m: m.group(1) + body + m.group(2), text)
    if n != 1:
        sys.exit(f"{where}: expected one block {name}, found {n}")
    return new


def outputs():
    rec = Records()
    drawn = images(rec)
    out = {ASSETS / f"{name}.svg": svg for name, (svg, _) in drawn.items()}
    for path, parts in blocks(rec, {name: alt for name, (_, alt) in drawn.items()}).items():
        text = path.read_text(encoding="utf-8")
        for name, body in parts.items():
            text = fill(text, name, body, path.relative_to(ROOT))
        out[path] = text
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="write nothing; exit code 1 if something does not match the records")
    args = p.parse_args()
    wrong = []
    for path, text in outputs().items():
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        wrong.append(path.relative_to(ROOT).as_posix())
        if not args.check:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
    if args.check and wrong:
        print("Do not match the records: " + ", ".join(wrong) + "\nRun: python3 scripts/make_readme_charts.py")
        return 1
    print("All images and tables match the records." if not wrong else "Written: " + ", ".join(wrong))
    return 0


if __name__ == "__main__":
    sys.exit(main())
