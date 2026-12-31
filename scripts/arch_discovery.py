#!/usr/bin/env python3
"""Discover model architectures and keep HydroXL's recognized-architecture catalog current.

Commands
  seed --llama-src DIR   Rebuild data/architectures/known.json from a llama.cpp checkout
                         (architecture names and the HF classes its converter accepts).
  fetch [--pages N]      Query public Hugging Face metadata into hf_inventory.json.
                         Never downloads weights and never runs or saves remote model code.
  generate               Rewrite ArchCatalog.inc and ARCHITECTURE_INVENTORY.md (offline).
  check                  Exit 1 if the generated files are stale (offline; run by ctest).
  report                 Print architectures seen on the Hub that HydroXL cannot run (offline).

The catalog only records that an architecture exists. Execution support is defined
solely by descriptors in src/hydroxl/ArchRegistry.cpp.
"""
import argparse
import datetime
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = ROOT / "data/architectures/known.json"
INVENTORY = ROOT / "data/architectures/hf_inventory.json"
REGISTRY = ROOT / "src/hydroxl/ArchRegistry.cpp"
CATALOG = ROOT / "src/hydroxl/ArchCatalog.inc"
DOC = ROOT / "docs/ARCHITECTURE_INVENTORY.md"

API = "https://huggingface.co/api/models"
MAX_RESPONSE = 64 * 1024 * 1024
# Everything taken from the network must match this before it is stored.
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,79}\Z")

KINDS = {
    "moe": "llama4 grok dbrx arctic deepseek deepseek2 deepseek32 deepseek4 qwen2moe qwen3moe phimoe olmoe "
           "granitemoe glm4moe glm-dsa bailingmoe bailingmoe2 dots1 afmoe ernie4_5-moe hunyuan-moe hy_v3 gpt-oss "
           "smallthinker grovemoe minimax-m2 mistral4 mimo2 step35 cohere2moe exaone-moe mellum",
    "recurrent": "mamba mamba2 rwkv6 rwkv6qwen2 rwkv7 arwkv7",
    "hybrid": "qwen3next qwen35 qwen35moe jamba falcon-h1 granitehybrid nemotron_h nemotron_h_moe lfm2 lfm2moe "
              "plamo2 kimi-linear",
    "encoder": "bert modern-bert nomic-bert nomic-bert-moe neo-bert jina-bert-v2 jina-bert-v3 eurobert "
               "gemma-embedding llama-embed t5encoder",
    "multimodal": "qwen2vl qwen3vl qwen3vlmoe chameleon cogvlm hunyuan_vl paddleocr deepseek2-ocr",
    "encoder-decoder": "t5",
    "audio": "wavtokenizer-dec",
    "diffusion": "dream llada llada-moe rnd1 dflash",
}
KIND_OF = {name: kind for kind, names in KINDS.items() for name in names.split()}


def load(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(value, indent=1, sort_keys=True) + "\n")


def executable_names():
    """general.architecture values with an execution descriptor in ArchRegistry.cpp."""
    text = REGISTRY.read_text(encoding="utf-8")
    names = set(re.findall(r'base\(ModelArch::\w+,\s*"([^"]+)"', text))
    for group in re.findall(r"d\.aliases = \{([^}]*)\}", text):
        names.update(re.findall(r'"([^"]+)"', group))
    if not names:
        raise SystemExit(f"no descriptors found in {REGISTRY}")
    return names


def seed(llama_src):
    src = Path(llama_src)
    table = (src / "src/llama-arch.cpp").read_text(encoding="utf-8")
    table = table[table.index("LLM_ARCH_NAMES"):]
    table = table[:table.index("};")]
    names = [n for n in re.findall(r'\{\s*LLM_ARCH_\w+,\s*"([^"]+)"', table) if n not in ("clip", "(unknown)")]

    constants = (src / "gguf-py/gguf/constants.py").read_text(encoding="utf-8")
    enum_name = dict(re.findall(r'MODEL_ARCH\.(\w+):\s*"([^"]+)"', constants))

    bases, arch, registered = {}, {}, {}
    for path in sorted((src / "conversion").glob("*.py")):
        pending, current = [], None
        text = re.sub(r"@ModelBase\.register\(([^)]*)\)",
                      lambda m: "@REGISTER " + " ".join(re.findall(r'"([^"]+)"', m[1])),
                      path.read_text(encoding="utf-8"))
        for line in text.splitlines():
            if line.startswith("@REGISTER "):
                pending += line.split()[1:]
            elif m := re.match(r"class (\w+)\(([^)]*)\)", line):
                current = m[1]
                bases[current] = [b.strip().split(".")[-1] for b in m[2].split(",")]
                registered[current], pending = pending, []
            elif current and (m := re.match(r"    model_arch\s*=\s*gguf\.MODEL_ARCH\.(\w+)", line)):
                arch[current] = enum_name.get(m[1])

    def resolve(cls, seen=()):
        if cls in arch:
            return arch[cls]
        return next((r for b in bases.get(cls, []) if b not in seen and (r := resolve(b, (*seen, cls)))), None)

    known = {n: {"kind": KIND_OF.get(n, "dense"), "hf_classes": []} for n in names}
    for cls, hf in registered.items():
        name = resolve(cls)
        if name in known:
            known[name]["hf_classes"] = sorted(set(known[name]["hf_classes"]) | set(hf))
    dump(KNOWN, known)
    print(f"{len(known)} architectures written to {KNOWN.relative_to(ROOT)}")


def request(url):
    if not url.startswith(API):
        raise SystemExit(f"refusing to follow a link outside {API}")
    req = urllib.request.Request(url, headers={"User-Agent": "arch-discovery/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise SystemExit("response too large")
        link = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", ""))
        return json.loads(body), link[1] if link else None


def summarize(models, gguf, transformers):
    """Fold API records into per-identifier counts. Ignores anything malformed."""
    def ident(v):
        return v if isinstance(v, str) and SAFE_ID.match(v) else None

    for m in models:
        if not isinstance(m, dict):
            continue
        downloads = m.get("downloads") if isinstance(m.get("downloads"), int) else 0
        g = m.get("gguf") if isinstance(m.get("gguf"), dict) else {}
        c = m.get("config") if isinstance(m.get("config"), dict) else {}
        task = ident(m.get("pipeline_tag"))
        targets = []
        if name := ident(g.get("architecture")):
            targets.append(gguf.setdefault(name, {"models": 0, "downloads": 0, "tasks": [], "max_params": 0}))
            if isinstance(g.get("total"), int):
                targets[0]["max_params"] = max(targets[0]["max_params"], g["total"])
        classes = c.get("architectures") if isinstance(c.get("architectures"), list) else []
        for cls in filter(None, map(ident, classes[:4])):
            e = transformers.setdefault(cls, {"models": 0, "downloads": 0, "tasks": [], "model_type": None})
            e["model_type"] = ident(c.get("model_type")) or e["model_type"]
            targets.append(e)
        for e in targets:
            e["models"] += 1
            e["downloads"] += downloads
            if task and task not in e["tasks"]:
                e["tasks"] = sorted([*e["tasks"], task])


def fetch(pages):
    gguf, transformers = {}, {}
    fields = ["config", "gguf", "pipeline_tag", "downloads"]
    for tag in ("gguf", "text-generation", "image-text-to-text"):
        query = [("sort", "downloads"), ("direction", "-1"), ("limit", "500"), ("filter", tag)]
        url = API + "?" + urllib.parse.urlencode(query + [("expand[]", f) for f in fields])
        for page in range(pages):
            models, url = request(url)
            summarize(models, gguf, transformers)
            print(f"{tag} page {page + 1}: {len(models)} models", file=sys.stderr)
            if not url:
                break
    dump(INVENTORY, {"fetched": datetime.date.today().isoformat(), "gguf": gguf, "transformers": transformers})
    print(f"{len(gguf)} GGUF and {len(transformers)} transformers identifiers cached")


def catalog():
    """known.json plus GGUF identifiers that only the Hub inventory has."""
    known = load(KNOWN, {})
    for name in load(INVENTORY, {}).get("gguf", {}):
        known.setdefault(name, {"kind": "unclassified", "hf_classes": []})
    for name in executable_names():
        known.setdefault(name, {"kind": "dense", "hf_classes": []})
    return dict(sorted(known.items()))


def render():
    known, runnable = catalog(), executable_names()
    inventory = load(INVENTORY, {"fetched": "never", "gguf": {}, "transformers": {}})
    for name in known:
        if not SAFE_ID.match(name):
            raise SystemExit(f"unsafe architecture name {name!r}")
    inc = ["// GENERATED by scripts/arch_discovery.py generate. Do not edit.\n"]
    for name, e in known.items():
        inc.append('{"%s", "%s", "%s"},\n' % (name, e["kind"], ",".join(e["hf_classes"])))

    covered = {c for e in known.values() for c in e["hf_classes"]}
    out = ["<!-- GENERATED by scripts/arch_discovery.py generate. Do not edit. -->\n",
           "# Architecture inventory\n\n",
           "**Listed here does not mean supported.** This is every architecture HydroXL can *name*. "
           "Execution support and its evidence are in [COMPATIBILITY_MATRIX.md](COMPATIBILITY_MATRIX.md).\n\n",
           f"{len(known)} architectures: {len(runnable)} with a HydroXL execution graph, "
           f"{len(set(known) - runnable)} recognized only. Hub metadata fetched {inventory['fetched']} "
           "(most-downloaded models only; counts are a sample).\n\n",
           "| `general.architecture` | Kind | HydroXL | Hub models sampled | Hugging Face classes |\n|---|---|---|---:|---|\n"]
    for name, e in known.items():
        n = inventory["gguf"].get(name, {}).get("models", 0)
        out.append(f"| `{name}` | {e['kind']} | {'executable' if name in runnable else 'recognized only'} | {n} | "
                   f"{', '.join(e['hf_classes']) or '-'} |\n")
    out.append("\n## Hugging Face classes with no known GGUF architecture\n\n"
               "Seen on the Hub but absent from the catalog; candidates for investigation.\n\n"
               "| Class | `model_type` | Hub models sampled |\n|---|---|---:|\n")
    missing = [(c, e) for c, e in inventory["transformers"].items() if c not in covered]
    for c, e in sorted(missing, key=lambda x: (-x[1]["models"], x[0])):
        out.append(f"| {c} | {e['model_type'] or '-'} | {e['models']} |\n")
    return {CATALOG: "".join(inc), DOC: "".join(out)}


def generate():
    for path, text in render().items():
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(f"wrote {path.relative_to(ROOT)}")


def check():
    stale = [p for p, text in render().items()
             if not p.exists() or p.read_text(encoding="utf-8").replace("\r\n", "\n") != text]
    for p in stale:
        print(f"stale: {p.relative_to(ROOT)} (run scripts/arch_discovery.py generate)")
    # Registry invariants the C++ side relies on.
    names = list(catalog())
    assert len(names) == len(set(names))
    # Hostile or malformed Hub records must not reach the generated files.
    gguf, hf = {}, {}
    summarize([None, {"gguf": {"architecture": 'x"},{"'}}, {"gguf": {"architecture": "../a"}},
               {"config": {"architectures": "NotAList"}}, {"config": {"architectures": ["Ok", "a|b", 3]}},
               {"gguf": {"architecture": "good", "total": 7}, "downloads": "many"}], gguf, hf)
    assert list(gguf) == ["good"] and list(hf) == ["Ok"], (gguf, hf)
    return 1 if stale else 0


def report():
    runnable, known = executable_names(), load(KNOWN, {})
    rows = load(INVENTORY, {"gguf": {}})["gguf"]
    total = sum(e["downloads"] for e in rows.values()) or 1
    done = sum(e["downloads"] for n, e in rows.items() if n in runnable)
    print(f"HydroXL has a graph for {100 * done / total:.0f}% of sampled GGUF downloads.\nMissing, by downloads:")
    for n, e in sorted(rows.items(), key=lambda x: -x[1]["downloads"]):
        if n not in runnable:
            print(f"  {n:20} {e['downloads']:>12} downloads  {e['models']:>4} models  "
                  f"{known.get(n, {'kind': 'NEW - not in known.json'})['kind']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed").add_argument("--llama-src", required=True)
    sub.add_parser("fetch").add_argument("--pages", type=int, default=4)
    for name in ("generate", "check", "report"):
        sub.add_parser(name)
    a = p.parse_args()
    if a.cmd == "seed":
        return seed(a.llama_src)
    if a.cmd == "fetch":
        return fetch(a.pages)
    return globals()[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
