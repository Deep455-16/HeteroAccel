#!/usr/bin/env python3
"""Every relative link and image in the Markdown files leads to a file of the repository, spelled the same way.

Upper and lower case count, although macOS and Windows ignore them: GitHub and Linux do not. Links to a heading are
checked against the headings of the target. Links to websites are not opened.
"""
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
# [text](target), <img src="target">, <a href="target">, <source srcset="target">
LINK = re.compile(r'\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)|\b(?:src|href|srcset)="([^"]+)"')
FENCE = re.compile(r"^( {0,3})(```+|~~~+).*?^ {0,3}\2[`~]*\s*$", re.M | re.S)


def files():
    """The files of the repository; without Git (a source archive) everything that is there."""
    r = subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotePath=false", "ls-files", "--cached", "--others", "--exclude-standard"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if r.returncode == 0 and r.stdout:
        return {f for f in r.stdout.decode("utf-8").splitlines() if (ROOT / f).exists()}
    return {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts}


def anchors(text):
    """The names GitHub gives to headings, and those set by hand."""
    out, seen = set(re.findall(r'\b(?:id|name)="([^"]+)"', text)), {}
    for h in re.findall(r"^#{1,6}\s+(.*?)\s*#*\s*$", FENCE.sub("", text), re.M):
        h = re.sub(r"<[^>]+>", "", re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", h))
        # Emoji disappear, but not the invisible mark U+FE0F that some of them carry.
        name = re.sub(r"[^\w\- \ufe0f]", "", h.lower()).replace(" ", "-")
        seen[name] = seen.get(name, -1) + 1
        out.add(name + (f"-{seen[name]}" if seen[name] else ""))
    return out


def main():
    have = files()
    folders = {posixpath.dirname(f) for f in have}
    folders |= {p for f in folders for p in [posixpath.join(*f.split("/")[:n]) for n in range(1, f.count("/") + 1)]}
    wrong, checked = [], 0
    pages = sorted(f for f in have if f.lower().endswith(".md") and not f.startswith((".claude/", "build")))
    for page in pages:
        text = (ROOT / page).read_text(encoding="utf-8")
        plain = re.sub(r"(`+)[^`].*?\1", "", FENCE.sub("", text))
        for m in LINK.finditer(plain):
            target = (m.group(1) or m.group(2)).split(" ")[0]
            if re.match(r"(https?|mailto):|//", target):
                continue
            checked += 1
            path, _, heading = target.partition("#")
            to = posixpath.normpath(posixpath.join(posixpath.dirname(page), unquote(path))) if path else page
            # Links such as ../../issues/new open a page of GitHub itself.
            if to.startswith("../") or re.match(r"[a-z]+:", target):
                if not re.search(r"(^|/)(issues|security|releases|discussions|actions)(/|$)", target):
                    wrong.append(f"{page}: {target} leads out of the repository")
            elif to not in have and to not in folders and to != ".":
                wrong.append(f"{page}: {target} does not exist")
            elif heading and to.endswith(".md") and heading not in anchors((ROOT / to).read_text(encoding="utf-8")):
                wrong.append(f"{page}: {target} names no heading of {to}")
    allowed = {"README.md", "ARCHITECTURE.md", "SECURITY.md"}
    extra = {f for f in have if "/" not in f and f.lower().endswith(".md")} - allowed
    wrong += [f"{f}: belongs into docs/ or .github/" for f in sorted(extra)]
    print("\n".join(wrong + [f"{checked} links in {len(pages)} pages, {len(wrong)} wrong"]))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
