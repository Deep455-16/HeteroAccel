#!/usr/bin/env python3
"""The places that name the current version agree with CMakeLists.txt. Reports, records and examples in tests are not among them."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = re.search(r"^project\(.*VERSION ([0-9]+\.[0-9]+\.[0-9]+)", (ROOT / "CMakeLists.txt").read_text(encoding="utf-8"), re.M).group(1)
MAJOR, MINOR, PATCH = VERSION.split(".")
NUMBER = r"([0-9]+\.[0-9]+\.[0-9]+)"

# File, pattern with the version as its group, expected text, how many there are
PLACES = [
    ("include/heteroaccel/heteroaccel.h", r"#define HETEROACCEL_VERSION_MAJOR ([0-9]+)", MAJOR, 1),
    ("include/heteroaccel/heteroaccel.h", r"#define HETEROACCEL_VERSION_MINOR ([0-9]+)", MINOR, 1),
    ("include/heteroaccel/heteroaccel.h", r"#define HETEROACCEL_VERSION_PATCH ([0-9]+)", PATCH, 1),
    ("include/heteroaccel/heteroaccel.h", r'#define HETEROACCEL_VERSION_STRING "([^"]*)"', VERSION, 1),
    ("src/sdk/HeteroAccelSDK.cpp", r"ha_version_string\(void\) \{\s*return ([^;]*);", "HETEROACCEL_VERSION_STRING", 1),
    ("src/colibri/ColibriEngine.cpp", r'/\* version +\*/ "([^"]*)"', VERSION, 1),
    ("docs/development/RELEASING.md", r'^\$?V ?= ?"?' + NUMBER, VERSION, 2),
    ("docs/guides/INSTALL.md", r"-[vV]ersion " + NUMBER, VERSION, 2),
]

wrong = []
for name, pattern, expected, count in PLACES:
    text = (ROOT / name).read_text(encoding="utf-8")
    found = list(re.finditer(pattern, text, re.M))
    if len(found) != count:
        wrong.append(f"{name}: {len(found)} places match {pattern!r}, not {count}")
    wrong += [f"{name}:{text.count(chr(10), 0, m.start(1)) + 1}: {m.group(1)}, expected {expected}" for m in found if m.group(1) != expected]

if wrong:
    print(f"The version in CMakeLists.txt is {VERSION}. These places differ:\n  " + "\n  ".join(wrong))
    sys.exit(1)
print(f"Every place names version {VERSION}.")
