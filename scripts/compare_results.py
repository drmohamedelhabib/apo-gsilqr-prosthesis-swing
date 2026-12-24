"""Compare regenerated results with a reference copy of the repository.

Usage: python3 -I scripts/compare_results.py <reference copy> <regenerated copy>

Every file in data/ and results/ of the reference copy is compared with the regenerated one, first
byte by byte. For JSON files that differ, the script reports how many numbers differ and the
largest relative change; for text files, it prints the lines that differ. Computing times
(elapsed_min, minutes) are ignored. test_metrics.json.gz is compared with test_metrics.json.
"""
import gzip
import json
import math
import sys
from pathlib import Path

IGNORE = {"elapsed_min", "minutes"}
if len(sys.argv) != 3:
    sys.exit(__doc__)
REF, NEW = Path(sys.argv[1]), Path(sys.argv[2])


def leaves(o, path=""):
    """All (path, value) pairs of a nested JSON object, without the ignored fields."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k not in IGNORE:
                yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, o


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def compare_json(a, b):
    a, b = dict(leaves(json.loads(a))), dict(leaves(json.loads(b)))
    if a.keys() != b.keys():
        return "different structure"
    changed, largest, where = 0, 0.0, ""
    for k, v in a.items():
        w = b[k]
        if v == w or (isinstance(v, float) and isinstance(w, float) and math.isnan(v) and math.isnan(w)):
            continue
        if not (is_number(v) and is_number(w)):
            return f"different value at {k}: {v} -> {w}"
        changed += 1
        rel = abs(v - w) / max(abs(v), abs(w))
        if rel > largest:
            largest, where = rel, k
    if changed == 0:
        return None
    return f"{changed} of {len(a)} values differ, largest relative change {largest:.1e} ({where})"


same, other = 0, 0
for f in sorted(p for d in ("data", "results") for p in (REF / d).rglob("*") if p.is_file()):
    rel = f.relative_to(REF)
    if rel.parts[:3] == ("results", "stage2", "stored_tuning") or f.suffix in (".pkl", ".md") or f.name == "LICENSE":
        continue
    a = f.read_bytes()
    g = NEW / rel
    if f.suffix == ".gz":
        a, g = gzip.decompress(a), g.with_suffix("")
    if not g.exists():
        print(f"not regenerated: {rel}")
        other += 1
        continue
    b = g.read_bytes()
    if a == b:
        same += 1
        continue
    if g.suffix == ".json":
        note = compare_json(a, b)
        if note is None:
            same += 1
            continue
    elif g.suffix in (".tex", ".csv"):
        la, lb = a.decode().splitlines(), b.decode().splitlines()
        lines = [(x, y) for x, y in zip(la, lb) if x != y]
        note = f"{len(lines)} of {len(la)} lines differ"
        if g.suffix == ".tex":
            note += "".join(f"\n    - {x}\n    + {y}" for x, y in lines)
    else:
        note = "binary file differs"
    print(f"{rel}: {note}")
    other += 1
print(f"{same} files identical, {other} not")
