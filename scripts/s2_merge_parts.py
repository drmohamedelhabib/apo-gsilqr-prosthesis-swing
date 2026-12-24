"""Merge the parts of a tuning job that was split by runs (s2_tune.py <controller> <opt> a:b).

Usage: python3 -I scripts/s2_merge_parts.py <controller> <optimizer> a:b c:d ...
The runs are independent (one seed each). The merged file equals a single 20-run job up to the
rounding of the fitness, which depends on the number of runs per job (docs/PROTOCOL.md, step 8).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.tuning import save_json   # noqa: E402

OUT = ROOT / "results" / "stage2"
name, optname, parts = sys.argv[1], sys.argv[2], sys.argv[3:]
tag = f"{name}_{optname}"
P = [json.load(open(OUT / f"tuned_{tag}_runs{p.replace(':', '-')}.json")) for p in parts]
m = dict(P[0])
m["runs"] = sum(p["runs"] for p in P)
m["run_seeds"] = sum((p["run_seeds"] for p in P), [])
m["best_theta_per_run"] = sum((p["best_theta_per_run"] for p in P), [])
m["best_J_per_run"] = sum((p["best_J_per_run"] for p in P), [])
m["history"] = np.concatenate([np.array(p["history"]) for p in P], axis=1)
fb = np.array(m["best_J_per_run"])
m["best_run"] = int(np.argmin(fb))
m["best_theta"] = m["best_theta_per_run"][m["best_run"]]
m["best_J"] = float(fb.min())
m["elapsed_min"] = sum(p["elapsed_min"] for p in P)          # total computing time
m["merged_from"] = [f"tuned_{tag}_runs{p.replace(':', '-')}.json" for p in parts]
assert m["run_seeds"] == list(range(9001, 9001 + m["runs"])), m["run_seeds"]
save_json(m, OUT / f"tuned_{tag}.json")
print(f"merged {tag}: {m['runs']} runs, best J {m['best_J']:.6f} (run {m['best_run']})")
