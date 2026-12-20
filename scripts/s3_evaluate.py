"""Stage 3a: evaluate the tuned controllers on the test sets (paired design).

Five scenario types, 250 independently drawn trials each (seeds different from training).
Every trial is simulated with all four controllers, and with three ablations of the tuned
GS-I-LQR (no integrator hold; no scheduling, i.e. near-ground gain = free-swing gain; no
knee-flexion response), on the same plant, terrain, pulse and sensor noise. For uneven ground, each trial is flagged before
simulation if its bump reaches the nominal foot path (contact subgroup; a property of the trial,
the same for every controller). A representative trial per scenario (the trial with the median
primary outcome under GS-I-LQR; for uneven ground, within the contact subgroup) is re-simulated
with time histories recorded for the figures.

Usage: python3 -I scripts/s3_evaluate.py   (from the repository root)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.model import Model                                               # noqa: E402
from gsilqr.scenarios import KINDS, draw                                     # noqa: E402
from gsilqr.simulate import ConditionSet, run                                # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, toe_bump_range,     # noqa: E402
                           Evaluator, save_json, TEST_SEED)
from s2_contact_rate import penetration                                      # noqa: E402

N_TRIALS = 250
ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
ABLATIONS = {"GS-I-LQR (no hold)": dict(equal=False, hold=False, lift=True),
             "GS-I-LQR (no scheduling)": dict(equal=True, hold=True, lift=True),
             "GS-I-LQR (no knee flexion)": dict(equal=False, hold=True, lift=False)}
OUT = ROOT / "results" / "stage3"
OUT.mkdir(parents=True, exist_ok=True)

ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
P = nominal_params(geo)
nom = Model(P)
nodes = design_points(ref, P)
final = json.load(open(ROOT / "results/stage2" / "final_params.json"))
theta = {k: np.array(final[k]["theta"]) for k in ORDER}
brange = toe_bump_range(ref, P)


def controller(name, cs, n):
    """Evaluator configured with the tuned parameters of 'name' (or of an ablation)."""
    base = "GS-I-LQR" if name in ABLATIONS else name
    ev = Evaluator(base, cs, nom, nodes)
    ev.configure(theta[base][None, :], n)
    if name in ABLATIONS:
        a = ABLATIONS[name]
        if a["equal"]:
            ev.ctrl.Kn = np.stack([ev.ctrl.Kn[0], ev.ctrl.Kn[0]])
        ev.ctrl.hold_enabled = a["hold"]
        ev.ctrl.lift_enabled = a["lift"]
    return ev


def rmse(M):
    return 0.5 * (np.degrees(np.sqrt(np.asarray(M["ise_h"]) / np.asarray(M["dur"])))
                  + np.degrees(np.sqrt(np.asarray(M["ise_k"]) / np.asarray(M["dur"]))))


all_conds, metrics, subgroup = {}, {}, {}
for i, kind in enumerate(KINDS):
    conds = draw(kind, N_TRIALS, TEST_SEED * 1000 + 17 * (i + 1), brange, lhs=False)
    all_conds[kind] = [c.as_dict() for c in conds]
    depth = penetration(conds, ref, P) if kind == "terrain" else np.full(N_TRIALS, -np.inf)
    subgroup[kind] = dict(depth_cm=(100 * depth).tolist(), in_path=(depth > 0).tolist())
    cs = ConditionSet(conds, ref, P, nom)
    metrics[kind] = {}
    for name in ORDER + list(ABLATIONS):
        ev = controller(name, cs, N_TRIALS)
        M, _ = run(cs, ev.ctrl, np.arange(N_TRIALS))
        metrics[kind][name] = {k: v.tolist() for k, v in M.items()}
        print(f"{kind:8s} {name:25s} median RMSE {np.median(rmse(M)):.3f} deg, scuffs {int(M['scuff'].sum())}, "
              f"trips {int(M['trip'].sum())}, impulse {M['impulse'].sum():.1f} N s, failed {int(M['failed'].sum())}", flush=True)
    prim = rmse(metrics[kind]["GS-I-LQR"])
    pool = np.flatnonzero(depth > 0) if kind == "terrain" else np.arange(N_TRIALS)
    j = int(pool[np.argsort(prim[pool])[len(pool) // 2]])
    recs = {}
    for name in ORDER:
        ev = controller(name, cs, 1)
        _, rec = run(cs, ev.ctrl, np.array([j]), record=np.array([0]))
        recs[name] = {k: v[:, ..., 0].tolist() for k, v in rec.items()}
    save_json(dict(trial=j, condition=all_conds[kind][j], records=recs), OUT / f"example_{kind}.json")

save_json(all_conds, OUT / "test_conditions.json")
save_json(metrics, OUT / "test_metrics.json")
save_json(subgroup, OUT / "test_subgroups.json")
print("saved")
