"""Checks of GS-I-LQR version 2 on the training conditions (no test condition is used).

1. With equal node gains and the contact responses switched off it must reproduce I-LQR exactly.
2. Ablations with the stage-2 (first tuning) LQR weights, release 50 ms, knee flexion 5 deg:
   I-LQR, I-LQR + hold, GS without contact responses, GS with hold, GS with hold and knee flexion.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.model import Model                                               # noqa: E402
from gsilqr.simulate import ConditionSet, run, fitness                       # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, training_conditions, kind_weights,  # noqa: E402
                           Evaluator, save_json, W_EFFORT, W_CONTACT)

ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
P = nominal_params(geo)
nom = Model(P)
nodes = design_points(ref, P)
conds = training_conditions(ref, P)
nc = len(conds)
cs = ConditionSet(conds, ref, P, nom)
wts = kind_weights(conds)
th7 = np.array(json.load(open(ROOT / "results/stage2_v1/final_params.json"))["GS-I-LQR"]["theta"])[:7]

ev_i = Evaluator("I-LQR", cs, nom, nodes)
J_i, M_i = ev_i(th7[None], return_metrics=True)
ev_g = Evaluator("GS-I-LQR", cs, nom, nodes)
th9 = np.concatenate([th7, [np.log10(0.05), 5.0]])[None]
out = {"n_conditions": nc, "theta_lqr": th7}


def gs_run(equal_nodes, hold, lift=False):
    ev_g.configure(th9, nc)
    if equal_nodes:
        ev_g.ctrl.Kn = np.stack([ev_g.ctrl.Kn[0], ev_g.ctrl.Kn[0]])
    ev_g.ctrl.hold_enabled = hold
    ev_g.ctrl.lift_enabled = lift
    M, _ = run(cs, ev_g.ctrl, np.arange(nc))
    return fitness(M, nc, W_EFFORT, W_CONTACT, wts)[0], M


J_eq, M_eq = gs_run(True, False)
dmax = max(float(np.max(np.abs(M_eq[k] - M_i[k]))) for k in M_i)
out["reduces_to_ILQR"] = dict(J_ILQR=float(J_i[0]), J_GS_equal_nodes_no_hold=float(J_eq), max_metric_difference=dmax)
rows = {"I-LQR": float(J_i[0])}
for lab, eq, hold, lift in (("I-LQR + contact hold", True, True, False), ("GS, no contact response", False, False, False),
                            ("GS + contact hold", False, True, False), ("GS + contact hold + knee flexion 5 deg", False, True, True)):
    rows[lab] = float(gs_run(eq, hold, lift)[0])
out["ablation_J"] = rows
print(json.dumps(out, indent=1, default=lambda o: o.tolist()))
save_json(out, ROOT / "results/stage2_gs_v2_checks.json")
