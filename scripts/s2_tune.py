"""Stage 2b: tune one controller with APO (20 seeded runs, checkpointed, resumable).

Training set: 24 conditions (scripts/../src/gsilqr/tuning.py); kind-balanced fitness with the
contact-impulse term. The parameters of the first design of GS-I-LQR, used only by
scripts/s2_redesign_prototypes.py, are in results/stage2_v1.

Usage: python3 -I scripts/s2_tune.py <controller> apo [first:last]
       controller in {PID, CTC-PID, I-LQR, GS-I-LQR}
       first:last (optional) runs only the runs first..last-1 (to share one job between two cores);
       scripts/s2_merge_parts.py merges the parts. The runs are independent, each with its own
       seed, but the number of runs per job affects the rounding of the fitness. Exact repetition
       of the stored results needs the job sizes of the study (docs/PROTOCOL.md, step 8).
A job whose result file already exists is skipped; run_all.sh --tune moves the stored files aside.
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.model import Model                                               # noqa: E402
from gsilqr.simulate import ConditionSet                                     # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, training_conditions,  # noqa: E402
                           Evaluator, save_json, W_EFFORT, W_CONTACT, N_TERRAIN_TRAIN)
from gsilqr.apo import APO                                                   # noqa: E402

RUNS, PS, ITERS = 20, 50, 100
RUN_SEEDS = [9001 + r for r in range(RUNS)]       # same run seeds for every controller and optimizer

name, optname = sys.argv[1], sys.argv[2]
tag = f"{name}_{optname}"
if len(sys.argv) > 3:
    a, b = map(int, sys.argv[3].split(":"))
    RUN_SEEDS = RUN_SEEDS[a:b]
    RUNS = len(RUN_SEEDS)
    tag += f"_runs{a}-{b}"
OUT = ROOT / "results" / "stage2"
OUT.mkdir(parents=True, exist_ok=True)
ck = OUT / f"ck_{tag}.pkl"
lock = OUT / f"lock_{tag}"
if (OUT / f"tuned_{tag}.json").exists():
    print(f"[{tag}] already finished, skipping", flush=True)
    sys.exit(0)
if lock.exists():
    try:
        os.kill(int(lock.read_text()), 0)
        print(f"[{tag}] already running in process {lock.read_text()}, skipping", flush=True)
        sys.exit(0)
    except (OSError, ValueError):
        pass
lock.write_text(str(os.getpid()))

ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
P = nominal_params(geo)
nom = Model(P)
nodes = design_points(ref, P)
conds = training_conditions(ref, P)
save_json([c.as_dict() for c in conds], OUT / "training_conditions.json")
cs = ConditionSet(conds, ref, P, nom)
ev = Evaluator(name, cs, nom, nodes)
dim = len(ev.lb)
if optname != "apo":
    sys.exit("only the APO optimizer is provided")
Opt = APO
opt = Opt(ev.lb, ev.ub, ps=PS, iters=ITERS, seeds=RUN_SEEDS)


def save():
    tmp = ck.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(opt=opt.state(), elapsed=elapsed), f)
    os.replace(tmp, ck)


def evaluate(X):
    return ev(X.reshape(-1, dim)).reshape(RUNS, PS)


elapsed = 0.0
if ck.exists():
    st = pickle.load(open(ck, "rb"))
    opt.load(st["opt"])
    elapsed = st["elapsed"]
    print(f"[{tag}] resumed at iteration {opt.it}", flush=True)
else:
    t0 = time.time()
    X0 = opt.initial()
    opt.tell_initial(X0, evaluate(X0))
    elapsed += time.time() - t0
    save()
    print(f"[{tag}] initial population evaluated ({time.time()-t0:.1f} s), best {opt.F.min():.6f}", flush=True)

while opt.it < ITERS:
    t0 = time.time()
    Xn = opt.propose()
    opt.tell(Xn, evaluate(Xn))
    elapsed += time.time() - t0
    save()
    b = opt.F.min(axis=1)
    print(f"[{tag}] it {opt.it:3d}  best {b.min():.6f}  median-of-runs {np.median(b):.6f}  ({time.time()-t0:.1f} s, total {elapsed/60:.1f} min)", flush=True)

xb, fb = opt.best()
hist = np.array(opt.history)
summary = dict(controller=name, optimizer=optname, runs=RUNS, ps=PS, iters=ITERS, run_seeds=RUN_SEEDS,
               evaluations_per_run=opt.n_eval // RUNS, w_effort=W_EFFORT, w_contact=W_CONTACT,
               n_terrain_training=N_TERRAIN_TRAIN, condition_weights=ev.weights, lb=ev.lb, ub=ev.ub,
               best_theta_per_run=xb, best_J_per_run=fb, history=hist,
               best_run=int(np.argmin(fb)), best_theta=xb[int(np.argmin(fb))], best_J=float(fb.min()),
               elapsed_min=elapsed / 60, n_training_conditions=len(conds))
save_json(summary, OUT / f"tuned_{tag}.json")
print(f"[{tag}] done: best J {fb.min():.6f} (run {int(np.argmin(fb))}), median {np.median(fb):.6f}, {elapsed/60:.1f} min", flush=True)
lock.unlink(missing_ok=True)
