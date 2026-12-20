"""Stage 2a: check the APO implementation on standard test functions.

Seven-dimensional sphere, Rosenbrock, Rastrigin and Ackley functions; budget 5050 evaluations
(population 50, 100 iterations) as in the controller tuning; 30 seeded runs. Uniform random
search with the same number of evaluations is the reference.

Usage: python3 -I scripts/s2_optimizer_check.py   (from the repository root)
Output: results/stage2_optimizer_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.apo import APO      # noqa: E402

DIM, PS, ITERS, RUNS = 7, 50, 100, 30
SEEDS = list(range(1000, 1000 + RUNS))


def sphere(x):
    return np.sum(x ** 2, axis=-1)


def rosenbrock(x):
    return np.sum(100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2, axis=-1)


def rastrigin(x):
    return 10 * x.shape[-1] + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x), axis=-1)


def ackley(x):
    n = x.shape[-1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=-1) / n))
            - np.exp(np.sum(np.cos(2 * np.pi * x), axis=-1) / n) + 20 + np.e)


FUNCS = {"Sphere": (sphere, 100.0), "Rosenbrock": (rosenbrock, 30.0),
         "Rastrigin": (rastrigin, 5.12), "Ackley": (ackley, 32.0)}


def drive(opt, f):
    X = opt.initial()
    opt.tell_initial(X, f(X))
    while opt.it < ITERS:
        Xn = opt.propose()
        opt.tell(Xn, f(Xn))
    return opt


out = {}
for name, (f, b) in FUNCS.items():
    lb, ub = -b * np.ones(DIM), b * np.ones(DIM)
    apo = drive(APO(lb, ub, ps=PS, iters=ITERS, seeds=SEEDS), f)
    rs = [f(np.random.default_rng(s).uniform(lb, ub, (PS * (ITERS + 1), DIM))).min() for s in SEEDS]
    res = {"APO": apo.best()[1], "Random search": np.array(rs)}
    out[name] = {k: dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))
                 for k, v in res.items()}
    out[name]["apo_history_median"] = list(map(float, np.median(np.array(apo.history), axis=1)))
    print(name, " | ".join(f"{k}: {np.median(v):.3g} [{np.percentile(v,25):.3g}, {np.percentile(v,75):.3g}]" for k, v in res.items()))
    print("   evaluations per APO run:", apo.n_eval // RUNS)
json.dump(out, open(ROOT / "results" / "stage2_optimizer_check.json", "w"), indent=1)
