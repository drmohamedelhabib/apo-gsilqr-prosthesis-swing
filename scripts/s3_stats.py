"""Stage 3b: statistical analysis of the test results, as fixed in the analysis plan.

Per scenario (and for the pre-specified contact subgroup of the uneven-ground scenario) and per
outcome: medians with bootstrap 95% CIs (10,000 resamples, fixed seed); Friedman test across the
four controllers; Wilcoxon signed-rank tests of GS-I-LQR against each baseline with Holm
correction over the three comparisons; Hodges-Lehmann paired differences with distribution-free
95% CIs; matched-pairs rank-biserial effect sizes. Binary outcomes: Cochran's Q and exact
McNemar tests with Holm correction. Diverged trials rank worst. Secondary ablation analysis:
GS-I-LQR against its three ablations (Holm over three) for the primary outcome and the contact
impulse, in the uneven-ground scenario and its contact subgroup.

Usage: python3 -I scripts/s3_stats.py   (from the repository root)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap, wilcoxon, friedmanchisquare, binomtest, chi2, norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.tuning import save_json   # noqa: E402

ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
BASE = ["PID", "CTC-PID", "I-LQR"]
ABL = ["GS-I-LQR (no hold)", "GS-I-LQR (no scheduling)", "GS-I-LQR (no knee flexion)"]
RES = Path(os.environ.get("S3_RES", ROOT / "results" / "stage3"))   # override only for dry runs
met = json.load(open(RES / "test_metrics.json"))
sub = json.load(open(RES / "test_subgroups.json"))


def outcomes(M, idx=None):
    a = {k: np.array(v) for k, v in M.items()}
    if idx is not None:
        a = {k: v[idx] for k, v in a.items()}
    d = a["dur"]
    rh = np.degrees(np.sqrt(a["ise_h"] / d))
    rk = np.degrees(np.sqrt(a["ise_k"] / d))
    out = {
        "rmse": 0.5 * (rh + rk), "rmse_h": rh, "rmse_k": rk,
        "itae": a["itae_h"] + a["itae_k"],
        "min_clear": 100 * a["min_clear"], "impulse": a["impulse"], "max_fn": a["max_fn"],
        "knee_stop": a["knee_stop"], "peak_h": a["peak_h"], "peak_k": a["peak_k"], "effort": a["effort"],
        "sat": 100 * a["sat_time"] / d, "heel_err": 100 * a["heel_err"],
        "scuff": a["scuff"], "trip": a["trip"],
    }
    fail = a["failed"] > 0
    for k, v in out.items():
        if k in ("scuff", "trip"):
            out[k] = np.where(fail, 1.0, v)
        elif k == "min_clear":
            out[k] = np.where(fail, -np.inf, v)       # lower clearance is worse
        else:
            out[k] = np.where(fail, np.inf, v)
    return out, fail


CONT = ["rmse", "rmse_h", "rmse_k", "itae", "min_clear", "impulse", "max_fn", "knee_stop", "peak_h", "peak_k",
        "effort", "sat", "heel_err"]
BIN = ["scuff", "trip"]


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0.0
    for i, j in enumerate(order):
        run_max = max(run_max, (len(p) - i) * p[j])
        adj[j] = min(1.0, run_max)
    return adj


def hodges_lehmann(d, alpha=0.05):
    d = d[np.isfinite(d)]
    n = len(d)
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2.0)
    m = len(w)
    c = int(np.floor(n * (n + 1) / 4 - norm.ppf(1 - alpha / 2) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    c = max(c, 1)
    return float(np.median(w)), float(w[c - 1]), float(w[m - c])


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    tp, tm = r[d > 0].sum(), r[d < 0].sum()
    return float((tp - tm) / (tp + tm))


def med_ci(x, seed):
    x = x[np.isfinite(x)]
    if np.all(x == x[0]):
        return float(x[0]), float(x[0]), float(x[0])
    b = bootstrap((x,), np.median, n_resamples=10000, method="percentile", random_state=seed)
    return float(np.median(x)), float(b.confidence_interval.low), float(b.confidence_interval.high)


def paired(a, b):
    """Wilcoxon signed-rank p, Hodges-Lehmann difference (a - b) with 95% CI, rank-biserial r."""
    d = a - b
    fin = np.isfinite(d)
    if np.all(d[fin] == 0) and fin.all():
        p = 1.0
    else:
        aa, bb = np.where(np.isinf(a), 1e300 * np.sign(a), a), np.where(np.isinf(b), 1e300 * np.sign(b), b)
        dd = aa - bb
        p = 1.0 if np.all(dd == 0) else float(wilcoxon(aa, bb, zero_method="wilcox").pvalue)
    return dict(p=p, hl=hodges_lehmann(d), rb=rank_biserial(np.where(np.isfinite(d), d, np.sign(d))))


def analyse(Mset, idx=None):
    O = {k: outcomes(Mset[k], idx)[0] for k in ORDER}
    r = {"n": int(len(O["GS-I-LQR"]["rmse"])), "failures": {k: int(outcomes(Mset[k], idx)[1].sum()) for k in ORDER}}
    for o in CONT:
        X = np.column_stack([O[k][o] for k in ORDER])
        entry = {"median": {k: med_ci(X[:, i], seed=1234 + i) for i, k in enumerate(ORDER)}}
        Xf = np.where(np.isinf(X), 1e300 * np.sign(X), X)
        entry["friedman_p"] = 1.0 if np.all(np.ptp(Xf, axis=1) == 0) else float(friedmanchisquare(*Xf.T).pvalue)
        comps = {b: paired(O["GS-I-LQR"][o], O[b][o]) for b in BASE}
        for b, pa in zip(BASE, holm([comps[b]["p"] for b in BASE])):
            comps[b]["p_holm"] = float(pa)
        entry["vs"] = comps
        r[o] = entry
    for o in BIN:
        X = np.column_stack([O[k][o] for k in ORDER]).astype(int)
        k_ = X.shape[1]
        C, R, N = X.sum(axis=0), X.sum(axis=1), X.sum()
        den = k_ * N - np.sum(R ** 2)
        Q = (k_ - 1) * (k_ * np.sum(C ** 2) - N ** 2) / den if den > 0 else 0.0
        entry = {"rate": {k: float(100 * X[:, i].mean()) for i, k in enumerate(ORDER)},
                 "count": {k: int(X[:, i].sum()) for i, k in enumerate(ORDER)},
                 "cochran_q": float(Q), "cochran_p": float(chi2.sf(Q, k_ - 1)) if den > 0 else 1.0}
        comps, ps = {}, []
        g = X[:, ORDER.index("GS-I-LQR")]
        for b in BASE:
            x = X[:, ORDER.index(b)]
            nb, nc = int(np.sum((g == 1) & (x == 0))), int(np.sum((g == 0) & (x == 1)))
            p = float(binomtest(nb, nb + nc, 0.5).pvalue) if nb + nc > 0 else 1.0
            comps[b] = dict(gs_only=nb, base_only=nc, p=p)
            ps.append(p)
        for b, pa in zip(BASE, holm(ps)):
            comps[b]["p_holm"] = float(pa)
        entry["vs"] = comps
        r[o] = entry
    return r


def ablation(Mset, idx=None):
    G = outcomes(Mset["GS-I-LQR"], idx)[0]
    out = {}
    for o in ("rmse", "impulse"):
        e = {"median": {k: med_ci(outcomes(Mset[k], idx)[0][o], seed=4321) for k in ["GS-I-LQR"] + ABL}}
        comps = {a: paired(G[o], outcomes(Mset[a], idx)[0][o]) for a in ABL}
        for a, pa in zip(ABL, holm([comps[a]["p"] for a in ABL])):
            comps[a]["p_holm"] = float(pa)
        e["vs"] = comps
        out[o] = e
    return out


res = {}
for kind, M in met.items():
    res[kind] = analyse(M)
    m = res[kind]["rmse"]["median"]
    print(f"{kind:8s} n={res[kind]['n']} RMSE medians: " + ", ".join(f"{k} {m[k][0]:.3f}" for k in ORDER) +
          f" | Friedman p {res[kind]['rmse']['friedman_p']:.3g} | GS vs " +
          ", ".join(f"{b}: p_holm {res[kind]['rmse']['vs'][b]['p_holm']:.3g}, HL {res[kind]['rmse']['vs'][b]['hl'][0]:+.3f}" for b in BASE))
idx = np.flatnonzero(sub["terrain"]["in_path"])
res["terrain_contact"] = analyse(met["terrain"], idx)
m = res["terrain_contact"]["rmse"]["median"]
print(f"terrain contact subgroup n={len(idx)} RMSE medians: " + ", ".join(f"{k} {m[k][0]:.3f}" for k in ORDER))
res["ablation"] = {"terrain": ablation(met["terrain"]), "terrain_contact": ablation(met["terrain"], idx)}
for g, a in res["ablation"].items():
    for o, e in a.items():
        print(f"ablation {g:16s} {o:8s} " + ", ".join(f"{k}: {e['vs'][k]['hl'][0]:+.4f} (p_holm {e['vs'][k]['p_holm']:.3g})" for k in ABL))
save_json(res, RES / "test_stats.json")
print("saved")
