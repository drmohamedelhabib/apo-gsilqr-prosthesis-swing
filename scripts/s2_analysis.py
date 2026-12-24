"""Stage 2c: tuning statistics, training-set check, ablation and figures.

Usage, from the repository root, after all tuning jobs:
    python3 -I scripts/s2_analysis.py
Environment variables S2_RES and S2_FIG override the result and figure folders (dry runs).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.ticker           # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from gsilqr.reference import Reference                                   # noqa: E402
from gsilqr.model import Model                                           # noqa: E402
from gsilqr.simulate import ConditionSet, run, fitness                   # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, training_conditions,  # noqa: E402
                           Evaluator, save_json, W_EFFORT, W_CONTACT)
from gsilqr.lqr import weights_from_log, ilqr_gain                       # noqa: E402
from s2_contact_rate import penetration                                  # noqa: E402

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "figure.dpi": 200,   # curves are simplified at this resolution, so it affects the drawn points
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
})
STY = {"PID": dict(c="#D55E00", ls=(0, (6, 1.6, 1.4, 1.6))), "CTC-PID": dict(c="#009E73", ls=(0, (2.2, 1.2))),
       "I-LQR": dict(c="#CC79A7", ls=(0, (5, 1.5))), "GS-I-LQR": dict(c="#0072B2", ls="-")}
ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
RES = Path(os.environ.get("S2_RES", ROOT / "results" / "stage2"))
FIG = Path(os.environ.get("S2_FIG", ROOT / "figures" / "stage2"))
FIG.mkdir(parents=True, exist_ok=True)
D = np.degrees

S = {name: json.load(open(RES / f"tuned_{name}_apo.json")) for name in ORDER}


def at_bound(th, lb, ub, tol=0.02):
    th, lb, ub = map(np.asarray, (th, lb, ub))
    return [i for i in range(len(th)) if min(th[i] - lb[i], ub[i] - th[i]) < tol * (ub[i] - lb[i])]


# ------------------------------------------------------------------ tuning statistics
stats = {}
for k, s in S.items():
    f = np.array(s["best_J_per_run"])
    th = np.array(s["best_theta"])
    stats[k] = dict(best=float(f.min()), median=float(np.median(f)), q1=float(np.percentile(f, 25)),
                    q3=float(np.percentile(f, 75)), worst=float(f.max()),
                    within1=int(np.sum(f <= 1.01 * f.min())), within5=int(np.sum(f <= 1.05 * f.min())),
                    n_par=len(th), at_bound=at_bound(th, s["lb"], s["ub"]), theta=th.tolist(),
                    minutes=s["elapsed_min"], evals=s["evaluations_per_run"],
                    iters_done=len(s["history"]) - 1)
    print(f"{k:15s} best {f.min():.6f} median {np.median(f):.6f} IQR [{np.percentile(f,25):.6f}, {np.percentile(f,75):.6f}] "
          f"worst {f.max():.6f} within1% {stats[k]['within1']} at-bound {stats[k]['at_bound']}")

# ------------------------------------------------------------------ final parameters (best APO run)
FINAL = {}
for k in ORDER:
    s = S[k]
    FINAL[k] = dict(theta=list(map(float, s["best_theta"])), J=float(s["best_J"]), source=f"{k} (APO)",
                    lb=s["lb"], ub=s["ub"], at_bound_final_space=at_bound(s["best_theta"], s["lb"], s["ub"]))
    print(f"final {k}: J {FINAL[k]['J']:.6f}, at bound: {FINAL[k]['at_bound_final_space']}")
save_json(FINAL, RES / "final_params.json")

# ------------------------------------------------------------------ physical parameters
ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
P = nominal_params(geo)
nom = Model(P)
nodes = design_points(ref, P)
phys = {}
for k in ORDER:
    th = np.array(FINAL[k]["theta"]) if k in FINAL else np.array(stats[k]["theta"])
    if k in ("PID", "CTC-PID"):
        g = 10.0 ** th
        phys[k] = dict(Kp=g[0:2].tolist(), Ki=g[2:4].tolist(), Kd=g[4:6].tolist())
    else:
        qd, rd = weights_from_log(th[:7])
        keys = ["free"] if k == "I-LQR" else ["free", "near"]
        phys[k] = dict(Q=qd.tolist(), R=rd.tolist(),
                       K={n: ilqr_gain(nodes[n]["Aa"], nodes[n]["Ba"], qd, rd).tolist() for n in keys})
        if k.startswith("GS"):
            phys[k]["t_rel"] = float(10.0 ** th[7])
            phys[k]["lift_deg"] = float(th[8])

# ------------------------------------------------------------------ training-set check of the tuned controllers
conds = training_conditions(ref, P)
save_json([c.as_dict() for c in conds], RES / "training_conditions.json")
nc = len(conds)
cs = ConditionSet(conds, ref, P, nom)
kinds = np.array([c.kind for c in conds])
depth = np.full(nc, -np.inf)
ter = np.flatnonzero(kinds == "terrain")
depth[ter] = penetration([conds[i] for i in ter], ref, P)
i_ex = int(np.argmax(depth))                    # deepest bump in the nominal foot path
check, recs = {}, {}
for k in ORDER:
    ctrl_name = "GS-I-LQR" if k.startswith("GS") else k
    ev = Evaluator(ctrl_name, cs, nom, nodes)
    th_k = FINAL[k]["theta"] if k in FINAL else stats[k]["theta"]
    J, M = ev(np.array([th_k]), return_metrics=True)
    rmse_h = D(np.sqrt(M["ise_h"] / M["dur"]))
    rmse_k = D(np.sqrt(M["ise_k"] / M["dur"]))
    cont = M["impulse"] > 0
    check[k] = dict(J=float(J[0]), itae=float((M["itae_h"] + M["itae_k"]) @ ev.weights),
                    rmse_h=float(rmse_h.mean()), rmse_k=float(rmse_k.mean()),
                    rmse_h_nocontact=float(rmse_h[~cont].mean()), rmse_k_nocontact=float(rmse_k[~cont].mean()),
                    peak_h=float(M["peak_h"].max()), peak_k=float(M["peak_k"].max()),
                    fb_effort=float(M["fb_effort"].mean()), scuffs=int(M["scuff"].sum()),
                    trips=int(M["trip"].sum()), max_fn=float(M["max_fn"].max()),
                    impulse=float(M["impulse"].sum()), heel_contact_cm=float(100 * M["heel_err"][cont].mean()),
                    sat=float(M["sat_time"].mean()), failed=int(M["failed"].sum()),
                    per_condition=dict(itae=(M["itae_h"] + M["itae_k"]).tolist(), rmse_h=rmse_h.tolist(),
                                       rmse_k=rmse_k.tolist(), max_fn=M["max_fn"].tolist(),
                                       impulse=M["impulse"].tolist(), heel_err=M["heel_err"].tolist()))
    # contact conditions: time histories (the deepest one is plotted), contact durations
    cidx = np.flatnonzero(depth > 0)
    ev.configure(np.array([th_k]), len(cidx))
    _, rec = run(cs, ev.ctrl, cidx, record=np.arange(len(cidx)))
    j = int(np.flatnonzero(cidx == i_ex)[0])
    recs[k] = {kk: vv[..., j:j + 1] for kk, vv in rec.items()}
    check[k]["contact_ms"] = [float(1e3 * np.sum(rec["fn"][:, i] > 1.0) * 1e-3) for i in range(len(cidx))]
    check[k]["contact_peak_N"] = [float(rec["fn"][:, i].max()) for i in range(len(cidx))]
    print(f"{k:15s} training check: J {J[0]:.6f}, RMSE hip/knee {rmse_h.mean():.2f}/{rmse_k.mean():.2f} deg, "
          f"peak {M['peak_h'].max():.1f}/{M['peak_k'].max():.1f} N m, scuffs {int(M['scuff'].sum())}, "
          f"impulse {M['impulse'].sum():.2f} N s, max fn {M['max_fn'].max():.0f} N")

# ------------------------------------------------------------------ parameters on a search bound: sensitivity
# A parameter that ends on a bound is moved 0.5, 1, 2 and 4 decades beyond it (all parameters are
# searched on a log10 scale), the others fixed, to see whether the bound restricts the controller.
bound_sens = {}
for k in ORDER:
    th = np.array(FINAL[k]["theta"])
    lb, ub = np.array(FINAL[k]["lb"]), np.array(FINAL[k]["ub"])
    for i in FINAL[k]["at_bound_final_space"]:
        if k.startswith("GS") and i == 8:
            continue                       # knee-lift amplitude: linear scale, reported separately
        sgn = -1.0 if th[i] - lb[i] < ub[i] - th[i] else 1.0
        edge = lb[i] if sgn < 0 else ub[i]
        steps = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
        X = np.repeat(th[None], len(steps), axis=0)
        X[:, i] = edge + sgn * steps
        evb = Evaluator(k, cs, nom, nodes)
        Jb = evb(X)
        bound_sens[f"{k}:{i}"] = dict(controller=k, index=int(i), side="lower" if sgn < 0 else "upper",
                                      values=X[:, i].tolist(), J=Jb.tolist(),
                                      max_rel_change_pct=float(100 * np.max(np.abs(Jb / Jb[0] - 1))))
        print(f"bound sensitivity {k} parameter {i}: J change up to {bound_sens[f'{k}:{i}']['max_rel_change_pct']:.3f}% "
              f"over {X[:, i].round(2).tolist()}")

# ------------------------------------------------------------------ resolution of the fitness
# Tiny changes of the log-scale parameters (sd 0.001, i.e. gain changes of about 0.2%) move the
# fitness through the sensor quantization; the spread sets the smallest meaningful difference.
resolution = {}
rng_res = np.random.default_rng(7)
for k in ("I-LQR", "GS-I-LQR"):
    th = np.array(FINAL[k]["theta"])
    X = np.repeat(th[None], 25, axis=0)
    X[1:, :8 if k == "GS-I-LQR" else 7] += rng_res.normal(0, 0.001, (24, 8 if k == "GS-I-LQR" else 7))
    Jr = Evaluator(k, cs, nom, nodes)(X)
    rel = 100 * (Jr[1:] / Jr[0] - 1)
    resolution[k] = dict(sd_pct=float(rel.std()), max_abs_pct=float(np.abs(rel).max()))
    print(f"fitness resolution {k}: sd {rel.std():.3f}%, largest change {np.abs(rel).max():.3f}%")

# ------------------------------------------------------------------ ablation of the tuned GS-I-LQR (training set)
ev = Evaluator("GS-I-LQR", cs, nom, nodes)
thg = np.array([FINAL["GS-I-LQR"]["theta"]])
abl = {}
for lab, equal, hold, lift in (("GS-I-LQR (tuned)", False, True, True),
                               ("without integrator hold", False, False, True),
                               ("without scheduling (near gain = free gain)", True, True, True),
                               ("without knee-flexion response", False, True, False),
                               ("without all three (I-LQR with the GS-I-LQR weights)", True, False, False)):
    ev.configure(thg, nc)
    if equal:
        ev.ctrl.Kn = np.stack([ev.ctrl.Kn[0], ev.ctrl.Kn[0]])
    ev.ctrl.hold_enabled = hold
    ev.ctrl.lift_enabled = lift
    M, _ = run(cs, ev.ctrl, np.arange(nc))
    Jab = float(fitness(M, nc, W_EFFORT, W_CONTACT, ev.weights)[0])
    cont = M["impulse"] > 0
    abl[lab] = dict(J=Jab, impulse=float(M["impulse"].sum()), heel_contact_cm=float(100 * M["heel_err"][cont].mean()),
                    itae=float((M["itae_h"] + M["itae_k"]) @ ev.weights))
    print(f"ablation {lab:48s} J {Jab:.6f} impulse {abl[lab]['impulse']:.2f} heel {abl[lab]['heel_contact_cm']:.2f} cm")

save_json(dict(stats=stats, phys=phys, check=check, final=FINAL, ablation=abl, bound_sensitivity=bound_sens,
               resolution=resolution, w_effort=W_EFFORT,
               w_contact=W_CONTACT, contact_conditions=np.flatnonzero(depth > 0).tolist(),
               nominal_path_depth_cm=(100 * depth[ter]).tolist(), example_condition=conds[i_ex].as_dict(),
               example_index=i_ex), RES / "stage2_summary.json")

# ------------------------------------------------------------------ Figure S5: convergence
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(width_ratios=[1.45, 1]))
allmed = []
for k in ORDER:
    h = np.array(S[k]["history"])          # (iters+1, runs)
    it = np.arange(h.shape[0])
    med = np.median(h, axis=1)
    lo, hi = np.percentile(h, 25, axis=1), np.percentile(h, 75, axis=1)
    allmed.append(med)
    st = STY[k]
    ax[0].plot(it, med * 1e3, color=st["c"], ls=st["ls"], lw=1.2, label=k)
    ax[0].fill_between(it, lo * 1e3, hi * 1e3, color=st["c"], alpha=0.15, lw=0)
ax[0].set_xlabel("Iteration")
ax[0].set_ylabel(r"Best fitness $J$ ($\times10^{-3}$)")
ax[0].set_xlim(0, 100)
ax[0].set_yscale("log")
lo_y = 0.95 * min(m.min() for m in allmed) * 1e3
hi_y = 1.05 * max(np.percentile(np.array(S[k]["history"])[0], 75) for k in S) * 1e3
ax[0].set_ylim(lo_y, hi_y)
ticks = [v for v in (2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20) if lo_y <= v <= hi_y]
ax[0].set_yticks(ticks)
ax[0].set_yticklabels([f"{v:g}" for v in ticks])
ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].legend(loc="upper right", frameon=False, handlelength=2.4)
ax[0].set_title("(a) best fitness so far", loc="left", fontsize=8)
pos = np.arange(len(ORDER))
for i, k in enumerate(ORDER):
    f = np.array(S[k]["best_J_per_run"]) * 1e3
    jit = (np.random.default_rng(i).random(len(f)) - 0.5) * 0.3
    ax[1].plot(np.full_like(f, i) + jit, f, "o", ms=2.6, mfc="none", mec=STY[k]["c"], mew=0.7)
    ax[1].plot([i - 0.25, i + 0.25], [np.median(f)] * 2, color="k", lw=1.0)
ax[1].set_xticks(pos)
ax[1].set_xticklabels(["PID", "CTC-PID", "I-LQR", "GS-I-LQR"])
ax[1].set_ylabel(r"Final $J$ ($\times10^{-3}$)")
ax[1].set_title("(b) final fitness of every run", loc="left", fontsize=8)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(FIG / "figS5_tuning.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Figure S6: training catch example
fig, ax = plt.subplots(3, 2, figsize=(6.6, 5.6), sharex=True)
n_sw = int(round(cs.dur[i_ex] / 1e-3)) + 1          # plot the swing only (the reference is held afterwards)
t = np.arange(n_sw) * 1e-3
recs = {k: {kk: vv[:n_sw] for kk, vv in r.items()} for k, r in recs.items()}
for k in ORDER:
    r = recs[k]
    st = STY[k]
    kw = dict(color=st["c"], ls=st["ls"], lw=1.0)
    ax[0, 0].plot(t, D(r["q"][:, 0, 0] - r["qr"][:, 0, 0]), label=k, **kw)
    ax[0, 1].plot(t, D(r["q"][:, 1, 0] - r["qr"][:, 1, 0]), **kw)
    ax[1, 0].plot(t, r["tau"][:, 0, 0], **kw)
    ax[1, 1].plot(t, r["tau"][:, 1, 0], **kw)
    ax[2, 0].plot(t, r["fn"][:, 0], **kw)
ax[2, 1].plot(t, recs["GS-I-LQR"]["sigma"][:, 0], color=STY["GS-I-LQR"]["c"], lw=1.0)
fn = recs["GS-I-LQR"]["fn"][:, 0]
on = np.where(fn > 1)[0]
for a in ax.ravel():
    if len(on):
        a.axvspan(t[on[0]], t[on[-1]], color="0.88", lw=0)
    a.set_xlim(0, t[-1])
ax[0, 0].set_ylabel("Hip error (deg)")
ax[0, 1].set_ylabel("Knee error (deg)")
ax[1, 0].set_ylabel(r"Hip torque (N$\cdot$m)")
ax[1, 1].set_ylabel(r"Knee torque (N$\cdot$m)")
ax[2, 0].set_ylabel("Normal contact force (N)")
ax[2, 1].set_ylabel(r"GS-I-LQR schedule $\sigma$")
ax[2, 1].set_ylim(-0.03, 1.05)
ax[2, 0].set_xlabel("Time after toe-off (s)")
ax[2, 1].set_xlabel("Time after toe-off (s)")
ax[0, 0].legend(loc="upper left", frameon=False, ncol=2, handlelength=2.4)
for a, lab in zip(ax.ravel(), "abcdef"):
    a.text(0.97, 0.95, f"({lab})", transform=a.transAxes, ha="right", va="top")
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=1.0)
fig.savefig(FIG / "figS6_training_catch.pdf")
plt.close(fig)
print("figures written")
