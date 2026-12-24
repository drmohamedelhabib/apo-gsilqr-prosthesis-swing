"""Stage 4: additional figures, design checks and tables for the manuscript.

Uses only stored inputs and results (no new test-set evaluation):
  - fig_scenarios.pdf      nominal foot path in the ground frame and the uneven-ground test bumps
  - fig_scheduling.pdf     clearance and scheduling variable along the nominal swing, and the two
                           scheduling functions of GS-I-LQR
  - fig_tuned_gains.pdf    closed-loop poles of the tuned design models (also for a frozen scheduling
                           variable at poses along the whole swing) and the state-feedback gains
  - fig_forest.pdf         paired differences of the primary outcome, GS-I-LQR against each baseline
  - fig_contact_trial.pdf  contact impulse against bump depth, and the contact response of
                           GS-I-LQR in the representative contact trial (re-simulated with logging;
                           the trajectories equal the stored ones in results/stage3/example_terrain.json)
  - fig_secondary.pdf      actuator effort and heel placement error without contact
Also writes results/stage4_design_checks.json, results/tables/rows_gains.tex and
results/tables/numbers_design.tex. The design checks include the open-loop and closed-loop
eigenvalues of the design models, the frozen-scheduling stability sweep, the toe displacement per
degree of knee flexion at the design poses, the contact signal that load-cell noise alone produces
in the test trials without contact (all GS-I-LQR test trials are re-simulated and compared with
the stored results), and the Spearman correlation between contact impulse and bump height in the
contact subgroup (descriptive).

Usage: python3 -I scripts/s4_figures.py   (from the repository root, after stages 1-3)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                         # noqa: E402
from gsilqr.model import Model                                                 # noqa: E402
from gsilqr.scenarios import KINDS, draw                                       # noqa: E402
from gsilqr.simulate import ConditionSet, run                                  # noqa: E402
from gsilqr.controllers import smoothstep, GSILQR                              # noqa: E402
from gsilqr.lqr import linearize, augment, ilqr_gain, weights_from_log        # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, toe_bump_range,     # noqa: E402
                           Evaluator, save_json, TEST_SEED)

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "figure.dpi": 200,   # curves are simplified at this resolution, so it affects the drawn points
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
})
ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
SHORT = {"PID": "PID", "CTC-PID": "CTC", "I-LQR": "I-LQR", "GS-I-LQR": "GS"}
COL = {"PID": "#D55E00", "CTC-PID": "#009E73", "I-LQR": "#CC79A7", "GS-I-LQR": "#0072B2"}
LS = {"PID": (0, (6, 1.6, 1.4, 1.6)), "CTC-PID": (0, (2.2, 1.2)), "I-LQR": (0, (5, 1.5)), "GS-I-LQR": "-"}
FIG = ROOT / "figures" / "stage4"
FIG.mkdir(parents=True, exist_ok=True)
TAB = ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
RES3 = ROOT / "results" / "stage3"

ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
P = nominal_params(geo)
nom = Model(P)
nodes = design_points(ref, P)
final = json.load(open(ROOT / "results/stage2/final_params.json"))
theta = {k: np.array(final[k]["theta"]) for k in ORDER}
met = json.load(open(RES3 / "test_metrics.json"))
sub = json.load(open(RES3 / "test_subgroups.json"))
st = json.load(open(RES3 / "test_stats.json"))
checks = {}

# ---------------------------------------------------------------- nominal swing kinematics
tau = np.arange(0.0, ref.duration + 1e-9, 1e-3)
qn, dqn, ddqn = ref.swing(tau)
pct = 100.0 * (ref.swing_start + tau / ref.period)
phi1, phi2 = nom.to_abs(qn.T)
yg0 = float(nom.y_ground[0])
v = float(P.v_walk)
paths = {}
for name, r in (("toe", nom.r_toe), ("heel", nom.r_heel)):
    px, py = nom.point(phi1, phi2, r)[:2]
    paths[name] = (px + v * tau, py - yg0)
clear = np.minimum(paths["toe"][1], paths["heel"][1])
s_clear = 1.0 - smoothstep((clear - GSILQR.h0) / (GSILQR.h1 - GSILQR.h0))

# ---------------------------------------------------------------- figure: scenarios
conds = draw("terrain", 250, TEST_SEED * 1000 + 17 * (KINDS.index("terrain") + 1), toe_bump_range(ref, P), lhs=False)
inpath = np.array(sub["terrain"]["in_path"])
depth = np.array(sub["terrain"]["depth_cm"])
bx = np.array([c.bump_x for c in conds])
bh = np.array([c.bump_h for c in conds])
bw = np.array([c.bump_w for c in conds])
brange = toe_bump_range(ref, P)

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]
xs = np.linspace(-0.45, 0.95, 1400)
pick = [int(np.flatnonzero(inpath)[np.argmax(depth[inpath])]),
        int(np.flatnonzero(inpath)[np.argsort(depth[inpath])[len(np.flatnonzero(inpath)) // 2]]),
        int(np.flatnonzero(~inpath)[np.argmax(bh[~inpath])])]
styles = [("deepest test bump", "#D55E00"), ("median in-path bump", "#0072B2"), ("tallest bump below the path", "0.45")]
for j, (lab, c) in zip(pick, styles):
    u = (xs - bx[j]) / bw[j]
    yb = np.where(np.abs(u) < 0.5, 0.5 * bh[j] * (1 + np.cos(2 * np.pi * u)), 0.0)
    ax.plot(xs, 100 * yb, color=c, lw=0.9, label=lab)
ax.axvspan(brange[0], brange[1], color="0.85", alpha=0.6, lw=0, label="range of bump centres")
ax.plot(paths["toe"][0], 100 * paths["toe"][1], color="k", lw=1.2, label="toe path")
ax.plot(paths["heel"][0], 100 * paths["heel"][1], color="k", lw=1.0, ls=(0, (3, 1.5)), label="heel path")
ax.axhline(0, color="k", lw=0.6)
ax.set_xlim(-0.45, 0.95)
ax.set_ylim(-0.2, 8.5)
ax.set_xlabel("Horizontal position in the ground frame (m)")
ax.set_ylabel("Height above the nominal ground (cm)")
ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=2.2)
ax.set_title("(a)", fontsize=9, loc="left")
ax = axs[1]
ax.scatter(bx[~inpath], 100 * bh[~inpath], s=9, facecolors="none", edgecolors="0.45", lw=0.6, label=f"below the foot path ($n={int((~inpath).sum())}$)")
ax.scatter(bx[inpath], 100 * bh[inpath], s=9, c="#0072B2", lw=0, label=f"contact subgroup ($n={int(inpath.sum())}$)")
ax.set_xlabel("Bump centre (m)")
ax.set_ylabel("Bump height (cm)")
ax.set_ylim(0.3, 3.6)
ax.legend(loc="upper left", frameon=False, handletextpad=0.3)
ax.set_title("(b)", fontsize=9, loc="left")
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(FIG / "fig_scenarios.pdf")
plt.close(fig)

# ---------------------------------------------------------------- design checks: gains and frozen poles
qd, rd = weights_from_log(theta["GS-I-LQR"][:7])
qdi, rdi = weights_from_log(theta["I-LQR"][:7])
Aa_f, Ba_f = augment(nodes["free"]["A"], nodes["free"]["B"])
Aa_n, Ba_n = augment(nodes["near"]["A"], nodes["near"]["B"])
K_free = ilqr_gain(Aa_f, Ba_f, qd, rd)
K_near = ilqr_gain(Aa_n, Ba_n, qd, rd)
K_il = ilqr_gain(Aa_f, Ba_f, qdi, rdi)
eig = {"I-LQR": np.linalg.eigvals(Aa_f - Ba_f @ K_il), "GS-I-LQR, free": np.linalg.eigvals(Aa_f - Ba_f @ K_free),
       "GS-I-LQR, near ground": np.linalg.eigvals(Aa_n - Ba_n @ K_near)}
mlin = Model(P)
mlin.use_friction = mlin.use_stops = False
mlin.use_contact = False
cloud, worst, worst_at = [], -np.inf, None
for p in np.linspace(60.0, 100.0, 81):
    tt = (p / 100.0 - ref.swing_start) * ref.period
    q, dq, ddq = ref.swing(np.array([tt]))
    t0 = mlin.inverse_dynamics(q.T, dq.T, ddq.T)[:, 0]
    A, B = linearize(mlin, q[0], dq[0], t0)
    Aa, Ba = augment(A, B)
    for s in np.linspace(0.0, 1.0, 21):
        ev = np.linalg.eigvals(Aa - Ba @ ((1 - s) * K_free + s * K_near))
        cloud.append(ev)
        if ev.real.max() > worst:
            worst, worst_at = float(ev.real.max()), (float(p), float(s))
cloud = np.concatenate(cloud)
wn = {k: np.abs(e) for k, e in eig.items()}
zeta = {k: -e.real / np.abs(e) for k, e in eig.items()}
checks["frozen_max_real"] = worst
checks["frozen_max_real_at_pct_sigma"] = worst_at
checks["design_eigs"] = {k: [[float(z.real), float(z.imag)] for z in np.sort_complex(e)] for k, e in eig.items()}
checks["design_wn_range"] = {k: [float(w.min()), float(w.max())] for k, w in wn.items()}
checks["design_min_damping"] = {k: float(z.min()) for k, z in zeta.items()}
checks["K_free"] = K_free.tolist()
checks["K_near"] = K_near.tolist()
checks["K_ilqr"] = K_il.tolist()
checks["nominal_sigma_toeoff"] = float(s_clear[0])
mid = (pct > 70.0) & (pct < 85.0)
i_mtc = np.flatnonzero(mid)[np.argmin(paths["toe"][1][mid])]
checks["nominal_sigma_mtc"] = float(s_clear[i_mtc])
checks["nominal_mtc_pct"] = float(pct[i_mtc])
checks["nominal_clear_min_cm"] = float(100 * clear.min())
checks["nominal_sigma_zero_after_pct"] = float(pct[np.flatnonzero(s_clear > 1e-9)[-1]])

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.45))
ax = axs[0]
ax.plot(pct, 100 * clear, color="k", lw=1.0, label=r"clearance $\hat h$")
ax.axhline(100 * GSILQR.h1, color="0.6", lw=0.6, ls=":")
ax.set_xlabel("Gait cycle (\\%)")
ax.set_ylabel(r"Clearance $\hat h$ (cm)")
ax.set_xlim(60, 100)
ax2 = ax.twinx()
ax2.plot(pct, s_clear, color="#0072B2", lw=1.2)
ax2.set_ylabel(r"$\sigma$", color="#0072B2")
ax2.set_ylim(-0.03, 1.03)
ax2.tick_params(axis="y", colors="#0072B2", direction="in")
ax.text(84.5, 100 * GSILQR.h1 - 0.15, r"$h_1=3$ cm", fontsize=7, color="0.4", va="top")
ax.text(0.0, 1.30, "(a)", fontsize=9, transform=ax.transAxes, ha="left", va="bottom")
ax = axs[1]
hh = np.linspace(-1.0, 5.0, 400)
ax.plot(hh, 1.0 - smoothstep((hh / 100.0 - GSILQR.h0) / (GSILQR.h1 - GSILQR.h0)), color="k", lw=1.0)
ax.set_xlabel(r"Estimated clearance $\hat h$ (cm)")
ax.set_ylabel(r"$s_c$, $s_l$")
ax.set_ylim(-0.03, 1.03)
axb = ax.twiny()
ff = np.linspace(0.0, 40.0, 400)
axb.plot(ff, smoothstep((ff - GSILQR.F0) / (GSILQR.F1 - GSILQR.F0)), color="#D55E00", lw=1.0, ls=(0, (4, 1.5)))
axb.set_xlabel(r"Measured load $F_m$ (N)", color="#D55E00")
axb.tick_params(axis="x", colors="#D55E00", direction="in")
ax.text(2.6, 0.55, r"$s_c(\hat h)$", fontsize=8)
ax.text(0.2, 0.25, r"$s_l(F_m)$", fontsize=8, color="#D55E00")
ax.text(0.0, 1.30, "(b)", fontsize=9, transform=ax.transAxes, ha="left", va="bottom")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(FIG / "fig_scheduling.pdf")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
ax = axs[0]
ax.scatter(cloud.real, cloud.imag, s=1.2, c="0.80", lw=0, label=r"all poses, $\sigma\in[0,1]$", rasterized=True)
mk = {"I-LQR": ("s", COL["I-LQR"]), "GS-I-LQR, free": ("o", COL["GS-I-LQR"]), "GS-I-LQR, near ground": ("^", "#E69F00")}
for k, e in eig.items():
    ax.scatter(e.real, e.imag, s=16, marker=mk[k][0], facecolors="none", edgecolors=mk[k][1], lw=0.8, label=k)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel(r"Re$(\lambda)$ (s$^{-1}$)")
ax.set_ylabel(r"Im$(\lambda)$ (rad/s)")
ax.set_xlim(-55, 5)
ax.set_ylim(-68, 50)
ax.legend(loc="lower center", frameon=False, fontsize=6.6, handletextpad=0.2, borderpad=0.2, ncol=2, columnspacing=0.8)
ax.set_title("(a)", fontsize=9, loc="left")
ax = axs[1]
labels = ["$q_h$", "$q_k$", r"$\dot q_h$", r"$\dot q_k$", "$z_h$", "$z_k$"]
xpos = np.arange(6)
w = 0.13
for i, (lab, K, c) in enumerate([("I-LQR", K_il, COL["I-LQR"]), (r"GS, $\mathbf{K}_{\mathrm{free}}$", K_free, COL["GS-I-LQR"]),
                                  (r"GS, $\mathbf{K}_{\mathrm{near}}$", K_near, "#E69F00")]):
    ax.bar(xpos + (i - 1) * w - 0.22, np.abs(K[0]) - 1.0, bottom=1.0, width=w, color=c, alpha=0.9, label=lab)
    ax.bar(xpos + (i - 1) * w + 0.22, np.abs(K[1]) - 1.0, bottom=1.0, width=w, color=c, alpha=0.45, hatch="////",
           edgecolor="white", lw=0)
ax.set_yscale("log")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel(r"$|K_{ij}|$ (SI units)")
ax.set_ylim(10, 4e5)
ax.legend(loc="upper left", frameon=False, fontsize=6.8, ncol=3, handlelength=1.0, columnspacing=0.8)
ax.text(0.02, 0.80, "solid: hip row, hatched: knee row", transform=ax.transAxes, ha="left", va="top", fontsize=6.8)
ax.set_title("(b)", fontsize=9, loc="left")
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(FIG / "fig_tuned_gains.pdf", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- figure: forest plot of the primary outcome
rows = [("nominal", "Nominal"), ("pace", "Walking pace"), ("terrain", "Uneven ground, all"), ("device", "Device variation"),
        ("impact", "Impact"), ("terrain_contact", "Uneven ground, contact")]
fig, ax = plt.subplots(figsize=(6.6, 2.7))
off = {"PID": -0.22, "CTC-PID": 0.0, "I-LQR": 0.22}
for i, (key, lab) in enumerate(rows):
    for b in ("PID", "CTC-PID", "I-LQR"):
        hl, lo, hi = st[key]["rmse"]["vs"][b]["hl"]
        y = -i + off[b]
        ax.plot([lo, hi], [y, y], color=COL[b], lw=1.1)
        ax.plot([hl], [y], marker="o", ms=3.4, color=COL[b], label=f"against {b}" if i == 0 else None)
ax.axvline(0, color="k", lw=0.6)
ax.set_xscale("symlog", linthresh=0.01, linscale=0.6)
ax.set_xticks([-1, -0.1, -0.01, 0, 0.01, 0.1, 1])
ax.set_xticklabels(["$-1$", "$-0.1$", "$-0.01$", "0", "0.01", "0.1", "1"])
ax.set_xlim(-2.5, 0.6)
ax.set_yticks([-i for i in range(len(rows))])
ax.set_yticklabels([r[1] for r in rows])
ax.set_xlabel("Paired difference in tracking RMSE, GS-I-LQR minus baseline (deg)")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, ncol=3, handlelength=1.2)
ax.text(-0.012, -len(rows) + 0.62, r"$\leftarrow$ GS-I-LQR better", ha="right", va="center", fontsize=7, color="0.35")
ax.text(0.012, -len(rows) + 0.62, r"baseline better $\rightarrow$", ha="left", va="center", fontsize=7, color="0.35")
ax.set_ylim(-len(rows) + 0.4, 0.45)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig_forest.pdf")
plt.close(fig)

# ---------------------------------------------------------------- representative contact trial with logging
ex = json.load(open(RES3 / "example_terrain.json"))
j = int(ex["trial"])
cs = ConditionSet(conds, ref, P, nom)
ev = Evaluator("GS-I-LQR", cs, nom, nodes)
ev.configure(theta["GS-I-LQR"][None, :], 1)
ctrl = ev.ctrl
log = {"r": [], "s_load": [], "z": []}
_step = ctrl.step


def step(dt, q, dq, fn, qr, dqr, ddqr, tff):
    u = _step(dt, q, dq, fn, qr, dqr, ddqr, tff)
    log["r"].append(float(ctrl.r[0]))
    log["s_load"].append(float(ctrl.sigma(q, fn)[1][0]))
    log["z"].append(ctrl.z[:, 0].copy())
    return u


ctrl.step = step
_, rec = run(cs, ctrl, np.array([j]), record=np.array([0]))
q_gs = rec["q"][:, :, 0]
same = np.allclose(q_gs, np.array(ex["records"]["GS-I-LQR"]["q"]), atol=1e-12)
checks["resimulated_trial_matches_stored"] = bool(same)
nt = len(log["r"])
tt = np.arange(nt) * 1e-3
r_sig = np.array(log["r"])
lift = float(np.radians(theta["GS-I-LQR"][8]))
qr_ex = np.array(ex["records"]["GS-I-LQR"]["qr"])[:nt]
q_il = np.array(ex["records"]["I-LQR"]["q"])[:nt]
fn_gs = np.array(ex["records"]["GS-I-LQR"]["fn"])[:nt]
fn_il = np.array(ex["records"]["I-LQR"]["fn"])[:nt]
sig = np.array(ex["records"]["GS-I-LQR"]["sigma"])[:nt]
inc = np.flatnonzero(fn_gs > 1.0)
checks["trial"] = j
checks["trial_contact_ms"] = [float(tt[inc[0]] * 1e3), float(tt[inc[-1]] * 1e3)] if inc.size else None
checks["trial_peak_force_gs"] = float(fn_gs.max())
checks["trial_peak_force_ilqr"] = float(fn_il.max())
checks["trial_r_peak"] = float(r_sig.max())
checks["trial_hold_ms"] = float(1e3 * np.sum(r_sig > GSILQR.R_HOLD) * 1e-3)
checks["trial_lift_peak_deg"] = float(np.degrees(lift * r_sig.max()))

# impulse against depth (contact subgroup)
idx = np.flatnonzero(inpath)
fig = plt.figure(figsize=(6.6, 3.3))
gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], hspace=0.12, wspace=0.32)
ax = fig.add_subplot(gs[:, 0])
for k in ORDER:
    imp = np.array(met["terrain"][k]["impulse"])[idx]
    ax.scatter(depth[idx], imp, s=6, color=COL[k], alpha=0.55, lw=0)
    edges = np.quantile(depth[idx], np.linspace(0, 1, 6))
    cen, medv = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (depth[idx] >= a) & (depth[idx] <= b)
        cen.append(np.median(depth[idx][sel]))
        medv.append(np.median(imp[sel]))
    ax.plot(cen, medv, color=COL[k], lw=1.2, ls=LS[k], label=SHORT[k])
ax.set_xlabel("Bump height above the nominal foot path (cm)")
ax.set_ylabel("Contact impulse (N$\\cdot$s)")
ax.set_yscale("log")
ax.legend(loc="lower right", frameon=False, title="binned medians", title_fontsize=7)
ax.set_title("(a)", fontsize=9, loc="left")
t0, t1 = 0.2, 0.55
win = (tt >= t0) & (tt <= t1)
a1 = fig.add_subplot(gs[0, 1])
a1.plot(tt[win], fn_il[win], color=COL["I-LQR"], lw=1.0, ls=LS["I-LQR"], label="I-LQR")
a1.plot(tt[win], fn_gs[win], color=COL["GS-I-LQR"], lw=1.0, label="GS-I-LQR")
a1.set_ylabel("$F_n$ (N)")
a1.legend(loc="upper right", frameon=False, ncol=2, fontsize=6.8)
a1.set_title("(b)", fontsize=9, loc="left")
a2 = fig.add_subplot(gs[1, 1], sharex=a1)
a2.plot(tt[win], sig[win], color="k", lw=1.0, label=r"$\sigma$")
a2.plot(tt[win], r_sig[win], color="#D55E00", lw=1.0, ls=(0, (4, 1.5)), label="$r$")
a2.fill_between(tt[win], 0, 1, where=r_sig[win] > GSILQR.R_HOLD, color="#D55E00", alpha=0.12, lw=0, label="integrator held")
a2.set_ylim(-0.05, 1.5)
a2.set_yticks([0, 0.5, 1])
a2.set_ylabel("GS signals")
a2.legend(loc="upper right", frameon=False, ncol=3, handlelength=1.6, fontsize=6.8)
a3 = fig.add_subplot(gs[2, 1], sharex=a1)
a3.axhline(0, color="k", lw=0.5)
a3.plot(tt[win], np.degrees(lift * r_sig[win]), color="#D55E00", lw=0.9, ls=(0, (1, 1)), label=r"$\Delta q_k\,r$")
a3.plot(tt[win], np.degrees(q_il[win, 1] - qr_ex[win, 1]), color=COL["I-LQR"], lw=1.0, ls=LS["I-LQR"], label="I-LQR")
a3.plot(tt[win], np.degrees(q_gs[:nt][win, 1] - qr_ex[win, 1]), color=COL["GS-I-LQR"], lw=1.0, label="GS-I-LQR")
a3.set_ylabel(r"$q_k-q_{r,k}$ (deg)")
a3.set_ylim(-3.5, 9.5)
a3.set_xlabel("Time after toe-off (s)")
a3.legend(loc="upper right", frameon=False, ncol=3, handlelength=1.6, fontsize=6.8)
for a in (a1, a2):
    plt.setp(a.get_xticklabels(), visible=False)
fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.12)
fig.savefig(FIG / "fig_contact_trial.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure: secondary outcomes without contact
kinds = [("nominal", "Nominal"), ("pace", "Walking pace"), ("device", "Device variation"), ("impact", "Impact")]
fig, axs = plt.subplots(2, 4, figsize=(6.6, 3.6))
for c, (kind, title) in enumerate(kinds):
    for r_, (key, lab, scale, log_) in enumerate([("effort", r"Effort (N$^2$m$^2$s)", 1.0, False),
                                                   ("heel_err", "Heel error (cm)", 100.0, True)]):
        ax = axs[r_, c]
        data = [scale * np.array(met[kind][k][key]) for k in ORDER]
        bp = ax.boxplot(data, positions=np.arange(4), widths=0.6, whis=(5, 95), patch_artist=True, showfliers=True,
                        flierprops=dict(marker="o", ms=1.4, mfc="none", mew=0.4, alpha=0.6),
                        medianprops=dict(color="k", lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                        boxprops=dict(lw=0.6))
        for b, f, k in zip(bp["boxes"], bp["fliers"], ORDER):
            b.set_facecolor(COL[k] + "40")
            b.set_edgecolor(COL[k])
            f.set_markeredgecolor(COL[k])
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels([SHORT[k] for k in ORDER], fontsize=7)
        if log_:
            ax.set_yscale("log")
        if c == 0:
            ax.set_ylabel(lab)
        if r_ == 0:
            ax.set_title(title, fontsize=8)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
fig.savefig(FIG / "fig_secondary.pdf")
plt.close(fig)

# ---------------------------------------------------------------- further design checks
# open-loop eigenvalues of the design models, and the toe displacement per degree of knee flexion
for key in ("free", "near"):
    checks[f"open_loop_eigs_{key}"] = [[float(e.real), float(e.imag)] for e in np.linalg.eigvals(nodes[key]["A"])]
    qd = nodes[key]["q"]
    pts = []
    for sgn in (-0.5, 0.5):
        qq = (qd + np.array([0.0, sgn * np.radians(1.0)]))[:, None]
        a1_, a2_ = nom.to_abs(qq)
        pts.append(np.array(nom.point(a1_, a2_, nom.r_toe)[:2])[:, 0])
    checks[f"toe_shift_mm_per_deg_knee_{key}"] = (1000.0 * (pts[1] - pts[0])).tolist()
    a1_, a2_ = nom.to_abs(qd[:, None])
    checks[f"clearance_cm_{key}"] = float(100.0 * min(nom.point(a1_, a2_, nom.r_toe)[1][0],
                                                      nom.point(a1_, a2_, nom.r_heel)[1][0]) - 100.0 * yg0)

# contact signal driven by load-cell noise alone: all test trials without foot contact, GS-I-LQR
r_noise = {}
for kind in KINDS:
    conds_k = draw(kind, 250, TEST_SEED * 1000 + 17 * (KINDS.index(kind) + 1), toe_bump_range(ref, P), lhs=False)
    cs_k = ConditionSet(conds_k, ref, P, nom)
    ev_k = Evaluator("GS-I-LQR", cs_k, nom, nodes)
    ev_k.configure(theta["GS-I-LQR"][None, :], len(conds_k))
    c_k = ev_k.ctrl
    rmax = np.zeros(len(conds_k))
    _st = c_k.step

    def step_k(dt, q, dq, fn, qr, dqr, ddqr, tff, _st=_st, c_k=c_k, rmax=rmax):
        u = _st(dt, q, dq, fn, qr, dqr, ddqr, tff)
        np.maximum(rmax, c_k.r, out=rmax)
        return u
    c_k.step = step_k
    M_k, _ = run(cs_k, c_k, np.arange(len(conds_k)))
    if not np.array_equal(M_k["ise_k"], np.array(met[kind]["GS-I-LQR"]["ise_k"])):
        raise RuntimeError(f"re-simulated {kind} trials differ from the stored test results")
    free_ = M_k["scuff"] == 0
    r_noise[kind] = float(rmax[free_].max())
checks["noise_r_max_without_contact"] = r_noise
checks["noise_lift_max_deg_without_contact"] = float(max(r_noise.values()) * theta["GS-I-LQR"][8])

# impulse against bump height above the nominal foot path (contact subgroup), descriptive
from scipy.stats import spearmanr   # noqa: E402
checks["impulse_depth_spearman"] = {k: float(spearmanr(depth[idx], np.array(met["terrain"][k]["impulse"])[idx]).statistic)
                                    for k in ORDER}

# ---------------------------------------------------------------- tables and macros


def fmt(x):
    ax_ = abs(x)
    return f"{x:.0f}" if ax_ >= 1000 else f"{x:.1f}" if ax_ >= 100 else f"{x:.2f}" if ax_ >= 10 else f"{x:.3f}"


lines = []
for lab, K in (("I-LQR", K_il), ("GS-I-LQR, $\\mathbf K_{\\mathrm{free}}$", K_free), ("GS-I-LQR, $\\mathbf K_{\\mathrm{near}}$", K_near)):
    for i, jn in enumerate(("hip", "knee")):
        first = lab if i == 0 else ""
        lines.append(f"{first} & {jn} & " + " & ".join(f"${fmt(x)}$".replace("$-", "$-") for x in K[i]) + r" \\")
    lines.append(r"\addlinespace")
(TAB / "rows_gains.tex").write_text("\n".join(lines[:-1]) + "\n")

eg = eig["GS-I-LQR, free"]
en = eig["GS-I-LQR, near ground"]
macros = {
    "dMaxRe": f"{worst:.1f}",
    "dWnLo": f"{min(w.min() for w in wn.values()):.0f}",
    "dWnHi": f"{max(w.max() for w in wn.values()):.0f}",
    "dZetaMin": f"{min(z.min() for z in zeta.values()):.2f}",
    "dSigToeOff": f"{s_clear[0]:.2f}",
    "dSigMtc": f"{checks['nominal_sigma_mtc']:.2f}",
    "dSigZeroPct": f"{checks['nominal_sigma_zero_after_pct']:.0f}",
    "dTrial": f"{j}",
    "dTrialPeakGs": f"{fn_gs.max():.0f}",
    "dTrialPeakIl": f"{fn_il.max():.0f}",
    "dTrialHold": f"{checks['trial_hold_ms']:.0f}",
    "dTrialLift": f"{checks['trial_lift_peak_deg']:.1f}",
    "dTrialRpeak": f"{r_sig.max():.2f}",
    "dNoiseRmax": f"{max(r_noise.values()):.3f}",
    "dNoiseLift": f"{checks['noise_lift_max_deg_without_contact']:.2f}",
    "dRhoLo": f"{min(checks['impulse_depth_spearman'].values()):.2f}",
    "dRhoHi": f"{max(checks['impulse_depth_spearman'].values()):.2f}",
    "dToeBackMtc": f"{-checks['toe_shift_mm_per_deg_knee_near'][0]:.1f}",
    "dToeUpMtc": f"{checks['toe_shift_mm_per_deg_knee_near'][1]:.1f}",
    "dClearFree": f"{checks['clearance_cm_free']:.1f}",
}
(TAB / "numbers_design.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
save_json(checks, ROOT / "results" / "stage4_design_checks.json")
print(json.dumps({k: checks[k] for k in checks if not k.startswith("K_")}, indent=1))
print(macros)
