"""Stage 3c: figures of the test results.

Usage: python3 -I scripts/s3_figures.py   (from the repository root, after s3_evaluate.py and s3_stats.py)
Writes figures/stage3/fig_primary.pdf, fig_contact.pdf, fig_ablation.pdf and fig_examples.pdf.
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
from gsilqr.reference import Reference   # noqa: E402


def outcomes(M, idx=None):
    """Outcome arrays of one controller (same definitions as scripts/s3_stats.py)."""
    a = {k: np.array(v) for k, v in M.items()}
    if idx is not None:
        a = {k: v[idx] for k, v in a.items()}
    d = a["dur"]
    rh, rk = np.degrees(np.sqrt(a["ise_h"] / d)), np.degrees(np.sqrt(a["ise_k"] / d))
    out = {"rmse": 0.5 * (rh + rk), "rmse_h": rh, "rmse_k": rk, "impulse": a["impulse"], "effort": a["effort"],
           "sat": 100 * a["sat_time"] / d, "knee_stop": a["knee_stop"]}
    fail = a["failed"] > 0
    return {k: np.where(fail, np.inf, v) for k, v in out.items()}, fail


plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "figure.dpi": 200,   # curves are simplified at this resolution, so it affects the drawn points
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": True,
})
ORDER = ["PID", "CTC-PID", "I-LQR", "GS-I-LQR"]
SHORT = {"PID": "PID", "CTC-PID": "CTC", "I-LQR": "I-LQR", "GS-I-LQR": "GS"}
COL = {"PID": "#D55E00", "CTC-PID": "#009E73", "I-LQR": "#CC79A7", "GS-I-LQR": "#0072B2"}
LS = {"PID": (0, (6, 1.6, 1.4, 1.6)), "CTC-PID": (0, (2.2, 1.2)), "I-LQR": (0, (5, 1.5)), "GS-I-LQR": "-"}
RES = ROOT / "results" / "stage3"
FIG = ROOT / "figures" / "stage3"
FIG.mkdir(parents=True, exist_ok=True)
met = json.load(open(RES / "test_metrics.json"))
sub = json.load(open(RES / "test_subgroups.json"))
st = json.load(open(RES / "test_stats.json"))
IDX = np.flatnonzero(sub["terrain"]["in_path"])
GROUPS = [("nominal", None, "Nominal"), ("pace", None, "Walking pace"), ("terrain", None, "Uneven ground (all trials)"),
          ("device", None, "Device variation"), ("impact", None, "Impact"),
          ("terrain", IDX, f"Uneven ground, contact ($n={len(IDX)}$)")]


def boxes(ax, data, log=False):
    pos = np.arange(len(ORDER))
    bp = ax.boxplot([d[np.isfinite(d)] for d in data], positions=pos, widths=0.6, whis=(5, 95), patch_artist=True,
                    showfliers=True, flierprops=dict(marker="o", ms=1.6, mfc="none", mew=0.4, alpha=0.6),
                    medianprops=dict(color="k", lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                    boxprops=dict(lw=0.6))
    for b, f, k in zip(bp["boxes"], bp["fliers"], ORDER):
        b.set_facecolor(COL[k] + "40")
        b.set_edgecolor(COL[k])
        f.set_markeredgecolor(COL[k])
    ax.set_xticks(pos)
    ax.set_xticklabels([SHORT[k] for k in ORDER])
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    if log:
        ax.set_yscale("log")


def outcome(kind, idx, name, o):
    return outcomes(met[kind][name], idx)[0][o]


# ---------------------------------------------------------------- primary outcome
fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.4))
for ax, (kind, idx, title) in zip(axs.ravel(), GROUPS):
    data = [outcome(kind, idx, k, "rmse") for k in ORDER]
    boxes(ax, data, log=kind == "terrain")
    ax.set_title(title, fontsize=8)
for ax in axs[:, 0]:
    ax.set_ylabel("Tracking RMSE (deg)")
fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.6)
fig.savefig(FIG / "fig_primary.pdf")
plt.close(fig)

# ---------------------------------------------------------------- contact subgroup outcomes
PANELS = [("rmse_h", "Hip RMSE (deg)", True), ("rmse_k", "Knee RMSE (deg)", True),
          ("impulse", r"Contact impulse (N$\cdot$s)", True), ("effort", r"Actuator effort (N$^2$m$^2$s)", True),
          ("sat", r"Time at a torque limit (\% of swing)", False), ("knee_stop", r"Knee-stop torque (N$\cdot$m)", False)]
fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.4))
for ax, (o, lab, log) in zip(axs.ravel(), PANELS):
    data = [outcome("terrain", IDX, k, o) for k in ORDER]
    boxes(ax, data, log=log)
    ax.set_ylabel(lab)
for ax, l in zip(axs.ravel(), "abcdef"):
    ax.set_title(f"({l})", loc="left", fontsize=8)
fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.8)
fig.savefig(FIG / "fig_contact.pdf")
plt.close(fig)

# ---------------------------------------------------------------- ablation (forest plot)
ABL = ["GS-I-LQR (no hold)", "GS-I-LQR (no scheduling)", "GS-I-LQR (no knee flexion)"]
ALAB = ["without integrator hold", "without scheduling", "without knee flexion"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.0))
for ax, (o, lab) in zip(axs, (("rmse", r"RMSE, GS-I-LQR $-$ ablation (deg)"),
                              ("impulse", r"Contact impulse, GS-I-LQR $-$ ablation (N$\cdot$s)"))):
    for j, (g, mk, off, gl) in enumerate((("terrain_contact", "o", -0.12, "contact subgroup"), ("terrain", "s", 0.12, "all uneven-ground trials"))):
        e = st["ablation"][g][o]
        for i, a in enumerate(ABL):
            hl, lo, hi = e["vs"][a]["hl"]
            ax.errorbar(hl, i + off, xerr=[[hl - lo], [hi - hl]], fmt=mk, ms=3.5, mfc="white" if j else "#0072B2",
                        mec="#0072B2", ecolor="#0072B2", elinewidth=0.8, capsize=2, label=gl if i == 0 else None)
    ax.axvline(0, color="0.5", lw=0.6)
    ax.set_yticks(range(len(ABL)))
    ax.set_yticklabels(ALAB)
    ax.set_ylim(len(ABL) - 0.5, -0.5)
    ax.set_xlabel(lab)
axs[1].set_yticklabels([])
axs[1].legend(loc="upper left", frameon=False, fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(FIG / "fig_ablation.pdf")
plt.close(fig)

# ---------------------------------------------------------------- representative trials
ex = {k: json.load(open(RES / f"example_{k}.json")) for k in ("nominal", "terrain")}
REF = Reference.from_json(ROOT / "data/processed/reference.json")
fig, axs = plt.subplots(7, 2, figsize=(6.6, 9.6), sharex="col")
D = np.degrees
for c, kind in enumerate(("nominal", "terrain")):
    E = ex[kind]
    dur = E["condition"]["time_scale"] * REF.duration
    for k in ORDER:
        r = {kk: np.array(vv) for kk, vv in E["records"][k].items()}
        n = min(int(round(dur / 1e-3)) + 1, len(r["fn"]) - 1)   # the last record slot is not filled
        t = np.arange(n) * 1e-3
        kw = dict(color=COL[k], ls=LS[k], lw=0.9)
        if k == ORDER[0]:                         # reference trajectory (the same for every controller)
            for j in (0, 1):
                axs[j, c].plot(t, D(r["qr"][:n, j]), color="black", lw=2.2, alpha=0.35, label="Reference",
                               solid_capstyle="butt")
        axs[0, c].plot(t, D(r["q"][:n, 0]), label=k, **kw)
        axs[1, c].plot(t, D(r["q"][:n, 1]), **kw)
        axs[2, c].plot(t, D(r["q"][:n, 0] - r["qr"][:n, 0]), **kw)
        axs[3, c].plot(t, D(r["q"][:n, 1] - r["qr"][:n, 1]), **kw)
        axs[4, c].plot(t, r["tau"][:n, 0], **kw)
        axs[5, c].plot(t, r["tau"][:n, 1], **kw)
        axs[6, c].plot(t, r["fn"][:n], **kw)
    fn = np.array(E["records"]["GS-I-LQR"]["fn"])[:n]
    on = np.flatnonzero(fn > 1)
    for ax in axs[:, c]:
        if len(on):
            ax.axvspan(t[on[0]], t[on[-1]], color="0.88", lw=0)
        ax.set_xlim(0, t[-1])
    axs[-1, c].set_xlabel("Time after toe-off (s)")
cnd = ex["terrain"]["condition"]
axs[0, 0].set_title(f"Nominal (trial {ex['nominal']['trial']})", fontsize=8)
axs[0, 1].set_title(f"Uneven ground (trial {ex['terrain']['trial']}): bump {100*cnd['bump_h']:.1f} cm", fontsize=8)
for ax, lab in zip(axs[:6, 0], ("Hip angle (deg)", "Knee angle (deg)", "Hip error (deg)", "Knee error (deg)",
                               r"Hip torque (N$\cdot$m)", r"Knee torque (N$\cdot$m)")):
    ax.set_ylabel(lab)
axs[6, 0].set_visible(False)                      # no contact in the nominal trial
axs[5, 0].tick_params(labelbottom=True)
axs[5, 0].set_xlabel("Time after toe-off (s)")
axs[6, 1].set_ylabel("Normal contact force (N)")
h, l = axs[0, 1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, handlelength=2.6, bbox_to_anchor=(0.5, 1.0))
fig.align_ylabels(axs[:, 0])
fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.8, rect=(0, 0, 1, 0.972))
fig.savefig(FIG / "fig_examples.pdf")
plt.close(fig)
print("figures written")
