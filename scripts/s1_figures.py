"""Stage 1c: figures for the stage-1 report (vector PDF, text set by pdflatex).

Usage: python3 -I scripts/s1_figures.py   (from the repository root)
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
from gsilqr.reference import Reference, load_points, fourier_eval   # noqa: E402
from gsilqr.params import Params                                      # noqa: E402
from gsilqr.model import Model                                        # noqa: E402

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
    "figure.dpi": 200,   # curves are simplified at this resolution, so it affects the drawn points
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.solid_capstyle": "butt",
})
BLUE, VERM, GREEN, ORANGE, SKY, PURPLE, BLACK = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#000000"
OUT = ROOT / "figures" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results" / "stage1"
D = np.degrees
NM = r"N$\cdot$m"

ref = Reference.from_json(ROOT / "data/processed/reference.json")
geo = json.load(open(RES / "reference_geometry.json"))
T = ref.period

# ------------------------------------------------------------------ Figure S1: reference
th, yh, _ = load_points(ROOT / "data/raw/hip_digitized.csv")
tk, yk, _ = load_points(ROOT / "data/raw/knee_digitized.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1]))
tt = np.linspace(0, 2 * T, 1500)
ax[0].plot(th, D(yh), "o", ms=2.2, mfc="none", mec=BLUE, mew=0.6, label="Hip angle (digitized)")
ax[0].plot(tt, D(fourier_eval(ref.coef_hip, tt, T)), color=BLUE, lw=1.1, label="Hip angle (fit)")
ax[0].plot(tk, D(yk), "s", ms=2.0, mfc="none", mec=VERM, mew=0.6, label="Shank angle (digitized)")
ax[0].plot(tt, D(fourier_eval(ref.coef_shank, tt, T)), color=VERM, lw=1.1, ls=(0, (5, 1.5)), label="Shank angle (fit)")
ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("Angle (deg)")
ax[0].set_xlim(0, 2 * T)
ax[0].legend(loc="lower left", frameon=False, ncol=2, handlelength=2.2, columnspacing=1.0, borderaxespad=0.2)
ax[0].set_ylim(-75, 45)
ax[0].text(0.02, 0.97, "(a)", transform=ax[0].transAxes, va="top")

pc = np.linspace(0, 100, 1001)
q, dq, ddq = ref.joint(pc / 100 * T)
# unconstrained fit for comparison
from gsilqr.reference import fourier_fit   # noqa: E402
cu_h, _ = fourier_fit(th, yh, T, ref.meta["fit"]["n_harmonics"])
cu_k, _ = fourier_fit(tk, yk, T, ref.meta["fit"]["n_harmonics"])
knee_u = fourier_eval(cu_h, pc / 100 * T, T) - fourier_eval(cu_k, pc / 100 * T, T)
ax[1].axvspan(60, 100, color="0.92", lw=0)
ax[1].axhline(0, color="0.5", lw=0.5)
ax[1].plot(pc, D(q[:, 0]), color=BLUE, lw=1.2, label="Hip angle")
ax[1].plot(pc, D(q[:, 1]), color=VERM, lw=1.2, ls=(0, (5, 1.5)), label="Knee flexion")
ax[1].plot(pc, D(knee_u), color=BLACK, lw=0.7, ls=(0, (1, 1.2)), label="Knee, unconstrained fit")
ax[1].set_xlabel("Gait cycle (\\%)")
ax[1].set_ylabel("Joint angle (deg)")
ax[1].set_xlim(0, 100)
ax[1].set_ylim(-20, 65)
ax[1].text(80, 61, "swing", ha="center", va="top", fontsize=8)
ax[1].legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.2)
ax[1].text(0.97, 0.03, "(b)", transform=ax[1].transAxes, ha="right", va="bottom")
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT / "figS1_reference.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Figure S2: swing geometry and clearance
P = Params(tilt=0.0, y_ground=geo["y_ground"], v_walk=geo["v_walk"])
m = Model(P)
ps = np.linspace(60, 100, 401)
ts = ps / 100 * T
q, dq, ddq = ref.joint(ts)
phi1, phi2 = m.to_abs(q.T)
kx, ky = m.knee_pos(phi1)
ax_, ay_ = m.point(phi1, phi2, np.array([[0.0], [-P.L2]]))[:2]
tox, toy = m.point(phi1, phi2, m.r_toe)[:2]
hex_, hey = m.point(phi1, phi2, m.r_heel)[:2]
shift = geo["v_walk"] * (ts - ts[0])             # ground frame: the hip moves forward
yg = geo["y_ground"]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.55), gridspec_kw=dict(width_ratios=[1.35, 1]))
for i in range(0, 401, 40):
    xs = np.array([0, kx[i], ax_[i], hex_[i], tox[i], ax_[i]]) + shift[i]
    ys = np.array([0, ky[i], ay_[i], hey[i], toy[i], ay_[i]]) - yg
    c = plt.cm.Greys(0.35 + 0.6 * i / 400)
    ax[0].plot(xs, ys, color=c, lw=1.0, solid_joinstyle="round")
    ax[0].plot(xs[0], ys[0], "o", color=c, ms=2.5)
ax[0].plot(tox + shift, toy - yg, color=VERM, lw=1.0, label="Toe path")
ax[0].plot(hex_ + shift, hey - yg, color=BLUE, lw=1.0, ls=(0, (4, 1.5)), label="Heel path")
ax[0].axhline(0, color=BLACK, lw=0.9)
ax[0].fill_between([-0.5, 1.2], -0.04, 0, color="0.85", lw=0)
ax[0].set_aspect("equal")
ax[0].set_xlim(-0.45, 1.42)
ax[0].set_ylim(-0.04, 0.98)
ax[0].set_xlabel("Forward position (m)")
ax[0].set_ylabel("Height (m)")
ax[0].legend(loc="upper right", frameon=False, handlelength=2.2, borderaxespad=0.2)
ax[0].text(0.02, 0.97, "(a)", transform=ax[0].transAxes, va="top")
ax[0].fill_between([-0.5, 1.5], -0.04, 0, color="0.85", lw=0)

cl_t = 100 * (toy - yg)
cl_h = 100 * (hey - yg)
ax[1].plot(ps, cl_t, color=VERM, lw=1.2, label="Toe")
ax[1].plot(ps, cl_h, color=BLUE, lw=1.2, ls=(0, (4, 1.5)), label="Heel")
mid = (ps >= 65) & (ps <= 95)
i_m = np.where(mid)[0][np.argmin(cl_t[mid])]
ax[1].plot(ps[i_m], cl_t[i_m], "v", color=BLACK, ms=4)
ax[1].annotate(f"MTC {cl_t[i_m]:.1f} cm", (ps[i_m], cl_t[i_m]), xytext=(ps[i_m] - 13, 12), fontsize=7.5,
               arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
ax[1].axhline(0, color=BLACK, lw=0.9)
ax[1].set_xlim(60, 100)
ax[1].set_ylim(-1, 26)
ax[1].set_xlabel("Gait cycle (\\%)")
ax[1].set_ylabel("Clearance (cm)")
ax[1].legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.2)
ax[1].text(0.97, 0.97, "(b)", transform=ax[1].transAxes, ha="right", va="top")
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT / "figS2_swing_geometry.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Figure S3: nominal torques and speeds
tau = m.inverse_dynamics(q.T, dq.T, ddq.T)
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2))
ax[0].axhline(0, color="0.5", lw=0.5)
ax[0].plot(ps, tau[0], color=BLUE, lw=1.2, label="Hip")
ax[0].plot(ps, tau[1], color=VERM, lw=1.2, ls=(0, (5, 1.5)), label="Knee")
ax[0].set_xlim(60, 100)
ax[0].set_xlabel("Gait cycle (\\%)")
ax[0].set_ylabel(f"Torque ({NM})")
ax[0].legend(loc="upper right", frameon=False, handlelength=2.2)
ax[0].text(0.03, 0.05, "(a)", transform=ax[0].transAxes)
ax[1].axhline(0, color="0.5", lw=0.5)
ax[1].plot(ps, D(dq[:, 0]), color=BLUE, lw=1.2, label="Hip")
ax[1].plot(ps, D(dq[:, 1]), color=VERM, lw=1.2, ls=(0, (5, 1.5)), label="Knee")
ax[1].set_xlim(60, 100)
ax[1].set_xlabel("Gait cycle (\\%)")
ax[1].set_ylabel("Angular velocity (deg/s)")
ax[1].legend(loc="upper right", frameon=False, handlelength=2.2)
ax[1].text(0.03, 0.05, "(b)", transform=ax[1].transAxes)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(OUT / "figS3_nominal_torque_speed.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Figure S4: verification
v = np.load(RES / "verification.npz")
fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6))
a = ax[0, 0]
for key, lab, col, ls in (("energy_1", "$h=1$ ms", VERM, "-"), ("energy_05", "$h=0.5$ ms", BLUE, (0, (5, 1.5))),
                          ("energy_025", "$h=0.25$ ms", GREEN, (0, (1.5, 1.2)))):
    a.semilogy(v["energy_t"], np.abs(v[key]) + 1e-18, color=col, lw=0.9, ls=ls, label=lab)
a.set_xlabel("Time (s)")
a.set_ylabel(r"$|E(t)-E(0)|\,/\,E_{\mathrm{ref}}$")
a.set_xlim(0, 5)
a.set_ylim(1e-16, 1e-6)
a.legend(loc="upper right", frameon=False, ncol=3, handlelength=1.8, columnspacing=0.8, bbox_to_anchor=(1.0, 0.9))
a.text(0.03, 0.92, "(a) Energy, passive model", transform=a.transAxes)

a = ax[0, 1]
s = v["lin_s"]
a.loglog(s, v["lin_free"], "o-", color=BLUE, ms=2.5, lw=0.9, label="Free swing")
a.loglog(s, v["lin_contact"], "s--", color=VERM, ms=2.5, lw=0.9, label="Toe in contact")
a.loglog(s, 0.6 * v["lin_contact"][7] * (s / s[7]) ** 2, color="0.4", lw=0.6, ls=":", label="Slope 2")
a.set_xlabel(r"Perturbation size $\varepsilon$")
a.set_ylabel("Linearization error")
a.legend(loc="lower right", frameon=False, handlelength=2.2)
a.text(0.03, 0.92, "(b) Linearization", transform=a.transAxes)

a = ax[1, 0]
hh = v["conv_h"] * 1e3
ee = D(v["conv_e"])
a.loglog(hh, ee, "o-", color=BLUE, ms=3, lw=0.9, label="Simulation with toe scuff")
a.loglog(hh, ee[2] * (hh / hh[2]) ** 4, color="0.4", lw=0.6, ls=":", label="Slope 4")
a.axvline(0.5, color=VERM, lw=0.7, ls=(0, (3, 2)), label="Step used, 0.5 ms")
a.set_xlabel("Integration step $h$ (ms)")
a.set_ylabel("Max. angle difference (deg)")
a.legend(loc="lower right", frameon=False, handlelength=2.2)
a.text(0.03, 0.92, "(c) Step-size convergence", transform=a.transAxes)

a = ax[1, 1]
c = v["collision"]
vv = np.linspace(0.05, 1.0, 100)
a.plot(c[:, 0], c[:, 4], "o", color=BLUE, ms=4, mfc="none", label="Reference (DOP853)")
a.plot(c[:, 0], c[:, 5], "x", color=VERM, ms=4, label="RK4, $h=0.5$ ms")
a.plot(vv, 1 - 2 / 3 * P.c_contact * vv, color="0.4", lw=0.7, ls=(0, (4, 2)), label=r"$1-\tfrac{2}{3}c\,v$")
a.plot(c[:, 0], c[:, 1], "^", color=GREEN, ms=3.5, label="Undamped ($c=0$)")
a.set_xlabel("Impact speed (m/s)")
a.set_ylabel("Restitution coefficient")
a.set_ylim(0.2, 1.08)
a.legend(loc="lower left", frameon=False, handlelength=1.8)
a.text(0.97, 0.92, "(d) Contact collision", transform=a.transAxes, ha="right")
fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=1.0)
fig.savefig(OUT / "figS4_verification.pdf")
plt.close(fig)
print("figures written:", sorted(p.name for p in OUT.glob("*.pdf")))
