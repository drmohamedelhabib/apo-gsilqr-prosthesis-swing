"""Tables and numbers of the manuscript that come from stages 1 and 2 (LaTeX).

Usage: python3 -I scripts/s4_tables.py   (from the repository root, after the stage-1 and
stage-2 scripts). Writes results/tables/*.tex: macros with the prefixes \\n (stage 1) and
\\t (stage 2), and table rows. The stage-3 tables are written by scripts/s3_tables.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.tuning import TRAIN_SEED, N_TERRAIN_TRAIN, W_EFFORT, W_CONTACT   # noqa: E402

OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
R1, R2 = ROOT / "results" / "stage1", ROOT / "results" / "stage2"
g = json.load(open(R1 / "reference_geometry.json"))
v = json.load(open(R1 / "verification.json"))
sen = json.load(open(R1 / "sensors.json"))
ref = json.load(open(ROOT / "data/processed/reference.json"))
summ = json.load(open(R2 / "stage2_summary.json"))
train = json.load(open(R2 / "training_conditions.json"))
opt = json.load(open(ROOT / "results" / "stage2_optimizer_check.json"))
proto = json.load(open(ROOT / "results" / "stage2_redesign_prototypes.json"))
crate = json.load(open(ROOT / "results" / "stage2_contact_rate.json"))
f = g["fit"]


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def g3(x):
    if x == 0:
        return "0"
    if abs(x) >= 1e4 or abs(x) < 1e-2:
        m, e = f"{x:.2e}".split("e")
        return rf"${m}\times10^{{{int(e)}}}$"
    if abs(x) >= 100:
        return f"{x:.0f}"
    return f"{x:.3g}"


def bnd(a, b):
    return f"[${a:g}$, ${b:g}$]"


def pct(x):
    return f"{x:+.1f}".replace("-", "$-$")


def write_macros(name, prefix, d):
    with open(OUT / name, "w") as fh:
        for k, val in d.items():
            fh.write(rf"\newcommand{{\{prefix}{k}}}{{{val}}}" + "\n")


# ---------------------------------------------------------------- stage 1
N = {
    "Period": f"{f['period']:.3f}", "Harm": f"{f['n_harmonics']}",
    "NptsHip": f"{f['n_points_hip']}", "NptsKnee": f"{f['n_points_knee']}",
    "ResHip": f"{f['resid_rms_deg'][0]:.2f}", "ResKnee": f"{f['resid_rms_deg'][1]:.2f}",
    "ResHipU": f"{f['resid_rms_deg_unconstrained'][0]:.2f}", "ResKneeU": f"{f['resid_rms_deg_unconstrained'][1]:.2f}",
    "KneeMinU": f"{f['knee_min_unconstrained_deg']:.1f}", "KneeChange": f"{f['knee_max_change_deg']:.1f}",
    "CVsixHip": f"{f['cv_rmse_deg']['6'][0]:.2f}", "CVsixKnee": f"{f['cv_rmse_deg']['6'][1]:.2f}",
    "Cadence": f"{g['cadence']:.0f}", "Vwalk": f"{g['v_walk']:.2f}", "Stride": f"{g['stride']:.2f}",
    "HipHeight": f"{g['hip_height']:.3f}", "HeelAbove": f"{g['heel_above_toe_untilted_cm']:.1f}",
    "MTC": f"{g['mtc_cm']:.2f}", "MTCpct": f"{g['mtc_pct']:.0f}", "SlipTO": f"{g['slip_toe_off']:.2f}",
    "TauHip": f"{g['tau_peak_swing'][0]:.1f}", "TauKnee": f"{g['tau_peak_swing'][1]:.1f}",
    "SwingDur": f"{g['swing_duration']:.3f}",
    "IDFD": sci(v["idfd_max_abs_err"]), "MinEig": f"{v['mass_matrix_min_eig']:.3f}",
    "EnOne": sci(v["energy_drift"]["1.00 ms"]), "EnHalf": sci(v["energy_drift"]["0.50 ms"]),
    "EnQuart": sci(v["energy_drift"]["0.25 ms"]),
    "ReplayC": sci(v["replay_max_err_deg"]["continuous"]), "ReplayZ": f"{v['replay_max_err_deg']['zoh_1khz']:.2f}",
    "SlopeFree": f"{v['linearization_slope']['free swing']:.2f}", "SlopeCont": f"{v['linearization_slope']['toe in contact']:.2f}",
    "LinForce": f"{v['linearization_contact_force']['toe in contact']:.0f}",
    "ConvOne": sci(v["convergence_deg"]["1.0000"]), "ConvHalf": sci(v["convergence_deg"]["0.5000"]),
    "ConvQuart": sci(v["convergence_deg"]["0.2500"]), "ConvForce": f"{v['convergence_peak_contact_force']:.0f}",
    "EnergyEmin": f"{min(c[1] for c in v['collision']):.4f}",
    "PenErr": f"{100 * max(abs(c[2] - c[3]) / c[3] for c in v['collision']):.2f}",
    "RestDiff": sci(max(abs(c[4] - c[5]) for c in v["collision"])),
    "SensAng": f"{sen['angle_err_rms_deg']:.3f}", "SensVel": f"{sen['vel_err_rms_deg_s']:.1f}",
    "SensDelay": f"{sen['vel_delay_ms']:.0f}",
}
write_macros("numbers_stage1.tex", "n", N)

ch, cs = np.array(ref["coef_hip"]), np.array(ref["coef_shank"])
K = (len(ch) - 1) // 2
rows = [rf"0 & {ch[0]:+.6f} & -- & {cs[0]:+.6f} & -- \\"]
for k in range(1, K + 1):
    rows.append(rf"{k} & {ch[2*k-1]:+.6f} & {ch[2*k]:+.6f} & {cs[2*k-1]:+.6f} & {cs[2*k]:+.6f} \\")
(OUT / "rows_fourier.tex").write_text("\n".join(rows).replace("-", "$-$").replace("$-$$-$", "--") + "\n")

SYM = {"M, H": "$M$, $H$", "L_1, L_2": "$L_1$, $L_2$", "m_1, m_2": "$m_1$, $m_2$", "l_c1": "$l_{c1}$",
       "l_c2, beta": r"$l_{c2}$, $\beta$", "I_1, I_2": "$I_1$, $I_2$", "l_f, h_a": "$l_f$, $h_a$"}
prow = []
for sym, desc, val, unit in g["params"]:
    unit = unit.replace("kg m^2", r"kg$\cdot$m$^2$").replace("deg", r"\textdegree")
    desc = desc.replace("COM", "centre of mass").replace("COMs", "centres of mass")
    prow.append(rf"{SYM[sym]} & {desc} & {val.replace(' deg', r'\textdegree')} & {unit} \\")
(OUT / "rows_params.tex").write_text("\n".join(prow) + "\n")

# ---------------------------------------------------------------- stage 2
st, fin, ch2, ab, ph = summ["stats"], summ["final"], summ["check"], summ["ablation"], summ["phys"]
TAGS = (("PID", "Pid"), ("CTC-PID", "Ctc"), ("I-LQR", "Ilqr"), ("GS-I-LQR", "Gs"))
T = {"TrainSeed": str(TRAIN_SEED), "NTer": str(N_TERRAIN_TRAIN), "NTrain": str(len(train)),
     "NContact": str(len(summ["contact_conditions"])), "WEffort": sci(W_EFFORT, 0), "WContact": sci(W_CONTACT, 0),
     "PathFrac": f"{100*crate['fraction_in_path']:.0f}", "PathN": f"{crate['n']:,}".replace(",", "{,}"),
     "PathDepthMed": f"{crate['penetration_cm_quantiles_if_hit'][1]:.2f}"}
for k, tag in TAGS:
    s = st[k]
    T[f"Best{tag}"] = f"{1e3*s['best']:.3f}"
    T[f"Med{tag}"] = f"{1e3*s['median']:.3f}"
    T[f"Win{tag}"] = str(s["within1"])
    T[f"Min{tag}"] = f"{s['minutes']:.0f}"
th = np.array(json.load(open(R2 / "tuned_GS-I-LQR_apo.json"))["best_theta_per_run"])
T["TRel"] = f"{1e3*ph['GS-I-LQR']['t_rel']:.0f}"
T["Lift"] = f"{ph['GS-I-LQR']['lift_deg']:.1f}"
T["TRelLo"], T["TRelHi"] = f"{1e3*10**th[:, 7].min():.0f}", f"{1e3*10**th[:, 7].max():.0f}"
T["LiftLo"], T["LiftHi"] = f"{th[:, 8].min():.1f}", f"{th[:, 8].max():.1f}"
T["ResMax"] = f"{max(r['max_abs_pct'] for r in summ['resolution'].values()):.2f}"
bs = summ["bound_sensitivity"]
T["BoundSens"] = f"{max(b['max_rel_change_pct'] for b in bs.values()):.2f}"
NONE = "without all three (I-LQR with the GS-I-LQR weights)"
for lab, tag in (("without integrator hold", "Hold"), ("without scheduling (near gain = free gain)", "Sched"),
                 ("without knee-flexion response", "Lift"), (NONE, "All")):
    T[f"Ab{tag}"] = f"{100*(ab[lab]['J']/ab['GS-I-LQR (tuned)']['J']-1):.2f}"
write_macros("numbers_stage2.tex", "t", T)

# tuned parameters with search bounds (main text)
rows = []
for k in ("PID", "CTC-PID"):
    lb, ub = fin[k]["lb"], fin[k]["ub"]
    p = ph[k]
    unit = (r"\Nm/rad; \Nm/(rad$\cdot$s); \Nm$\cdot$s/rad" if k == "PID" else r"s$^{-2}$; s$^{-3}$; s$^{-1}$")
    rows.append(f"{k} & $K_p$: {g3(p['Kp'][0])} / {g3(p['Kp'][1])} {bnd(lb[0], ub[0])}; "
                f"$K_i$: {g3(p['Ki'][0])} / {g3(p['Ki'][1])} {bnd(lb[2], ub[2])}; "
                f"$K_d$: {g3(p['Kd'][0])} / {g3(p['Kd'][1])} {bnd(lb[4], ub[4])} & {unit}" + r" \\")
for k in ("I-LQR", "GS-I-LQR"):
    lb, ub = fin[k]["lb"], fin[k]["ub"]
    q, r = ph[k]["Q"], ph[k]["R"]
    extra = (f"; $t_{{\\mathrm{{rel}}}}$: {1e3*ph[k]['t_rel']:.0f}~ms {bnd(lb[7], ub[7])}; "
             f"$\\Delta q_k$: {ph[k]['lift_deg']:.1f}\\textdegree{{}} {bnd(lb[8], ub[8])}" if k == "GS-I-LQR" else "")
    rows.append(f"{k} & $q_p$: {g3(q[0])} / {g3(q[1])} {bnd(lb[0], ub[0])}; $q_v$: {g3(q[2])} / {g3(q[3])} "
                f"{bnd(lb[2], ub[2])}; $q_i$: {g3(q[4])} / {g3(q[5])} {bnd(lb[4], ub[4])}; "
                f"$r_k$: {g3(r[1])} {bnd(lb[6], ub[6])}{extra} & weights of $\\mathbf Q$ and $\\mathbf R$ ($r_h=1$)" + r" \\")
(OUT / "rows_tuned_params.tex").write_text("\n".join(rows) + "\n")

# tuning statistics
PN = {"PID": ["$K_{p,h}$", "$K_{p,k}$", "$K_{i,h}$", "$K_{i,k}$", "$K_{d,h}$", "$K_{d,k}$"],
      "LQR": ["$q_{p,h}$", "$q_{p,k}$", "$q_{v,h}$", "$q_{v,k}$", "$q_{i,h}$", "$q_{i,k}$", "$r_k$",
              r"$t_{\mathrm{rel}}$", r"$\Delta q_k$"]}
rows = []
for k, _ in TAGS:
    s = st[k]
    pn = PN["PID"] if k in ("PID", "CTC-PID") else PN["LQR"]
    abd = ", ".join(pn[i] for i in s["at_bound"]) or "none"
    rows.append(f"{k} & {s['n_par']} & {1e3*s['best']:.4f} & {1e3*s['median']:.4f} [{1e3*s['q1']:.4f}, {1e3*s['q3']:.4f}] & "
                f"{s['within1']} & {abd}" + r" \\")
(OUT / "rows_tuning_stats.tex").write_text("\n".join(rows) + "\n")

# training conditions
by = {}
for d in train:
    by.setdefault(d["kind"], []).append(d)
depth = summ["nominal_path_depth_cm"]
lines = [r"Nominal & three sensor-noise realizations \\",
         "Walking pace & swing duration scaled by " + ", ".join(f"{d['time_scale']:.2f}" for d in by["pace"]) + r" \\",
         "Uneven ground & bumps (height, centre, width) of " + "; ".join(
             (r"\textbf{" if dp > 0 else "") + f"{100*d['bump_h']:.1f}~cm, $x={d['bump_x']:+.2f}$~m, {100*d['bump_w']:.0f}~cm"
             + ("}" if dp > 0 else "") for d, dp in zip(by["terrain"], depth)) + r" \\",
         "Device variation & " + "; ".join(
             f"mass {d['mass_thigh']:.2f}/{d['mass_shank']:.2f}, contact stiffness $\\times${d['k_scale']:.2f}, "
             f"$\\mu$ {d['mu']:.2f}, joint friction $\\times${d['fric_scale']:.2f}, $T_a$ {1e3*d['t_act']:.1f}~ms" for d in by["device"]) + r" \\",
         "Impact & torque pulses (hip/knee, 30~ms) of " + "; ".join(
             f"{d['pulse_h']:+.1f}/{d['pulse_k']:+.1f}~\\Nm{{}} at {d['pulse_t']:.3f}~s" for d in by["impact"]) + r" \\"]
(OUT / "rows_training.tex").write_text("\n".join(lines).replace("$+", "$+").replace("/-", "/$-$").replace(" -", " $-$") + "\n")

# design comparison on the training set
P = {r["variant"]: r for r in proto["rows"]}
SEL = [("I-LQR (free-swing gain only)", "Integral LQR (free-swing gain), reference"),
       ("GS-I-LQR version 1 (free, near, contact nodes)", "First design: free, near-ground and in-contact design points"),
       ("free + near nodes (no contact node)", "First design without the in-contact design point"),
       ("I-LQR + hold, release 50 ms", "Integral LQR + integrator hold on contact"),
       ("free + near nodes + hold, release 50 ms", "Free and near-ground points + integrator hold"),
       ("contact gains with R x 100, scheduled on r, release 50 ms", r"Compliant contact gains ($\mathbf R\times100$) + hold"),
       ("near-node position x 10, velocity x 1, + hold", r"Near-ground position weights $\times10$ + hold"),
       ("toe lift 2 cm, release 50 ms (version 1 + hold)", "First design + hold + toe lift 2~cm on contact"),
       ("knee lift 15 deg, release 150 ms (version 1 + hold)", "First design + hold + knee flexion 15\\textdegree{} on contact"),
       ("knee lift 5 deg, release 50 ms (free + near nodes + hold)", "Free and near-ground points + hold + knee flexion 5\\textdegree"),
       ("toe clearance margin 4 cm (version 1)", "First design + feedback toe-clearance margin of 4~cm"),
       ("version 2: free + near nodes on max(s_clear, s_load), hold and knee lift 5 deg, release 50 ms",
        r"\textbf{Final structure} (scheduling on $\sigma$, hold, knee flexion 5\textdegree)")]
rows = []
for key, lab in SEL:
    r = P[key]
    rows.append(f"{lab} & {1e3*r['J']:.3f} & {pct(r['J_change_vs_ILQR_pct'])} & {r['rmse_nominal_deg']:.2f} & "
                f"{r['impulse_Ns']:.1f} & {np.mean(r['heel_err_contact_cm']):.2f}" + r" \\")
(OUT / "rows_design.tex").write_text("\n".join(rows) + "\n")

# APO on test functions
rows = []
for n in ("APO", "Random search"):
    med, iqr = [], []
    for fn in ("Sphere", "Rosenbrock", "Rastrigin", "Ackley"):
        d = opt[fn][n]
        med.append(g3(d["median"]))
        iqr.append(r"{\scriptsize [" + g3(d["q1"]) + ", " + g3(d["q3"]) + "]}")
    rows.append(f"{n} & " + " & ".join(med) + r" \\")
    rows.append(r"\addlinespace[-1pt] & " + " & ".join(iqr) + r" \\ \addlinespace[2pt]")
(OUT / "rows_apo_check.tex").write_text("\n".join(rows) + "\n")

# training-set check of the tuned controllers
rows = []
for k, _ in TAGS:
    d = ch2[k]
    rows.append(f"{k} & {1e3*d['J']:.3f} & {d['rmse_h_nocontact']:.2f} / {d['rmse_k_nocontact']:.2f} & "
                f"{d['impulse']:.1f} & {d['max_fn']:.0f} & {d['heel_contact_cm']:.2f}" + r" \\")
(OUT / "rows_training_check.tex").write_text("\n".join(rows) + "\n")

# ablation on the training set
rows = []
for lab, txt in (("GS-I-LQR (tuned)", "GS-I-LQR as tuned"), ("without integrator hold", "without integrator hold"),
                 ("without scheduling (near gain = free gain)", "without scheduling"),
                 ("without knee-flexion response", "without knee flexion"), (NONE, "without all three")):
    a = ab[lab]
    rows.append(f"{txt} & {1e3*a['J']:.3f} & {pct(100*(a['J']/ab['GS-I-LQR (tuned)']['J']-1))} & {a['impulse']:.1f} & "
                f"{a['heel_contact_cm']:.2f}" + r" \\")
(OUT / "rows_ablation_training.tex").write_text("\n".join(rows) + "\n")
print("written", len(N), "stage-1 and", len(T), "stage-2 macros")
