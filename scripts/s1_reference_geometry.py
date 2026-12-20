"""Stage 1a: fit the reference, calibrate the socket tilt and ground level, estimate walking speed.

Usage: python3 -I scripts/s1_reference_geometry.py   (run from the repository root)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import build_reference          # noqa: E402
from gsilqr.params import Params, table_rows            # noqa: E402
from gsilqr.model import Model                          # noqa: E402

OUT = ROOT / "results" / "stage1"
OUT.mkdir(parents=True, exist_ok=True)
D = np.degrees

# ---------------------------------------------------------------- reference fit
ref, rep, raw = build_reference(ROOT / "data/raw/hip_digitized.csv", ROOT / "data/raw/knee_digitized.csv")
T = ref.period
print(f"period {T:.4f} s, harmonics {rep['n_harmonics']}, residual RMS hip/knee {rep['resid_rms_deg'][0]:.2f}/{rep['resid_rms_deg'][1]:.2f} deg")
print("unsorted rows (hip, knee):", rep["unsorted_hip"], rep["unsorted_knee"])

tc = np.linspace(0, T, 2001)                       # one full cycle
q, dq, ddq = ref.joint(tc)
k_raw = ref.knee_raw(tc)
pc = tc / T * 100
print(f"knee flexion min: unconstrained fit {rep['knee_min_unconstrained_deg']:.2f} deg, constrained fit {rep['knee_min_deg']:.2f} deg "
      f"(max change {rep['knee_max_change_deg']:.2f} deg); residual RMS unconstrained {rep['resid_rms_deg_unconstrained'][0]:.2f}/{rep['resid_rms_deg_unconstrained'][1]:.2f} deg")

# ---------------------------------------------------------------- geometry calibration
base = Params()
m0 = Model(base)
i_to = np.argmin(np.abs(pc - 100 * ref.swing_start))
i_hs = len(tc) - 1


def foot_points(tilt, qq):
    m0.tilt = np.array([tilt])
    phi1, phi2 = m0.to_abs(qq.T)
    toe = m0.point(phi1, phi2, m0.r_toe)[:2]
    heel = m0.point(phi1, phi2, m0.r_heel)[:2]
    ank = m0.point(phi1, phi2, np.array([[0.0], [-base.L2]]))[:2]
    return np.array(toe), np.array(heel), np.array(ank)


def mismatch(tilt):
    toe, heel, _ = foot_points(tilt, q)
    return toe[1][i_to] - heel[1][i_hs]


toe0, heel0, _ = foot_points(0.0, q)
heel_above_toe_cm = 100 * (heel0[1][i_hs] - toe0[1][i_to])
tilt_consistent = brentq(mismatch, np.radians(-5), np.radians(25))
toe_c, heel_c, _ = foot_points(tilt_consistent, q)
sw = pc >= 100 * ref.swing_start
mid = sw & (pc >= 65) & (pc <= 95)
pen_c = 100 * (np.minimum(toe_c[1], heel_c[1])[mid].min() - toe_c[1][i_to])
print(f"source angles as given: rigid-foot heel at heel strike is {heel_above_toe_cm:.1f} cm above the toe at toe-off")
print(f"a forward tilt of {D(tilt_consistent):.2f} deg would level them but puts the foot {-pen_c:.1f} cm below ground in mid-swing -> not used")

tilt = 0.0
CLEARANCE = 0.015      # nominal minimum foot clearance over the swing (m)
toe, heel, ank = foot_points(tilt, q)
foot_low = np.minimum(toe[1], heel[1])
i_low = np.where(sw)[0][np.argmin(foot_low[sw])]
y_ground = float(foot_low[i_low] - CLEARANCE)
print(f"lowest foot point in swing at {pc[i_low]:.1f}% ; ground placed {100*CLEARANCE:.1f} cm below it: y = {y_ground:.4f} m")

# walking speed: during foot-flat the ankle is fixed on the ground, so it moves backward at -v in the hip frame
ff = (pc >= 15) & (pc <= 35)
slope = np.polyfit(tc[ff], ank[0][ff], 1)[0]
v_walk = float(-slope)
dy_hip = -(ank[1][ff] - ank[1][ff][0])
m0.tilt = np.array([tilt])
phi1, phi2, w1, w2 = m0.to_abs(q.T, dq.T)
_, _, j1x, j1y, j2x, j2y = m0.point(phi1, phi2, m0.r_toe)
vx_toe = j1x * w1 + j2x * w2
_, _, j1x, j1y, j2x, j2y = m0.point(phi1, phi2, m0.r_heel)
vx_heel = j1x * w1 + j2x * w2
stride = v_walk * T
print(f"walking speed from foot-flat (15-35%): {v_walk:.3f} m/s, stride {stride:.2f} m, cadence {120/T:.1f} steps/min")
print(f"implied hip rise during foot-flat 15-35%: {100*dy_hip.max():.1f} cm")

cl_toe = toe[1] - y_ground
cl_heel = heel[1] - y_ground
cl_foot = np.minimum(cl_toe, cl_heel)
i_mtc = np.where(mid)[0][np.argmin(cl_toe[mid])]
i_mfc = np.where(mid)[0][np.argmin(cl_foot[mid])]
print(f"mid-swing minimum toe clearance (65-95%): {100*cl_toe[i_mtc]:.2f} cm at {pc[i_mtc]:.1f}% ; foot: {100*cl_foot[i_mfc]:.2f} cm at {pc[i_mfc]:.1f}%")
for pp in (60, 62, 65, 70, 75, 80, 85, 90, 95, 100):
    i = np.argmin(np.abs(pc - pp))
    print(f"  {pp:3d}%  toe {100*cl_toe[i]:6.2f} cm   heel {100*cl_heel[i]:6.2f} cm")

# ---------------------------------------------------------------- nominal torques
P = base.replace(tilt=tilt, y_ground=y_ground, v_walk=v_walk)
m = Model(P)
tau = m.inverse_dynamics(q.T, dq.T, ddq.T)
print(f"swing inverse-dynamics torque peaks: hip {np.abs(tau[0][sw]).max():.1f} N m at {pc[sw][np.argmax(np.abs(tau[0][sw]))]:.1f}%, knee {np.abs(tau[1][sw]).max():.1f} N m at {pc[sw][np.argmax(np.abs(tau[1][sw]))]:.1f}%")
for pp in (60, 62, 65, 70, 75, 80, 85, 90, 95, 100):
    i = np.argmin(np.abs(pc - pp)); print(f"  {pp:3d}%  tau_hip {tau[0][i]:7.1f}  tau_knee {tau[1][i]:7.1f} N m")
print(f"swing peak speeds: hip {D(np.abs(dq[sw,0]).max()):.0f} deg/s, knee {D(np.abs(dq[sw,1]).max()):.0f} deg/s")

# ---------------------------------------------------------------- save
ref.meta.update(geometry=dict(tilt=tilt, y_ground=y_ground, v_walk=v_walk))
ref.to_json(ROOT / "data/processed/reference.json")
res = dict(fit=rep, tilt_deg=D(tilt), y_ground=y_ground, hip_height=-y_ground, v_walk=v_walk,
           stride=stride, cadence=120 / T,
           slip_toe_off=float(vx_toe[i_to] + v_walk), slip_heel_strike=float(vx_heel[i_hs] + v_walk),
           hip_rise_footflat_cm=float(100 * dy_hip.max()),
           heel_above_toe_untilted_cm=heel_above_toe_cm, tilt_consistent_deg=D(tilt_consistent), tilt_consistent_midswing_pen_cm=-pen_c, clearance_nominal_cm=100*CLEARANCE, lowest_point_pct=float(pc[i_low]),
           mtc_cm=float(100 * cl_toe[i_mtc]), mtc_pct=float(pc[i_mtc]),
           mfc_cm=float(100 * cl_foot[i_mfc]), mfc_pct=float(pc[i_mfc]),
           tau_peak_swing=(float(np.abs(tau[0][sw]).max()), float(np.abs(tau[1][sw]).max())),
           swing_duration=ref.duration, params=table_rows(P))
with open(OUT / "reference_geometry.json", "w") as f:
    json.dump(res, f, indent=2, default=float)

# processed reference over the swing (for the repository and the figures)
ts = np.linspace(0, ref.duration, 613)
qs, dqs, ddqs = ref.swing(ts)
np.savetxt(ROOT / "data/processed/reference_swing.csv",
           np.column_stack([ts, qs, dqs, ddqs]), delimiter=",", fmt="%.8f",
           header="t_s,q_hip_rad,q_knee_rad,dq_hip_rad_s,dq_knee_rad_s,ddq_hip_rad_s2,ddq_knee_rad_s2",
           comments="")
np.savez(OUT / "reference_cycle.npz", t=tc, q=q, dq=dq, ddq=ddq, k_raw=k_raw, toe=toe, heel=heel,
         ank=ank, cl_toe=cl_toe, cl_heel=cl_heel, tau=tau, raw=np.array(raw, dtype=object), allow_pickle=True)
print("saved")
