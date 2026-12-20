"""Stage 1b: verification of the model implementation.

Tests
  1. algebraic consistency of inverse and forward dynamics at random states
  2. energy conservation of the passive model (no friction, contact, stops or actuation)
  3. open-loop replay of the inverse-dynamics torques (continuous and 1 kHz zero-order hold)
  4. linearization error scaling (free swing and foot in contact)
  5. step-size convergence of the closed-loop simulation with foot contact
  6. contact drop test against a high-accuracy reference solution and the Hunt-Crossley relation

Usage: python3 -I scripts/s1_verify.py   (from the repository root)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference      # noqa: E402
from gsilqr.params import Params             # noqa: E402
from gsilqr.model import Model               # noqa: E402

OUT = ROOT / "results" / "stage1"
geo = json.load(open(OUT / "reference_geometry.json"))
ref = Reference.from_json(ROOT / "data/processed/reference.json")
P = Params(tilt=0.0, y_ground=geo["y_ground"], v_walk=geo["v_walk"])
res = {}
rng = np.random.default_rng(20261220)


def mech_rk4(m, x, tau_fun, t, h):
    """RK4 step of the mechanical state (phi1, phi2, w1, w2) with joint torque tau_fun(t, x)."""
    def f(tt, xx):
        th, tk = tau_fun(tt, xx)
        a1, a2 = m.accel(xx[0], xx[1], xx[2], xx[3], th, tk)
        return np.stack([xx[2], xx[3], a1, a2])
    k1 = f(t, x)
    k2 = f(t + h / 2, x + h / 2 * k1)
    k3 = f(t + h / 2, x + h / 2 * k2)
    k4 = f(t + h, x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ------------------------------------------------------------------ 1. ID/FD consistency
m = Model(P)
m.use_contact = m.use_friction = m.use_stops = False
n = 10000
q = np.stack([rng.uniform(-0.6, 0.8, n), rng.uniform(0.0, 1.6, n)])
dq = rng.uniform(-6, 6, (2, n))
ddq = rng.uniform(-60, 60, (2, n))
tau = m.inverse_dynamics(q, dq, ddq)
dd = m.accel_joint(q, dq, tau)
Mq = m.mass_matrix_joint(q)
eig = np.linalg.eigvalsh(np.moveaxis(Mq, -1, 0))
res["idfd_max_abs_err"] = float(np.abs(dd - ddq).max())
res["mass_matrix_min_eig"] = float(eig.min())
print(f"1. ID/FD consistency: max |ddq error| = {res['idfd_max_abs_err']:.2e} rad/s^2; min eigenvalue of M(q) = {eig.min():.4f} kg m^2")

# ------------------------------------------------------------------ 2. energy conservation
m = Model(P)
m.use_contact = m.use_friction = m.use_stops = False
zero = lambda t, x: (0.0 * x[0], 0.0 * x[0])
energy = {}
for h in (1e-3, 5e-4, 2.5e-4):
    x = np.array([[0.6], [-0.4], [0.0], [0.0]])
    E0 = m.energy(*x)[0]
    tt, EE = [0.0], [0.0]
    N = int(round(5.0 / h))
    for k in range(N):
        x = mech_rk4(m, x, zero, k * h, h)
        if (k + 1) % max(1, int(round(1e-3 / h))) == 0:
            tt.append((k + 1) * h)
            EE.append(m.energy(*x)[0] - E0)
    Escale = float(m.G1[0] * m.g[0] * 0.6)        # order of the energy exchanged during the swing
    energy[h] = (np.array(tt), np.array(EE) / Escale)
    print(f"2. energy: h = {h*1e3:.2f} ms, max relative drift over 5 s = {np.abs(EE).max()/Escale:.2e}")
res["energy_drift"] = {f"{h*1e3:.2f} ms": float(np.abs(v[1]).max()) for h, v in energy.items()}

# ------------------------------------------------------------------ 3. inverse-dynamics replay
m = Model(P)
m.use_contact = m.use_friction = m.use_stops = False
Tsw = ref.duration


def ref_abs(tau_t):
    qq, dqq, _ = ref.swing(tau_t)
    return m.to_abs(qq.T, dqq.T)


def tau_ff(t, x=None):
    qq, dqq, ddqq = ref.swing(np.atleast_1d(t))
    tq = m.inverse_dynamics(qq.T, dqq.T, ddqq.T)
    return tq[0], tq[1]


replay = {}
for mode in ("continuous", "zoh_1khz"):
    h = 5e-4
    x = np.array(ref_abs(np.array([0.0]))).reshape(4, 1)
    held = tau_ff(0.0)
    errs, tt = [], []
    N = int(round(Tsw / h))
    for k in range(N):
        t = k * h
        if mode == "zoh_1khz" and k % 2 == 0:
            held = tau_ff(t)
        fun = tau_ff if mode == "continuous" else (lambda tt_, xx_, held=held: held)
        x = mech_rk4(m, x, fun, t, h)
        r = np.array(ref_abs(np.array([t + h]))).reshape(4, 1)
        qe = np.abs(np.array(m.to_joint(x[0], x[1])) - np.array(m.to_joint(r[0], r[1]))).max()
        errs.append(qe)
        tt.append(t + h)
    replay[mode] = (np.array(tt), np.array(errs))
    print(f"3. ID replay ({mode}): max joint-angle error over the swing = {np.degrees(max(errs)):.2e} deg")
res["replay_max_err_deg"] = {k: float(np.degrees(v[1].max())) for k, v in replay.items()}

# ------------------------------------------------------------------ 4. linearization error scaling
def lin_test(ground_offset):
    mm = Model(P.replace(y_ground=P.y_ground + ground_offset))
    tq = 0.4 * Tsw
    qq, dqq, ddqq = ref.swing(np.array([tq]))
    q0, dq0 = qq.T, dqq.T
    t0 = mm.inverse_dynamics(q0, dq0, ddqq.T)
    x0 = np.concatenate([q0, dq0, t0])[:, 0]

    def f(xv):
        xv = np.atleast_2d(xv).T if xv.ndim == 1 else xv
        return mm.accel_joint(xv[0:2], xv[2:4], xv[4:6])

    e = 1e-6
    J = np.zeros((2, 6))
    for i in range(6):
        dx = np.zeros(6)
        dx[i] = e
        J[:, i] = (f(x0 + dx)[:, 0] - f(x0 - dx)[:, 0]) / (2 * e)
    scale = np.array([0.1, 0.1, 1.0, 1.0, 5.0, 5.0])
    dirs = rng.normal(size=(6, 20))
    dirs /= np.linalg.norm(dirs, axis=0)
    ss = np.logspace(-5, -1.5, 15)
    errs = []
    for s in ss:
        dx = (dirs * scale[:, None]) * s
        fx = f(x0[:, None] + dx) - f(x0[:, None])
        errs.append(np.median(np.linalg.norm(fx - J @ dx, axis=0)))
    errs = np.array(errs)
    ok = (ss > 3e-5) & (ss < 1e-2)
    slope = np.polyfit(np.log10(ss[ok]), np.log10(errs[ok]), 1)[0]
    # contact state at the operating point
    out = {}
    phi = mm.to_abs(q0, dq0)
    mm.accel(*phi, t0[0], t0[1], out=out)
    fn = out["toe"][1][0] + out["heel"][1][0]
    return ss, errs, slope, fn, J


lin = {}
for name, off in (("free swing", 0.0), ("toe in contact", 0.0185)):
    ss, errs, slope, fn, J = lin_test(off)
    lin[name] = (ss, errs, slope, fn)
    print(f"4. linearization ({name}, normal force {fn:.1f} N): error slope = {slope:.2f} (2 expected)")
res["linearization_slope"] = {k: float(v[2]) for k, v in lin.items()}
res["linearization_contact_force"] = {k: float(v[3]) for k, v in lin.items()}

# ------------------------------------------------------------------ 5. step-size convergence
Pc = P.replace(y_ground=P.y_ground + 0.025)        # raise the ground 2.5 cm: the toe scuffs in mid-swing
Kp = np.array([[400.0], [300.0]])
Kd = np.array([[20.0], [15.0]])


def closed_loop(h, P_=Pc):
    mm = Model(P_)
    qq, dqq, _ = ref.swing(np.array([0.0]))
    x = np.zeros((6, 1))
    x[0:4] = np.array(mm.to_abs(qq.T, dqq.T)).reshape(4, 1)
    sub = int(round(1e-3 / h))
    n_ctrl = int(round(Tsw / 1e-3))
    traj, fmax = [], 0.0
    for k in range(n_ctrl):
        t = k * 1e-3
        qr, dqr, ddqr = ref.swing(np.array([t]))
        qm, dqm = mm.to_joint(x[0], x[1], x[2], x[3])
        u = mm.inverse_dynamics(qr.T, dqr.T, ddqr.T) + Kp * (qr.T - qm) + Kd * (dqr.T - dqm)
        for _ in range(sub):
            x = mm.rk4(x, u, h)
        out = {}
        mm.accel(x[0], x[1], x[2], x[3], x[4], x[5], out=out)
        fmax = max(fmax, float(out["toe"][1][0] + out["heel"][1][0]))
        traj.append(np.array(mm.to_joint(x[0], x[1]))[:, 0])
    return np.array(traj), fmax


t_start = time.time()
ref_traj, fmax_ref = closed_loop(1e-3 / 64)
conv = {}
for h in (1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5):
    tr, fmax = closed_loop(h)
    conv[h] = float(np.abs(tr - ref_traj).max())
    print(f"5. step size {h*1e3:.4f} ms: max joint-angle difference to h = 1/64 ms: {np.degrees(conv[h]):.2e} deg (peak contact force {fmax:.1f} N)")
res["convergence_deg"] = {f"{h*1e3:.4f}": float(np.degrees(v)) for h, v in conv.items()}
res["convergence_peak_contact_force"] = fmax_ref
print(f"   ({time.time()-t_start:.1f} s)")

# ------------------------------------------------------------------ 6. contact collision test
# A point mass hits the ground (no gravity, so that only the contact law acts). With zero damping
# the collision must be elastic and the maximum penetration must match the Hertz-type closed form
# delta_max = (5 m v^2 / (4 k))^(2/5); with damping the restitution coefficient is compared between
# the fixed-step RK4 used in the study and a high-accuracy reference integration.
mass = 2.0


def collide(v_in, c, h=None):
    mm = Model(P.replace(y_ground=0.0, v_walk=0.0, c_contact=c))

    def f(t, st):
        _, fn = mm.contact_force(np.array([st[0]]), np.array([0.0]), np.array([st[1]]))
        return np.array([st[1], fn[0] / mass])
    y0 = 1e-9
    st = np.array([y0, -v_in])
    if h is None:
        ev = lambda t, z: z[0] - y0
        ev.terminal, ev.direction = True, 1
        sol = solve_ivp(f, (0, 1.0), st, method="DOP853", rtol=1e-12, atol=1e-15, max_step=1e-5, events=ev,
                        dense_output=True)
        tt = np.linspace(0, sol.t[-1], 20001)
        pen = -sol.sol(tt)[0].min()
        return sol.y_events[0][0][1] / v_in, pen
    t, pen = 0.0, 0.0
    while True:
        k1 = f(t, st); k2 = f(t, st + h / 2 * k1); k3 = f(t, st + h / 2 * k2); k4 = f(t, st + h * k3)
        nxt = st + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        pen = max(pen, -nxt[0])
        if nxt[0] >= y0 and nxt[1] > 0 and t > 2 * h:
            frac = (y0 - st[0]) / (nxt[0] - st[0])
            return (st[1] + frac * (nxt[1] - st[1])) / v_in, pen
        st = nxt


drops = []
for v in (0.1, 0.25, 0.5, 1.0):
    e0, pen0 = collide(v, 0.0, h=5e-4)
    pen_th = (5 * mass * v ** 2 / (4 * P.k_contact)) ** 0.4
    e_ref, _ = collide(v, P.c_contact)
    e_rk4, _ = collide(v, P.c_contact, h=5e-4)
    e_hc = 1 - 2.0 / 3.0 * P.c_contact * v
    drops.append((v, e0, pen0, pen_th, e_ref, e_rk4, e_hc))
    print(f"6. v = {v:.2f} m/s | undamped: e = {e0:.5f}, max penetration {pen0*1e3:.4f} mm (closed form {pen_th*1e3:.4f}) | "
          f"damped: e reference {e_ref:.4f}, RK4 0.5 ms {e_rk4:.4f}, 1 - 2cv/3 = {e_hc:.4f}")
res["collision"] = drops

json.dump(res, open(OUT / "verification.json", "w"), indent=2)
np.savez(OUT / "verification.npz",
         energy_t=energy[5e-4][0], energy_1=energy[1e-3][1], energy_05=energy[5e-4][1], energy_025=energy[2.5e-4][1],
         replay_t=replay["continuous"][0], replay_cont=replay["continuous"][1], replay_zoh=replay["zoh_1khz"][1],
         lin_s=lin["free swing"][0], lin_free=lin["free swing"][1], lin_contact=lin["toe in contact"][1],
         conv_h=np.array(list(conv.keys())), conv_e=np.array(list(conv.values())),
         collision=np.array(drops))
print("saved")
