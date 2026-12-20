"""Closed-loop swing simulation, vectorized over a batch of trials.

A 'ConditionSet' holds the unique swing conditions (plant, pace, terrain, torque pulse, noise
realization) and precomputed per-condition tables (reference, feedforward, noise, pulse).
'run' simulates any number of trials, each defined by a condition index and a column of the
controller's parameter arrays. The controller runs at 1 kHz with zero-order hold; the plant is
integrated with RK4 at 0.5 ms. Metrics are accumulated online over each trial's swing.
"""
import numpy as np

from .model import Model
from .params import Params
from .scenarios import params_for
from .sensors import Sensors

DT = 1e-3
NSUB = 2
Q_LIMITS = (np.array([-1.5, -0.5]), np.array([2.0, 2.6]))   # rad, divergence detection


class ConditionSet:
    def __init__(self, conditions, ref, base: Params, nominal_model: Model):
        self.conds = list(conditions)
        self.ref = ref
        self.base = base
        n = len(self.conds)
        plant = Model([params_for(c, base) for c in self.conds])
        plant.bump_h = np.array([c.bump_h for c in self.conds])
        plant.bump_x = np.array([c.bump_x for c in self.conds])
        plant.bump_w = np.array([c.bump_w for c in self.conds])
        self.plant = plant
        self.dur = np.array([ref.duration * c.time_scale for c in self.conds])
        self.n_ticks = int(np.ceil(self.dur.max() / DT - 1e-9))
        N = self.n_ticks
        t = np.arange(N + 1) * DT
        self.t = t
        qr = np.zeros((N + 1, 2, n))
        dqr = np.zeros_like(qr)
        ddqr = np.zeros_like(qr)
        for j, c in enumerate(self.conds):
            tau = np.minimum(t, self.dur[j])
            q, dq, ddq = ref.swing(tau, c.time_scale)
            qr[:, :, j], dqr[:, :, j], ddqr[:, :, j] = q, dq, ddq
        self.qr, self.dqr, self.ddqr = qr, dqr, ddqr
        # rigid-body feedforward of the nominal model
        self.tff = np.moveaxis(nominal_model.inverse_dynamics(
            np.moveaxis(qr, 1, 0), np.moveaxis(dqr, 1, 0), np.moveaxis(ddqr, 1, 0)), 0, 1)
        self.active = t[:, None] < self.dur[None, :] - 1e-12            # (N+1, n)
        # noise realizations and torque pulses
        self.nq = np.zeros((N + 1, 2, n))
        self.nf = np.zeros((N + 1, n))
        self.pulse = np.zeros((N + 1, 2, n))
        for j, c in enumerate(self.conds):
            r = np.random.default_rng(c.seed)
            self.nq[:, :, j] = r.standard_normal((N + 1, 2))
            self.nf[:, j] = r.standard_normal(N + 1)
            on = (t >= c.pulse_t) & (t < c.pulse_t + c.pulse_d - 1e-12)
            self.pulse[on, 0, j] = c.pulse_h
            self.pulse[on, 1, j] = c.pulse_k


METRIC_KEYS = ("itae_h", "itae_k", "ise_h", "ise_k", "emax_h", "emax_k", "fb_effort", "effort",
               "peak_h", "peak_k", "sat_time", "min_clear", "impulse", "max_fn", "scuff", "trip",
               "knee_stop", "end_err_h", "end_err_k", "heel_err", "failed", "dur")


def run(cs: ConditionSet, ctrl, cidx, record=None, sensor_kw=None):
    """Simulate trials with condition indices cidx (B,) and the controller's current parameters.

    record: optional array of trial positions whose time histories are returned.
    Returns (metrics dict of (B,) arrays, recorded histories or None).
    """
    cidx = np.asarray(cidx)
    B = len(cidx)
    m = cs.plant.subset(cidx)
    h = DT / NSUB
    N = cs.n_ticks
    # initial state: reference at toe-off, actuators already producing the feedforward torque
    q0, dq0 = cs.qr[0][:, cidx], cs.dqr[0][:, cidx]
    phi1, phi2, w1, w2 = m.to_abs(q0, dq0)
    x = np.stack([phi1, phi2, w1, w2, cs.tff[0][0, cidx], cs.tff[0][1, cidx]])
    sens = Sensors(B, dt=DT, **(sensor_kw or {}))
    sens.reset(q0, dq0)
    ctrl.reset(B)
    M = {k: np.zeros(B) for k in METRIC_KEYS}
    M["min_clear"][:] = np.inf
    failed = np.zeros(B, dtype=bool)
    dur = cs.dur[cidx]
    M["dur"] = dur.copy()
    tau_max = m.tau_max
    rec = None
    if record is not None:
        record = np.asarray(record)
        rec = {k: np.zeros((N + 1,) + s) for k, s in
               (("q", (2, len(record))), ("qr", (2, len(record))), ("u", (2, len(record))),
                ("tau", (2, len(record))), ("fn", (len(record),)), ("clear", (len(record),)),
                ("sigma", (len(record),)))}
    x_end = np.zeros((4, B))
    for k in range(N + 1):
        t = k * DT
        act = cs.active[k, cidx] & ~failed
        q, dq = m.to_joint(x[0], x[1], x[2], x[3])
        foot = m.foot_state(x, t)
        fn = foot["toe"][2] + foot["heel"][2]
        clear = np.minimum(foot["toe"][4], foot["heel"][4])
        qr, dqr, ddqr = cs.qr[k][:, cidx], cs.dqr[k][:, cidx], cs.ddqr[k][:, cidx]
        # end-of-swing quantities (heel placement in the hip frame)
        ending = (k == np.round(dur / DT).astype(int)) & ~failed
        if ending.any():
            x_end[:, ending] = x[0:4, ending]
        if k == N:
            break
        qm, dqm, fnm = sens.measure(q, fn, cs.nq[k][:, cidx], cs.nf[k][cidx])
        tff = cs.tff[k][:, cidx]
        u = ctrl.step(DT, qm, dqm, fnm, qr, dqr, ddqr, tff)
        dist = cs.pulse[k][:, cidx]
        # ---- metrics (true state at time t) ----
        e = q - qr
        ae = np.abs(e)
        w = np.where(act, DT, 0.0)
        M["itae_h"] += t * ae[0] * w
        M["itae_k"] += t * ae[1] * w
        M["ise_h"] += e[0] ** 2 * w
        M["ise_k"] += e[1] ** 2 * w
        M["emax_h"] = np.where(act, np.maximum(M["emax_h"], ae[0]), M["emax_h"])
        M["emax_k"] = np.where(act, np.maximum(M["emax_k"], ae[1]), M["emax_k"])
        fb = np.clip(u, -tau_max, tau_max) - tff      # feedback torque the actuators can deliver
        M["fb_effort"] += (fb[0] ** 2 + fb[1] ** 2) * w
        ta = x[4:6]
        M["effort"] += (ta[0] ** 2 + ta[1] ** 2) * w
        M["peak_h"] = np.where(act, np.maximum(M["peak_h"], np.abs(ta[0])), M["peak_h"])
        M["peak_k"] = np.where(act, np.maximum(M["peak_k"], np.abs(ta[1])), M["peak_k"])
        M["sat_time"] += np.any(np.abs(u) >= tau_max, axis=0) * w
        M["min_clear"] = np.where(act, np.minimum(M["min_clear"], clear), M["min_clear"])
        M["impulse"] += fn * w
        M["max_fn"] = np.where(act, np.maximum(M["max_fn"], fn), M["max_fn"])
        incontact = fn > 1.0
        M["scuff"] = np.where(act & incontact, 1.0, M["scuff"])
        caught = ((foot["toe"][2] > 1.0) & (foot["toe"][5] < 0.1)) | ((foot["heel"][2] > 1.0) & (foot["heel"][5] < 0.1))
        M["trip"] = np.where(act & caught, 1.0, M["trip"])
        stop = np.maximum(m.knee_lo - q[1], 0.0) * m.k_stop
        M["knee_stop"] = np.where(act, np.maximum(M["knee_stop"], stop), M["knee_stop"])
        if rec is not None:
            r = record
            rec["q"][k] = q[:, r]
            rec["qr"][k] = qr[:, r]
            rec["u"][k] = u[:, r]
            rec["tau"][k] = ta[:, r]
            rec["fn"][k] = fn[r]
            rec["clear"][k] = clear[r]
            rec["sigma"][k] = getattr(ctrl, "last_sigma", np.zeros(B))[r]
        # ---- integrate ----
        for s in range(NSUB):
            x = m.rk4(x, u, h, dist, t + s * h)
        bad = ~np.all(np.isfinite(x), axis=0)
        qq = np.stack([x[0] + m.tilt, x[0] - x[1]])
        bad |= np.any((qq < Q_LIMITS[0][:, None]) | (qq > Q_LIMITS[1][:, None]), axis=0)
        if bad.any():
            failed |= bad
            x[:, bad] = np.stack([phi1, phi2, w1, w2, cs.tff[0][0, cidx], cs.tff[0][1, cidx]])[:, bad]
    # end-of-swing errors
    qe, _ = m.to_joint(x_end[0], x_end[1], x_end[2], x_end[3])
    qr_end = np.stack([cs.qr[np.minimum(np.round(dur / DT).astype(int), N), 0, cidx],
                       cs.qr[np.minimum(np.round(dur / DT).astype(int), N), 1, cidx]])
    M["end_err_h"] = np.abs(qe[0] - qr_end[0])
    M["end_err_k"] = np.abs(qe[1] - qr_end[1])
    pa = m.to_abs(qe)
    pr = m.to_abs(qr_end)
    M["heel_err"] = np.abs(m.point(pa[0], pa[1], m.r_heel)[0] - m.point(pr[0], pr[1], m.r_heel)[0])
    M["failed"] = failed.astype(float)
    return M, rec


def fitness(M, n_cond, w_effort, w_contact=0.0, weights=None):
    """Weighted mean over conditions of ITAE (hip + knee) + w_effort * feedback effort
    + w_contact * contact impulse; failures -> 1e10.

    weights: (n_cond,) condition weights summing to 1 (default: equal weights).
    M arrays are ordered candidate-major: position = candidate * n_cond + condition.
    """
    J = (M["itae_h"] + M["itae_k"] + w_effort * M["fb_effort"] + w_contact * M["impulse"]).reshape(-1, n_cond)
    fail = M["failed"].reshape(-1, n_cond).max(axis=1) > 0
    J = J.mean(axis=1) if weights is None else J @ np.asarray(weights)
    return np.where(fail | ~np.isfinite(J), 1e10, J)
