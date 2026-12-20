"""Swing-phase controllers, vectorized over a batch of simulations.

All controllers run at the controller rate on measured joint angles and filtered velocities
and return the actuator torque command u (2, B). PID and the integral-LQR controllers add their
feedback to the same rigid-body feedforward tau_ff computed from the reference with the
nominal model; the computed-torque controller evaluates the nominal inverse dynamics at the
measured state. Integrators use conditional integration (anti-windup): a joint's integrator is
frozen while its command is saturated and the error would drive it further into saturation.
"""
import numpy as np

from .model import Model


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _pchip_slopes3(y0, y1, y2, h=0.5):
    """PCHIP derivatives at three equally spaced nodes (elementwise)."""
    d0 = (y1 - y0) / h
    d1 = (y2 - y1) / h
    same = d0 * d1 > 0
    m1 = np.where(same, 2.0 / (1.0 / np.where(same, d0, 1.0) + 1.0 / np.where(same, d1, 1.0)), 0.0)

    def end(dA, dB):
        m = (3.0 * dA - dB) / 2.0
        m = np.where(np.sign(m) != np.sign(dA), 0.0, m)
        m = np.where((np.sign(dA) != np.sign(dB)) & (np.abs(m) > 3 * np.abs(dA)), 3 * dA, m)
        return m
    return end(d0, d1), m1, end(d1, d0)


class Controller:
    name = "base"

    def __init__(self, nominal: Model, tau_max):
        self.nom = nominal
        self.tau_max = np.asarray(tau_max, dtype=float).reshape(2, 1)

    def reset(self, B):
        self.z = np.zeros((2, B))

    def _integrate(self, e, u_unsat, dt):
        """Conditional integration of the error e (same sign convention as the integrator)."""
        sat = np.abs(u_unsat) >= self.tau_max
        pushing = np.sign(u_unsat) == np.sign(self._int_drive(e))
        self.z = self.z + np.where(sat & pushing, 0.0, e * dt)

    def _int_drive(self, e):
        return e


class PID(Controller):
    """u = tau_ff + Kp e + Ki int(e) + Kd de, with e = q_r - q (per joint)."""
    name = "PID"
    n_par = 6
    lb = np.array([1.0, 1.0, 0.0, 0.0, -1.0, -1.0])     # log10 [Kp_h, Kp_k, Ki_h, Ki_k, Kd_h, Kd_k]
    ub = np.array([3.5, 3.5, 5.0, 5.0, 2.0, 2.0])       # Ki bound widened from 10^4 after the first tuning

    def set_params(self, theta):
        th = 10.0 ** np.atleast_2d(theta)                  # (n, 6)
        self.Kp, self.Ki, self.Kd = th[:, 0:2].T, th[:, 2:4].T, th[:, 4:6].T

    def step(self, dt, q, dq, fn, qr, dqr, ddqr, tau_ff):
        e = qr - q
        de = dqr - dq
        u = tau_ff + self.Kp * e + self.Ki * self.z + self.Kd * de
        self._integrate(e, u, dt)
        return u


class CTC(Controller):
    """Computed torque: u = M(q)(ddq_r + Kd de + Kp e + Ki int(e)) + C(q, dq) dq + G(q), nominal model."""
    name = "CTC-PID"
    n_par = 6
    lb = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])        # log10 [Kp, Kp, Ki, Ki, Kd, Kd] (acceleration units)
    ub = np.array([4.0, 4.0, 6.5, 6.5, 2.5, 2.5])        # Ki bound widened from 10^5 after the first tuning

    def set_params(self, theta):
        th = 10.0 ** np.atleast_2d(theta)
        self.Kp, self.Ki, self.Kd = th[:, 0:2].T, th[:, 2:4].T, th[:, 4:6].T

    def step(self, dt, q, dq, fn, qr, dqr, ddqr, tau_ff):
        e = qr - q
        de = dqr - dq
        a = ddqr + self.Kd * de + self.Kp * e + self.Ki * self.z
        u = self.nom.inverse_dynamics(q, dq, a)
        self._integrate(e, u, dt)
        return u


class ILQR(Controller):
    """Integral LQR with a single design point (free swing): u = tau_ff - K x."""
    name = "I-LQR"
    n_par = 7
    lb = np.array([0.0, 0.0, -2.0, -2.0, 0.0, 0.0, -2.0])  # log10 [qp_h, qp_k, qv_h, qv_k, qi_h, qi_k, r_k]
    ub = np.array([8.0, 8.0, 4.0, 4.0, 10.0, 10.0, 2.0])

    def set_gains(self, K):
        """K: (2, 6, n) gains for n parameter sets."""
        self.K = K

    def gains(self, q, fn):
        return self.K

    def step(self, dt, q, dq, fn, qr, dqr, ddqr, tau_ff):
        x = np.concatenate([q - qr, dq - dqr, self.z])     # (6, B)
        K = self.gains(q, fn)
        u = tau_ff - np.einsum("ijb,jb->ib", K, x)
        self._integrate(q - qr, u, dt)
        return u

    def _int_drive(self, e):
        return -e      # z integrates q - q_r and enters with -K, so it pushes u opposite to e


class GSILQR(ILQR):
    """Contact-aware integral LQR (version 2).

    Gain scheduling: the gains are interpolated between two design points, free swing (pose at
    90% of the gait cycle) and near the ground (pose at minimum toe clearance, 76.4%), both
    linearized without ground contact: K = (1 - sigma) K_free + sigma K_near, with
    sigma = max(s_clear, s_load) in [0, 1]. s_clear rises from 0 to 1 (smoothstep) as the
    foot clearance estimated from the measured angles over the nominal ground falls from h1 to
    h0; s_load rises from 0 to 1 as the measured normal load rises from F0 to F1.

    Contact response: a contact signal r follows s_load with the rise time constant T_RISE and
    the tuned release time constant t_rel. While r is up, (i) the integrator is held (r > R_HOLD),
    so the tracking error imposed by an obstacle is not integrated, and (ii) the knee reference
    is flexed by lift * r (elevating response, tuned amplitude). Version 1 (stage 2, first tuning)
    used a third design point linearized in ground contact and no contact response; the
    training-set comparison of the alternatives is in scripts/s2_redesign_prototypes.py.
    The flags hold_enabled and lift_enabled switch the two contact responses off for ablations.
    """
    name = "GS-I-LQR"
    n_par = 9
    # log10 LQR weights (7), log10 t_rel (s, 10 ... 316 ms), knee lift amplitude (deg, 0 ... 15)
    lb = np.concatenate([ILQR.lb, [-2.0, 0.0]])
    ub = np.concatenate([ILQR.ub, [-0.5, 15.0]])
    h0, h1 = 0.0, 0.03          # m
    F0, F1 = 5.0, 25.0          # N
    T_RISE = 0.01               # s
    R_HOLD = 0.05

    def set_gains(self, Knodes, t_rel=None, lift=None):
        """Knodes: (2, 2, 6, n) gains at the free and near-ground design points;
        t_rel: (n,) release time constants (s); lift: (n,) knee-flexion amplitudes (rad)."""
        self.Kn = Knodes
        n = Knodes.shape[-1]
        self.t_rel = np.full(n, 0.05) if t_rel is None else np.asarray(t_rel, dtype=float)
        self.lift = np.zeros(n) if lift is None else np.asarray(lift, dtype=float)
        self.hold_enabled = True
        self.lift_enabled = True

    def reset(self, B):
        super().reset(B)
        self.r = np.zeros(B)

    def sigma(self, q, fn):
        nom = self.nom
        phi1, phi2 = nom.to_abs(q)
        ytoe = nom.point(phi1, phi2, nom.r_toe)[1]
        yheel = nom.point(phi1, phi2, nom.r_heel)[1]
        h = np.minimum(ytoe, yheel) - nom.y_ground
        s_clear = 1.0 - smoothstep((h - self.h0) / (self.h1 - self.h0))
        s_load = smoothstep((fn - self.F0) / (self.F1 - self.F0))
        return np.maximum(s_clear, s_load), s_load

    def gains(self, q, fn):
        s, _ = self.sigma(q, fn)
        self.last_sigma = s
        return (1.0 - s) * self.Kn[0] + s * self.Kn[1]

    def step(self, dt, q, dq, fn, qr, dqr, ddqr, tau_ff):
        s, s_load = self.sigma(q, fn)
        self.last_sigma = s
        rate = np.where(s_load > self.r, 1.0 / self.T_RISE, 1.0 / self.t_rel)
        self.r = self.r + dt * rate * (s_load - self.r)
        K = (1.0 - s) * self.Kn[0] + s * self.Kn[1]
        qr2 = qr
        if self.lift_enabled:
            qr2 = qr + np.stack([np.zeros_like(self.r), self.lift * self.r])
        x = np.concatenate([q - qr2, dq - dqr, self.z])
        u = tau_ff - np.einsum("ijb,jb->ib", K, x)
        hold = self.hold_enabled & (self.r > self.R_HOLD)
        self._integrate(np.where(hold, 0.0, q - qr2), u, dt)
        return u
