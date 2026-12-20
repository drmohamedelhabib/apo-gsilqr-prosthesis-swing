"""Planar two-segment model of a powered hip-knee prosthesis in swing.

Coordinates
-----------
Hip frame: origin at the hip joint, x forward (walking direction), y up. The pelvis (socket)
translates forward at constant speed v_walk relative to the ground and keeps a constant
forward tilt; the ground is the line y = y_ground. Absolute segment angles phi1 (thigh) and
phi2 (shank-foot body) are measured from the downward vertical, positive counterclockwise
(i.e. the distal end moves forward). Joint angles: hip q1 = phi1 + tilt (flexion positive),
knee q2 = phi1 - phi2 (flexion positive). Joint torques act in the directions of q1 and q2.

The ground is flat at y = y_ground except, optionally, for one raised-cosine bump per trial
(height bump_h, width bump_w, centre bump_x in a ground-fixed frame whose origin is the hip
position at the start of the swing). Contact forces act along the local terrain normal.

The state of one simulation is x = [phi1, phi2, dphi1, dphi2, tau_hip, tau_knee], where the
last two are the actuator output torques (first-order lag behind the saturated command).
All functions are vectorized over a batch dimension: state arrays have shape (6, B) and
parameters have shape (B,) or (1,).
"""
import numpy as np
from .params import Params


class Model:
    def __init__(self, plist):
        if isinstance(plist, Params):
            plist = [plist]
        self.params = list(plist)
        seg = [p.segments() for p in plist]
        arr = lambda f: np.array([f(p) for p in plist], dtype=float)
        sarr = lambda k: np.array([s[k] for s in seg], dtype=float)
        self.B = len(plist)
        self.g = arr(lambda p: p.g)
        self.L1 = arr(lambda p: p.L1)
        m1, lc1, I1 = sarr("m1"), sarr("lc1"), sarr("I1")
        m2, lc2, I2, beta = sarr("m2"), sarr("lc2"), sarr("I2"), sarr("beta")
        self.m1, self.lc1, self.I1, self.m2, self.lc2, self.I2 = m1, lc1, I1, m2, lc2, I2
        self.beta = beta
        self.a = I1 + m1 * lc1 ** 2 + m2 * self.L1 ** 2
        self.b = m2 * self.L1 * lc2
        self.c = I2 + m2 * lc2 ** 2
        self.G1 = m1 * lc1 + m2 * self.L1
        self.G2 = m2 * lc2
        self.r_toe = np.array([p.r_toe for p in plist]).T      # (2, B)
        self.r_heel = np.array([p.r_heel for p in plist]).T
        self.tilt = arr(lambda p: p.tilt)
        self.y_ground = arr(lambda p: p.y_ground)
        self.v_walk = arr(lambda p: p.v_walk)
        self.k_c = arr(lambda p: p.k_contact)
        self.c_c = arr(lambda p: p.c_contact)
        self.mu = arr(lambda p: p.mu)
        self.v_eps = arr(lambda p: p.v_eps)
        self.b_joint = np.array([p.b_joint for p in plist], dtype=float).T   # (2, B)
        self.c_joint = np.array([p.c_joint for p in plist], dtype=float).T
        self.w_eps = arr(lambda p: p.w_eps)
        self.knee_lo = arr(lambda p: p.knee_lo)
        self.knee_hi = arr(lambda p: p.knee_hi)
        self.k_stop = arr(lambda p: p.k_stop)
        self.c_stop = arr(lambda p: p.c_stop)
        self.tau_max = np.array([p.tau_max for p in plist], dtype=float).T   # (2, B)
        self.t_act = np.array([p.t_act for p in plist], dtype=float).T
        # terrain: one raised-cosine bump per trial (zero height = flat ground)
        self.bump_h = np.zeros(self.B)
        self.bump_x = np.zeros(self.B)
        self.bump_w = np.full(self.B, 0.15)
        # switches used by the verification tests
        self.use_contact = True
        self.use_friction = True
        self.use_stops = True

    def subset(self, idx):
        """Model whose trial-specific arrays are taken at positions idx (tiling or selection)."""
        new = object.__new__(Model)
        idx = np.asarray(idx)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[-1] == self.B:
                setattr(new, k, v[..., idx])
            else:
                setattr(new, k, v)
        new.B = len(idx)
        return new

    # ---- coordinates ------------------------------------------------------------------
    def to_abs(self, q, dq=None):
        """Joint (q1, q2) -> absolute (phi1, phi2); q has shape (2, ...)."""
        phi1 = q[0] - self.tilt
        phi2 = q[0] - self.tilt - q[1]
        if dq is None:
            return phi1, phi2
        return phi1, phi2, dq[0], dq[0] - dq[1]

    def to_joint(self, phi1, phi2, w1=None, w2=None):
        q = np.stack([phi1 + self.tilt, phi1 - phi2])
        if w1 is None:
            return q
        return q, np.stack([w1, w1 - w2])

    # ---- kinematics -------------------------------------------------------------------
    def point(self, phi1, phi2, r):
        """Position of a shank-fixed point r=(rx, ry) and the columns of its Jacobian."""
        s1, c1, s2, c2 = np.sin(phi1), np.cos(phi1), np.sin(phi2), np.cos(phi2)
        rx, ry = r[0], r[1]
        px = self.L1 * s1 + c2 * rx - s2 * ry
        py = -self.L1 * c1 + s2 * rx + c2 * ry
        return px, py, self.L1 * c1, self.L1 * s1, -s2 * rx - c2 * ry, c2 * rx - s2 * ry

    def foot_state(self, x, t):
        """Contact forces, clearance and slip of the toe and heel for the state x at time t."""
        out = {}
        phi1, phi2, w1, w2 = x[0], x[1], x[2], x[3]
        for name, r in (("toe", self.r_toe), ("heel", self.r_heel)):
            px, py, j1x, j1y, j2x, j2y = self.point(phi1, phi2, r)
            vx = j1x * w1 + j2x * w2
            vy = j1y * w1 + j2y * w2
            out[name] = self.contact_terrain(px, py, vx, vy, t) + (px, py)
        return out

    def knee_pos(self, phi1):
        return self.L1 * np.sin(phi1), -self.L1 * np.cos(phi1)

    # ---- forces -----------------------------------------------------------------------
    def contact_force(self, py, vx, vy):
        """Hunt-Crossley normal force and regularized Coulomb friction on a foot point."""
        pen = np.maximum(self.y_ground - py, 0.0)
        fn = np.maximum(self.k_c * pen ** 1.5 * (1.0 - self.c_c * vy), 0.0)
        ft = -self.mu * fn * np.tanh((vx + self.v_walk) / self.v_eps)
        return ft, fn

    def ground(self, xg):
        """Ground height and slope at the ground-frame horizontal position xg."""
        u = (xg - self.bump_x) / self.bump_w
        inside = np.abs(u) < 0.5
        arg = 2.0 * np.pi * u
        yb = np.where(inside, 0.5 * self.bump_h * (1.0 + np.cos(arg)), 0.0)
        sb = np.where(inside, -np.pi * self.bump_h / self.bump_w * np.sin(arg), 0.0)
        return self.y_ground + yb, sb

    def contact_terrain(self, px, py, vx, vy, t):
        """Contact force (Fx, Fy) on a foot point, with normal and friction along the terrain.

        Also returns the normal force, the tangential force, the vertical clearance to the
        terrain and the slip velocity along the terrain.
        """
        xg = px + self.v_walk * t
        yg, s = self.ground(xg)
        inv = 1.0 / np.sqrt(1.0 + s * s)
        nx, ny = -s * inv, inv                     # outward terrain normal
        tx, ty = inv, s * inv                      # terrain tangent (forward)
        pen = np.maximum((yg - py) * inv, 0.0)
        vrx = vx + self.v_walk                     # point velocity relative to the ground
        dpen = -(vrx * nx + vy * ny)
        fn = np.maximum(self.k_c * pen ** 1.5 * (1.0 + self.c_c * dpen), 0.0)
        vt = vrx * tx + vy * ty
        ft = -self.mu * fn * np.tanh(vt / self.v_eps)
        return fn * nx + ft * tx, fn * ny + ft * ty, fn, ft, py - yg, vt

    def joint_passive(self, q2, w1, dq2):
        """Joint friction and knee-stop torques (hip, knee)."""
        th = np.zeros_like(w1)
        tk = np.zeros_like(w1)
        if self.use_friction:
            th = th - self.b_joint[0] * w1 - self.c_joint[0] * np.tanh(w1 / self.w_eps)
            tk = tk - self.b_joint[1] * dq2 - self.c_joint[1] * np.tanh(dq2 / self.w_eps)
        if self.use_stops:
            p_lo = np.maximum(self.knee_lo - q2, 0.0)
            p_hi = np.maximum(q2 - self.knee_hi, 0.0)
            tk = tk + np.maximum(self.k_stop * p_lo * (1.0 - self.c_stop * dq2), 0.0)
            tk = tk - np.maximum(self.k_stop * p_hi * (1.0 + self.c_stop * dq2), 0.0)
        return th, tk

    def accel(self, phi1, phi2, w1, w2, tau_h, tau_k, t=0.0, out=None):
        """Absolute angular accelerations for given external joint torques (hip, knee).

        tau_h and tau_k include actuator, disturbance and any other applied joint torques;
        friction, stops and contact are added here according to the switches. If 'out' is a
        dict, contact forces are stored in it.
        """
        q2 = phi1 - phi2
        dq2 = w1 - w2
        fh, fk = self.joint_passive(q2, w1, dq2)
        th = tau_h + fh
        tk = tau_k + fk
        Q1 = th + tk
        Q2 = -tk
        if self.use_contact:
            for name, r in (("toe", self.r_toe), ("heel", self.r_heel)):
                px, py, j1x, j1y, j2x, j2y = self.point(phi1, phi2, r)
                vx = j1x * w1 + j2x * w2
                vy = j1y * w1 + j2y * w2
                fx, fy, fn, ft, clr, vt = self.contact_terrain(px, py, vx, vy, t)
                Q1 = Q1 + fx * j1x + fy * j1y
                Q2 = Q2 + fx * j2x + fy * j2y
                if out is not None:
                    out[name] = (ft, fn, px, py, vx, vy, clr, vt)
        d = phi1 - phi2 - self.beta
        cd, sd = np.cos(d), np.sin(d)
        m12 = self.b * cd
        r1 = Q1 - self.b * sd * w2 ** 2 - self.G1 * self.g * np.sin(phi1)
        r2 = Q2 + self.b * sd * w1 ** 2 - self.G2 * self.g * np.sin(phi2 + self.beta)
        det = self.a * self.c - m12 ** 2
        return (self.c * r1 - m12 * r2) / det, (self.a * r2 - m12 * r1) / det

    def rhs(self, x, u, dist=None, t=0.0):
        """Time derivative of the state for actuator command u (2, B) and disturbance torque."""
        phi1, phi2, w1, w2, ta1, ta2 = x
        d1 = 0.0 if dist is None else dist[0]
        d2 = 0.0 if dist is None else dist[1]
        dw1, dw2 = self.accel(phi1, phi2, w1, w2, ta1 + d1, ta2 + d2, t)
        us = np.clip(u, -self.tau_max, self.tau_max)
        dta = (us - x[4:6]) / self.t_act
        return np.stack([w1, w2, dw1, dw2, dta[0], dta[1]])

    def rk4(self, x, u, h, dist=None, t=0.0):
        k1 = self.rhs(x, u, dist, t)
        k2 = self.rhs(x + 0.5 * h * k1, u, dist, t + 0.5 * h)
        k3 = self.rhs(x + 0.5 * h * k2, u, dist, t + 0.5 * h)
        k4 = self.rhs(x + h * k3, u, dist, t + h)
        return x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # ---- rigid-body quantities --------------------------------------------------------
    def energy(self, phi1, phi2, w1, w2):
        d = phi1 - phi2 - self.beta
        T = 0.5 * self.a * w1 ** 2 + self.b * np.cos(d) * w1 * w2 + 0.5 * self.c * w2 ** 2
        V = -self.g * (self.G1 * np.cos(phi1) + self.G2 * np.cos(phi2 + self.beta))
        return T + V

    def inverse_dynamics(self, q, dq, ddq):
        """Rigid-body joint torques (hip, knee) for joint motion; no friction or contact."""
        phi1 = q[0] - self.tilt
        phi2 = q[0] - self.tilt - q[1]
        w1, w2 = dq[0], dq[0] - dq[1]
        a1, a2 = ddq[0], ddq[0] - ddq[1]
        d = phi1 - phi2 - self.beta
        Q1 = self.a * a1 + self.b * np.cos(d) * a2 + self.b * np.sin(d) * w2 ** 2 \
            + self.G1 * self.g * np.sin(phi1)
        Q2 = self.c * a2 + self.b * np.cos(d) * a1 - self.b * np.sin(d) * w1 ** 2 \
            + self.G2 * self.g * np.sin(phi2 + self.beta)
        return np.stack([Q1 + Q2, -Q2])

    def mass_matrix_joint(self, q):
        """Joint-space mass matrix M(q) (2, 2, B)."""
        phi1 = q[0] - self.tilt
        phi2 = q[0] - self.tilt - q[1]
        m12 = self.b * np.cos(phi1 - phi2 - self.beta)
        # M_q = T' M_abs T with T = [[1, 0], [1, -1]]
        Mq11 = self.a + 2 * m12 + self.c
        Mq12 = -(m12 + self.c)
        Mq11, Mq12, Mq22 = np.broadcast_arrays(Mq11, Mq12, self.c)
        return np.array([[Mq11, Mq12], [Mq12, Mq22]])

    def accel_joint(self, q, dq, tau, t=0.0):
        """Joint accelerations for joint torques tau (applied directly, no actuator lag)."""
        phi1, phi2, w1, w2 = self.to_abs(q, dq)
        dw1, dw2 = self.accel(phi1, phi2, w1, w2, tau[0], tau[1], t)
        return np.stack([dw1, dw1 - dw2])
