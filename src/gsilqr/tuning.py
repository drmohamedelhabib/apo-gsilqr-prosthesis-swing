"""Tuning set-up: design points of the LQR controllers, controller factory, fitness evaluator."""
import json
import numpy as np
from scipy.optimize import brentq

from .controllers import PID, CTC, ILQR, GSILQR
from .lqr import linearize, augment, ilqr_gain, weights_from_log
from .model import Model
from .params import Params
from .scenarios import KINDS, draw
from .simulate import ConditionSet, run, fitness

TRAIN_SEED = 12345           # training conditions (tuning only)
TEST_SEED = 2026             # test conditions (stage 3), different streams
W_EFFORT = 1.0e-5            # weight of the feedback effort in the fitness (rad s^2 per N^2 m^2 s)
W_CONTACT = 1.0e-3           # weight of the contact impulse in the fitness (rad s^2 per N s)
NODE_PCT = {"free": 90.0, "near": 76.4}   # gait-cycle percentages of the design poses
NODE_FN = 50.0               # N, toe normal force at the contact design point
N_TERRAIN_TRAIN = 12         # uneven-ground training conditions (3 of the 12 bumps reach the nominal foot path)
CTRL = {"PID": PID, "CTC-PID": CTC, "I-LQR": ILQR, "GS-I-LQR": GSILQR}


def nominal_params(geo):
    return Params(tilt=0.0, y_ground=geo["y_ground"], v_walk=geo["v_walk"])


def design_points(ref, P: Params):
    """Linearized models (A_aug, B_aug) at the free, near-ground and contact design points.

    GS-I-LQR version 2 uses the free and near-ground points; the contact point (linearized with
    the toe in ground contact) belonged to version 1 and is kept for the redesign comparison.
    """
    out = {}
    for key, pct in NODE_PCT.items():
        tau = (pct / 100.0 - ref.swing_start) * ref.period
        q, dq, ddq = ref.swing(np.array([tau]))
        m = Model(P)
        m.use_friction = m.use_stops = False
        m.use_contact = False
        t0 = m.inverse_dynamics(q.T, dq.T, ddq.T)[:, 0]
        A, B = linearize(m, q[0], dq[0], t0)
        out[key] = dict(pct=pct, q=q[0], dq=dq[0], tau=t0, A=A, B=B)
        if key == "near":
            # contact design point: same pose, ground raised until the toe carries NODE_FN
            mc = Model(P)
            mc.use_friction = mc.use_stops = False
            phi1, phi2, w1, w2 = mc.to_abs(q.T, dq.T)

            def fn_at(yg):
                mc.y_ground = np.array([yg])
                st = mc.foot_state(np.vstack([phi1, phi2, w1, w2]), 0.0)
                return st["toe"][2][0] - NODE_FN
            ytoe = mc.point(phi1, phi2, mc.r_toe)[1][0]
            yg = brentq(fn_at, ytoe, ytoe + 0.02)
            mc.y_ground = np.array([yg])
            Ac, Bc = linearize(mc, q[0], dq[0], t0)
            st = mc.foot_state(np.vstack([phi1, phi2, w1, w2]), 0.0)
            out["contact"] = dict(pct=pct, q=q[0], dq=dq[0], tau=t0, A=Ac, B=Bc,
                                  penetration=float(yg - ytoe), fn=float(st["toe"][2][0]),
                                  ft=float(st["toe"][3][0]), slip=float(st["toe"][5][0]))
    for k in out:
        out[k]["Aa"], out[k]["Ba"] = augment(out[k]["A"], out[k]["B"])
        m = Model(P)
        phi1, phi2 = m.to_abs(out[k]["q"][:, None])
        _, _, _, j1y, _, j2y = m.point(phi1, phi2, m.r_toe)
        out[k]["Jy"] = np.array([j1y[0] + j2y[0], -j2y[0]])
    return out


def toe_bump_range(ref, P: Params, lo_pct=62.0, hi_pct=80.0):
    """Ground-frame x of the toe between two gait-cycle percentages (bump centre range).

    Between 62% and 80% of the cycle the nominal toe passes within about 3 cm of the ground.
    """
    m = Model(P)
    xs = []
    for pct in (lo_pct, hi_pct):
        tau = (pct / 100.0 - ref.swing_start) * ref.period
        q, dq, _ = ref.swing(np.array([tau]))
        phi1, phi2 = m.to_abs(q.T)
        xs.append(float(m.point(phi1, phi2, m.r_toe)[0][0] + P.v_walk * tau))
    return tuple(xs)


def training_conditions(ref, P, per_kind=3, terrain=N_TERRAIN_TRAIN):
    """Training set: Latin hypercube samples of each scenario type (more of the uneven-ground type,
    so that tuning sees several foot-ground contacts)."""
    rng = toe_bump_range(ref, P)
    conds = []
    for i, kind in enumerate(KINDS):
        conds += draw(kind, terrain if kind == "terrain" else per_kind, TRAIN_SEED + 101 * i, rng, lhs=True)
    return conds


def kind_weights(conds):
    """Condition weights that give every scenario type the same total weight (stratified mean)."""
    kinds = [c.kind for c in conds]
    n_k = len(set(kinds))
    return np.array([1.0 / (n_k * kinds.count(k)) for k in kinds])


class Evaluator:
    """Fitness of parameter vectors for one controller type over a ConditionSet."""

    def __init__(self, name, cs: ConditionSet, nominal: Model, nodes, w_effort=W_EFFORT, w_contact=W_CONTACT):
        self.name = name
        self.cs = cs
        self.cls = CTRL[name]
        self.ctrl = self.cls(nominal, nominal.tau_max[:, 0])
        self.nodes = nodes
        self.w = w_effort
        self.wc = w_contact
        self.n_cond = len(cs.conds)
        self.weights = kind_weights(cs.conds)
        self.lb, self.ub = self.cls.lb, self.cls.ub

    def gains(self, theta):
        """Controller gains for parameter vectors theta (n, dim); returns (gains, ok mask)."""
        theta = np.atleast_2d(theta)
        n = len(theta)
        ok = np.ones(n, dtype=bool)
        if self.name in ("PID", "CTC-PID"):
            return theta, ok
        keys = ["free"] if self.name == "I-LQR" else ["free", "near"]
        K = np.zeros((len(keys), 2, 6, n))
        for i, th in enumerate(theta):
            qd, rd = weights_from_log(th[:7])
            try:
                for j, k in enumerate(keys):
                    K[j, :, :, i] = ilqr_gain(self.nodes[k]["Aa"], self.nodes[k]["Ba"], qd, rd)
            except Exception:
                ok[i] = False
        return K, ok

    def configure(self, theta, repeat):
        """Set the controller parameters for theta (n, dim), each repeated 'repeat' times."""
        g, ok = self.gains(theta)
        if self.name in ("PID", "CTC-PID"):
            self.ctrl.set_params(np.repeat(g, repeat, axis=0))
        elif self.name == "I-LQR":
            self.ctrl.set_gains(np.repeat(g[0], repeat, axis=-1))
        else:
            th = np.atleast_2d(theta)
            lift = np.repeat(np.radians(th[:, 8]), repeat) if th.shape[1] > 8 else None
            self.ctrl.set_gains(np.repeat(g, repeat, axis=-1), np.repeat(10.0 ** th[:, 7], repeat), lift)
        return ok

    def __call__(self, theta, return_metrics=False):
        theta = np.atleast_2d(theta)
        n = len(theta)
        ok = self.configure(theta, self.n_cond)
        cidx = np.tile(np.arange(self.n_cond), n)
        M, _ = run(self.cs, self.ctrl, cidx)
        J = fitness(M, self.n_cond, self.w, self.wc, self.weights)
        J = np.where(ok, J, 1e10)
        return (J, M) if return_metrics else J


def save_json(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
