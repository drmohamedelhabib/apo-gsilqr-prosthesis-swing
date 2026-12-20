"""Swing conditions (scenarios) and their random draws.

Each condition defines the plant (device parameters), the walking pace (time scaling of the
reference), the terrain (one bump) and an external torque pulse. Every condition also carries
its own seed for the sensor-noise realization. Conditions are drawn from fixed distributions
with documented seeds; the training set used for tuning and the test sets of stage 3 use
different seeds, so no test condition is seen during tuning.
"""
from dataclasses import dataclass, asdict
import numpy as np

KINDS = ("nominal", "pace", "terrain", "device", "impact")


@dataclass
class Condition:
    kind: str = "nominal"
    seed: int = 0
    time_scale: float = 1.0      # swing duration / nominal duration (walking speed scales by 1/time_scale)
    bump_h: float = 0.0          # m
    bump_x: float = 0.0          # m, ground frame (origin: hip position at toe-off)
    bump_w: float = 0.15         # m
    mass_thigh: float = 1.0      # scale of thigh mass and inertia
    mass_shank: float = 1.0      # scale of shank-foot mass and inertia
    k_scale: float = 1.0         # scale of contact stiffness
    mu: float = 0.6
    fric_scale: float = 1.0      # scale of joint friction (viscous and Coulomb)
    t_act: float = 0.005         # s
    pulse_t: float = 0.0         # s after toe-off
    pulse_d: float = 0.0         # s
    pulse_h: float = 0.0         # N m
    pulse_k: float = 0.0         # N m

    def as_dict(self):
        return asdict(self)


def draw(kind, n, seed, bump_range, lhs=False):
    """Draw n conditions of one kind. bump_range = (x_lo, x_hi) of bump centres (ground frame).

    lhs=False: independent uniform draws (Monte Carlo test sets).
    lhs=True: Latin hypercube sampling, i.e. each parameter range is split into n equal strata
    and every stratum is used exactly once (training set, to cover the ranges with few samples).
    """
    rng = np.random.default_rng(seed)

    def u(lo, hi, size=n):
        if not lhs:
            return rng.uniform(lo, hi, size)
        strata = rng.permutation(size)
        return lo + (strata + rng.random(size)) / size * (hi - lo)

    out = [Condition(kind=kind, seed=int(rng.integers(0, 2 ** 31 - 1))) for _ in range(n)]
    if kind == "pace":
        for c, v in zip(out, u(0.8, 1.2)):
            c.time_scale = float(v)
    elif kind == "terrain":
        for c, h, x, w in zip(out, u(0.005, 0.030), u(*bump_range), u(0.10, 0.20)):
            c.bump_h, c.bump_x, c.bump_w = float(h), float(x), float(w)
    elif kind == "device":
        cols = [u(0.6, 1.25), u(0.6, 1.25), 10.0 ** u(-0.3, 0.3), u(0.4, 0.8), 10.0 ** u(-0.3, 0.3), u(0.003, 0.010)]
        for c, (mt, ms, ks, mu, fs, ta) in zip(out, zip(*cols)):
            c.mass_thigh, c.mass_shank, c.k_scale = float(mt), float(ms), float(ks)
            c.mu, c.fric_scale, c.t_act = float(mu), float(fs), float(ta)
    elif kind == "impact":
        cols = [u(0.03, 0.50), u(5.0, 15.0), u(3.0, 10.0)]
        sh = rng.choice([-1.0, 1.0], n)
        sk = rng.choice([-1.0, 1.0], n)
        for i, (c, (tp, ah, ak)) in enumerate(zip(out, zip(*cols))):
            c.pulse_t, c.pulse_d = float(tp), 0.03
            c.pulse_h, c.pulse_k = float(sh[i] * ah), float(sk[i] * ak)
    elif kind != "nominal":
        raise ValueError(kind)
    return out


def params_for(cond: Condition, base):
    """Plant parameters for a condition, starting from the nominal Params 'base'."""
    return base.replace(
        mass_scale_thigh=cond.mass_thigh, mass_scale_shank=cond.mass_shank,
        k_contact=base.k_contact * cond.k_scale, mu=cond.mu,
        b_joint=tuple(cond.fric_scale * b for b in base.b_joint),
        c_joint=tuple(cond.fric_scale * c for c in base.c_joint),
        t_act=(cond.t_act, cond.t_act), v_walk=base.v_walk / cond.time_scale)
