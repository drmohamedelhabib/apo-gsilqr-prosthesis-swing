"""Model parameters.

Segment properties follow the anthropometric table of Winter (2009, Table 4.1): mass as a
fraction of body mass, centre of mass (COM) from the proximal joint and radius of gyration
about the COM as fractions of segment length, and segment lengths as fractions of body height.
The shank and the foot form one rigid body (ankle locked at neutral); the foot COM is placed
halfway between the ankle and the toe point.
"""
from dataclasses import dataclass, field, replace
import numpy as np

WINTER_2009 = {
    "thigh": dict(mass=0.100, com=0.433, rg=0.323, length=0.245),
    "leg": dict(mass=0.0465, com=0.433, rg=0.302, length=0.246),
    "foot": dict(mass=0.0145, com=0.500, rg=0.475, length=0.152, ankle_height=0.039),
}


@dataclass
class Params:
    body_mass: float = 75.0          # kg
    body_height: float = 1.75        # m
    g: float = 9.81                  # m/s^2
    heel_frac: float = 0.25          # heel behind the ankle, fraction of foot length
    toe_frac: float = 0.75           # toe ahead of the ankle, fraction of foot length
    mass_scale_thigh: float = 1.0    # scales mass and inertia of the thigh (prosthesis variation)
    mass_scale_shank: float = 1.0    # scales mass and inertia of the shank-foot body
    # pelvis and ground (hip frame: origin at the hip joint, x forward, y up)
    tilt: float = 0.0                # forward (anterior) tilt of the socket/pelvis, rad
    y_ground: float = -0.90          # ground height in the hip frame, m
    v_walk: float = 1.0              # forward speed of the hip relative to the ground, m/s
    # foot-ground contact (Hunt-Crossley normal force, regularized Coulomb friction)
    k_contact: float = 2.0e6         # N/m^1.5
    c_contact: float = 1.0           # s/m
    mu: float = 0.6
    v_eps: float = 0.05              # m/s
    # joint friction (viscous + regularized Coulomb), hip and knee
    b_joint: tuple = (0.3, 0.3)      # N m s/rad
    c_joint: tuple = (1.0, 1.0)      # N m
    w_eps: float = 0.05              # rad/s
    # knee mechanical stops (Hunt-Crossley-type, acting on the knee flexion angle)
    knee_lo: float = 0.0             # rad (full extension)
    knee_hi: float = np.radians(120.0)
    k_stop: float = 2000.0           # N m/rad
    c_stop: float = 1.0              # s/rad
    # actuators
    tau_max: tuple = (75.0, 60.0)    # N m (hip, knee)
    t_act: tuple = (0.005, 0.005)    # s, first-order torque lag

    def replace(self, **kw):
        return replace(self, **kw)

    # ---- derived geometry and inertia -------------------------------------------------
    @property
    def L1(self):
        return WINTER_2009["thigh"]["length"] * self.body_height

    @property
    def L2(self):
        return WINTER_2009["leg"]["length"] * self.body_height

    @property
    def foot_len(self):
        return WINTER_2009["foot"]["length"] * self.body_height

    @property
    def ankle_h(self):
        return WINTER_2009["foot"]["ankle_height"] * self.body_height

    @property
    def r_toe(self):
        """Toe point in the shank frame (origin at the knee, y along the shank towards the knee)."""
        return np.array([self.toe_frac * self.foot_len, -(self.L2 + self.ankle_h)])

    @property
    def r_heel(self):
        return np.array([-self.heel_frac * self.foot_len, -(self.L2 + self.ankle_h)])

    def segments(self):
        """Mass, COM and inertia (about the COM) of the thigh and of the shank-foot body."""
        w = WINTER_2009
        M = self.body_mass
        m1 = w["thigh"]["mass"] * M * self.mass_scale_thigh
        lc1 = w["thigh"]["com"] * self.L1
        I1 = m1 * (w["thigh"]["rg"] * self.L1) ** 2
        # leg (shank) on the shank axis
        ml = w["leg"]["mass"] * M
        rl = np.array([0.0, -w["leg"]["com"] * self.L2])
        Il = ml * (w["leg"]["rg"] * self.L2) ** 2
        # foot between ankle and toe point
        mf = w["foot"]["mass"] * M
        ankle = np.array([0.0, -self.L2])
        toe = self.r_toe
        lf = np.linalg.norm(toe - ankle)
        rf = ankle + w["foot"]["com"] * (toe - ankle)
        If = mf * (w["foot"]["rg"] * lf) ** 2
        m2 = ml + mf
        rc2 = (ml * rl + mf * rf) / m2
        I2 = Il + ml * np.sum((rl - rc2) ** 2) + If + mf * np.sum((rf - rc2) ** 2)
        s = self.mass_scale_shank
        return dict(m1=m1, lc1=lc1, I1=I1, m2=m2 * s, rc2=rc2, I2=I2 * s,
                    lc2=float(np.linalg.norm(rc2)), beta=float(np.arctan2(rc2[0], -rc2[1])))


def table_rows(p: Params):
    """Rows (symbol, description, value, unit) for the parameter table of the report."""
    s = p.segments()
    return [
        ("M, H", "body mass, body height", f"{p.body_mass:.0f}, {p.body_height:.2f}", "kg, m"),
        ("L_1, L_2", "thigh length, shank length (knee to ankle)", f"{p.L1:.4f}, {p.L2:.4f}", "m"),
        ("m_1, m_2", "thigh mass, shank-foot mass", f"{s['m1']:.3f}, {s['m2']:.3f}", "kg"),
        ("l_c1", "hip to thigh COM", f"{s['lc1']:.4f}", "m"),
        ("l_c2, beta", "knee to shank-foot COM, angle of the COM from the shank axis",
         f"{s['lc2']:.4f}, {np.degrees(s['beta']):.2f} deg", "m, deg"),
        ("I_1, I_2", "moments of inertia about the COMs", f"{s['I1']:.4f}, {s['I2']:.4f}", "kg m^2"),
        ("l_f, h_a", "foot length, ankle height", f"{p.foot_len:.4f}, {p.ankle_h:.4f}", "m"),
    ]
