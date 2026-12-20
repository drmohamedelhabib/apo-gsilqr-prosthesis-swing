"""Stage 2 (redesign): compare contact-aware mechanisms on the TRAINING conditions only.

Every variant uses the LQR weights of GS-I-LQR from the first tuning (results/stage2_v1), so
only the mechanism differs; the fitness is the version-2 fitness (24 training conditions,
kind-balanced weights, delivered feedback effort, contact impulse). No test condition is
simulated. The version-1 controller logic is reproduced here (class Proto) with switches for
each mechanism; the final version-2 structure (with a 5 deg knee flexion and a 50 ms release
for this comparison; both are tuned later) is evaluated with the package class.

Usage: python3 -I scripts/s2_redesign_prototypes.py
Output: results/stage2_redesign_prototypes.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.model import Model                                               # noqa: E402
from gsilqr.simulate import ConditionSet, run, fitness                       # noqa: E402
from gsilqr.tuning import (nominal_params, design_points, training_conditions, kind_weights,  # noqa: E402
                           Evaluator, save_json, W_EFFORT, W_CONTACT)
from gsilqr.lqr import ilqr_gain, weights_from_log                          # noqa: E402
from gsilqr.controllers import ILQR, smoothstep, _pchip_slopes3              # noqa: E402

THETA = np.array(json.load(open(ROOT / "results/stage2_v1/final_params.json"))["GS-I-LQR"]["theta"])[:7]
DEG = np.pi / 180


class Proto(ILQR):
    """Version-1 GS-I-LQR (three nodes, PCHIP in sigma = max(0.5 s_clear, s_load)) with switches:
    hold (integrator held while the contact signal r > 0.05), t_rel (release time constant of r),
    sig_r (use r instead of s_load in sigma), lift and lift_dir (elevating response: 0 = minimum-norm
    vertical toe shift, 1 = knee flexion), margin (clearance regulation: vertical toe shift that
    restores a toe clearance margin over the nominal ground)."""
    h0, h1, F0, F1, T_RISE, R_HOLD = 0.0, 0.03, 5.0, 25.0, 0.01, 0.05

    def setup(self, Kn, hold, t_rel, sig_r, lift, lift_dir, margin):
        self.Kn = Kn
        self.Km = _pchip_slopes3(Kn[0], Kn[1], Kn[2])
        self.hold, self.t_rel, self.sig_r = hold, t_rel, sig_r
        self.lift, self.lift_dir, self.margin = lift, lift_dir, margin

    def reset(self, B):
        super().reset(B)
        self.r = np.zeros(B)

    def step(self, dt, q, dq, fn, qr, dqr, ddqr, tau_ff):
        nom = self.nom
        phi1, phi2 = nom.to_abs(q)
        ytoe = nom.point(phi1, phi2, nom.r_toe)[1]
        yheel = nom.point(phi1, phi2, nom.r_heel)[1]
        h = np.minimum(ytoe, yheel) - nom.y_ground
        s_clear = 1.0 - smoothstep((h - self.h0) / (self.h1 - self.h0))
        s_load = smoothstep((fn - self.F0) / (self.F1 - self.F0))
        rate = np.where(s_load > self.r, 1.0 / self.T_RISE, 1.0 / self.t_rel)
        self.r = self.r + dt * rate * (s_load - self.r)
        s = np.maximum(0.5 * s_clear, np.where(self.sig_r, self.r, s_load))
        upper = s > 0.5
        t = (s - np.where(upper, 0.5, 0.0)) / 0.5
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        K0, K1, K2 = self.Kn
        m0, m1, m2 = self.Km
        K = (h00 * np.where(upper, K1, K0) + h10 * 0.5 * np.where(upper, m1, m0)
             + h01 * np.where(upper, K2, K1) + h11 * 0.5 * np.where(upper, m2, m1))
        _, _, _, j1y, _, j2y = nom.point(phi1, phi2, nom.r_toe)
        Jy = np.stack([j1y + j2y, -j2y * np.ones_like(j1y)])
        vert = Jy / (Jy[0] ** 2 + Jy[1] ** 2)
        lift = np.where(self.lift_dir == 1, np.stack([np.zeros_like(self.r), self.lift * self.r]),
                        vert * (self.lift * self.r))
        deficit = np.maximum(self.margin - (ytoe - nom.y_ground), 0.0) * (self.margin > 0)
        qr2 = qr + lift + vert * deficit
        x = np.concatenate([q - qr2, dq - dqr, self.z])
        u = tau_ff - np.einsum("ijb,jb->ib", K, x)
        held = self.hold & (self.r > self.R_HOLD)
        self._integrate(np.where(held, 0.0, q - qr2), u, dt)
        return u


def main():
    ref = Reference.from_json(ROOT / "data/processed/reference.json")
    geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
    P = nominal_params(geo)
    nom = Model(P)
    nodes = design_points(ref, P)
    conds = training_conditions(ref, P)
    nc = len(conds)
    cs = ConditionSet(conds, ref, P, nom)
    wts = kind_weights(conds)
    kinds = np.array([c.kind for c in conds])
    qd, rd = weights_from_log(THETA)

    def gain(node, rho=1.0, kp=1.0, kv=1.0):
        q2 = qd.copy()
        q2[0:2] *= kp
        q2[2:4] *= kv
        return ilqr_gain(nodes[node]["Aa"], nodes[node]["Ba"], q2, rd * rho)

    F, N, C = gain("free"), gain("near"), gain("contact")
    V = []   # (group, label, Kn, hold, t_rel, sig_r, lift, lift_dir, margin)

    def add(group, label, Kn, hold=False, t_rel=0.05, sig_r=False, lift=0.0, lift_dir=0, margin=0.0):
        V.append((group, label, np.stack(Kn), hold, t_rel, sig_r, lift, lift_dir, margin))

    add("reference", "I-LQR (free-swing gain only)", [F, F, F])
    add("reference", "GS-I-LQR version 1 (free, near, contact nodes)", [F, N, C])
    add("contact node", "free + contact nodes", [F, F, C])
    add("contact node", "free + near nodes (no contact node)", [F, N, N])
    add("integrator hold", "I-LQR + hold, release 50 ms", [F, F, F], hold=True)
    for tr in (0.02, 0.05, 0.15):
        add("integrator hold", f"version 1 + hold, release {1e3*tr:.0f} ms", [F, N, C], hold=True, t_rel=tr)
    add("integrator hold", "free + near nodes + hold, release 50 ms", [F, N, N], hold=True)
    for rho in (10.0, 100.0, 1000.0):
        add("compliant contact node", f"contact gains with R x {rho:g}, scheduled on r, release 50 ms",
            [F, N, gain("near", rho=rho)], hold=True, sig_r=True)
    for kp, kv in ((0.1, 1.0), (10.0, 1.0), (1.0, 0.3), (1.0, 3.0)):
        Nk = gain("near", kp=kp, kv=kv)
        add("near-ground weights", f"near-node position x {kp:g}, velocity x {kv:g}, + hold", [F, Nk, Nk], hold=True)
    for lift in (0.01, 0.02, 0.03):
        for tr in (0.05, 0.15):
            add("elevating response", f"toe lift {100*lift:.0f} cm, release {1e3*tr:.0f} ms (version 1 + hold)",
                [F, N, C], hold=True, t_rel=tr, lift=lift)
    for lift in (5, 10, 15):
        for tr in (0.05, 0.15):
            add("elevating response", f"knee lift {lift} deg, release {1e3*tr:.0f} ms (version 1 + hold)",
                [F, N, C], hold=True, t_rel=tr, lift=lift * DEG, lift_dir=1)
    for lift in (2, 5, 8):
        add("elevating response", f"knee lift {lift} deg, release 50 ms (free + near nodes + hold)",
            [F, N, N], hold=True, lift=lift * DEG, lift_dir=1)
    for mg in (0.02, 0.03, 0.04):
        add("clearance regulation", f"toe clearance margin {100*mg:.0f} cm (version 1)", [F, N, C], margin=mg)

    nv = len(V)
    ctrl = Proto(nom, nom.tau_max[:, 0])
    rep = lambda a: np.repeat(np.asarray(a), nc)                       # noqa: E731
    ctrl.setup(np.concatenate([np.repeat(v[2][..., None], nc, axis=-1) for v in V], axis=-1),
               rep([v[3] for v in V]), rep([v[4] for v in V]), rep([v[5] for v in V]),
               rep([v[6] for v in V]), rep([v[7] for v in V]), rep([v[8] for v in V]))
    M, _ = run(cs, ctrl, np.tile(np.arange(nc), nv))
    J = fitness(M, nc, W_EFFORT, W_CONTACT, wts)
    contact = np.flatnonzero(M["impulse"][:nc] > 0)

    # final version-2 structure, evaluated with the package class
    ev = Evaluator("GS-I-LQR", cs, nom, nodes)
    J2, M2 = ev(np.concatenate([THETA, [np.log10(0.05), 5.0]])[None], return_metrics=True)

    def row(group, label, Ji, Mi):
        it = Mi["itae_h"] + Mi["itae_k"]
        rmse = np.degrees(0.5 * (np.sqrt(Mi["ise_h"] / Mi["dur"]) + np.sqrt(Mi["ise_k"] / Mi["dur"])))
        return dict(group=group, variant=label, J=float(Ji), itae=float(it @ wts),
                    rmse_nominal_deg=float(rmse[kinds == "nominal"].mean()),
                    impulse_Ns=float(Mi["impulse"].sum()), max_fn=float(Mi["max_fn"].max()),
                    itae_contact=(it[contact]).tolist(), heel_err_contact_cm=(100 * Mi["heel_err"][contact]).tolist(),
                    sat_contact_s=Mi["sat_time"][contact].tolist(), failed=int(Mi["failed"].sum()))

    rows = []
    for i, v in enumerate(V):
        s = slice(i * nc, (i + 1) * nc)
        rows.append(row(v[0], v[1], J[i], {k: a[s] for k, a in M.items()}))
    rows.append(row("final", "version 2: free + near nodes on max(s_clear, s_load), hold and knee lift 5 deg, release 50 ms",
                    J2[0], M2))
    J0 = rows[0]["J"]
    print(f"{nc} training conditions; contact in conditions {contact.tolist()}")
    for r in rows:
        r["J_change_vs_ILQR_pct"] = 100 * (r["J"] / J0 - 1)
        print(f"{r['group']:24s} {r['variant']:72s} J {1e3*r['J']:.4f} ({r['J_change_vs_ILQR_pct']:+5.1f}%)  "
              f"RMSE nom {r['rmse_nominal_deg']:.3f}  impulse {r['impulse_Ns']:.2f}  heel {np.round(r['heel_err_contact_cm'], 2)}")
    save_json(dict(theta_lqr=THETA, n_conditions=nc, contact_conditions=contact, rows=rows),
              ROOT / "results/stage2_redesign_prototypes.json")


if __name__ == "__main__":
    main()
