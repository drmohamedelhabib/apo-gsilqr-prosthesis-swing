"""How often does a bump of the uneven-ground scenario reach the nominal foot path?

The nominal swing (reference trajectory, nominal plant, no controller error) is swept over a
large sample of bumps drawn from the uneven-ground distribution with a seed used nowhere else
(777). A bump is 'in the path' when the terrain rises above the toe or heel at some instant of
the swing. The script also reports this for the training sets with 6 and 12 bumps.
No controller is simulated.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gsilqr.reference import Reference                                       # noqa: E402
from gsilqr.model import Model                                               # noqa: E402
from gsilqr.scenarios import draw                                            # noqa: E402
from gsilqr.tuning import nominal_params, toe_bump_range, training_conditions, save_json  # noqa: E402


def penetration(conds, ref, P):
    """Largest depth (m) of the nominal toe/heel path below the terrain of each condition."""
    m = Model(P)
    tau = np.arange(0.0, ref.duration + 1e-9, 1e-3)
    q, _, _ = ref.swing(tau)
    phi1, phi2 = m.to_abs(q.T)
    out = []
    for c in conds:
        m.bump_h, m.bump_x, m.bump_w = np.array([c.bump_h]), np.array([c.bump_x]), np.array([c.bump_w])
        d = -np.inf
        for r in (m.r_toe, m.r_heel):
            px, py = m.point(phi1, phi2, r)[:2]
            yg, _ = m.ground(px + P.v_walk * tau)
            d = max(d, float(np.max(yg - py)))
        out.append(d)
    return np.array(out)


def main():
    ref = Reference.from_json(ROOT / "data/processed/reference.json")
    geo = json.load(open(ROOT / "results/stage1/reference_geometry.json"))
    P = nominal_params(geo)
    rng = toe_bump_range(ref, P)
    big = draw("terrain", 4000, 777, rng)
    d = penetration(big, ref, P)
    hit = d > 0
    h = np.array([c.bump_h for c in big])
    res = dict(n=len(big), fraction_in_path=float(hit.mean()),
               fraction_in_path_h_gt_2cm=float(hit[h > 0.02].mean()),
               penetration_cm_quantiles_if_hit=np.percentile(100 * d[hit], [10, 50, 90]).tolist())
    for nt in (6, 12):
        tr = [c for c in training_conditions(ref, P, terrain=nt) if c.kind == "terrain"]
        dt = penetration(tr, ref, P)
        res[f"training_{nt}"] = dict(in_path=int((dt > 0).sum()), depth_cm=np.round(100 * dt, 2).tolist(),
                                     bump_h_cm=[round(100 * c.bump_h, 2) for c in tr])
    print(json.dumps(res, indent=1))
    save_json(res, ROOT / "results/stage2_contact_rate.json")


if __name__ == "__main__":
    main()
