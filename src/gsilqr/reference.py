"""Reference gait trajectories from the digitized curves.

The two input files hold digitized points (time in s, angle in rad) of two consecutive gait
cycles. The 'hip' curve is used as the hip joint angle and the 'knee' curve is the angle of
the shank from the vertical, so the knee flexion angle is hip - knee. Both curves are fitted
with one truncated Fourier series with a common period, which gives smooth angles and exact
derivatives for the feedforward terms. The digitized knee curve dips slightly past full
extension near the end of swing (fit and digitizing error), which the prosthetic knee stop does
not allow, so the coefficients are estimated with knee flexion constrained to >= 1 deg.
"""
from dataclasses import dataclass, field
import json
import numpy as np


def load_points(path):
    """Return the digitized points sorted by time and the number of out-of-order rows."""
    d = np.loadtxt(path, delimiter=",")
    t, y = d[:, 0], d[:, 1]
    n_unsorted = int(np.sum(np.diff(t) < 0))
    order = np.argsort(t, kind="stable")
    return t[order], y[order], n_unsorted


def fourier_design(t, period, n_harm):
    w = 2.0 * np.pi / period
    cols = [np.ones_like(t)]
    for k in range(1, n_harm + 1):
        cols += [np.cos(k * w * t), np.sin(k * w * t)]
    return np.column_stack(cols)


def fourier_fit(t, y, period, n_harm):
    a = fourier_design(t, period, n_harm)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return coef, y - a @ coef


def fourier_eval(coef, t, period, der=0):
    """Value (der=0) or time derivative (der=1, 2, 3) of a Fourier series."""
    t = np.asarray(t, dtype=float)
    n_harm = (len(coef) - 1) // 2
    w = 2.0 * np.pi / period
    out = np.full_like(t, coef[0] if der == 0 else 0.0)
    for k in range(1, n_harm + 1):
        a, b = coef[2 * k - 1], coef[2 * k]
        kw = k * w
        c, s = np.cos(kw * t), np.sin(kw * t)
        if der == 0:
            out = out + a * c + b * s
        elif der == 1:
            out = out + kw * (-a * s + b * c)
        elif der == 2:
            out = out - kw ** 2 * (a * c + b * s)
        elif der == 3:
            out = out + kw ** 3 * (a * s - b * c)
        else:
            raise ValueError("der must be 0..3")
    return out


def cv_rmse(t, y, period, n_harm, folds=10, seed=0):
    """K-fold cross-validated RMSE of a Fourier fit (fixed, seeded fold assignment)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(t))
    errs = []
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        coef, _ = fourier_fit(t[train], y[train], period, n_harm)
        errs.append(y[test] - fourier_design(t[test], period, n_harm) @ coef)
    e = np.concatenate(errs)
    return float(np.sqrt(np.mean(e ** 2)))


def estimate_period(th, yh, tk, yk, n_harm, lo=1.40, hi=1.65, n=1001):
    """Common period minimizing the summed squared residuals of both curves."""
    grid = np.linspace(lo, hi, n)
    sse = np.array([np.sum(fourier_fit(th, yh, p, n_harm)[1] ** 2)
                    + np.sum(fourier_fit(tk, yk, p, n_harm)[1] ** 2) for p in grid])
    return float(grid[np.argmin(sse)])


@dataclass
class Reference:
    """Smooth periodic joint reference (hip angle q1, knee flexion q2), in rad and s."""
    period: float
    coef_hip: np.ndarray
    coef_shank: np.ndarray
    knee_floor: float = np.radians(1.0)  # lower bound imposed on knee flexion during the fit
    swing_start: float = 0.60          # fraction of the gait cycle at toe-off
    swing_end: float = 1.00            # fraction of the gait cycle at heel strike
    meta: dict = field(default_factory=dict)

    def joint(self, t):
        """q, dq, ddq (each shape (..., 2)) at absolute time t (s) within the periodic cycle.

        q[..., 0] is the hip angle and q[..., 1] the knee flexion angle (hip minus shank).
        """
        p = self.period
        h = [fourier_eval(self.coef_hip, t, p, d) for d in range(3)]
        s = [fourier_eval(self.coef_shank, t, p, d) for d in range(3)]
        q = np.stack([h[0], h[0] - s[0]], axis=-1)
        dq = np.stack([h[1], h[1] - s[1]], axis=-1)
        ddq = np.stack([h[2], h[2] - s[2]], axis=-1)
        return q, dq, ddq

    def knee_raw(self, t):
        p = self.period
        return fourier_eval(self.coef_hip, t, p) - fourier_eval(self.coef_shank, t, p)

    @property
    def t0(self):
        return self.swing_start * self.period

    @property
    def duration(self):
        return (self.swing_end - self.swing_start) * self.period

    def swing(self, tau, time_scale=1.0):
        """Reference at time tau (s) after toe-off. time_scale > 1 slows the swing down.

        Returns q, dq, ddq for a swing that lasts duration*time_scale seconds.
        """
        t = self.t0 + np.asarray(tau, dtype=float) / time_scale
        q, dq, ddq = self.joint(t)
        return q, dq / time_scale, ddq / time_scale ** 2

    def to_json(self, path):
        d = dict(period=self.period, coef_hip=list(map(float, self.coef_hip)),
                 coef_shank=list(map(float, self.coef_shank)), knee_floor=self.knee_floor, swing_start=self.swing_start, swing_end=self.swing_end,
                 meta=self.meta)
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(period=d["period"], coef_hip=np.array(d["coef_hip"]),
                   coef_shank=np.array(d["coef_shank"]), knee_floor=d["knee_floor"], swing_start=d["swing_start"],
                   swing_end=d["swing_end"], meta=d.get("meta", {}))


def constrained_fit(th, yh, tk, yk, period, n_harm, knee_floor, n_grid=600):
    """Least-squares Fourier fit of both curves with knee flexion (hip - shank) >= knee_floor.

    The constraint is enforced on a dense grid over one period (SLSQP). Returns the hip and
    shank coefficients and the residuals.
    """
    from scipy.optimize import minimize
    ah = fourier_design(th, period, n_harm)
    ak = fourier_design(tk, period, n_harm)
    g = fourier_design(np.linspace(0.0, period, n_grid, endpoint=False), period, n_harm)
    n = ah.shape[1]
    ch0, _ = fourier_fit(th, yh, period, n_harm)
    ck0, _ = fourier_fit(tk, yk, period, n_harm)
    x0 = np.concatenate([ch0, ck0])
    Hh, bh = ah.T @ ah, ah.T @ yh
    Hk, bk = ak.T @ ak, ak.T @ yk

    def f(x):
        ch, ck = x[:n], x[n:]
        val = np.sum((ah @ ch - yh) ** 2) + np.sum((ak @ ck - yk) ** 2)
        grad = np.concatenate([2 * (Hh @ ch - bh), 2 * (Hk @ ck - bk)])
        return val, grad

    cons = dict(type="ineq", fun=lambda x: g @ (x[:n] - x[n:]) - knee_floor,
                jac=lambda x: np.hstack([g, -g]))
    sol = minimize(f, x0, jac=True, constraints=[cons], method="SLSQP",
                   options=dict(maxiter=500, ftol=1e-14))
    if not sol.success:
        raise RuntimeError(sol.message)
    ch, ck = sol.x[:n], sol.x[n:]
    return ch, ck, yh - ah @ ch, yk - ak @ ck


def build_reference(hip_csv, knee_csv, harmonics=range(3, 13), folds=10, seed=0,
                    knee_floor=np.radians(1.0)):
    """Fit the reference and return (Reference, report dict, raw data)."""
    th, yh, nh = load_points(hip_csv)
    tk, yk, nk = load_points(knee_csv)
    period = estimate_period(th, yh, tk, yk, n_harm=6)
    cv = {int(k): (cv_rmse(th, yh, period, k, folds, seed), cv_rmse(tk, yk, period, k, folds, seed))
          for k in harmonics}
    k_best = min(cv, key=lambda k: cv[k][0] ** 2 + cv[k][1] ** 2)
    period = estimate_period(th, yh, tk, yk, n_harm=k_best)
    ch_u, rh_u = fourier_fit(th, yh, period, k_best)
    ck_u, rk_u = fourier_fit(tk, yk, period, k_best)
    ch, ck, rh, rk = constrained_fit(th, yh, tk, yk, period, k_best, knee_floor)
    grid = np.linspace(0.0, period, 4001)
    knee_u = fourier_eval(ch_u, grid, period) - fourier_eval(ck_u, grid, period)
    knee_c = fourier_eval(ch, grid, period) - fourier_eval(ck, grid, period)
    rms = lambda r: float(np.degrees(np.sqrt(np.mean(r ** 2))))
    report = dict(n_points_hip=len(th), n_points_knee=len(tk), unsorted_hip=nh, unsorted_knee=nk,
                  period=period, n_harmonics=k_best, knee_floor_deg=float(np.degrees(knee_floor)),
                  cv_rmse_deg={k: (np.degrees(v[0]), np.degrees(v[1])) for k, v in cv.items()},
                  resid_rms_deg_unconstrained=(rms(rh_u), rms(rk_u)),
                  resid_rms_deg=(rms(rh), rms(rk)),
                  resid_max_deg=(float(np.degrees(np.abs(rh).max())), float(np.degrees(np.abs(rk).max()))),
                  knee_min_unconstrained_deg=float(np.degrees(knee_u.min())),
                  knee_min_deg=float(np.degrees(knee_c.min())),
                  knee_max_change_deg=float(np.degrees(np.abs(knee_c - knee_u).max())))
    ref = Reference(period=period, coef_hip=ch, coef_shank=ck, knee_floor=knee_floor,
                    meta=dict(fit=report))
    return ref, report, (th, yh, tk, yk, rh, rk)
