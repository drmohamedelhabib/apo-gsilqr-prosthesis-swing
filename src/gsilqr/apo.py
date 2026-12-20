"""Artificial Protozoa Optimizer (APO), vectorized over independent runs.

Implemented from the published description (Wang et al., 2024, Knowledge-Based Systems 295,
111737): each iteration sorts the population, sends a random fraction pf = pf_max*rand of it
to dormancy or reproduction, and lets the others forage in autotrophic or heterotrophic mode
with np neighbour pairs, rank-dependent mapping vectors and a decaying foraging factor.
New positions replace old ones only if they are better (greedy selection). The whole new
population is evaluated in one batch per iteration (synchronous update); candidates are
clipped to the search bounds.
"""
import math
import numpy as np

EPS = 2.2204e-16


def _random_mask(rng, shape_ps_dim, counts):
    """0/1 masks with counts[i] ones at random positions per row (rows = individuals)."""
    u = rng.random(shape_ps_dim)
    ranks = np.argsort(np.argsort(u, axis=-1), axis=-1)
    return (ranks < counts[..., None]).astype(float)


class APO:
    def __init__(self, lb, ub, ps=50, iters=100, n_pairs=1, pf_max=0.1, seeds=(0,)):
        self.lb = np.asarray(lb, dtype=float)
        self.ub = np.asarray(ub, dtype=float)
        self.dim = len(self.lb)
        self.ps, self.iters, self.n_pairs, self.pf_max = ps, iters, n_pairs, pf_max
        self.R = len(seeds)
        self.rngs = [np.random.default_rng(s) for s in seeds]
        self.it = 0
        self.X = None
        self.F = None
        self.history = []          # best fitness per run after each iteration (incl. initial)
        self.n_eval = 0

    # ---------------------------------------------------------------- ask / tell
    def initial(self):
        X = np.stack([self.lb + r.random((self.ps, self.dim)) * (self.ub - self.lb) for r in self.rngs])
        return X

    def tell_initial(self, X, F):
        self.X, self.F = X.copy(), F.copy()
        self.n_eval += X.shape[0] * X.shape[1]
        self.history.append(self.F.min(axis=1).copy())

    def propose(self):
        """Sort the population and return the candidate population for the next iteration."""
        self.it += 1
        order = np.argsort(self.F, axis=1, kind="stable")
        self.X = np.take_along_axis(self.X, order[..., None], axis=1)
        self.F = np.take_along_axis(self.F, order, axis=1)
        ps, dim = self.ps, self.dim
        ranks = np.arange(ps)
        frac = self.it / self.iters
        cos_t = math.cos(frac * math.pi)
        p_ah = 0.5 * (1.0 + cos_t)
        p_dr = 0.5 * (1.0 + np.cos((1.0 - (ranks + 1) / ps) * math.pi))
        new = np.empty_like(self.X)
        for r, rng in enumerate(self.rngs):
            X, F = self.X[r], self.F[r]
            pf = self.pf_max * rng.random()
            n_dr = int(math.ceil(ps * pf))
            in_dr = np.zeros(ps, dtype=bool)
            in_dr[rng.choice(ps, n_dr, replace=False)] = True
            pos_rand = self.lb + rng.random((ps, dim)) * (self.ub - self.lb)
            # dormancy / reproduction
            dormant = in_dr & (rng.random(ps) < p_dr)
            flag_r = np.where(rng.random(ps) < 0.5, 1.0, -1.0)
            mr = _random_mask(rng, (ps, dim), np.ceil(rng.random(ps) * dim).astype(int))
            repro = X + (flag_r * rng.random(ps))[:, None] * pos_rand * mr
            # foraging
            ff = (rng.random(ps) * (1.0 + cos_t))[:, None]
            mf = _random_mask(rng, (ps, dim), np.ceil(dim * (ranks + 1) / ps).astype(int))
            auto = rng.random(ps) < p_ah
            # autotrophic: random j, neighbour pair k- (better rank) and k+ (worse rank)
            j = rng.integers(0, ps, ps)
            epn_a = np.zeros((ps, dim))
            epn_h = np.zeros((ps, dim))
            for kk in range(1, self.n_pairs + 1):
                km = np.where(ranks > 0, (rng.random(ps) * ranks).astype(int), ranks)
                kp = np.where(ranks < ps - 1,
                              ranks + 1 + (rng.random(ps) * (ps - 1 - ranks)).astype(int), ranks)
                wa = np.exp(-np.abs(F[km] / (F[kp] + EPS)))
                epn_a += wa[:, None] * (X[km] - X[kp])
                im = np.maximum(ranks - kk, 0)
                ip = np.minimum(ranks + kk, ps - 1)
                wh = np.exp(-np.abs(F[im] / (F[ip] + EPS)))
                epn_h += wh[:, None] * (X[im] - X[ip])
            auto_new = X + ff * (X[j] - X + epn_a / self.n_pairs) * mf
            flag_h = np.where(rng.random(ps) < 0.5, 1.0, -1.0)[:, None]
            x_near = (1.0 + flag_h * rng.random((ps, dim)) * (1.0 - frac)) * X
            het_new = X + ff * (x_near - X + epn_h / self.n_pairs) * mf
            cand = np.where(auto[:, None], auto_new, het_new)
            cand = np.where(in_dr[:, None], np.where(dormant[:, None], pos_rand, repro), cand)
            new[r] = np.clip(cand, self.lb, self.ub)
        return new

    def tell(self, Xn, Fn):
        better = Fn < self.F
        self.X = np.where(better[..., None], Xn, self.X)
        self.F = np.where(better, Fn, self.F)
        self.n_eval += Xn.shape[0] * Xn.shape[1]
        self.history.append(self.F.min(axis=1).copy())

    def best(self):
        i = np.argmin(self.F, axis=1)
        return self.X[np.arange(self.R), i], self.F[np.arange(self.R), i]

    # ---------------------------------------------------------------- checkpointing
    def state(self):
        return dict(X=self.X, F=self.F, it=self.it, history=np.array(self.history), n_eval=self.n_eval,
                    rng=[r.bit_generator.state for r in self.rngs])

    def load(self, st):
        self.X, self.F, self.it, self.n_eval = st["X"], st["F"], int(st["it"]), int(st["n_eval"])
        self.history = list(st["history"])
        for r, s in zip(self.rngs, st["rng"]):
            r.bit_generator.state = s


def run_apo(fun, lb, ub, ps=50, iters=100, seeds=(0,), **kw):
    """Convenience driver for vectorized objective fun(X (R*ps, dim)) -> F (R*ps,)."""
    opt = APO(lb, ub, ps=ps, iters=iters, seeds=seeds, **kw)
    X = opt.initial()
    opt.tell_initial(X, fun(X.reshape(-1, opt.dim)).reshape(opt.R, ps))
    while opt.it < iters:
        Xn = opt.propose()
        opt.tell(Xn, fun(Xn.reshape(-1, opt.dim)).reshape(opt.R, ps))
    return opt
