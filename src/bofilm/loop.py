"""The optimisation loops (BO and baselines) and the regret bookkeeping.

Every run returns the evaluated points, the noisy observations y and the noiseless values
f_true. Two regret curves are computed from them, for k = 1 .. budget experiments:

* ``regret_rec``  f_true(x_rec) - f_min, where x_rec is the evaluated point with the lowest
                  *observed* y: what an experimenter would actually pick. Noise can make
                  this choice wrong. This is the headline metric.
* ``regret_best`` min f_true over the evaluated points - f_min: the best point that was
                  tried, whether or not the noisy data reveal it.

At the full budget only, ``final_regret_gp`` uses a model-based pick instead: fit a GP to all
observations and recommend the tried point with the lowest posterior mean. It is computed
the same way for every method (random and LHS included), so it separates how good the
tried points are from how well noisy data let you pick among them.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .acquisition import propose
from .gp import GP
from .objectives import Objective


def lhs(n: int, d: int, seed: int) -> np.ndarray:
    return qmc.LatinHypercube(d=d, seed=seed).random(n)


def _observe(obj: Objective, X: np.ndarray, noise_sd: float, rng: np.random.Generator):
    f = obj(X)
    return f + noise_sd * rng.standard_normal(f.shape), f


def run_bo(obj: Objective, budget: int, n_init: int, noise_sd: float, seed: int,
           acq: str = "ei", fit_noise: bool = True, n_cand: int = 2000) -> dict:
    """GP-based BO: an LHS design of ``n_init`` points (seeded by ``seed``, so EI and UCB
    share it), then one point at a time. ``fit_noise=False`` makes the GP assume (almost)
    noiseless data, to test a misspecified noise model.

    For calibration, each new observation is scored by its z-value under the GP's
    predictive distribution *before* it was observed: z = (y - mean) / sqrt(var_f + noise).
    """
    rng = np.random.default_rng(10_000 + seed)
    X = lhs(n_init, obj.dim, seed)
    y, f = _observe(obj, X, noise_sd, rng)
    z, n_at_z = [], []
    while len(X) < budget:
        gp = GP(noise=None if fit_noise else 1e-6).fit(X, y, rng)
        best = float(gp.predict(X)[0].min()) if acq == "ei" else None
        x = propose(gp, obj.dim, rng, acq, best, n_cand=n_cand)
        m, v = gp.predict(x[None])
        yn, fn = _observe(obj, x[None], noise_sd, rng)
        z.append(float((yn[0] - m[0]) / np.sqrt(v[0] + gp.noise_var)))
        n_at_z.append(len(X))
        X, y, f = np.vstack([X, x]), np.append(y, yn), np.append(f, fn)
    return _finish(obj, X, y, f, seed) | {"z": z, "n_at_z": n_at_z}


def run_random(obj: Objective, budget: int, noise_sd: float, seed: int) -> dict:
    """Uniform random search."""
    rng = np.random.default_rng(20_000 + seed)
    X = rng.random((budget, obj.dim))
    y, f = _observe(obj, X, noise_sd, rng)
    return _finish(obj, X, y, f, seed)


def run_lhs(obj: Objective, budget: int, noise_sd: float, seed: int) -> dict:
    """Latin hypercube, a non-sequential design: the regret after k experiments uses a
    fresh k-point LHS, not the first k points of a larger one."""
    rng = np.random.default_rng(30_000 + seed)
    rec, best = [], []
    for k in range(1, budget + 1):
        X = lhs(k, obj.dim, 1000 * seed + k)
        y, f = _observe(obj, X, noise_sd, rng)
        rec.append(float(f[np.argmin(y)] - obj.f_min))
        best.append(float(f.min() - obj.f_min))
    return {"regret_rec": rec, "regret_best": best,
            "final_regret_gp": gp_recommend_regret(obj, X, y, f, seed)}


def gp_recommend_regret(obj: Objective, X, y, f, seed: int) -> float:
    """Regret of the tried point with the lowest GP posterior mean."""
    gp = GP().fit(X, y, np.random.default_rng(40_000 + seed))
    return float(f[int(np.argmin(gp.predict(X)[0]))] - obj.f_min)


def _finish(obj: Objective, X, y, f, seed: int) -> dict:
    rec_idx = [int(np.argmin(y[:k])) for k in range(1, len(y) + 1)]
    return {
        "final_regret_gp": gp_recommend_regret(obj, X, y, f, seed),
        "regret_rec": [float(f[i] - obj.f_min) for i in rec_idx],
        "regret_best": [float(np.min(f[:k]) - obj.f_min) for k in range(1, len(f) + 1)],
        "X": X.tolist(),
        "y": y.tolist(),
    }


# --- Replicate measurements (B5) ----------------------------------------------------------------
# All strategies below spend the same total number of measurements as plain BO, so the
# comparison asks: given a fixed budget, is it better to explore more or to measure again?


def confirm(obj: Objective, X, y, f, noise_sd: float, seed: int, k: int, r: int) -> dict:
    """Confirmation round: fit a GP to the data, take the k tried points with the lowest
    posterior mean, measure each of them r more times, and recommend the candidate whose
    measurements (the original one plus the r replicates) have the lowest mean.
    Uses k * r extra measurements."""
    X, y, f = np.asarray(X), np.asarray(y), np.asarray(f)
    gp = GP().fit(X, y, np.random.default_rng(40_000 + seed))
    cand = np.argsort(gp.predict(X)[0])[:k]
    rng = np.random.default_rng(50_000 + seed)
    means = [(y[i] + (f[i] + noise_sd * rng.standard_normal(r)).sum()) / (r + 1) for i in cand]
    pick = cand[int(np.argmin(means))]
    return {"final_regret": float(f[pick] - obj.f_min),
            "candidate_regrets": [float(f[i] - obj.f_min) for i in cand],
            "search_best_regret": float(f.min() - obj.f_min),
            "search_best_in_candidates": bool(int(np.argmin(f)) in set(cand.tolist()))}


def _with_f(obj: Objective, run: dict) -> tuple:
    X = np.asarray(run["X"])
    return X, np.asarray(run["y"]), obj(X)


def run_bo_confirm(obj: Objective, budget: int, n_init: int, noise_sd: float, seed: int,
                   k: int, r: int, acq: str = "ei") -> dict:
    """BO for budget - k r measurements, then a k x r confirmation round."""
    run = run_bo(obj, budget - k * r, n_init, noise_sd, seed, acq=acq)
    return confirm(obj, *_with_f(obj, run), noise_sd, seed, k, r)


def run_lhs_confirm(obj: Objective, budget: int, noise_sd: float, seed: int,
                    k: int, r: int) -> dict:
    """A (budget - k r)-point Latin hypercube, then the same confirmation round."""
    rng = np.random.default_rng(30_000 + seed)
    X = lhs(budget - k * r, obj.dim, 1000 * seed + budget - k * r)
    y, f = _observe(obj, X, noise_sd, rng)
    return confirm(obj, X, y, f, noise_sd, seed, k, r)


def run_bo_replicated(obj: Objective, budget: int, n_init: int, noise_sd: float, seed: int,
                      reps: int, acq: str = "ei") -> dict:
    """Measure every chosen point ``reps`` times and work with the averages: budget / reps
    distinct points, each with noise sd / sqrt(reps). Averaging Gaussian noise is exactly
    equivalent to observing once with the reduced noise, which is how it is simulated.
    The recommendation is the point with the lowest average."""
    run = run_bo(obj, budget // reps, max(2, n_init // reps), noise_sd / np.sqrt(reps), seed, acq=acq)
    return {"final_regret": run["regret_rec"][-1], "final_regret_gp": run["final_regret_gp"]}
