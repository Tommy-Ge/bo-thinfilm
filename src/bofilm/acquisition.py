"""Acquisition functions (for minimisation) and their optimisation over the unit cube."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def expected_improvement(mean, var, best, xi: float = 0.0):
    """EI for minimisation: E[max(best - f - xi, 0)] under f ~ N(mean, var).

    EI = (best - mean - xi) Phi(z) + sd phi(z),  z = (best - mean - xi) / sd.
    """
    mean, var = np.asarray(mean, float), np.asarray(var, float)
    sd = np.sqrt(np.maximum(var, 0.0))
    imp = best - mean - xi
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 1e-12, imp / sd, 0.0)
    ei = imp * norm.cdf(z) + sd * norm.pdf(z)
    return np.where(sd > 1e-12, np.maximum(ei, 0.0), np.maximum(imp, 0.0))


def lower_confidence_bound(mean, var, beta: float = 4.0):
    """LCB = mean - sqrt(beta * var); the minimisation form of GP-UCB. beta = 4 is a two-sigma
    bound. TODO: compare with the beta schedule of Srinivas et al. (2010)."""
    return np.asarray(mean) - np.sqrt(beta * np.maximum(np.asarray(var), 0.0))


def propose(gp, d: int, rng: np.random.Generator, acq: str = "ei", best: float | None = None,
            n_cand: int = 2000, n_local: int = 5) -> np.ndarray:
    """Next point to evaluate: score ``n_cand`` uniform random candidates, then polish the
    ``n_local`` best with L-BFGS-B inside the unit cube. Returns an array of shape (d,)."""

    def score(X):  # lower is better
        m, v = gp.predict(X)
        if acq == "ei":
            return -expected_improvement(m, v, best)
        if acq == "ucb":
            return lower_confidence_bound(m, v)
        raise ValueError(acq)

    cand = rng.random((n_cand, d))
    s = score(cand)
    starts = cand[np.argsort(s)[:n_local]]
    best_x, best_s = starts[0], s.min()
    for x0 in starts:
        res = minimize(lambda x: float(score(x[None])[0]), x0, method="L-BFGS-B",
                       bounds=[(0.0, 1.0)] * d, options={"maxiter": 50})
        if res.fun < best_s:
            best_x, best_s = res.x, res.fun
    return np.clip(best_x, 0.0, 1.0)
