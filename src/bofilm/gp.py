"""Gaussian-process regression with an ARD Matern-5/2 kernel, written from scratch.

Inputs live in the unit cube [0, 1]^d. Outputs are standardised (zero mean, unit variance)
before fitting, and predictions are mapped back. Hyperparameters, all on a log scale:

* one length scale per input dimension (ARD),
* the signal variance s2 (in standardised units),
* the noise variance sn2 (in standardised units), unless it is fixed by the caller.

They are fitted by minimising the negative log marginal likelihood (NLL) with L-BFGS-B and
an analytic gradient, from several starting points.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

SQRT5 = np.sqrt(5.0)
JITTER = 1e-8

# Search bounds (log scale), matching the ones used in the scikit-learn cross-check.
LS_BOUNDS = (1e-2, 1e1)
S2_BOUNDS = (1e-3, 1e2)
NOISE_BOUNDS = (1e-6, 1e0)


def matern52(X1: np.ndarray, X2: np.ndarray, ls: np.ndarray, s2: float) -> np.ndarray:
    """k(x, x') = s2 (1 + sqrt5 r + 5 r^2 / 3) exp(-sqrt5 r), r = ||(x - x') / ls||."""
    D = (X1[:, None, :] - X2[None, :, :]) / ls
    r2 = np.maximum((D**2).sum(-1), 0.0)
    r = np.sqrt(r2)
    return s2 * (1.0 + SQRT5 * r + 5.0 / 3.0 * r2) * np.exp(-SQRT5 * r)


class GP:
    """GP regression. ``noise=None`` fits the noise variance; a number fixes it (in
    standardised units), e.g. ``noise=1e-6`` for a model that assumes noiseless data."""

    def __init__(self, noise: float | None = None, n_restarts: int = 3, normalize: bool = True):
        self.fixed_noise = noise
        self.n_restarts = n_restarts
        self.normalize = normalize

    # --- parameter vector <-> hyperparameters ------------------------------------------------

    def _unpack(self, p: np.ndarray, d: int):
        ls = np.exp(p[:d])
        s2 = np.exp(p[d])
        sn2 = np.exp(p[d + 1]) if self.fixed_noise is None else self.fixed_noise
        return ls, s2, sn2

    def _bounds(self, d: int):
        b = [tuple(np.log(LS_BOUNDS))] * d + [tuple(np.log(S2_BOUNDS))]
        if self.fixed_noise is None:
            b.append(tuple(np.log(NOISE_BOUNDS)))
        return b

    # --- objective ---------------------------------------------------------------------------

    def nll(self, p: np.ndarray, X: np.ndarray, y: np.ndarray, grad: bool = True):
        """Negative log marginal likelihood of standardised targets ``y`` and its gradient
        with respect to the log hyperparameters:

        NLL = 1/2 y^T K^-1 y + sum log diag(L) + n/2 log(2 pi)
        dNLL/dtheta = 1/2 tr((K^-1 - alpha alpha^T) dK/dtheta),  alpha = K^-1 y
        """
        n, d = X.shape
        ls, s2, sn2 = self._unpack(p, d)
        D2 = ((X[:, None, :] - X[None, :, :]) / ls) ** 2  # (n, n, d)
        r = np.sqrt(np.maximum(D2.sum(-1), 0.0))
        e = np.exp(-SQRT5 * r)
        Kf = s2 * (1.0 + SQRT5 * r + 5.0 / 3.0 * r**2) * e
        K = Kf + (sn2 + JITTER) * np.eye(n)
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return (1e10, np.zeros_like(p)) if grad else 1e10
        alpha = cho_solve(c, y)
        val = 0.5 * y @ alpha + np.log(np.diag(c[0])).sum() + 0.5 * n * np.log(2 * np.pi)
        if not grad:
            return val
        W = cho_solve(c, np.eye(n)) - np.outer(alpha, alpha)
        # dk/dlog(ls_i) = 5/3 s2 (1 + sqrt5 r) exp(-sqrt5 r) * D_i^2
        base = 5.0 / 3.0 * s2 * (1.0 + SQRT5 * r) * e
        g = np.empty_like(p)
        g[:d] = 0.5 * np.einsum("ij,ijk->k", W * base, D2)
        g[d] = 0.5 * (W * Kf).sum()
        if self.fixed_noise is None:
            g[d + 1] = 0.5 * sn2 * np.trace(W)
        return val, g

    # --- fitting and prediction --------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator | None = None,
            params: np.ndarray | None = None) -> "GP":
        """Fit to data. ``params`` (log hyperparameters) skips the optimisation."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.X = X
        n, d = X.shape
        if self.normalize:
            self.y_mean = y.mean()
            self.y_std = y.std() if y.std() > 0 else 1.0
        else:
            self.y_mean, self.y_std = 0.0, 1.0
        ys = (y - self.y_mean) / self.y_std

        if params is None:
            rng = rng or np.random.default_rng(0)
            bounds = self._bounds(d)
            starts = [np.array([np.log(0.3)] * d + [0.0] + ([np.log(1e-2)] if self.fixed_noise is None else []))]
            lo, hi = np.array(bounds).T
            starts += [rng.uniform(lo, hi) for _ in range(self.n_restarts - 1)]
            best = None
            for p0 in starts:
                res = minimize(self.nll, p0, args=(X, ys), jac=True, method="L-BFGS-B", bounds=bounds)
                if best is None or res.fun < best.fun:
                    best = res
            params = best.x
        self.params = np.asarray(params, dtype=float)
        self.nll_value = float(self.nll(self.params, X, ys, grad=False))
        self.ls, self.s2, self.sn2 = self._unpack(self.params, d)
        K = matern52(X, X, self.ls, self.s2) + (self.sn2 + JITTER) * np.eye(n)
        self._c = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._c, ys)
        return self

    @property
    def noise_var(self) -> float:
        """Fitted (or fixed) noise variance in the original output units."""
        return float(self.sn2 * self.y_std**2)

    def predict(self, Xs: np.ndarray):
        """Posterior mean and variance of the latent function f (no observation noise),
        in original output units."""
        Xs = np.atleast_2d(Xs)
        Ks = matern52(Xs, self.X, self.ls, self.s2)
        mean = Ks @ self._alpha
        v = cho_solve(self._c, Ks.T)
        var = np.maximum(self.s2 - np.einsum("ij,ji->i", Ks, v), 1e-12)
        return mean * self.y_std + self.y_mean, var * self.y_std**2
