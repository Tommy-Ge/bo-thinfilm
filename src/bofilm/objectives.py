"""Test objectives, all to be *minimised* over the unit cube [0, 1]^d.

* ``branin``      2D standard test function (rescaled input), min 0.397887
* ``hartmann6``   6D standard test function, min -3.32237
* ``branin_D``    Branin in the first two of D dimensions; the other D - 2 are irrelevant
* ``thinfilm``    a hand-made 4D stand-in for "log10 resistivity of a doped oxide thin film
                  versus growth conditions". It is NOT a physical model and NOT fitted to
                  data: it only has qualitative features that real growth windows often have
                  (a narrow diagonal valley between temperature and oxygen pressure, a
                  solubility limit for the dopant, one weakly relevant input).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class Objective:
    name: str
    dim: int
    f: Callable[[np.ndarray], np.ndarray]  # (n, dim) in [0, 1]^dim -> (n,)
    f_min: float
    x_min: tuple

    def __call__(self, U: np.ndarray) -> np.ndarray:
        return self.f(np.atleast_2d(U))


# --- Branin ----------------------------------------------------------------------------------

def _branin(U):
    x1 = -5.0 + 15.0 * U[:, 0]
    x2 = 15.0 * U[:, 1]
    b, c, t = 5.1 / (4 * np.pi**2), 5 / np.pi, 1 / (8 * np.pi)
    return (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1 - t) * np.cos(x1) + 10.0


BRANIN = Objective("branin", 2, _branin, 0.397887, ((np.pi + 5) / 15, 2.275 / 15))


def branin_embedded(D: int) -> Objective:
    """Branin in dimensions 0 and 1 of a D-dimensional cube; dimensions 2.. are ignored."""
    return Objective(f"branin_{D}d", D, lambda U: _branin(U[:, :2]), BRANIN.f_min,
                     BRANIN.x_min + (0.5,) * (D - 2))


# --- Hartmann 6 ------------------------------------------------------------------------------

_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_H_A = np.array([[10, 3, 17, 3.5, 1.7, 8],
                 [0.05, 10, 17, 0.1, 8, 14],
                 [3, 3.5, 1.7, 10, 17, 8],
                 [17, 8, 0.05, 10, 0.1, 14]], dtype=float)
_H_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                        [2329, 4135, 8307, 3736, 1004, 9991],
                        [2348, 1451, 3522, 2883, 3047, 6650],
                        [4047, 8828, 8732, 5743, 1091, 381]], dtype=float)


def _hartmann6(U):
    inner = (_H_A[None] * (U[:, None, :] - _H_P[None]) ** 2).sum(-1)  # (n, 4)
    return -(_H_ALPHA[None] * np.exp(-inner)).sum(-1)


HARTMANN6 = Objective("hartmann6", 6, _hartmann6, -3.32237,
                      (0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573))


# --- Synthetic thin film ---------------------------------------------------------------------

THINFILM_INPUTS = (
    ("substrate temperature", "T = 300 + 500 u  (deg C)"),
    ("oxygen partial pressure", "log10 pO2 = -6 + 5 u  (Torr)"),
    ("laser fluence", "F = 1 + 2 u  (J/cm^2)"),
    ("dopant fraction", "x = 0.1 u"),
)


def _thinfilm(U):
    """log10 resistivity (arbitrary offset) of a synthetic doped-oxide film.

    Terms, in unit-cube coordinates (uT, uP, uF, ux):
      poor crystallinity at low T      1.5 / (1 + exp(12 (uT - 0.35)))
      dopant segregation at high T     6 max(uT - 0.8, 0)^2
      oxygen: optimum rises with T     5 (uP - (0.25 + 0.45 uT))^2
      dopant: carriers, then limit     -1.2 ux + 8 max(ux - 0.65, 0)^2
      fluence: weak                    0.4 (uF - 0.45)^2
    """
    uT, uP, uF, ux = U[:, 0], U[:, 1], U[:, 2], U[:, 3]
    cryst = 1.5 / (1.0 + np.exp(12.0 * (uT - 0.35)))
    segreg = 6.0 * np.maximum(uT - 0.8, 0.0) ** 2
    vac = 5.0 * (uP - (0.25 + 0.45 * uT)) ** 2
    dop = -1.2 * ux + 8.0 * np.maximum(ux - 0.65, 0.0) ** 2
    flu = 0.4 * (uF - 0.45) ** 2
    return 1.0 + cryst + segreg + vac + dop + flu


@lru_cache(maxsize=None)
def _numerical_min(name: str, dim: int):
    f = {"thinfilm": _thinfilm}[name]
    rng = np.random.default_rng(0)
    starts = rng.random((4000, dim))
    starts = starts[np.argsort(f(starts))[:20]]
    best = None
    for x0 in starts:
        res = minimize(lambda x: float(f(x[None])[0]), x0, method="L-BFGS-B",
                       bounds=[(0, 1)] * dim, options={"ftol": 1e-14, "gtol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    return float(best.fun), tuple(float(v) for v in best.x)


def thinfilm() -> Objective:
    f_min, x_min = _numerical_min("thinfilm", 4)
    return Objective("thinfilm", 4, _thinfilm, f_min, x_min)


def get(name: str) -> Objective:
    if name == "branin":
        return BRANIN
    if name == "hartmann6":
        return HARTMANN6
    if name == "thinfilm":
        return thinfilm()
    if name.startswith("branin_") and name.endswith("d"):
        return branin_embedded(int(name[len("branin_"):-1]))
    raise ValueError(name)
