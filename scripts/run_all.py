"""Run the experiments in parallel and write JSON to results/.

    python scripts/run_all.py                 # every experiment, 20 seeds
    python scripts/run_all.py --exp b2 b4     # only some
    python scripts/run_all.py --quick         # 3 seeds, for checking the pipeline
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one BLAS thread per worker process

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

from bofilm.loop import (  # noqa: E402
    run_bo, run_bo_confirm, run_bo_replicated, run_lhs, run_lhs_confirm, run_random)
from bofilm.objectives import get  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METHODS = ("ei", "ucb", "random", "lhs")


def tasks_b1(seeds):
    """B1: standard test functions, low noise."""
    for obj, budget, n_init, noise in (("branin", 30, 5, 0.1), ("hartmann6", 60, 12, 0.02)):
        for m in METHODS:
            for s in seeds:
                yield dict(obj=obj, method=m, noise=noise, seed=s, budget=budget, n_init=n_init)


def tasks_b2(seeds):
    """B2: synthetic thin film, 40 experiments, three noise levels (log10 units)."""
    for noise in (0.05, 0.15, 0.3):
        for m in METHODS:
            for s in seeds:
                yield dict(obj="thinfilm", method=m, noise=noise, seed=s, budget=40, n_init=8)


def tasks_b3(seeds):
    """B3: misspecified noise. Same as B2's EI, but the GP assumes noiseless data."""
    for noise in (0.05, 0.15, 0.3):
        for s in seeds:
            yield dict(obj="thinfilm", method="ei_noiseless", noise=noise, seed=s, budget=40, n_init=8)


def tasks_b4(seeds):
    """B4: dimension. Branin in the first 2 of D dims (D - 2 irrelevant), 40 experiments."""
    for D in (2, 6, 10):
        for m in ("ei", "random"):
            for s in seeds:
                yield dict(obj=f"branin_{D}d", method=m, noise=0.1, seed=s, budget=40, n_init=D + 1)


B5_METHODS = ("ei_confirm3x3", "ei_confirm5x2", "ei_rep2", "lhs_confirm3x3")


def tasks_b5(seeds):
    """B5: replicate measurements on the thin film, same total of 40 measurements.
    ei_confirmKxR: EI for 40 - K R measurements, then re-measure the K best (by GP mean) R times.
    ei_rep2: every point measured twice (20 points). lhs_confirm3x3: LHS + the same round.
    The plain EI and LHS baselines are B2's runs."""
    for noise in (0.05, 0.15, 0.3):
        for m in B5_METHODS:
            for s in seeds:
                yield dict(obj="thinfilm", method=m, noise=noise, seed=s, budget=40, n_init=8)


EXPERIMENTS = {"b1": tasks_b1, "b2": tasks_b2, "b3": tasks_b3, "b4": tasks_b4, "b5": tasks_b5}


def run_one(t: dict) -> dict:
    obj = get(t["obj"])
    m = t["method"]
    if m in ("ei", "ucb"):
        r = run_bo(obj, t["budget"], t["n_init"], t["noise"], t["seed"], acq=m)
    elif m == "ei_noiseless":
        r = run_bo(obj, t["budget"], t["n_init"], t["noise"], t["seed"], acq="ei", fit_noise=False)
    elif m == "random":
        r = run_random(obj, t["budget"], t["noise"], t["seed"])
    elif m == "lhs":
        r = run_lhs(obj, t["budget"], t["noise"], t["seed"])
    elif m.startswith(("ei_confirm", "lhs_confirm")):
        k, rr = (int(v) for v in m.split("confirm")[1].split("x"))
        if m.startswith("ei"):
            r = run_bo_confirm(obj, t["budget"], t["n_init"], t["noise"], t["seed"], k, rr)
        else:
            r = run_lhs_confirm(obj, t["budget"], t["noise"], t["seed"], k, rr)
    elif m.startswith("ei_rep"):
        r = run_bo_replicated(obj, t["budget"], t["n_init"], t["noise"], t["seed"], int(m[len("ei_rep"):]))
    else:
        raise ValueError(m)
    r.pop("X", None)
    r.pop("y", None)
    return t | r | {"f_min": obj.f_min}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--exp", nargs="+", choices=sorted(EXPERIMENTS), default=sorted(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    seeds = range(3) if args.quick else range(20)
    tag = "_quick" if args.quick else ""
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.exp:
            t0 = time.time()
            tasks = list(EXPERIMENTS[name](seeds))
            res = list(pool.map(run_one, tasks, chunksize=1))
            (RESULTS / f"{name}{tag}.json").write_text(json.dumps(res))
            print(f"{name}: {len(res)} runs in {time.time() - t0:.1f}s -> results/{name}{tag}.json")


if __name__ == "__main__":
    main()
