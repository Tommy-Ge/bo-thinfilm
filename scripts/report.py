"""Figures and summary tables from results/*.json.

    python scripts/report.py           # every experiment found in results/
    python scripts/report.py --quick
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
THRESHOLD = 0.1  # "good enough": regret of the recommended point <= 0.1 (log10 units for thinfilm)
FLOOR = 1e-3     # plotting floor for log-scale regret
COLORS = {"ei": "C3", "ucb": "C1", "random": "C0", "lhs": "C2", "ei_noiseless": "C4"}


def groups(runs):
    out = {}
    for r in runs:
        out.setdefault((r["obj"], r["noise"]), {}).setdefault(r["method"], []).append(r)
    return out


def curves(rs, key="regret_rec"):
    return np.array([r[key] for r in rs])


def k_to_reach(rs, thr=THRESHOLD):
    """Experiments until the recommended point is first within ``thr`` of the optimum
    (inf if never within the budget)."""
    out = []
    for r in rs:
        hit = np.flatnonzero(np.array(r["regret_rec"]) <= thr)
        out.append(hit[0] + 1 if hit.size else np.inf)
    return np.array(out, dtype=float)


def fmt_med_iqr(v):
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"{q2:.3g} [{q1:.3g}, {q3:.3g}]"


def fmt_k(k, budget):
    med = np.median(k)
    return f"{med:.0f}" if np.isfinite(med) else f"> {budget}"


def summary_table(g) -> str:
    lines = ["| objective | noise sd | method | runs | final regret, lowest observed: median [IQR] | "
             "final regret, GP pick: median [IQR] | final regret, best tried: median | "
             f"experiments to regret ≤ {THRESHOLD} (median) | reached within budget | vs random: Mann–Whitney p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (obj, noise), by in sorted(g.items()):
        budget = len(next(iter(by.values()))[0]["regret_rec"])
        rand_final = curves(by["random"])[:, -1] if "random" in by else None
        for m, rs in by.items():
            c = curves(rs)
            k = k_to_reach(rs)
            gp_rec = np.array([r["final_regret_gp"] for r in rs])
            if m == "lhs":  # non-sequential: a fresh design per k, so "first k that hits" is meaningless
                k_cell, reach_cell = "n/a", "n/a"
            else:
                k_cell, reach_cell = fmt_k(k, budget), f"{np.isfinite(k).mean():.0%}"
            p = "–"
            if rand_final is not None and m != "random":
                p = f"{mannwhitneyu(c[:, -1], rand_final, alternative='two-sided').pvalue:.2g}"
            lines.append(f"| {obj} | {noise} | {m} | {len(rs)} | {fmt_med_iqr(c[:, -1])} | "
                         f"{fmt_med_iqr(gp_rec)} | {np.median(curves(rs, 'regret_best')[:, -1]):.3g} | "
                         f"{k_cell} | {reach_cell} | {p} |")
    return "\n".join(lines)


def fig_curves(g, name, tag):
    keys = sorted(g)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), squeeze=False)
    for ax, key in zip(axes[0], keys):
        for m, rs in g[key].items():
            c = np.maximum(curves(rs), FLOOR)
            k = np.arange(1, c.shape[1] + 1)
            q1, q2, q3 = np.percentile(c, [25, 50, 75], axis=0)
            ax.plot(k, q2, color=COLORS.get(m), label=m)
            ax.fill_between(k, q1, q3, color=COLORS.get(m), alpha=0.15)
        ax.axhline(THRESHOLD, color="k", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set(xlabel="experiments", title=f"{key[0]}, noise sd = {key[1]}")
    axes[0][0].set_ylabel("regret of recommended point\n(median, IQR band)")
    axes[0][0].legend(fontsize=7)
    path = FIGURES / f"{name}_regret{tag}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def calibration_table(runs) -> str:
    bins = [(8, 16), (16, 24), (24, 40)]
    lines = ["| method | noise sd | observations in the GP | predictions | 95% interval coverage | mean z² |",
             "|---|---|---|---|---|---|"]
    for m in ("ei", "ucb", "ei_noiseless"):
        for noise in sorted({r["noise"] for r in runs}):
            rs = [r for r in runs if r["method"] == m and r["noise"] == noise and "z" in r]
            if not rs:
                continue
            z = np.concatenate([r["z"] for r in rs])
            n = np.concatenate([r["n_at_z"] for r in rs])
            for lo, hi in bins:
                sel = (n >= lo) & (n < hi)
                if sel.any():
                    zz = z[sel]
                    lines.append(f"| {m} | {noise} | {lo}–{hi - 1} | {sel.sum()} | "
                                 f"{np.mean(np.abs(zz) < 1.96):.0%} | {np.mean(zz**2):.2f} |")
    return "\n".join(lines)


def fig_dimension(g, tag):
    Ds, med, iqr = {}, {}, {}
    for (obj, _), by in g.items():
        D = int(obj.split("_")[1][:-1])
        for m, rs in by.items():
            v = curves(rs)[:, -1]
            Ds.setdefault(m, []).append(D)
            med.setdefault(m, []).append(np.median(v))
            iqr.setdefault(m, []).append(np.percentile(v, [25, 75]))
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    for m in Ds:
        o = np.argsort(Ds[m])
        D = np.array(Ds[m])[o]
        q = np.array(iqr[m])[o]
        ax.errorbar(D, np.maximum(np.array(med[m])[o], FLOOR),
                    yerr=[np.array(med[m])[o] - q[:, 0], q[:, 1] - np.array(med[m])[o]],
                    marker="o", capsize=3, color=COLORS.get(m), label=m)
    ax.set_yscale("log")
    ax.set(xlabel="dimension D (2 relevant)", ylabel="final regret after 40 experiments",
           title="Branin embedded in D dimensions")
    ax.legend(fontsize=7)
    path = FIGURES / f"b4_dimension{tag}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def b5_table(b2, b5) -> str:
    """Final regret under a fixed total of 40 measurements, B2 baselines vs B5 strategies."""
    rows = {}
    for r in b2:
        if r["method"] in ("ei", "lhs"):
            rows.setdefault((r["noise"], f"{r['method']} (lowest observed)"), []).append(r["regret_rec"][-1])
            rows.setdefault((r["noise"], f"{r['method']} (GP pick)"), []).append(r["final_regret_gp"])
    for r in b5:
        rows.setdefault((r["noise"], r["method"]), []).append(r["final_regret"])
    desc = {"ei (lowest observed)": "40 EI", "ei (GP pick)": "40 EI", "lhs (lowest observed)": "40 LHS",
            "lhs (GP pick)": "40 LHS", "ei_confirm3x3": "31 EI + 3×3 confirm",
            "ei_confirm5x2": "30 EI + 5×2 confirm", "ei_rep2": "20 EI points × 2 replicates",
            "lhs_confirm3x3": "31 LHS + 3×3 confirm"}
    lines = ["| noise sd | strategy | measurements | final regret median [IQR] | regret ≤ 0.1 | "
             "vs EI (lowest observed): p | vs EI (GP pick): p |", "|---|---|---|---|---|---|---|"]
    for noise in sorted({k[0] for k in rows}):
        base1 = np.array(rows[(noise, "ei (lowest observed)")])
        base2 = np.array(rows[(noise, "ei (GP pick)")])
        for name in desc:
            if (noise, name) not in rows:
                continue
            v = np.array(rows[(noise, name)])
            p1 = "–" if name == "ei (lowest observed)" else f"{mannwhitneyu(v, base1).pvalue:.2g}"
            p2 = "–" if name == "ei (GP pick)" else f"{mannwhitneyu(v, base2).pvalue:.2g}"
            lines.append(f"| {noise} | {name} | {desc[name]} | {fmt_med_iqr(v)} | {np.mean(v <= THRESHOLD):.0%} | {p1} | {p2} |")
    return "\n".join(lines)


def fig_b5(b2, b5, tag):
    names = ["ei (lowest observed)", "ei (GP pick)", "ei_confirm3x3", "ei_confirm5x2", "ei_rep2",
             "lhs (GP pick)", "lhs_confirm3x3"]
    noises = sorted({r["noise"] for r in b5})
    fig, axes = plt.subplots(1, len(noises), figsize=(4.4 * len(noises), 3.8), sharey=True)
    for ax, noise in zip(axes, noises):
        data = []
        for name in names:
            if name.endswith("(lowest observed)") or name.endswith("(GP pick)"):
                meth = name.split(" ")[0]
                key = "regret_rec" if "lowest" in name else "final_regret_gp"
                v = [(r[key][-1] if key == "regret_rec" else r[key]) for r in b2
                     if r["method"] == meth and r["noise"] == noise]
            else:
                v = [r["final_regret"] for r in b5 if r["method"] == name and r["noise"] == noise]
            data.append(np.maximum(v, FLOOR))
        ax.boxplot(data, vert=False, tick_labels=names, showfliers=True)
        ax.axvline(THRESHOLD, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set(title=f"noise sd = {noise}", xlabel="final regret (40 measurements)")
    path = FIGURES / f"b5_replicates{tag}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    tag = "_quick" if args.quick else ""
    FIGURES.mkdir(exist_ok=True)
    load = lambda n: json.loads(p.read_text()) if (p := RESULTS / f"{n}{tag}.json").exists() else None  # noqa: E731

    parts = [f"# Summary ({'quick' if tag else 'full'} run)",
             f"Regret = f(recommended) − f_min, where the recommended point is the tried point with the "
             f"lowest *observed* value. Threshold for 'good enough': {THRESHOLD}."]
    b1, b2, b3, b4, b5 = (load(n) for n in ("b1", "b2", "b3", "b4", "b5"))
    if b1:
        g = groups(b1)
        parts += ["## B1: standard test functions", summary_table(g)]
        print(fig_curves(g, "b1", tag))
    if b2:
        g = groups(b2 + (b3 or []))
        parts += ["## B2 (+B3): synthetic thin film, 40 experiments; ei_noiseless = GP assumes no noise",
                  summary_table(g)]
        print(fig_curves(g, "b2", tag))
        parts += ["## GP calibration on thin film: z of each new observation before it was made",
                  calibration_table(b2 + (b3 or []))]
    if b4:
        g = groups(b4)
        parts += ["## B4: Branin embedded in D dimensions (D − 2 irrelevant), 40 experiments",
                  summary_table(g)]
        print(fig_curves(g, "b4", tag), fig_dimension(g, tag))
    if b2 and b5:
        parts += ["## B5: replicate measurements, 40 measurements in total (thin film)", b5_table(b2, b5)]
        print(fig_b5(b2, b5, tag))
    (RESULTS / f"summary{tag}.md").write_text("\n\n".join(parts) + "\n")
    print(f"results/summary{tag}.md")


if __name__ == "__main__":
    main()
