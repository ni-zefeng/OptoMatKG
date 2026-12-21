"""
Proxy-objective GA benchmark: NSGA-II vs Random (matched evaluation budget).

This is a *computational* experiment under device/material proxy fitness — not a
claim of experimentally validated photodetector performance.

Usage (from repo root):
  # quick look (~1–2 min)
  python tests/evaluation/run_ga_proxy_benchmark.py --quick

  # paper-ish defaults (pop=40, gen=30, 5 seeds)
  python tests/evaluation/run_ga_proxy_benchmark.py

Outputs:
  tests/evaluation/results/ga_proxy/
    ga_proxy_runs.csv
    ga_proxy_summary.md
    ga_proxy_benchmark.png / .svg / .pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Offline proxy-only: avoid MatSciBERT / Neo4j side channels during fitness.
os.environ.setdefault("GA_USE_SEMANTIC_FITNESS", "0")
os.environ.setdefault("GA_USE_KG_FITNESS", "0")
os.environ.setdefault("GA_USE_MP_BANDGAP", "0")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = Path(__file__).resolve().parent / "results" / "ga_proxy"


@dataclass
class RunMetrics:
    method: str
    seed: int
    n_eval: int
    hypervolume: float
    best_sum_obj: float
    best_bandgap_mismatch: float
    n_pareto: int
    n_targets_met_best: int
    wall_s: float
    hv_curve: List[float]


def _build_context_and_fitness(preset: str = "gesn_waveguide_pd"):
    from ga.design_space import DesignSpace
    from ga.device_fitness import build_fitness
    from ga.fitness import FitnessConfig
    from ga.presets import load_preset
    from kg.design_context import InverseDesignContext

    space = DesignSpace.from_dict(load_preset(preset))
    ctx = InverseDesignContext(
        user_query=(
            "1550 nm room-temperature photodetector with high detectivity, "
            "fast response, and low dark current"
        ),
        # Calibrated to the GeSn waveguide *proxy* ranges so objectives trade off:
        #   tau ~ 2–8 ps, Id ~ 11–400 nA, D* ~ 3.3e7 Jones (order-of-magnitude model).
        # Strict datasheet-like targets (1 nA / 5e11 Jones) saturate several objectives
        # and make optimizer comparisons uninformative.
        objectives=[
            {"metric": "wavelength", "value": "1550", "unit": "nm"},
            {"metric": "response time", "value": "4", "unit": "ps"},
            {"metric": "dark current", "value": "50", "unit": "nA"},
            {"metric": "detectivity", "value": "3.4e7", "unit": "Jones"},
        ],
        semantic_query="1550 nm GeSn waveguide photodetector",
        design_space=space.to_dict(),
    )
    fit_cfg = FitnessConfig.from_context(ctx)
    fit_cfg.use_semantic = False
    fit_cfg.use_kg = False
    fitness = build_fitness(space, fit_cfg, ctx, kg_search_fn=None)
    return ctx, space, fitness


def _nondominated_mask(F: np.ndarray) -> np.ndarray:
    """Pareto non-dominated mask for minimization."""
    n = F.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if np.all(F[j] <= F[i]) and np.any(F[j] < F[i]):
                keep[i] = False
                break
    return keep


def _hypervolume(F: np.ndarray, ref: np.ndarray) -> float:
    """Hypervolume for minimization; F rows are objective vectors."""
    if F.size == 0:
        return 0.0
    from pymoo.indicators.hv import HV

    # Keep only points that strictly dominate the reference point.
    mask = np.all(F < ref, axis=1)
    F_dom = F[mask]
    if F_dom.size == 0:
        return 0.0
    nd = F_dom[_nondominated_mask(F_dom)]
    return float(HV(ref_point=ref)(nd))


def _reference_point(n_obj: int) -> np.ndarray:
    # Objectives are already clipped ~[0,1]; use a slightly worse nadir.
    return np.ones(n_obj, dtype=float) * 1.1


def _count_targets_met(detail: dict) -> int:
    meets = detail.get("meets_device_targets") or {}
    if not isinstance(meets, dict):
        return 0
    return sum(1 for v in meets.values() if v)


def run_nsga2(
    fitness,
    space,
    *,
    pop_size: int,
    generations: int,
    seed: int,
) -> RunMetrics:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination

    n_var = space.n_var
    n_obj = fitness.n_obj
    ref = _reference_point(n_obj)
    # Matched budget with Random: initial pop + one offspring batch per generation.
    budget = pop_size * (generations + 1)

    archive_F: List[np.ndarray] = []
    archive_X: List[np.ndarray] = []

    class Prob(Problem):
        def __init__(self):
            super().__init__(
                n_var=n_var,
                n_obj=n_obj,
                n_ieq_constr=0,
                xl=np.zeros(n_var),
                xu=np.ones(n_var),
            )

        def _evaluate(self, x, out, *args, **kwargs):
            rows = []
            for row in x:
                f, _ = fitness.evaluate_one(row)
                rows.append(f)
                archive_F.append(np.asarray(f, dtype=float))
                archive_X.append(np.asarray(row, dtype=float))
            out["F"] = np.asarray(rows, dtype=float)

    class HVCallback(Callback):
        def __init__(self):
            super().__init__()
            self.hv: List[float] = []

        def notify(self, algorithm):
            if not archive_F:
                self.hv.append(0.0)
                return
            F_all = np.vstack(archive_F)
            nd = F_all[_nondominated_mask(F_all)]
            self.hv.append(_hypervolume(nd, ref))

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=15),
        eliminate_duplicates=True,
    )
    cb = HVCallback()
    t0 = time.perf_counter()
    minimize(
        Prob(),
        algorithm,
        get_termination("n_eval", budget),
        seed=seed,
        verbose=False,
        callback=cb,
    )
    wall = time.perf_counter() - t0

    F_all = np.vstack(archive_F)
    X_all = np.vstack(archive_X)
    nd_mask = _nondominated_mask(F_all)
    F_nd = F_all[nd_mask]
    X_nd = X_all[nd_mask]
    hv = _hypervolume(F_nd, ref)
    sums = F_nd.sum(axis=1)
    best_i = int(np.argmin(sums))
    _, detail = fitness.evaluate_one(X_nd[best_i])
    bg = float(F_nd[best_i, 0])

    return RunMetrics(
        method="NSGA-II",
        seed=seed,
        n_eval=len(archive_F),
        hypervolume=hv,
        best_sum_obj=float(sums[best_i]),
        best_bandgap_mismatch=bg,
        n_pareto=int(nd_mask.sum()),
        n_targets_met_best=_count_targets_met(detail),
        wall_s=wall,
        hv_curve=list(cb.hv),
    )


def run_random(
    fitness,
    space,
    *,
    pop_size: int,
    generations: int,
    seed: int,
) -> RunMetrics:
    """Uniform random sampling with the same evaluation budget as NSGA-II."""
    rng = np.random.default_rng(seed)
    n_var = space.n_var
    n_obj = fitness.n_obj
    ref = _reference_point(n_obj)
    budget = pop_size * (generations + 1)
    batch = pop_size

    archive_F: List[np.ndarray] = []
    archive_X: List[np.ndarray] = []
    hv_curve: List[float] = []

    t0 = time.perf_counter()
    evaluated = 0
    while evaluated < budget:
        n = min(batch, budget - evaluated)
        Xb = rng.random((n, n_var))
        for row in Xb:
            f, _ = fitness.evaluate_one(row)
            archive_F.append(np.asarray(f, dtype=float))
            archive_X.append(np.asarray(row, dtype=float))
        evaluated += n
        F_all = np.vstack(archive_F)
        nd = F_all[_nondominated_mask(F_all)]
        hv_curve.append(_hypervolume(nd, ref))
    wall = time.perf_counter() - t0

    F_all = np.vstack(archive_F)
    X_all = np.vstack(archive_X)
    nd_mask = _nondominated_mask(F_all)
    F_nd = F_all[nd_mask]
    X_nd = X_all[nd_mask]
    hv = _hypervolume(F_nd, ref)
    sums = F_nd.sum(axis=1)
    best_i = int(np.argmin(sums))
    _, detail = fitness.evaluate_one(X_nd[best_i])
    bg = float(F_nd[best_i, 0])

    return RunMetrics(
        method="Random",
        seed=seed,
        n_eval=budget,
        hypervolume=hv,
        best_sum_obj=float(sums[best_i]),
        best_bandgap_mismatch=bg,
        n_pareto=int(nd_mask.sum()),
        n_targets_met_best=_count_targets_met(detail),
        wall_s=wall,
        hv_curve=hv_curve,
    )


def _summarize(runs: Sequence[RunMetrics]) -> List[dict]:
    methods = sorted({r.method for r in runs})
    rows = []
    for m in methods:
        sub = [r for r in runs if r.method == m]
        def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
            a = np.asarray(vals, dtype=float)
            return float(a.mean()), float(a.std(ddof=1) if len(a) > 1 else 0.0)

        hv_m, hv_s = mean_std([r.hypervolume for r in sub])
        sum_m, sum_s = mean_std([r.best_sum_obj for r in sub])
        bg_m, bg_s = mean_std([r.best_bandgap_mismatch for r in sub])
        t_m, t_s = mean_std([r.wall_s for r in sub])
        rows.append(
            {
                "method": m,
                "n_seeds": len(sub),
                "HV_mean": hv_m,
                "HV_std": hv_s,
                "best_sum_mean": sum_m,
                "best_sum_std": sum_s,
                "bg_mismatch_mean": bg_m,
                "bg_mismatch_std": bg_s,
                "targets_met_mean": float(np.mean([r.n_targets_met_best for r in sub])),
                "wall_s_mean": t_m,
                "wall_s_std": t_s,
                "n_eval": sub[0].n_eval,
            }
        )
    return rows


def _write_outputs(runs: List[RunMetrics], summary: List[dict], meta: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUT_DIR / "ga_proxy_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "seed",
                "n_eval",
                "hypervolume",
                "best_sum_obj",
                "best_bandgap_mismatch",
                "n_pareto",
                "n_targets_met_best",
                "wall_s",
            ],
        )
        w.writeheader()
        for r in runs:
            w.writerow(
                {
                    "method": r.method,
                    "seed": r.seed,
                    "n_eval": r.n_eval,
                    "hypervolume": f"{r.hypervolume:.6f}",
                    "best_sum_obj": f"{r.best_sum_obj:.6f}",
                    "best_bandgap_mismatch": f"{r.best_bandgap_mismatch:.6f}",
                    "n_pareto": r.n_pareto,
                    "n_targets_met_best": r.n_targets_met_best,
                    "wall_s": f"{r.wall_s:.3f}",
                }
            )

    md_path = OUT_DIR / "ga_proxy_summary.md"
    lines = [
        "# GA proxy benchmark (NSGA-II vs Random)",
        "",
        "> Proxy objectives only (bandgap + device proxies). Not experimental device validation.",
        "",
        f"- Preset: `{meta.get('preset')}`",
        f"- Objectives: {meta.get('objective_names')}",
        f"- Budget: population={meta.get('pop_size')}, generations={meta.get('generations')} "
        f"(n_eval≈{meta.get('n_eval')} per run; archive hypervolume)",
        f"- Seeds: {meta.get('seeds')}",
        "",
        "| Method | HV (mean±std) | Best Σf (mean±std) | Bandgap mismatch (mean±std) | Targets met (mean) | Wall time s |",
        "|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['method']} | {s['HV_mean']:.4f}±{s['HV_std']:.4f} | "
            f"{s['best_sum_mean']:.4f}±{s['best_sum_std']:.4f} | "
            f"{s['bg_mismatch_mean']:.4f}±{s['bg_mismatch_std']:.4f} | "
            f"{s['targets_met_mean']:.2f} | "
            f"{s['wall_s_mean']:.2f}±{s['wall_s_std']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation for manuscript",
            "",
            "- Higher hypervolume (HV) is better under the fixed reference point.",
            "- Lower best Σf is a scalar compromise ranking of the proxy front.",
            "- Use this table to support: *under matched evaluation budgets, NSGA-II "
            "improves the proxy multi-objective front relative to random sampling*.",
            "- Targets are calibrated to the *proxy model range* (not commercial datasheet specs),",
            "  so that objectives actually trade off; otherwise HV comparisons collapse.",
            "- Do **not** claim experimental photodetector superiority from these numbers.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    (OUT_DIR / "ga_proxy_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


def _plot(runs: List[RunMetrics], summary: List[dict]) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )

    COLORS = {"NSGA-II": "#2E6DB4", "Random": "#C0392B"}

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # (a) HV convergence (mean ± std across seeds)
    ax = axes[0]
    for method in ("NSGA-II", "Random"):
        curves = [r.hv_curve for r in runs if r.method == method]
        if not curves:
            continue
        L = min(len(c) for c in curves)
        arr = np.asarray([c[:L] for c in curves], dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        xs = np.arange(1, L + 1)
        ax.plot(xs, mean, color=COLORS[method], lw=1.8, label=method)
        ax.fill_between(xs, mean - std, mean + std, color=COLORS[method], alpha=0.18, linewidth=0)
    ax.set_xlabel("Generation (or matched batch)")
    ax.set_ylabel("Hypervolume")
    ax.set_title("(a) Convergence under matched budget", fontweight="bold")
    ax.legend(frameon=False, loc="lower right")

    # (b) Final HV bar
    ax = axes[1]
    methods = [s["method"] for s in summary]
    means = [s["HV_mean"] for s in summary]
    stds = [s["HV_std"] for s in summary]
    xs = np.arange(len(methods))
    bars = ax.bar(
        xs,
        means,
        yerr=stds,
        color=[COLORS.get(m, "#666") for m in methods],
        width=0.55,
        capsize=4,
        error_kw={"lw": 1.2},
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Final hypervolume")
    ax.set_title("(b) Final HV (mean ± s.d.)", fontweight="bold")
    for b, m, s in zip(bars, means, stds):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + s + 0.01 * max(means),
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "Proxy multi-objective optimization: NSGA-II vs Random (GeSn waveguide PD)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    for ext in ("png", "svg", "pdf"):
        out = OUT_DIR / f"ga_proxy_benchmark.{ext}"
        fig.savefig(out, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"Saved {out}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="GA proxy benchmark: NSGA-II vs Random")
    parser.add_argument("--quick", action="store_true", help="Small budget for a fast preview")
    parser.add_argument("--pop", type=int, default=0)
    parser.add_argument("--gen", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=0, help="Number of random seeds")
    parser.add_argument(
        "--preset",
        default="gesn_waveguide_pd",
        choices=("gesn_waveguide_pd", "gesn_strained_1550nm"),
    )
    args = parser.parse_args()

    if args.quick:
        pop, gen, n_seeds = 20, 15, 5
    else:
        pop, gen, n_seeds = 40, 30, 5
    if args.pop > 0:
        pop = args.pop
    if args.gen > 0:
        gen = args.gen
    if args.seeds > 0:
        n_seeds = args.seeds

    try:
        import pymoo  # noqa: F401
    except ImportError as e:
        raise SystemExit("pymoo is required: pip install pymoo>=0.6.0") from e

    print(f"Building fitness ({args.preset}) ...")
    _, space, fitness = _build_context_and_fitness(args.preset)
    print(f"n_var={space.n_var}, n_obj={fitness.n_obj}, objectives={fitness.objective_names}")
    print(f"Budget: pop={pop}, gen={gen}, n_eval={pop * gen}, seeds={n_seeds}")

    seeds = list(range(42, 42 + n_seeds))
    runs: List[RunMetrics] = []
    for seed in seeds:
        print(f"[seed={seed}] NSGA-II ...")
        runs.append(run_nsga2(fitness, space, pop_size=pop, generations=gen, seed=seed))
        print(f"[seed={seed}] Random ...")
        runs.append(run_random(fitness, space, pop_size=pop, generations=gen, seed=seed))

    summary = _summarize(runs)
    meta = {
        "preset": args.preset,
        "objective_names": fitness.objective_names,
        "pop_size": pop,
        "generations": gen,
        "n_eval": pop * (gen + 1),
        "seeds": seeds,
        "note": "Proxy objectives only; not experimental validation",
    }
    _write_outputs(runs, summary, meta)
    _plot(runs, summary)

    print("\n=== Summary ===")
    for s in summary:
        print(
            f"{s['method']:8s}  HV={s['HV_mean']:.4f}±{s['HV_std']:.4f}  "
            f"Σf={s['best_sum_mean']:.4f}±{s['best_sum_std']:.4f}"
        )


if __name__ == "__main__":
    main()
