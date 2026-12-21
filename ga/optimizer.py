"""
pymoo 多目标 / 单目标进化优化。

支持算法（材料设计领域常用）：
  - nsga2   : NSGA-II（默认，2–3 目标 Pareto，Deb 2002）
  - nsga3   : NSGA-III（多目标参考点，4+ 目标）
  - moead   : MOEA/D（分解多目标）
  - smsemoa : SMS-EMOA（超体积导向）
  - de      : 差分进化（单目标聚合时）
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, List, Optional, Sequence

import numpy as np

from ga.design_space import DesignSpace
from ga.fitness import FitnessConfig, MaterialDesignFitness
from ga.device_fitness import build_fitness
from ga.space_builder import infer_design_space_from_context
from kg.design_context import InverseDesignContext

logger = logging.getLogger(__name__)


class GAAlgorithm(str, Enum):
    NSGA2 = "nsga2"
    NSGA3 = "nsga3"
    MOEAD = "moead"
    SMSEMOA = "smsemoa"
    DE = "de"

    @classmethod
    def from_env(cls, default: str = "nsga2") -> "GAAlgorithm":
        raw = os.getenv("GA_ALGORITHM", default).strip().lower()
        for a in cls:
            if a.value == raw:
                return a
        return cls.NSGA2


@dataclass
class GAConfig:
    algorithm: GAAlgorithm = GAAlgorithm.NSGA2
    population_size: int = 40
    generations: int = 30
    seed: int = 42
    crossover_prob: float = 0.9
    mutation_eta: float = 15.0
    return_pareto: int = 15

    @classmethod
    def from_env(cls) -> "GAConfig":
        def _int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)))
            except ValueError:
                return default

        return cls(
            algorithm=GAAlgorithm.from_env(),
            population_size=_int("GA_POP_SIZE", 40),
            generations=_int("GA_GENERATIONS", 30),
            seed=_int("GA_SEED", 42),
            return_pareto=_int("GA_PARETO_SIZE", 15),
        )


@dataclass
class GAResult:
    design_space: DesignSpace
    algorithm: str
    pareto_front: List[dict] = field(default_factory=list)
    best_single: Optional[dict] = None
    config: dict = field(default_factory=dict)
    generations_run: int = 0

    def to_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "design_space": self.design_space.to_dict(),
            "pareto_front": self.pareto_front,
            "best_single": self.best_single,
            "config": self.config,
            "generations_run": self.generations_run,
        }


def _build_pymoo_problem(fitness: MaterialDesignFitness, n_var: int):
    from pymoo.core.problem import Problem

    class MatDesignProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=n_var,
                n_obj=fitness.n_obj,
                n_ieq_constr=0,
                xl=np.zeros(n_var),
                xu=np.ones(n_var),
            )

        def _evaluate(self, x, out, *args, **kwargs):
            rows = []
            for row in x:
                f, _ = fitness.evaluate_one(row)
                rows.append(f)
            out["F"] = np.array(rows, dtype=float)

    return MatDesignProblem()


def _select_algorithm(cfg: GAConfig, n_obj: int):
    from pymoo.algorithms.moo.moead import MOEAD
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.algorithms.moo.sms import SMSEMOA
    from pymoo.algorithms.soo.nonconvex.de import DE
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.util.ref_dirs import get_reference_directions

    pop = cfg.population_size
    if cfg.algorithm == GAAlgorithm.NSGA2:
        return NSGA2(
            pop_size=pop,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=cfg.crossover_prob, eta=cfg.mutation_eta),
            mutation=PM(eta=cfg.mutation_eta),
            eliminate_duplicates=True,
        )
    if cfg.algorithm == GAAlgorithm.NSGA3:
        ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=12)
        return NSGA3(
            pop_size=pop,
            ref_dirs=ref_dirs,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=cfg.crossover_prob, eta=cfg.mutation_eta),
            mutation=PM(eta=cfg.mutation_eta),
            eliminate_duplicates=True,
        )
    if cfg.algorithm == GAAlgorithm.MOEAD:
        ref_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=12)
        return MOEAD(
            ref_dirs,
            n_neighbors=15,
            prob_neighbor_mating=0.7,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=cfg.crossover_prob, eta=cfg.mutation_eta),
            mutation=PM(eta=cfg.mutation_eta),
        )
    if cfg.algorithm == GAAlgorithm.SMSEMOA:
        return SMSEMOA(
            pop_size=pop,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=cfg.crossover_prob, eta=cfg.mutation_eta),
            mutation=PM(eta=cfg.mutation_eta),
        )
    return DE(pop_size=pop)


def _aggregate_objectives(F_row: Sequence[float], weights: Optional[Sequence[float]] = None) -> float:
    w = weights or [1.0] * len(F_row)
    return float(sum(float(f) * float(wi) for f, wi in zip(F_row, w)))


def run_ga_optimization(
    ctx: InverseDesignContext,
    *,
    design_space: Optional[DesignSpace] = None,
    ga_config: Optional[GAConfig] = None,
    kg_search_fn: Optional[Callable[..., str]] = None,
) -> GAResult:
    """通用 GA 入口：从 InverseDesignContext 推断或使用自定义 design_space。"""
    try:
        import pymoo  # noqa: F401
    except ImportError as e:
        raise RuntimeError("未安装 pymoo。请执行: pip install pymoo>=0.6.0") from e

    from pymoo.optimize import minimize
    from pymoo.termination import get_termination

    cfg = ga_config or GAConfig.from_env()
    space = design_space or infer_design_space_from_context(ctx)
    fit_cfg = FitnessConfig.from_context(ctx)
    fitness = build_fitness(space, fit_cfg, ctx, kg_search_fn=kg_search_fn)

    n_obj = fitness.n_obj
    algo_name = cfg.algorithm.value
    if cfg.algorithm == GAAlgorithm.DE and n_obj > 1:
        logger.info("DE 用于单目标聚合 %d 个目标", n_obj)
        problem = _build_pymoo_problem_aggregated(fitness, space.n_var, n_obj)
        algorithm = _select_algorithm(cfg, 1)
    else:
        if cfg.algorithm == GAAlgorithm.NSGA3 and n_obj < 3:
            algo_name = GAAlgorithm.NSGA2.value
            cfg = replace(cfg, algorithm=GAAlgorithm.NSGA2)
        problem = _build_pymoo_problem(fitness, space.n_var)
        algorithm = _select_algorithm(cfg, n_obj)

    termination = get_termination("n_gen", cfg.generations)
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=cfg.seed,
        verbose=False,
    )

    X = res.X
    F = res.F
    if X is None or F is None:
        logger.warning("GA 未返回有效解")
        return GAResult(
            design_space=space,
            algorithm=algo_name,
            config={
                "population_size": cfg.population_size,
                "generations": cfg.generations,
            },
        )

    if getattr(X, "ndim", 1) == 1:
        X = [X]
        F = [F]

    pareto: List[dict] = []
    for genes, f_row in zip(X, F):
        decoded = space.decode_individual(genes)
        _, detail = fitness.evaluate_one(genes)
        row = {
            "genes": [float(g) for g in genes],
            "objectives": dict(zip(fitness.objective_names, [float(v) for v in f_row])),
            "design": {k: v for k, v in decoded.items() if not str(k).startswith("_")},
            "scores": detail,
        }
        pareto.append(row)

    pareto.sort(key=lambda r: sum(r["objectives"].values()))
    pareto = pareto[: cfg.return_pareto]
    best = pareto[0] if pareto else None

    return GAResult(
        design_space=space,
        algorithm=algo_name,
        pareto_front=pareto,
        best_single=best,
        config={
            "population_size": cfg.population_size,
            "generations": cfg.generations,
            "objective_names": fitness.objective_names,
            "target_wavelength_nm": fit_cfg.target_wavelength_nm,
        },
        generations_run=cfg.generations,
    )


def _build_pymoo_problem_aggregated(fitness: MaterialDesignFitness, n_var: int, n_obj: int):
    from pymoo.core.problem import Problem

    class AggregatedProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=n_var,
                n_obj=1,
                n_ieq_constr=0,
                xl=np.zeros(n_var),
                xu=np.ones(n_var),
            )

        def _evaluate(self, x, out, *args, **kwargs):
            rows = []
            for row in x:
                f, _ = fitness.evaluate_one(row)
                rows.append([_aggregate_objectives(f)])
            out["F"] = np.array(rows, dtype=float)

    return AggregatedProblem()
