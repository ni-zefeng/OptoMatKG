"""
从逆向设计上下文推断通用设计空间（不绑定单一材料体系）。
"""

from __future__ import annotations

from typing import Any, List, Optional

from ga.design_space import DesignSpace, DesignVariable
from kg.design_context import InverseDesignContext

_PLAUSIBLE_SHORT = frozenset({"Ge", "Sn", "Si", "In", "Ga", "As", "P", "Al", "Sb"})


def _is_plausible_material_name(name: str) -> bool:
    t = (name or "").strip()
    if len(t) < 2 or len(t) > 40:
        return False
    if t.lower() in ("empty", "nan", "none", "n/a", "gb", "gr"):
        return False
    if len(t) <= 3 and t not in _PLAUSIBLE_SHORT:
        # 过滤 KG 碎片名（如 Gb）与纯数字
        if t.isdigit() or (len(t) == 2 and t[1].islower()):
            return False
    return True


def _unique_materials(ctx: InverseDesignContext, limit: int = 8) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for row in ctx.candidate_materials + [{"material": r.get("formula")} for r in ctx.mp_prescreen]:
        name = (row.get("material") or row.get("formula") or "").strip()
        if not _is_plausible_material_name(name):
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(name)
        if len(out) >= limit:
            break
    return out


def _endmembers_with_bandgap(ctx: InverseDesignContext) -> List[dict]:
    members: List[dict] = []
    seen: set[str] = set()
    for row in ctx.mp_prescreen:
        f = (row.get("formula") or "").strip()
        eg = row.get("band_gap_ev")
        if f and eg is not None and f.lower() not in seen:
            seen.add(f.lower())
            members.append({"formula": f, "band_gap_ev": float(eg)})
    return members[:4]


def build_default_design_space(
    *,
    material_pool: Optional[List[str]] = None,
    n_fraction_vars: int = 3,
) -> DesignSpace:
    """无上下文时的最小通用空间：若干 [0,1] 配比基因 + 材料池。"""
    pool = material_pool or ["MaterialA", "MaterialB", "MaterialC"]
    n = min(max(2, n_fraction_vars), len(pool))
    variables = [
        DesignVariable(
            name=f"w{i+1}",
            kind="continuous",
            low=0.0,
            high=1.0,
            description=f"weight gene for {pool[i % len(pool)]}",
        )
        for i in range(n)
    ]
    return DesignSpace(
        variables=variables,
        material_pool=pool[:n],
        composition_mode="weighted",
        metadata={"source": "default"},
    )


def infer_design_space_from_context(
    ctx: InverseDesignContext,
    *,
    max_pool: int = 6,
) -> DesignSpace:
    """
    推断策略（优先级）：
    1. ctx.design_space 已给定 → 直接使用
    2. MP 预筛 ≥2 个不同带隙端元 → vegard_binary（通用二元/伪二元）
    3. 候选材料 ≥2 → weighted 多材料配比
    4. 单变量连续 + 单材料池
    """
    if ctx.design_space:
        return DesignSpace.from_dict(ctx.design_space)

    pool = _unique_materials(ctx, limit=max_pool)
    endmembers = _endmembers_with_bandgap(ctx)

    if len(endmembers) >= 2:
        return DesignSpace(
            variables=[
                DesignVariable(
                    name="x",
                    kind="continuous",
                    low=0.0,
                    high=1.0,
                    description="alloy fraction x in Vegard model",
                )
            ],
            material_pool=[m["formula"] for m in endmembers[:2]],
            composition_mode="vegard_binary",
            vegard_endmembers=endmembers[:2],
            process_choices=_process_from_evidence(ctx),
            metadata={"source": "inferred_vegard", "user_query": ctx.user_query[:200]},
        )

    if len(pool) >= 2:
        n = min(len(pool), 4)
        return DesignSpace(
            variables=[
                DesignVariable(
                    name=f"w{i+1}",
                    kind="continuous",
                    low=0.0,
                    high=1.0,
                    description=f"composition weight for {pool[i]}",
                )
                for i in range(n)
            ],
            material_pool=pool[:n],
            composition_mode="weighted",
            process_choices=_process_from_evidence(ctx),
            metadata={"source": "inferred_weighted", "user_query": ctx.user_query[:200]},
        )

    if len(pool) == 1:
        return DesignSpace(
            variables=[
                DesignVariable(name="x1", kind="continuous", low=0.0, high=1.0),
                DesignVariable(name="x2", kind="continuous", low=0.0, high=1.0),
            ],
            material_pool=pool,
            composition_mode="free_vars",
            metadata={"source": "inferred_single_material"},
        )

    return build_default_design_space()


def _process_from_evidence(ctx: InverseDesignContext) -> List[str]:
    procs: List[str] = []
    seen: set[str] = set()
    for row in ctx.evidence:
        for p in row.get("processes") or []:
            if isinstance(p, str) and p.strip():
                k = p.strip().lower()
                if k not in seen:
                    seen.add(k)
                    procs.append(p.strip())
    return procs[:8]


def infer_design_space_from_retrieval(retrieval: Any) -> DesignSpace:
    return infer_design_space_from_context(InverseDesignContext.from_retrieval(retrieval))
