"""
从 Query Profile 动态合并材料候选池（替代硬编码 _STRICT_MATERIALS / _TELECOM_PD_MATERIALS）。

来源（去重合并）：
  plan.material_keywords / mp_search_formulas
  MP prescreen / candidate_materials
  波长波段物理提示（非器件特例白名单）
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

from kg.mp_prescreen import wavelength_nm_from_objectives, _wavelength_from_query

# 按光子能量波段给出的「常见吸收层/探测器材料」提示（用于 KG 检索扩展，非穷尽）
_WAVELENGTH_BAND_HINTS: tuple[tuple[int, int], tuple[str, ...]] = (
    ((1500, 1650), ("GeSn", "Ge", "GeSi", "InGaAs", "InP", "GaInAs", "InGaAs/InP")),
    ((1300, 1499), ("InGaAs", "InP", "GaInAs", "GaAs")),
    ((1000, 1299), ("InGaAs", "GaAs", "InP", "Si")),
    ((400, 999), ("GaN", "ZnO", "SiC", "GaAs", "Si")),
)


def _dedupe_terms(terms: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in terms:
        t = (raw or "").strip()
        if not t or len(t) > 40:
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def target_wavelength_nm(
    objectives: Sequence[dict],
    user_query: str = "",
) -> Optional[int]:
    wl = wavelength_nm_from_objectives(objectives)
    if wl is not None:
        return int(wl)
    q_wl = _wavelength_from_query(user_query or "")
    return int(q_wl) if q_wl is not None else None


def wavelength_band_material_hints(wl_nm: Optional[int]) -> List[str]:
    if wl_nm is None:
        return []
    for (lo, hi), hints in _WAVELENGTH_BAND_HINTS:
        if lo <= wl_nm <= hi:
            return list(hints)
    return []


def _split_keyword_blob(blob: str) -> List[str]:
    if not blob:
        return []
    return [p.strip() for p in re.split(r"[,;，、/|]", blob) if p.strip()]


def build_material_universe(
    plan: Any,
    *,
    mp_prescreen_rows: Optional[Sequence[dict]] = None,
    candidate_materials: Optional[Sequence[dict]] = None,
    max_terms: int = 16,
) -> List[str]:
    """
    合并材料检索词表，供 per-metric / strict conjunctive / semantic enrich 共用。
    """
    terms: List[str] = []
    terms.extend(_split_keyword_blob(getattr(plan, "material_keywords", "") or ""))
    terms.extend(list(getattr(plan, "mp_search_formulas", None) or []))

    for row in mp_prescreen_rows or []:
        f = (row.get("formula") or "").strip()
        if f:
            terms.append(f)

    for row in candidate_materials or []:
        m = (row.get("material") or "").strip()
        if m:
            terms.append(m)

    objectives = getattr(plan, "objectives", None) or []
    user_query = getattr(plan, "user_query", "") or ""
    wl = target_wavelength_nm(objectives, user_query)
    terms.extend(wavelength_band_material_hints(wl))

    return _dedupe_terms(terms)[:max_terms]


def merge_material_keywords(existing: str, extra: Sequence[str]) -> str:
    parts = _split_keyword_blob(existing)
    parts.extend(extra)
    return ",".join(_dedupe_terms(parts))


def enriched_semantic_query(
    plan: Any,
    user_query: str,
    mp_prescreen_rows: Sequence[dict],
    material_universe: Sequence[str],
) -> str:
    """语义检索 query：用户意图 + 动态材料池（非固定 III-V 串）。"""
    parts = [getattr(plan, "semantic_query", None) or user_query]
    mp_formulas = [r.get("formula") for r in mp_prescreen_rows if r.get("formula")][:8]
    mats = _dedupe_terms(list(material_universe) + mp_formulas)[:10]
    if mats:
        parts.append("materials: " + ", ".join(mats))
    if getattr(plan, "material_keywords", None):
        parts.append(plan.material_keywords)
    wl = target_wavelength_nm(getattr(plan, "objectives", None) or [], user_query)
    if wl and 1400 <= wl <= 1700:
        parts.append(f"{wl} nm infrared photodetector telecom bandgap absorber")
    text = " | ".join(p for p in parts if p)
    return text[:2000]
