"""Retrieval metrics for inverse-design baseline comparison."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

from kg.evidence_quality import row_mentions_objective
from kg.physics_gate import row_passes_physics_gate


def normalize_doi(doi: str) -> str:
    s = (doi or "").strip().lower()
    for p in ("doi:", "https://doi.org/", "http://doi.org/", "https://dx.doi.org/"):
        if s.startswith(p):
            s = s[len(p) :]
    return s.replace("/", "").replace(" ", "")


def _doi_core(doi: str) -> str:
    """再去掉 . _ -，用于近似匹配（gold 常缺斜杠/标点）。"""
    return "".join(c for c in normalize_doi(doi) if c.isalnum())


def doi_close_match(a: str, b: str) -> bool:
    """同一 DOI：去斜杠后全等，或去掉标点后全等。不做子串包含，避免不同论文互配。"""
    sa, sb = normalize_doi(a), normalize_doi(b)
    if sa and sb and sa == sb:
        return True
    na, nb = _doi_core(a), _doi_core(b)
    return bool(na and nb and na == nb)


def _doi_from_sys_id(sys_id: str) -> str:
    s = (sys_id or "").strip()
    if "#" in s:
        s = s.split("#", 1)[0]
    return s


def system_key(doi: str, sys_id: str = "") -> Tuple[str, str]:
    d = doi or ""
    if not d:
        d = _doi_from_sys_id(sys_id)
    return normalize_doi(d), normalize_doi(sys_id or "")


def build_gold_keys(
    gold_doi: Sequence[str],
    gold_sys_id: Optional[Sequence[str]] = None,
) -> List[Tuple[str, str]]:
    keys: List[Tuple[str, str]] = []
    sys_ids = list(gold_sys_id or [])
    for i, doi in enumerate(gold_doi or []):
        sid = sys_ids[i] if i < len(sys_ids) else ""
        keys.append(system_key(doi, sid))
    return keys


def retrieved_keys_from_rows(rows: Sequence[dict], limit: int = 10) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for row in rows[:limit]:
        key = system_key(str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        if key[0] and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _matches_gold(retrieved: Tuple[str, str], gold: Tuple[str, str]) -> bool:
    """放宽：同一篇文献（DOI 近似）即命中，不要求 sys_id 逐字符一致。"""
    r_doi, r_sys = retrieved
    g_doi, g_sys = gold
    r_doi = r_doi or _doi_from_sys_id(r_sys)
    g_doi = g_doi or _doi_from_sys_id(g_sys)
    if not r_doi or not g_doi:
        return False
    return doi_close_match(r_doi, g_doi)


def recall_at_k(
    retrieved: Sequence[Tuple[str, str]],
    gold: Sequence[Tuple[str, str]],
    k: int = 10,
) -> Optional[float]:
    if not gold:
        return None
    top = retrieved[:k]
    for g in gold:
        if any(_matches_gold(r, g) for r in top):
            return 1.0
    return 0.0


def reciprocal_rank(
    retrieved: Sequence[Tuple[str, str]],
    gold: Sequence[Tuple[str, str]],
) -> Optional[float]:
    if not gold:
        return None
    for rank, r in enumerate(retrieved, start=1):
        if any(_matches_gold(r, g) for g in gold):
            return 1.0 / rank
    return 0.0


def metric_coverage(
    rows: Sequence[dict],
    target_metrics: Sequence[str],
) -> Optional[float]:
    if not target_metrics:
        return None
    objectives = [{"metric": m} for m in target_metrics if m]
    if not objectives:
        return None
    if not rows:
        return 0.0
    return 1.0 if any(row_mentions_objective(r, objectives) for r in rows) else 0.0


def aggregate(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def precision_at_k(
    retrieved: Sequence[Tuple[str, str]],
    gold: Sequence[Tuple[str, str]],
    k: int = 10,
) -> Optional[float]:
    """Fraction of top-k results that are relevant (binary relevance)."""
    if not gold:
        return None
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if any(_matches_gold(r, g) for g in gold))
    return hits / len(top)


def ndcg_at_k(
    retrieved: Sequence[Tuple[str, str]],
    gold: Sequence[Tuple[str, str]],
    k: int = 10,
) -> Optional[float]:
    """DOI nDCG at card depth k. Repeated DOIs consume ranks but earn no gain."""
    if not gold:
        return None
    import math

    top = retrieved[:k]
    if not top:
        return 0.0

    unique_gold = []
    for g in gold:
        if not any(_matches_gold(g, other) for other in unique_gold):
            unique_gold.append(g)
    n_rel_ideal = min(k, len(unique_gold))
    dcg = 0.0
    for rank, result in enumerate(top, 1):
        for index, g in enumerate(unique_gold):
            if _matches_gold(result, g):
                dcg += 1.0 / math.log2(rank + 1)
                unique_gold.pop(index)
                break
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel_ideal + 1))
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def doi_hit_rate(rows: Sequence[dict], limit: int = 10) -> float:
    """Fraction of top-k evidence rows carrying a non-empty DOI."""
    subset = list(rows[:limit])
    if not subset:
        return 0.0
    return sum(1 for r in subset if normalize_doi(str(r.get("doi") or ""))) / len(subset)


def _normalize_material(name: str) -> str:
    return (name or "").strip().lower().replace(" ", "")


def material_family_recall_at_k(
    rows: Sequence[dict],
    gold_materials: Sequence[str],
    k: int = 10,
) -> Optional[float]:
    """Top-K 证据 materials 字段是否覆盖任一 gold 材料族（子串匹配）。"""
    if not gold_materials:
        return None
    gold = [_normalize_material(m) for m in gold_materials if m]
    if not gold:
        return None
    for row in rows[:k]:
        mats = row.get("materials") or []
        blob = " ".join(str(m) for m in mats).lower()
        if any(g in blob.replace(" ", "") for g in gold):
            return 1.0
    return 0.0


def physics_violation_rate(
    rows: Sequence[dict],
    objectives: Sequence[dict],
    user_query: str = "",
    *,
    limit: int = 10,
) -> Optional[float]:
    """Top-K 中未通过物理门控的比例。"""
    subset = list(rows[:limit])
    if not subset:
        return None
    bad = 0
    for row in subset:
        ok, _ = row_passes_physics_gate(row, objectives, user_query)
        if not ok:
            bad += 1
    return bad / len(subset)


def evidence_tier_distribution(
    rows: Sequence[dict],
    *,
    limit: int = 10,
) -> dict[str, int]:
    """统计 Top-K 证据 tier 标签分布。"""
    dist: dict[str, int] = {}
    for row in rows[:limit]:
        label = str(row.get("evidence_tier_label") or "unknown")
        dist[label] = dist.get(label, 0) + 1
    return dist
