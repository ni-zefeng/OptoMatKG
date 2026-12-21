"""
按用户 numeric objectives 分路 KG 检索，合并进主证据池（Path 3）。

每条 objective 使用独立的 metric_keywords + material_hints 调用 kg_search_inverse_design，
避免单一语义 Top-K 只召回「像探测器」但指标不对齐的体系（如 ZnO UV）。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_METRIC_KG_TERMS: dict[str, tuple[str, ...]] = {
    "specific detectivity": (
        "detectivity",
        "d*",
        "jones",
        "specific detectivity",
        "探测率",
        "比探测",
    ),
    "detectivity": ("detectivity", "d*", "jones"),
    "response time": (
        "response time",
        "rise time",
        "fall time",
        "recovery time",
        "bandwidth",
        "响应时间",
    ),
    "dark current": ("dark current", "leakage current", "暗电流"),
    "wavelength": (
        "wavelength",
        "1550",
        "1310",
        "cutoff wavelength",
        "spectral responsivity",
        "波长",
    ),
    "temperature": ("300 k", "room temperature", "operating temperature", "300k"),
}

from kg.material_universe import build_material_universe


def per_metric_retrieval_enabled() -> bool:
    v = (os.getenv("PER_METRIC_RETRIEVAL") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _dedupe_terms(terms: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for t in terms:
        s = (t or "").strip()
        if not s:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def build_per_metric_queries(
    plan,
    objectives: Sequence[dict],
    *,
    material_universe: Optional[Sequence[str]] = None,
) -> List[dict]:
    """为每个 objective 生成独立 KG 检索参数。"""
    universe = list(material_universe or []) or build_material_universe(plan)
    queries: List[dict] = []

    for obj in objectives:
        metric = (obj.get("metric") or "").strip().lower()
        if not metric:
            continue
        terms = list(_METRIC_KG_TERMS.get(metric, (metric,)))
        mats: List[str] = list(universe)

        if metric == "wavelength":
            try:
                wl = int(float(obj.get("value")))
                terms.append(str(wl))
            except (TypeError, ValueError):
                pass

        mat_kw = ",".join(_dedupe_terms(mats)[:14])
        queries.append(
            {
                "metric": metric,
                "metric_keywords": ",".join(_dedupe_terms(terms)),
                "material_keywords": mat_kw,
            }
        )
    return queries


def _merge_rows(
    base: List[dict],
    extra: List[dict],
    *,
    max_rows: int,
) -> List[dict]:
    seen = {(r.get("doi"), r.get("sys_id")) for r in base}
    for row in extra:
        key = (row.get("doi"), row.get("sys_id"))
        if key in seen or not key[0] or not key[1]:
            continue
        base.append(row)
        seen.add(key)

    def _sort_key(r: dict) -> tuple:
        from kg.evidence_quality import evidence_tier_sort_key

        return evidence_tier_sort_key(r)

    base.sort(key=_sort_key)
    return base[:max_rows]


def diversify_evidence_topk(
    rows: List[dict],
    objectives: Sequence[dict],
    topk: int,
    *,
    user_query: Optional[str] = None,
) -> List[dict]:
    """
    最终 Top-K：每个 objective 至少保留 1 条 per_metric 命中（若存在且器件相关），再按分数填满。
    """
    if not rows or topk <= 0:
        return []
    if not objectives:
        return rows[:topk]

    from kg.device_relevance import is_relevant_for_evidence_pool

    def _eligible(row: dict) -> bool:
        if not user_query:
            return True
        return is_relevant_for_evidence_pool(row, user_query)

    best_per_metric: Dict[str, dict] = {}
    for row in rows:
        if not _eligible(row):
            continue
        metric = str(row.get("per_metric_target") or "").lower()
        if not metric or not str(row.get("retrieval_source") or "").startswith("per_metric:"):
            continue
        prev = best_per_metric.get(metric)
        if prev is None or float(row.get("semantic_score") or 0) > float(
            prev.get("semantic_score") or 0
        ):
            best_per_metric[metric] = row

    picked: List[dict] = []
    seen: set[Tuple[str, str]] = set()

    for obj in objectives:
        metric = (obj.get("metric") or "").strip().lower()
        row = best_per_metric.get(metric)
        if not row:
            continue
        key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        if key in seen or not key[0]:
            continue
        picked.append(row)
        seen.add(key)

    for row in rows:
        if not _eligible(row):
            continue
        key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        if key in seen or not key[0]:
            continue
        picked.append(row)
        seen.add(key)
        if len(picked) >= topk:
            break

    from kg.evidence_quality import evidence_tier_sort_key

    picked.sort(key=evidence_tier_sort_key)
    return picked[:topk]


def supplement_evidence_per_metric(
    evidence: List[dict],
    plan,
    *,
    kg_search: Callable[..., str],
    per_metric_topk: int = 6,
    max_pool: Optional[int] = None,
) -> tuple[List[dict], List[str]]:
    """
    对每个 objective 分路 KG 检索并合并。返回 (merged_evidence, stage_labels)。
    """
    objectives = getattr(plan, "objectives", None) or []
    if not objectives or not per_metric_retrieval_enabled():
        return evidence, []

    queries = build_per_metric_queries(plan, objectives)
    if not queries:
        return evidence, []

    pool_cap = max_pool or max(getattr(plan, "topk", 20) * 2, 40)
    per_k = max(3, min(int(per_metric_topk), 12))
    stages: List[str] = []
    extra_all: List[dict] = []

    for q in queries:
        metric = q["metric"]
        stages.append(f"per_metric_kg:{metric}")
        try:
            raw = kg_search(
                {
                    "metric_keywords": q["metric_keywords"],
                    "material_keywords": q["material_keywords"],
                    "topk": per_k,
                }
            )
            rows = json.loads(raw or "[]")
        except Exception as exc:
            logger.warning("per-metric KG failed for %s: %s", metric, exc)
            continue
        if not isinstance(rows, list):
            continue
        from kg.device_relevance import filter_evidence_pool

        user_q = getattr(plan, "user_query", None) or ""
        rows, _ = filter_evidence_pool(rows, user_q)
        for row in rows:
            row["retrieval_source"] = f"per_metric:{metric}"
            row["per_metric_target"] = metric
            try:
                row["semantic_score"] = max(float(row.get("semantic_score") or 0), 0.58)
            except (TypeError, ValueError):
                row["semantic_score"] = 0.58
        extra_all.extend(rows)
        logger.info("per-metric KG %s → %d rows", metric, len(rows))

    if not extra_all:
        return evidence, stages

    merged = _merge_rows(list(evidence), extra_all, max_rows=pool_cap)
    return merged, stages
