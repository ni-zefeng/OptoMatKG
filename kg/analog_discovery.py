"""
MatSciBERT 多锚点类比发现（P0）。

当 KG 分指标 leader（A 有 D*、B 有响应时间等）无法被单一体系覆盖时，
在语义索引中寻找与多个锚点同时相似的候选 C，作为 **hypothesis-only** 推荐
（不写入 evidence audit 的已报道数值）。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_NUMERIC_VS = frozenset({"meets_target", "below_target", "above_target", "off_target"})


def analog_discovery_enabled() -> bool:
    v = (os.getenv("ANALOG_DISCOVERY") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def _row_key(row: dict) -> Tuple[str, str]:
    return str(row.get("doi") or ""), str(row.get("sys_id") or "")


def build_material_process_card(row: dict) -> str:
    """材料+工艺通道：不含 performance，减少「像探测器」的共现偏差。"""
    from kg.matreason_embedding import system_card_text

    return system_card_text(
        doi=str(row.get("doi") or ""),
        original_name=str(row.get("device_name") or ""),
        sys_name=str(row.get("system_name") or ""),
        materials=row.get("materials") if isinstance(row.get("materials"), list) else [],
        processes=row.get("processes") if isinstance(row.get("processes"), list) else [],
        performances=[],
    )


def build_metric_anchor_card(row: dict, metric: str, snippets: Sequence[str]) -> str:
    """单指标锚点：材料/工艺 + 该指标 KG 片段。"""
    from kg.matreason_embedding import system_card_text

    perf_lines = [s for s in snippets if s][:4]
    if not perf_lines:
        from kg.evidence_quality import evaluate_row_objective

        ev = evaluate_row_objective(row, {"metric": metric})
        perf_lines = list(ev.get("snippets") or [])[:4]
    return system_card_text(
        doi=str(row.get("doi") or ""),
        original_name=str(row.get("device_name") or ""),
        sys_name=str(row.get("system_name") or ""),
        materials=row.get("materials") if isinstance(row.get("materials"), list) else [],
        processes=row.get("processes") if isinstance(row.get("processes"), list) else [],
        performances=perf_lines,
    )


def extract_metric_anchors(
    partial_match: dict,
    evidence: Sequence[dict],
    *,
    max_anchors: int = 4,
) -> List[dict]:
    """从 partial_match 的 per-metric leaders 提取锚点（每指标最多 1 条）。"""
    rows_by_key = {_row_key(r): r for r in evidence if r.get("doi")}
    anchors: List[dict] = []
    seen_keys: Set[Tuple[str, str]] = set()

    for block in partial_match.get("per_metric") or []:
        metric = str(block.get("metric") or "").strip()
        if not metric:
            continue
        leaders = block.get("leaders") or []
        if not leaders:
            continue
        leader = leaders[0]
        vs = str(leader.get("vs_target") or "")
        if vs not in _NUMERIC_VS and vs not in ("reported_unclear", "mentioned_only"):
            continue
        key = (str(leader.get("doi") or ""), str(leader.get("sys_id") or ""))
        if not key[0] or key in seen_keys:
            continue
        row = rows_by_key.get(key)
        if not row:
            continue
        seen_keys.add(key)
        anchors.append(
            {
                "metric": metric,
                "doi": key[0],
                "sys_id": key[1],
                "row": row,
                "snippets": list(leader.get("kg_snippets") or []),
                "vs_target": vs,
            }
        )
        if len(anchors) >= max_anchors:
            break
    return anchors


def _missing_objective_metrics(row: dict, objectives: Sequence[dict]) -> List[str]:
    from kg.evidence_quality import evaluate_row_objective

    missing: List[str] = []
    for obj in objectives:
        metric = str(obj.get("metric") or "").strip()
        if not metric:
            continue
        ev = evaluate_row_objective(row, obj)
        vs = ev.get("vs_target")
        if vs in (None, "not_reported", "mentioned_only"):
            missing.append(metric)
    return missing


def _top_similarity_map(
    query_vec: np.ndarray,
    emb: np.ndarray,
    *,
    pool_size: int,
) -> Dict[int, float]:
    scores = emb @ query_vec
    n = len(scores)
    if n == 0:
        return {}
    k = min(max(1, pool_size), n)
    idx = np.argpartition(-scores, k - 1)[:k]
    return {int(i): float(scores[i]) for i in idx}


def _should_run_analog(partial_match: dict, objectives: Sequence[dict]) -> bool:
    if not objectives:
        return False
    if partial_match.get("no_single_system_meets_all"):
        return True
    return bool(partial_match.get("any_partial_match"))


def discover_analog_candidates(
    evidence: Sequence[dict],
    partial_match: dict,
    objectives: Sequence[dict],
    user_query: str,
    *,
    max_candidates: int = 5,
    min_anchors: int = 2,
    pool_size: int = 400,
    min_combined_sim: Optional[float] = None,
    hydrate: bool = True,
) -> List[dict]:
    """
    多锚点交集检索。返回 hypothesis 候选（含 combined_similarity、anchor_similarities）。
    """
    if not analog_discovery_enabled():
        return []
    if not _should_run_analog(partial_match, objectives):
        return []

    anchors = extract_metric_anchors(partial_match, evidence)
    if len(anchors) < min_anchors:
        logger.info("analog discovery: need %d anchors, got %d", min_anchors, len(anchors))
        return []

    from kg.matreason_embedding import (
        _load_index,
        default_index_dir,
        get_matreason_service,
        index_available,
    )

    index_dir = default_index_dir()
    if not index_available(index_dir):
        logger.info("analog discovery: semantic index missing")
        return []

    sim_thr = min_combined_sim if min_combined_sim is not None else _env_float(
        "ANALOG_MIN_COMBINED_SIM", 0.52
    )

    emb, meta = _load_index(index_dir)
    svc = get_matreason_service()

    evidence_keys = {_row_key(r) for r in evidence if r.get("doi")}
    anchor_keys = {(a["doi"], a["sys_id"]) for a in anchors}

    sim_maps: List[Dict[int, float]] = []
    anchor_meta: List[dict] = []
    for anc in anchors:
        card = build_metric_anchor_card(anc["row"], anc["metric"], anc["snippets"])
        q = svc.encode_one(card)
        smap = _top_similarity_map(q, emb, pool_size=pool_size)
        sim_maps.append(smap)
        anchor_meta.append(
            {
                "metric": anc["metric"],
                "doi": anc["doi"],
                "sys_id": anc["sys_id"],
                "vs_target": anc.get("vs_target"),
            }
        )

    common_idx = set(sim_maps[0].keys())
    for sm in sim_maps[1:]:
        common_idx &= set(sm.keys())
    if not common_idx:
        logger.info("analog discovery: empty multi-anchor intersection")
        return []

    from kg.device_relevance import is_relevant_for_evidence_pool
    from kg.physics_gate import row_passes_physics_gate
    from kg.strict_pd_retrieval import is_strict_telecom_pd_query, row_off_band_gaas, target_wavelength_nm

    telecom = is_strict_telecom_pd_query(user_query, objectives)
    target_wl = target_wavelength_nm(objectives, user_query) or 1550

    ranked: List[dict] = []
    for i in common_idx:
        row_meta = meta[i]
        key = (str(row_meta.get("doi") or ""), str(row_meta.get("sys_id") or ""))
        if not key[0] or key in evidence_keys or key in anchor_keys:
            continue

        combined = min(sim_maps[j][i] for j in range(len(sim_maps)))
        if combined < sim_thr:
            continue

        stub = {
            "doi": key[0],
            "sys_id": key[1],
            "device_name": row_meta.get("device_name") or row_meta.get("original_name"),
            "system_name": row_meta.get("sys_name") or "",
            "materials": row_meta.get("materials") or [],
            "processes": [],
            "performances": [],
            "semantic_index_card": str(row_meta.get("text") or "")[:500],
        }
        if user_query and not is_relevant_for_evidence_pool(stub, user_query):
            continue
        if telecom and row_off_band_gaas(stub, target_wl):
            continue
        ok_phy, _ = row_passes_physics_gate(stub, objectives, user_query)
        if not ok_phy:
            continue

        missing = _missing_objective_metrics(stub, objectives)
        anchor_metrics = {a["metric"] for a in anchor_meta}
        fills_gap = bool(missing) and bool(anchor_metrics - set(missing))
        if not fills_gap and missing == []:
            continue

        per_anchor = [
            {
                "metric": anchor_meta[j]["metric"],
                "anchor_doi": anchor_meta[j]["doi"],
                "anchor_sys_id": anchor_meta[j]["sys_id"],
                "similarity": round(sim_maps[j][i], 4),
            }
            for j in range(len(anchor_meta))
        ]
        ranked.append(
            {
                "doi": key[0],
                "sys_id": key[1],
                "combined_similarity": round(combined, 4),
                "anchor_similarities": per_anchor,
                "missing_metrics": missing,
                "retrieval_source": "analog_hypothesis",
                "hypothesis_note": (
                    "MatBERT multi-anchor analogy; missing metrics are not "
                    "graph-evidenced—verify by deep-fetch or re-extraction."
                ),
                "_meta_idx": i,
            }
        )

    ranked.sort(
        key=lambda r: (
            -float(r.get("combined_similarity") or 0),
            -len(r.get("missing_metrics") or []),
        ),
    )
    ranked = ranked[:max_candidates]

    if hydrate and ranked:
        ranked = _hydrate_analog_rows(ranked)

    logger.info("analog discovery: %d candidates (anchors=%d)", len(ranked), len(anchors))
    return ranked


def _hydrate_analog_rows(candidates: List[dict]) -> List[dict]:
    try:
        from tools.neo4j_kg import kg_fetch_systems_by_candidates
    except ImportError:
        return candidates

    payload = [{"doi": c["doi"], "sys_id": c["sys_id"]} for c in candidates]
    try:
        raw = kg_fetch_systems_by_candidates(payload, limit=len(payload))
        rows = json.loads(raw or "[]")
    except Exception as exc:
        logger.warning("analog hydrate failed: %s", exc)
        return candidates

    if not isinstance(rows, list):
        return candidates

    by_key = {_row_key(r): r for r in rows}
    out: List[dict] = []
    for cand in candidates:
        key = (cand["doi"], cand["sys_id"])
        row = dict(by_key.get(key, {}))
        if not row:
            out.append(cand)
            continue
        row["combined_similarity"] = cand.get("combined_similarity")
        row["anchor_similarities"] = cand.get("anchor_similarities")
        row["missing_metrics"] = cand.get("missing_metrics") or _missing_objective_metrics(
            row, []
        )
        row["retrieval_source"] = "analog_hypothesis"
        row["hypothesis_note"] = cand.get("hypothesis_note")
        row["semantic_score"] = float(cand.get("combined_similarity") or 0)
        out.append(row)
    return out


def build_analog_discovery_summary(candidates: Sequence[dict]) -> Dict[str, Any]:
    return {
        "count": len(candidates),
        "candidates": [
            {
                "doi": c.get("doi"),
                "sys_id": c.get("sys_id"),
                "combined_similarity": c.get("combined_similarity"),
                "missing_metrics": c.get("missing_metrics"),
            }
            for c in candidates
        ],
    }


def format_analog_candidates_markdown(
    candidates: Sequence[dict],
    *,
    lang: str = "en",
) -> str:
    if not candidates:
        return (
            "_No multi-anchor analogy candidates passed filters._"
            if lang == "en"
            else "_无通过过滤的多锚点类比候选。_"
        )

    if lang == "en":
        lines = [
            "#### Hypothesis candidates (MatBERT multi-anchor analogy)",
            "_Not graph-evidenced for missing metrics; for deep-fetch / targeted re-extraction only._",
            "",
        ]
        for i, c in enumerate(candidates, start=1):
            doi = c.get("doi") or "—"
            sid = c.get("sys_id") or "—"
            sim = c.get("combined_similarity", "—")
            missing = ", ".join(c.get("missing_metrics") or []) or "—"
            anchors = c.get("anchor_similarities") or []
            anc_txt = "; ".join(
                f"{a.get('metric')}: sim={a.get('similarity')} → "
                f"`{a.get('anchor_sys_id')}`"
                for a in anchors
            )
            mats = ", ".join(
                (m if isinstance(m, str) else str(m))
                for m in (c.get("materials") or [])[:4]
            ) or "—"
            lines.append(
                f"**{i}.** `{sid}` — DOI `{doi}`  \n"
                f"- Combined similarity (min across anchors): **{sim}**  \n"
                f"- Materials: {mats}  \n"
                f"- Missing in KG: {missing}  \n"
                f"- Anchors: {anc_txt}"
            )
        return "\n".join(lines)

    lines = [
        "#### 类比假说候选（MatBERT 多锚点）",
        "_缺失指标未经图谱实测；仅用于深查或定向重抽取。_",
        "",
    ]
    for i, c in enumerate(candidates, start=1):
        doi = c.get("doi") or "—"
        sid = c.get("sys_id") or "—"
        sim = c.get("combined_similarity", "—")
        missing = "、".join(c.get("missing_metrics") or []) or "—"
        lines.append(
            f"**{i}.** `{sid}` — DOI `{doi}`  \n"
            f"- 合取相似度（多锚点最小值）：**{sim}**  \n"
            f"- KG 未覆盖指标：{missing}"
        )
    return "\n".join(lines)
