"""
1550 nm 电信 photodetector 定向精确检索。

对同时含 D* 与响应时间约束的查询：
  1) 追加 InGaAs/InP + 1550 nm + 300 K 的 KG 合取检索；
  2) 主证据池按「波段对齐 + 双字段齐备」分层排序；
  3) 压制 GaAs@1300 nm 等带隙不匹配条目。
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

_STRICT_METRIC_KW = (
    "detectivity",
    "d*",
    "jones",
    "specific detectivity",
    "response time",
    "rise time",
    "fall time",
    "1550",
    "300K",
    "300 K",
    "room temperature",
    "dark current",
    "比探测",
    "响应时间",
    "暗电流",
)

_TELECOM_WL = (1550, 1310)


def strict_telecom_pd_enabled() -> bool:
    v = (os.getenv("STRICT_TELECOM_PD") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def strict_require_d_and_rt() -> bool:
    v = (os.getenv("STRICT_REQUIRE_D_AND_RT") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _objective_metrics(objectives: Sequence[dict]) -> set[str]:
    return {(o.get("metric") or "").strip().lower() for o in objectives if o.get("metric")}


def target_wavelength_nm(objectives: Sequence[dict], user_query: str) -> Optional[int]:
    for obj in objectives:
        if (obj.get("metric") or "").lower() == "wavelength":
            try:
                return int(float(obj.get("value")))
            except (TypeError, ValueError):
                pass
    q = (user_query or "").lower()
    for wl in _TELECOM_WL:
        if str(wl) in q:
            return wl
    return None


def is_strict_telecom_pd_query(
    user_query: str,
    objectives: Sequence[dict],
) -> bool:
    if not strict_telecom_pd_enabled():
        return False
    q = (user_query or "").lower()
    if not any(tok in q for tok in ("photodetector", "photo detector", "探测器", "光电探测器")):
        return False
    wl = target_wavelength_nm(objectives, user_query)
    if wl not in _TELECOM_WL:
        return False
    metrics = _objective_metrics(objectives)
    needs_d = bool(metrics & {"specific detectivity", "detectivity"})
    needs_rt = "response time" in metrics
    return needs_d and needs_rt


def _flatten_row_text(row: dict) -> str:
    from kg.device_relevance import flatten_row_text

    return flatten_row_text(row)


def row_mentions_detectivity(row: dict) -> bool:
    from kg.evidence_quality import _hints_for_metric, _find_snippets_for_hints

    hints = _hints_for_metric("specific detectivity")
    return bool(_find_snippets_for_hints(row, hints, "specific detectivity"))


def row_mentions_response_time(row: dict) -> bool:
    from kg.evidence_quality import _hints_for_metric, _find_snippets_for_hints

    hints = _hints_for_metric("response time")
    return bool(_find_snippets_for_hints(row, hints, "response time"))


def row_has_parsed_detectivity(row: dict) -> bool:
    from kg.evidence_quality import _parse_detectivity_jones, _field_strings

    for text in _field_strings(row, "performances"):
        if _parse_detectivity_jones(text) is not None:
            return True
    return False


def row_has_parsed_response_time(row: dict) -> bool:
    from kg.evidence_quality import _parse_response_time_ps, _field_strings

    for text in _field_strings(row, "performances"):
        if _parse_response_time_ps(text) is not None:
            return True
    return False


def row_has_dual_core_fields(row: dict) -> bool:
    return row_mentions_detectivity(row) and row_mentions_response_time(row)


def _parse_nm_values(text: str) -> List[float]:
    vals: List[float] = []
    low = text.lower()
    for m in re.finditer(r"([\d.]+)\s*nm", low):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    for m in re.finditer(r"([\d.]+)\s*(?:µm|um)\b", low):
        try:
            vals.append(float(m.group(1)) * 1000.0)
        except ValueError:
            pass
    return vals


def row_covers_wavelength(row: dict, target_nm: int, *, tol_nm: float = 120.0) -> bool:
    blob = _flatten_row_text(row)
    if str(target_nm) in blob or f"{target_nm / 1000:.3f}" in blob:
        return True
    if "wavelength range" in blob or "cutoff wavelength" in blob or "spectral" in blob:
        nums = _parse_nm_values(blob)
        if nums:
            lo, hi = min(nums), max(nums)
            if lo - tol_nm <= target_nm <= hi + tol_nm:
                return True
    ir_mats = ("ingaas", "inp", "inasb", "ingaasp", "gainsb", "inassb")
    if any(m in blob for m in ir_mats):
        if target_nm >= 1500:
            off_band = re.search(r"\bgaas\b", blob) and not any(m in blob for m in ir_mats)
            if not off_band:
                if "1550" in blob or "1.55" in blob or "near-infrared" in blob:
                    return True
                if "wavelength" in blob or "responsivity" in blob or "detectivity" in blob:
                    return True
    return False


def row_flagged_low_temperature(row: dict) -> bool:
    blob = _flatten_row_text(row)
    if not re.search(r"low\s*temperature|cryogenic|77\s*k|4\s*k", blob):
        return False
    if re.search(r"\b300\s*k\b|room temperature|operating temperature.*300", blob):
        return False
    if "wavelength range" in blob or str(1550) in blob:
        return True
    return False


def row_off_band_gaas(row: dict, target_nm: int) -> bool:
    if target_nm < 1500:
        return False
    blob = _flatten_row_text(row)
    if not re.search(r"\bgaas\b", blob):
        return False
    if any(m in blob for m in ("ingaas", "inp", "inasb", "ingaasp")):
        return False
    if str(target_nm) in blob or "1550" in blob or "1.55" in blob:
        return False
    if re.search(r"1300|1\.3\s*(?:µm|um)", blob):
        return True
    if "photodetector" in blob and "ingaas" not in blob:
        return True
    return False


def build_strict_conjunctive_kg_params(
    plan,
    *,
    topk: int = 30,
    material_universe: Optional[Sequence[str]] = None,
) -> dict:
    from kg.material_universe import build_material_universe

    mats = list(material_universe or []) or build_material_universe(plan)
    wl = target_wavelength_nm(getattr(plan, "objectives", None) or [], plan.user_query)
    metric_kw = list(_STRICT_METRIC_KW)
    if wl:
        metric_kw.append(str(wl))
    return {
        "metric_keywords": ",".join(metric_kw),
        "material_keywords": ",".join(mats[:12]),
        "topk": topk,
    }


def supplement_strict_conjunctive_kg(
    evidence: List[dict],
    plan,
    *,
    kg_search: Callable[..., str],
    topk: int = 30,
    max_pool: Optional[int] = None,
) -> tuple[List[dict], List[str]]:
    if not is_strict_telecom_pd_query(plan.user_query, getattr(plan, "objectives", None) or []):
        return evidence, []

    params = build_strict_conjunctive_kg_params(plan, topk=topk)
    stages = ["strict_conjunctive_kg"]
    try:
        raw = kg_search(params)
        rows = json.loads(raw or "[]")
    except Exception as exc:
        logger.warning("strict conjunctive KG failed: %s", exc)
        stages.append(f"strict_conjunctive_failed:{exc!s}")
        return evidence, stages

    if not isinstance(rows, list) or not rows:
        stages.append("strict_conjunctive_empty")
        return evidence, stages

    from kg.device_relevance import filter_evidence_pool

    rows, _ = filter_evidence_pool(rows, plan.user_query)
    for row in rows:
        row["retrieval_source"] = "strict_conjunctive"
        row["per_metric_target"] = "conjunctive"
        try:
            row["semantic_score"] = max(float(row.get("semantic_score") or 0), 0.72)
        except (TypeError, ValueError):
            row["semantic_score"] = 0.72

    cap = max_pool or max(getattr(plan, "topk", 20) * 2, 40)
    merged = _merge_strict_rows(list(evidence), rows, max_rows=cap)
    stages.append(f"strict_conjunctive_hits:{len(rows)}")
    logger.info("strict conjunctive KG → %d rows (pool %d)", len(rows), len(merged))
    return merged, stages


def _merge_strict_rows(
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
        src = str(r.get("retrieval_source") or "")
        boost = 0.0
        if src == "strict_conjunctive":
            boost += 0.35
        elif src.startswith("per_metric:"):
            boost += 0.18
        elif src == "material_kg" and r.get("material_match_terms"):
            boost += 0.12
        return (-(float(r.get("semantic_score") or 0.0) + boost), src != "semantic_system")

    base.sort(key=_sort_key)
    return base[:max_rows]


def _strict_row_tier(
    row: dict,
    *,
    target_nm: int,
    require_dual: bool,
) -> int:
    if row_off_band_gaas(row, target_nm):
        return 4
    wl_ok = row_covers_wavelength(row, target_nm)
    has_d = row_mentions_detectivity(row)
    has_rt = row_mentions_response_time(row)
    if require_dual and not (has_d and has_rt):
        if wl_ok:
            return 3
        return 4
    if wl_ok and has_d and has_rt:
        return 0
    if wl_ok and (has_d or has_rt):
        return 1
    if wl_ok:
        return 2
    if has_d and has_rt:
        return 2
    return 3


def _strict_row_score(row: dict, objectives: Sequence[dict]) -> float:
    from kg.evidence_quality import evaluate_row_objective

    try:
        base = float(row.get("semantic_score") or 0.0)
    except (TypeError, ValueError):
        base = 0.0
    bonus = 0.0
    if row_has_parsed_detectivity(row):
        bonus += 0.25
    if row_has_parsed_response_time(row):
        bonus += 0.25
    if row_flagged_low_temperature(row):
        bonus -= 0.35
    for obj in objectives:
        ev = evaluate_row_objective(row, obj)
        if ev.get("vs_target") == "meets_target":
            bonus += 0.5
        elif ev.get("parsed_value") is not None:
            bonus += 0.1
    return base + bonus


def strict_finalize_topk(
    rows: List[dict],
    objectives: Sequence[dict],
    user_query: str,
    topk: int,
) -> List[dict]:
    if not rows or topk <= 0:
        return []
    wl = target_wavelength_nm(objectives, user_query) or 1550
    require_dual = strict_require_d_and_rt()

    ranked = sorted(
        rows,
        key=lambda r: (
            _strict_row_tier(r, target_nm=wl, require_dual=require_dual),
            -_strict_row_score(r, objectives),
        ),
    )
    ranked = [r for r in ranked if not row_off_band_gaas(r, wl)]

    if not require_dual:
        return ranked[:topk]

    dual_first: List[dict] = []
    rest: List[dict] = []
    for row in ranked:
        if _strict_row_tier(row, target_nm=wl, require_dual=False) <= 1 and row_has_dual_core_fields(row):
            dual_first.append(row)
        else:
            rest.append(row)

    out: List[dict] = []
    seen: set[Tuple[str, str]] = set()
    for row in dual_first + rest:
        key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= topk:
            break
    return out


def build_strict_retrieval_summary(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
    user_query: str,
) -> Dict[str, Any]:
    wl = target_wavelength_nm(objectives, user_query) or 1550
    rows = list(evidence or [])
    wl_match = [r for r in rows if row_covers_wavelength(r, wl)]
    with_d = [r for r in rows if row_mentions_detectivity(r)]
    with_rt = [r for r in rows if row_mentions_response_time(r)]
    with_both = [r for r in rows if row_has_dual_core_fields(r)]
    room_ok = [r for r in wl_match if not row_flagged_low_temperature(r)]

    from kg.evidence_quality import evaluate_row_objective

    meets_all = 0
    for r in rows:
        if not row_has_dual_core_fields(r) or not row_covers_wavelength(r, wl):
            continue
        if all(
            evaluate_row_objective(r, obj).get("vs_target") == "meets_target"
            for obj in objectives
            if obj.get("metric")
        ):
            meets_all += 1

    gaps: List[str] = []
    if not wl_match:
        gaps.append(f"No evidence with spectral alignment near {wl} nm in Top-{len(rows)}.")
    elif not with_both:
        gaps.append(
            "Material systems near the target band exist, but none report both "
            "specific detectivity (D*) and response time in KG performance fields."
        )
    else:
        gaps.append(
            f"{len(with_both)} system(s) mention both D* and response time; "
            f"none meet all numeric objectives simultaneously."
        )
    if wl_match and not room_ok:
        gaps.append("Matched-band entries are tagged low-temperature/cryogenic without clear 300 K operation.")

    return {
        "mode": "telecom_conjunctive",
        "target_wavelength_nm": wl,
        "total": len(rows),
        "wavelength_match_count": len(wl_match),
        "with_detectivity_count": len(with_d),
        "with_response_time_count": len(with_rt),
        "with_both_fields_count": len(with_both),
        "room_temp_ok_count": len(room_ok),
        "meets_all_targets_count": meets_all,
        "gaps": gaps,
        "recommendation": (
            "Prioritize InGaAs/InP systems with parsed D* and response-time values at 300 K; "
            "treat band-only matches as weak evidence."
        ),
    }


def format_strict_summary_markdown(summary: Dict[str, Any]) -> str:
    if not summary:
        return ""
    wl = summary.get("target_wavelength_nm", 1550)
    lines = [
        f"**Strict telecom PD retrieval** (target **{wl} nm**)",
        f"- Band-aligned: **{summary.get('wavelength_match_count', 0)}** / {summary.get('total', 0)}",
        f"- With D* field: **{summary.get('with_detectivity_count', 0)}**",
        f"- With response time: **{summary.get('with_response_time_count', 0)}**",
        f"- With **both** D* + response time: **{summary.get('with_both_fields_count', 0)}**",
        f"- Room-temp (300 K) OK among band matches: **{summary.get('room_temp_ok_count', 0)}**",
        f"- Meets **all** numeric targets: **{summary.get('meets_all_targets_count', 0)}**",
    ]
    for g in summary.get("gaps") or []:
        lines.append(f"- ⚠ {g}")
    rec = summary.get("recommendation")
    if rec:
        lines.append(f"- *Next:* {rec}")
    return "\n".join(lines)
