"""
评估 KG 检索证据是否足以回答带数值指标约束的逆向设计问题。
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# adequate: 证据较完整，可偏「验证型」回答
# weak_partial: 有条目但缺关键性能 / 语义相似度低 / 与目标指标不对齐
# semantic_only: 无 KG 详情，仅有 MatReason 语义索引卡片
# empty: 无证据且无语义上下文
RETRIEVAL_ADEQUATE = "adequate"
RETRIEVAL_WEAK_PARTIAL = "weak_partial"
RETRIEVAL_SEMANTIC_ONLY = "semantic_only"
RETRIEVAL_EMPTY = "empty"

_METRIC_HINTS: dict[str, tuple[str, ...]] = {
    "specific detectivity": ("detectivity", "d*", "jones", "探测率", "比探测"),
    "detectivity": ("detectivity", "d*", "jones", "探测率"),
    "responsivity": ("responsivity", "响应率", "a/w"),
    "response time": ("response time", "响应时间", "rise time", "fall time", "ps", "ns"),
    "dark current": ("dark current", "暗电流", "leakage"),
    "bandgap": ("bandgap", "带隙", "eg"),
    "wavelength": ("nm", "wavelength", "波长", "1550", "1310", "1.55"),
    "transmittance": ("transmittance", "透过", "透光"),
    "temperature": ("300 k", "300k", "room temperature", "operating temperature", "温度"),
}

_FIELD_PRIORITY = ("performances", "structures", "characterizations", "characterization_techniques", "material_properties", "materials", "processes", "act_on_processes")
_DEVICE_MATERIAL_SKIP = (
    "electrode",
    "lens",
    "substrate",
    "template",
    "contact layer",
    "interdigital",
    "heater",
    "stage",
)
_NUMERIC_VS = frozenset({"meets_target", "below_target", "above_target", "off_target"})
# 器件级指标：仅 performances 中数值可标 meets_target；表征/PL 降级
_DEVICE_PERFORMANCE_METRICS = frozenset({
    "wavelength",
    "specific detectivity",
    "detectivity",
    "response time",
    "dark current",
    "responsivity",
})
_PERFORMANCE_FIELDS = frozenset({"performances"})
_CHAR_FIELDS = frozenset({
    "characterizations",
    "characterization_techniques",
    "material_properties",
})
_PL_MARKERS = (
    "photoluminescence",
    "pl peak",
    "pl emission",
    "pl spectrum",
    "pl ",
    "pl,",
    "pl:",
)


def _flatten_row_text(row: dict) -> str:
    parts: List[str] = []
    for key in (
        "device_name",
        "system_name",
        "materials",
        "processes",
        "performances",
        "structures",
        "characterizations",
        "characterization_techniques",
        "material_properties",
    ):
        val = row.get(key)
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.extend(str(v) for v in item.values() if v)
    return " ".join(parts).lower()


def row_has_performance_fields(row: dict) -> bool:
    perfs = row.get("performances") or []
    if perfs:
        return True
    props = row.get("material_properties") or []
    if props:
        return True
    chars = row.get("characterizations") or row.get("characterization_techniques") or []
    if chars:
        return True
    return False


EVIDENCE_TIER_DEVICE_NUMERIC = 1
EVIDENCE_TIER_METRIC_MENTION = 2
EVIDENCE_TIER_CHARACTERIZATION = 3
EVIDENCE_TIER_MATERIAL_ONLY = 4

_TIER_LABELS = {
    1: "device_numeric",
    2: "metric_mention",
    3: "characterization_only",
    4: "material_only",
}


def _snippet_in_fields(row: dict, snippet: str, fields: frozenset[str]) -> bool:
    sn = (snippet or "").strip()
    if not sn:
        return False
    for key in fields:
        for text in _field_strings(row, key):
            if sn in text or text in sn:
                return True
    return False


def _has_numeric_in_performances(row: dict, objectives: Sequence[dict]) -> bool:
    """tier-1：仅 performances 字段内可解析的器件数值。"""
    for obj in objectives:
        metric = str(obj.get("metric") or "").strip().lower()
        if not metric:
            continue
        hints = _hints_for_metric(metric)
        for text in _field_strings(row, "performances"):
            for chunk in _split_perf_chunks(text):
                if metric == "wavelength" and _parse_metric_value(metric, chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric):
                        return True
                    continue
                if metric in ("specific detectivity", "detectivity") and _parse_detectivity_jones(chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric):
                        return True
                    continue
                if metric == "response time" and _parse_response_time_ps(chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric):
                        return True
                    continue
                if not any(h and h in chunk.lower() for h in hints):
                    continue
                if _is_low_quality_snippet(chunk, metric):
                    continue
                if _parse_metric_value(metric, chunk) is not None:
                    return True
    return False


def _is_pl_characterization_snippet(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _PL_MARKERS)


def _apply_device_metric_evidence_gate(
    row: dict,
    obj: dict,
    vs: str,
    snippets: Sequence[str],
) -> str:
    """tier≥3 / PL / 非 performances 的器件指标不得标 meets_target。"""
    if vs != "meets_target":
        return vs
    metric = str(obj.get("metric") or "").strip().lower()
    if metric not in _DEVICE_PERFORMANCE_METRICS:
        return vs
    if not snippets:
        return "characterization_indirect"
    has_perf = any(_snippet_in_fields(row, s, _PERFORMANCE_FIELDS) for s in snippets)
    if not has_perf:
        return "characterization_indirect"
    if metric == "wavelength" and all(_is_pl_characterization_snippet(s) for s in snippets):
        return "characterization_indirect"
    return vs


def classify_evidence_tier(row: dict, objectives: Optional[Sequence[dict]] = None) -> int:
    """
    证据分层（数值越低越优先展示）：
      1 device_numeric — Performance 中有可解析数值
      2 metric_mention — Performance 提及目标指标但无数值/未解析
      3 characterization_only — 仅表征/物性（如 PL）
      4 material_only — 仅材料/工艺共现
    """
    objectives = objectives or []
    if objectives:
        if _has_numeric_in_performances(row, objectives):
            return EVIDENCE_TIER_DEVICE_NUMERIC
        perfs = row.get("performances") or []
        if perfs and row_mentions_objective(row, objectives):
            return EVIDENCE_TIER_METRIC_MENTION
    elif row.get("performances"):
        return EVIDENCE_TIER_METRIC_MENTION

    if (
        row.get("characterizations")
        or row.get("characterization_techniques")
        or row.get("material_properties")
        or row.get("structures")
    ):
        return EVIDENCE_TIER_CHARACTERIZATION
    return EVIDENCE_TIER_MATERIAL_ONLY


def annotate_evidence_tier(row: dict, objectives: Optional[Sequence[dict]] = None) -> dict:
    tier = classify_evidence_tier(row, objectives)
    row["evidence_tier"] = tier
    row["evidence_tier_label"] = _TIER_LABELS.get(tier, "unknown")
    return row


def annotate_evidence_tiers(
    rows: Sequence[dict],
    objectives: Optional[Sequence[dict]] = None,
) -> List[dict]:
    return [annotate_evidence_tier(dict(r), objectives) for r in rows]


def evidence_tier_sort_key(row: dict) -> tuple:
    tier = int(row.get("evidence_tier") or classify_evidence_tier(row))
    sem = float(row.get("semantic_score") or 0.0)
    src = str(row.get("retrieval_source") or "")
    boost = 0.15 if src.startswith("per_metric:") else 0.0
    return (tier, -(sem + boost))


def row_mentions_objective(row: dict, objectives: Sequence[dict]) -> bool:
    if not objectives:
        return True
    blob = _flatten_row_text(row)
    for obj in objectives:
        metric = (obj.get("metric") or "").strip().lower()
        hints = _METRIC_HINTS.get(metric, (metric,)) if metric else ()
        if not hints:
            continue
        if any(h and h in blob for h in hints):
            return True
    return False


def has_numeric_objective_evidence(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
) -> bool:
    """至少一条证据对某一目标指标有可解析数值（含未达标）。"""
    for row in evidence:
        for obj in objectives:
            if evaluate_row_objective(row, obj).get("vs_target") in _NUMERIC_VS:
                return True
    return False


def count_objectives_with_numeric_evidence(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
) -> int:
    """有多少个不同 objective 在证据池里出现过可解析数值。"""
    hit: set[str] = set()
    for obj in objectives:
        metric = str(obj.get("metric") or "").strip().lower()
        if not metric:
            continue
        for row in evidence:
            if evaluate_row_objective(row, obj).get("vs_target") in _NUMERIC_VS:
                hit.add(metric)
                break
    return len(hit)


def any_row_meets_all_objectives(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
) -> bool:
    if not objectives:
        return True
    for row in evidence:
        if all(
            evaluate_row_objective(row, obj).get("vs_target") == "meets_target"
            for obj in objectives
            if obj.get("metric")
        ):
            return True
    return False


def any_objective_meets_target(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
) -> bool:
    for row in evidence:
        for obj in objectives:
            if evaluate_row_objective(row, obj).get("vs_target") == "meets_target":
                return True
    return False


def audit_metrics_for_row(
    row: dict,
    objectives: Sequence[dict],
) -> Dict[str, List[str]]:
    """
    用 KG 解析结果覆盖 LLM 填写的 Matches。
    metrics_covered：仅 meets_target；metrics_partial：有数值但未达标；metrics_missing：其余。
    """
    meets: List[str] = []
    partial: List[str] = []
    missing: List[str] = []
    for obj in objectives:
        metric = str(obj.get("metric") or "").strip()
        if not metric:
            continue
        ev = evaluate_row_objective(row, obj)
        vs = str(ev.get("vs_target") or "not_reported")
        parsed = ev.get("parsed_value")
        unit = str(ev.get("parsed_unit") or "").strip()
        val_txt = ""
        if parsed is not None:
            try:
                val_txt = f" ({parsed:.2e} {unit})".strip()
            except (TypeError, ValueError):
                val_txt = f" ({parsed} {unit})".strip()

        if vs == "meets_target":
            meets.append(f"{metric}{val_txt}")
        elif vs == "characterization_indirect":
            missing.append(f"{metric}: characterization only (PL/indirect, not device)")
        elif vs in _NUMERIC_VS:
            partial.append(f"{metric}: {vs.replace('_', ' ')}{val_txt}")
        elif vs == "mentioned_only":
            missing.append(f"{metric}: mentioned only")
        else:
            missing.append(metric)
    return {
        "metrics_covered": meets[:3],
        "metrics_partial": partial[:3],
        "metrics_missing": missing[:3],
    }


def audit_selection_metrics(
    selections: Sequence[dict],
    evidence: Sequence[dict],
    objectives: Sequence[dict],
) -> List[dict]:
    """深查筛选结果：用 KG 审计替换 metrics_covered 中的「水分」。"""
    if not objectives:
        return list(selections)
    by_key = {
        (str(r.get("doi") or ""), str(r.get("sys_id") or "")): r
        for r in evidence
        if r.get("doi")
    }
    out: List[dict] = []
    for sel in selections:
        item = dict(sel)
        key = (str(item.get("doi") or ""), str(item.get("sys_id") or ""))
        row = by_key.get(key)
        if row:
            audited = audit_metrics_for_row(row, objectives)
            item["metrics_covered"] = audited["metrics_covered"]
            item["metrics_partial"] = audited["metrics_partial"]
            item["metrics_missing"] = audited["metrics_missing"]
            item["metrics_audited"] = True
        out.append(item)
    return out


def _max_semantic_score(evidence: List[dict], semantic_hits: List[dict]) -> float:
    scores: List[float] = []
    for row in evidence:
        try:
            scores.append(float(row.get("semantic_score") or 0.0))
        except (TypeError, ValueError):
            pass
    for hit in semantic_hits:
        try:
            scores.append(float(hit.get("score") or 0.0))
        except (TypeError, ValueError):
            pass
    return max(scores) if scores else 0.0


def _semantic_similarity_threshold() -> float:
    try:
        raw = os.getenv("MATREASON_WEAK_SIM_THRESHOLD") or os.getenv("MATSCI_WEAK_SIM_THRESHOLD")
        return float(raw if raw else "0.42")
    except ValueError:
        return 0.42


def assess_retrieval_mode(
    evidence: List[dict],
    *,
    objectives: Optional[List[dict]] = None,
    semantic_hits: Optional[List[dict]] = None,
    semantic_context: Optional[List[dict]] = None,
) -> str:
    """
    判断应用「严格证据」还是「MatReason 语义 + 领域通则」混合回答。
    """
    objectives = objectives or []
    semantic_hits = semantic_hits or []
    has_semantic = bool(semantic_context or semantic_hits)

    if not evidence:
        return RETRIEVAL_SEMANTIC_ONLY if has_semantic else RETRIEVAL_EMPTY

    any_perf = any(row_has_performance_fields(r) for r in evidence)
    max_sim = _max_semantic_score(evidence, semantic_hits)
    sim_thr = _semantic_similarity_threshold()

    if objectives:
        numeric_hits = count_objectives_with_numeric_evidence(evidence, objectives)
        need_numeric = min(2, len(objectives))
        if not any_perf or not has_numeric_objective_evidence(evidence, objectives):
            return RETRIEVAL_WEAK_PARTIAL
        if numeric_hits < need_numeric and not any_objective_meets_target(
            evidence, objectives
        ):
            return RETRIEVAL_WEAK_PARTIAL
        if not any_row_meets_all_objectives(evidence, objectives) and not any_objective_meets_target(
            evidence, objectives
        ):
            return RETRIEVAL_WEAK_PARTIAL
    elif not any_perf:
        return RETRIEVAL_WEAK_PARTIAL

    if max_sim > 0 and max_sim < sim_thr:
        return RETRIEVAL_WEAK_PARTIAL
    return RETRIEVAL_ADEQUATE


def summarize_objectives_for_prompt(objectives: Sequence[dict]) -> str:
    if not objectives:
        return ""
    lines: List[str] = []
    for obj in objectives:
        metric = obj.get("metric", "")
        op = obj.get("op", "")
        val = obj.get("value", "")
        unit = obj.get("unit", "")
        lines.append(f"- {metric} {op} {val} {unit}".strip())
    return "\n".join(lines)


def format_semantic_context_block(semantic_context: List[dict], limit: int = 10) -> str:
    import json

    return json.dumps(semantic_context[:limit], ensure_ascii=False, indent=2)


def format_objective_target(obj: dict) -> str:
    metric = obj.get("metric", "")
    op = obj.get("op", "")
    val = obj.get("value", "")
    unit = obj.get("unit", "")
    try:
        fval = float(val)
        if abs(fval) >= 1e4 or (0 < abs(fval) < 1e-2):
            val = f"{fval:.2e}"
    except (TypeError, ValueError):
        pass
    return f"{metric} {op} {val} {unit}".strip()


def _split_perf_chunks(text: str) -> List[str]:
    chunks: List[str] = []
    for part in re.split(r"[;；]", text):
        part = part.strip()
        if part:
            chunks.append(part)
    return chunks or [text]


def _is_low_quality_snippet(text: str, metric: str) -> bool:
    """Drop plot-axis labels, reference strings, and characterization-only hits."""
    low = text.lower()
    if re.search(r"\bvs\.?\b", low):
        return True
    if "lower than" in low and re.search(r"n\d{4}", low):
        return True
    if metric == "response time" and "dlts" in low:
        return True
    if metric == "dark current" and "leakage" in low and "na" not in low:
        return True
    if metric in ("specific detectivity", "detectivity"):
        if "detectivity" not in low and "d*" not in low:
            return True
        val = _parse_detectivity_jones(text)
        if val is None:
            return True
        if val > 1e16:
            return True
    if metric == "wavelength":
        return _is_low_quality_wavelength_snippet(text)
    if metric == "temperature":
        return _is_low_quality_temperature_snippet(text)
    return False


def _is_low_quality_wavelength_snippet(text: str) -> bool:
    low = text.lower()
    if any(
        tok in low
        for tok in (
            "trap concentration",
            "depth range",
            "measured depth",
            "ideality factor",
            "barrier height",
            "dlts",
            "emitter",
            "hbt",
            "transistor",
            "self-aligned base",
            "fabrication process",
        )
    ):
        return True
    if re.search(r"\d+\s*[-–]\s*\d+\s*nm", low) and not _wavelength_spectral_context(low):
        return True
    if re.search(r"([\d.]+)\s*µm", low) and "emitter" in low:
        return True
    return False


def _is_low_quality_temperature_snippet(text: str) -> bool:
    low = text.lower()
    if "wavelength range" in low and "conductivity" not in low:
        if not re.search(r"\b300\s*k\b|at room temperature|operating temperature", low):
            return True
    if "specific region" in low and "room temperature" in low:
        return True
    return False


def _wavelength_spectral_context(low: str) -> bool:
    return any(
        tok in low
        for tok in (
            "wavelength",
            "cutoff",
            "emission",
            "spectral",
            "responsivity",
            "photoresponse",
            "peak",
            "1550",
            "1310",
            "wavelength range",
            "nm to",
        )
    )


def _parse_detectivity_jones(text: str) -> Optional[float]:
    low = text.lower()
    if not any(t in low for t in ("detectivity", "d*", "jones", "cmhz")):
        return None
    m = re.search(
        r"detectivity[^0-9]*([\d.]+)\s*[x×]\s*10\s*\^?\s*([+\-]?\d+)",
        text,
        re.I,
    )
    if m:
        return float(m.group(1)) * (10 ** int(m.group(2)))
    m = re.search(r"([\d.]+)\s*[x×]\s*10\s*\^?\s*([+\-]?\d+)", text, re.I)
    if m and ("detectivity" in low or "cmhz" in low or "jones" in low):
        return float(m.group(1)) * (10 ** int(m.group(2)))
    m = re.search(r"([\d.]+)\s*[eE]\s*([+\-]?\d+)", text)
    if m and ("detectivity" in low or "cmhz" in low):
        return float(m.group(1)) * (10 ** int(m.group(2)))
    return None


def _parse_response_time_ps(text: str) -> Optional[float]:
    low = text.lower()
    if not any(
        t in low
        for t in ("response time", "rise time", "recovery time", "τrise", "τdecay", "trise", "tdecay")
    ):
        return None
    m = re.search(r"([\d.]+)\s*ps", low)
    if m:
        return float(m.group(1))
    m = re.search(r"([\d.]+)\s*ns", low)
    if m:
        return float(m.group(1)) * 1000.0
    m = re.search(r"ms,\s*([\d.]+)", text, re.I)
    if m:
        return float(m.group(1)) * 1_000_000.0
    m = re.search(r"([\d.]+)\s*ms", low)
    if m:
        return float(m.group(1)) * 1_000_000.0
    m = re.search(r"([\d.]+)\s*µs|([\d.]+)\s*us", low)
    if m:
        val = m.group(1) or m.group(2)
        return float(val) * 1_000_000_000.0
    return None


def _hints_for_metric(metric: str) -> tuple[str, ...]:
    key = (metric or "").strip().lower()
    if not key:
        return ()
    return _METRIC_HINTS.get(key, (key,))


def _field_strings(row: dict, key: str) -> List[str]:
    val = row.get(key)
    out: List[str] = []
    if isinstance(val, str) and val.strip():
        out.append(val.strip())
    elif isinstance(val, list):
        for item in val:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                out.append(" ".join(str(v) for v in item.values() if v))
    return out


def _find_snippets_for_hints(row: dict, hints: tuple[str, ...], metric: str = "") -> List[str]:
    metric_key = (metric or "").lower()
    snippets: List[str] = []
    for key in _FIELD_PRIORITY:
        for text in _field_strings(row, key):
            for chunk in _split_perf_chunks(text) if key == "performances" else [text]:
                low = chunk.lower()
                if metric_key in ("response time",) and _parse_response_time_ps(chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric_key):
                        snippets.append(chunk)
                    continue
                if metric_key == "wavelength" and _parse_metric_value(metric_key, chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric_key):
                        snippets.append(chunk)
                    continue
                if metric_key in ("specific detectivity", "detectivity") and _parse_detectivity_jones(chunk) is not None:
                    if not _is_low_quality_snippet(chunk, metric_key):
                        snippets.append(chunk)
                    continue
                if not any(h and h in low for h in hints):
                    continue
                if metric_key and _is_low_quality_snippet(chunk, metric_key):
                    continue
                if metric_key and _parse_metric_value(metric_key, chunk) is None:
                    continue
                snippets.append(chunk)
    seen = set()
    deduped: List[str] = []
    for s in snippets:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped[:3]


def _parse_scientific_number(text: str) -> Optional[float]:
    m = re.search(r"([\d.]+)\s*[x×]\s*10\s*\^?\s*([+\-]?\d+)", text, re.I)
    if m:
        return float(m.group(1)) * (10 ** int(m.group(2)))
    m = re.search(r"([\d.]+)\s*[eE]\s*([+\-]?\d+)", text)
    if m:
        return float(m.group(1)) * (10 ** int(m.group(2)))
    m = re.search(r"([\d.]+)", text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _parse_metric_value(metric: str, text: str) -> Optional[float]:
    low = text.lower()
    key = (metric or "").lower()
    if key in ("specific detectivity", "detectivity"):
        return _parse_detectivity_jones(text)
    if key == "response time":
        return _parse_response_time_ps(text)
    if key == "dark current":
        m = re.search(r"([\d.]+)\s*na", low)
        if m:
            return float(m.group(1))
        m = re.search(r"([\d.]+)\s*µa|([\d.]+)\s*ua", low)
        if m:
            val = m.group(1) or m.group(2)
            return float(val) * 1000.0
        m = re.search(r"([\d.]+)\s*ma", low)
        if m:
            return float(m.group(1)) * 1_000_000.0
        return None
    if key == "wavelength":
        if not _wavelength_spectral_context(low):
            return None
        m = re.search(
            r"(?:um|µm),\s*([\d.]+).*(?:cutoff\s*)?wavelength",
            text,
            re.I,
        )
        if m:
            return float(m.group(1)) * 1000.0
        m = re.search(r"cutoff\s*wavelength.*?([\d.]+)\s*µm", low)
        if m:
            return float(m.group(1)) * 1000.0
        m = re.search(
            r"(?:wavelength|emission|peak|spectral)[^0-9]{0,40}([\d.]+)\s*nm",
            low,
            re.I,
        )
        if m:
            return float(m.group(1))
        m = re.search(r"([\d.]+)\s*nm\s+to\s+([\d.]+)\s*nm", low)
        if m:
            return float(m.group(1))
        m = re.search(r"nm,\s*([\d.]+).*wavelength", text, re.I)
        if m:
            return float(m.group(1))
        if re.search(r"\b1550\b", low) and _wavelength_spectral_context(low):
            return 1550.0
        return None
    if key == "temperature":
        if _is_low_quality_temperature_snippet(text):
            return None
        m = re.search(r"([\d.]+)\s*k", low)
        if m:
            return float(m.group(1))
        if re.search(r"\bat room temperature\b|room-temperature", low):
            return 300.0
        return None
    return _parse_scientific_number(text)


def _compare_to_target(obj: dict, snippets: List[str]) -> str:
    """meets_target | below_target | above_target | reported_unclear"""
    metric = (obj.get("metric") or "").lower()
    op = (obj.get("op") or "").strip()
    try:
        target = float(obj.get("value"))
    except (TypeError, ValueError):
        return "reported_unclear"

    values: List[float] = []
    for snip in snippets:
        val = _parse_metric_value(metric, snip)
        if val is not None:
            values.append(val)
    if not values:
        return "reported_unclear"

    best = max(values) if op in (">", "≥", ">=") else min(values)
    if op in (">", "≥", ">="):
        return "meets_target" if best >= target else "below_target"
    if op in ("<", "≤", "<="):
        return "meets_target" if best <= target else "above_target"
    if op == "=":
        tol = max(abs(target) * 0.08, 20.0)
        if abs(best - target) <= tol:
            return "meets_target"
        return "off_target"
    return "reported_unclear"


def _metric_counts_for_cover(vs: str) -> bool:
    """Only numeric comparisons count toward multi-cover."""
    return vs in _NUMERIC_VS


def evaluate_row_objective(row: dict, obj: dict) -> Dict[str, Any]:
    metric = str(obj.get("metric") or "")
    hints = _hints_for_metric(metric)
    snippets = _find_snippets_for_hints(row, hints, metric=metric)
    if not snippets:
        blob = _flatten_row_text(row)
        metric_low = metric.lower()
        if any(h and h in blob for h in hints):
            if metric_low == "wavelength" and not _wavelength_spectral_context(blob):
                pass
            elif metric_low == "temperature" and _is_low_quality_temperature_snippet(blob):
                pass
            else:
                return {
                    "vs_target": "mentioned_only",
                    "snippets": [],
                    "in_performance_fields": False,
                    "parsed_value": None,
                    "parsed_unit": None,
                }
        return {
            "vs_target": "not_reported",
            "snippets": [],
            "in_performance_fields": False,
            "parsed_value": None,
            "parsed_unit": None,
        }
    vs = _compare_to_target(obj, snippets)
    vs = _apply_device_metric_evidence_gate(row, obj, vs, snippets)
    parsed = _parse_metric_value(metric.lower(), snippets[0])
    unit = str(obj.get("unit") or "")
    in_perf = any(_snippet_in_fields(row, s, _PERFORMANCE_FIELDS) for s in snippets)
    return {
        "vs_target": vs,
        "snippets": snippets[:2],
        "in_performance_fields": in_perf,
        "parsed_value": parsed,
        "parsed_unit": unit,
        "evidence_tier": classify_evidence_tier(row, [obj]),
    }


def _row_score(row: dict) -> float:
    try:
        return float(row.get("semantic_score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _material_cluster_label(row: dict) -> str:
    mats = _field_strings(row, "materials")
    for m in mats:
        low = m.lower()
        if any(skip in low for skip in _DEVICE_MATERIAL_SKIP):
            continue
        head = m.split("|")[0].split(";")[0].strip()
        if head:
            return head[:48]
    if mats:
        return mats[0].split("|")[0].split(";")[0].strip()[:48] or "unknown"
    return "unknown"


def build_partial_match_report(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
    *,
    user_query: str = "",
    leaders_per_metric: int = 2,
    cluster_top_n: int = 4,
) -> Dict[str, Any]:
    """
    分指标匹配 Top 证据，并给出材料簇与多指标覆盖排名（供简报与深查候选）。
    """
    from kg.device_relevance import detect_application_domain, flatten_row_text, _has_pd_signal

    pd_domain = detect_application_domain(user_query) == "photodetector"
    objs = list(objectives or [])
    rows = list(evidence or [])
    if not rows:
        return {
            "per_metric": [],
            "best_multi_cover": [],
            "material_clusters": [],
            "no_single_system_meets_all": True,
            "any_partial_match": False,
        }

    per_metric: List[dict] = []
    any_partial = False

    for obj in objs:
        target = format_objective_target(obj)
        metric = obj.get("metric", "")
        ranked: List[dict] = []
        for row in rows:
            metric_key = (obj.get("metric") or "").lower()
            if pd_domain and metric_key == "temperature":
                if not _has_pd_signal(flatten_row_text(row)):
                    continue
            ev = evaluate_row_objective(row, obj)
            vs = ev["vs_target"]
            if vs not in _NUMERIC_VS:
                continue
            any_partial = True
            ranked.append(
                {
                    "doi": row.get("doi"),
                    "sys_id": row.get("sys_id"),
                    "semantic_score": _row_score(row),
                    "vs_target": vs,
                    "kg_snippets": ev.get("snippets") or [],
                    "parsed_value": ev.get("parsed_value"),
                    "parsed_unit": ev.get("parsed_unit"),
                    "cluster": _material_cluster_label(row),
                }
            )
        ranked.sort(
            key=lambda r: (
                0 if r["vs_target"] == "meets_target" else 1,
                0 if r["vs_target"] in ("below_target", "above_target", "off_target") else 2,
                -r["semantic_score"],
            )
        )
        per_metric.append(
            {
                "metric": metric,
                "target": target,
                "leaders": ranked[:leaders_per_metric],
            }
        )

    cover_rows: List[dict] = []
    for row in rows:
        covered: List[str] = []
        meets: List[str] = []
        for obj in objs:
            metric_key = (obj.get("metric") or "").lower()
            if pd_domain and metric_key == "temperature":
                if not _has_pd_signal(flatten_row_text(row)):
                    continue
            ev = evaluate_row_objective(row, obj)
            vs = ev["vs_target"]
            label = str(obj.get("metric") or "")
            if not _metric_counts_for_cover(vs):
                continue
            covered.append(label)
            if vs == "meets_target":
                meets.append(label)
        if not covered:
            continue
        cover_rows.append(
            {
                "doi": row.get("doi"),
                "sys_id": row.get("sys_id"),
                "semantic_score": _row_score(row),
                "metrics_touched": covered,
                "metrics_met": meets,
                "cover_count": len(covered),
                "meet_count": len(meets),
                "cluster": _material_cluster_label(row),
            }
        )
    cover_rows.sort(key=lambda r: (-r["meet_count"], -r["cover_count"], -r["semantic_score"]))

    cluster_map: Dict[str, dict] = {}
    for row in cover_rows:
        label = row["cluster"]
        bucket = cluster_map.setdefault(
            label,
            {"label": label, "members": [], "metrics_present": set()},
        )
        bucket["members"].append(
            {"doi": row["doi"], "sys_id": row["sys_id"], "cover_count": row["cover_count"]}
        )
        bucket["metrics_present"].update(row["metrics_touched"])
    clusters = sorted(
        cluster_map.values(),
        key=lambda c: (-len(c["metrics_present"]), -len(c["members"])),
    )[:cluster_top_n]
    for c in clusters:
        c["metrics_present"] = sorted(c["metrics_present"])
        c["members"] = c["members"][:3]

    all_met = any(r["meet_count"] == len(objs) for r in cover_rows) if objs else False
    any_meets = any(
        leader.get("vs_target") == "meets_target"
        for block in per_metric
        for leader in (block.get("leaders") or [])
    )
    any_partial = any((block.get("leaders") or []) for block in per_metric)

    return {
        "per_metric": per_metric,
        "best_multi_cover": cover_rows[:5],
        "material_clusters": clusters,
        "no_single_system_meets_all": not all_met,
        "any_meets_target": any_meets,
        "any_partial_match": any_partial,
    }


def pick_deep_fetch_candidates(
    evidence: Sequence[dict],
    objectives: Sequence[dict],
    partial_report: Dict[str, Any],
    *,
    deep_n: int = 3,
    user_query: str = "",
) -> List[dict]:
    """按分指标领先者与多指标覆盖度挑选深查候选；工程不可行路线降权。"""
    from kg.device_relevance import is_relevant_for_deep_fetch
    from kg.route_feasibility import row_engineering_penalty

    rows_by_key = {
        (str(r.get("doi") or ""), str(r.get("sys_id") or "")): r for r in evidence
    }
    picks: List[dict] = []
    seen: set[Tuple[str, str]] = set()

    def _add(doi: str, sys_id: str, reason: str, *, penalty: float = 0.0) -> None:
        key = (doi, sys_id)
        if not doi or not sys_id or key in seen or len(picks) >= deep_n:
            return
        row = rows_by_key.get(key)
        if row and user_query and not is_relevant_for_deep_fetch(row, user_query):
            return
        if row and penalty >= 1.5:
            return
        seen.add(key)
        picks.append(
            {
                "doi": doi,
                "sys_id": sys_id,
                "pick_reason": reason,
                "engineering_penalty": penalty,
            }
        )

    for row in partial_report.get("best_multi_cover") or []:
        key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
        full_row = rows_by_key.get(key) or {}
        pen, _ = row_engineering_penalty(full_row, objectives, user_query)
        _add(
            key[0],
            key[1],
            f"multi-cover ({row.get('cover_count', 0)} metrics touched)",
            penalty=pen,
        )

    for block in partial_report.get("per_metric") or []:
        metric = block.get("metric") or "metric"
        for leader in block.get("leaders") or []:
            if leader.get("vs_target") not in _NUMERIC_VS:
                continue
            key = (str(leader.get("doi") or ""), str(leader.get("sys_id") or ""))
            full_row = rows_by_key.get(key) or {}
            pen, notes = row_engineering_penalty(full_row, objectives, user_query)
            reason = f"leader for {metric} ({leader.get('vs_target')})"
            if notes:
                reason += f"; penalty={pen:.1f}"
            _add(key[0], key[1], reason, penalty=pen)

    if len(picks) < deep_n:
        ranked_fallback = []
        for row in evidence:
            pen, _ = row_engineering_penalty(row, objectives, user_query)
            ranked_fallback.append((pen, _row_score(row), row))
        ranked_fallback.sort(key=lambda x: (x[0], -x[1]))
        for pen, _, row in ranked_fallback:
            _add(
                str(row.get("doi") or ""),
                str(row.get("sys_id") or ""),
                "retrieval rank fallback",
                penalty=pen,
            )
            if len(picks) >= deep_n:
                break

    return picks[:deep_n]
