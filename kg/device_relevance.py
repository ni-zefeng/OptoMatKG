"""
器件/应用相关性过滤（主证据池 + 深查）。

在 photodetector 类查询中剔除气体传感器、催化等非光电探测体系，
避免「温度 multi-cover」等分指标逻辑把 SnO₂ 气体传感器拉进 Top-K。
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

_PD_POSITIVE = (
    "photodetector",
    "photo detector",
    "photodiode",
    "photo diode",
    "qwip",
    "qwIP",
    "pin photodiode",
    "avalanche photodiode",
    "apd",
    "photoconductive",
    "photoresponse",
    "photocurrent",
    "responsivity",
    "detectivity",
    "optical receiver",
    "ir detector",
    "infrared detector",
    "near-infrared",
    "光电探测器",
    "探测器",
)

_PD_BLOCK_ANY = (
    "gas sensor",
    "gas sensing",
    "gas-sensing",
    "chemiresist",
    "gas sensitivity",
    "towards ethanol",
    "towards methanol",
    "towards ammonia",
    "ethanol at",
    "methanol at",
    "ammonia at",
    "气体传感器",
    "气敏",
)

_PD_BLOCK_UNLESS_PD = (
    "heterojunction bipolar",
    " hbt",
    "hbt ",
    "bipolar transistor",
)

_DLTS_ONLY_MARKERS = (
    "dlts",
    "deep-level transient",
    "trap concentration",
    "ideality factor",
    "barrier height",
)


def _env_flag_enabled(name: str, *, default: str = "1") -> bool:
    v = (os.getenv(name) or default).strip().lower()
    return v not in ("0", "false", "no", "off")


def deep_fetch_device_filter_enabled() -> bool:
    return _env_flag_enabled("DEEP_FETCH_DEVICE_FILTER")


def evidence_pool_device_filter_enabled() -> bool:
    """主证据池 Top-K 过滤；默认与深查开关一致，可用 EVIDENCE_DEVICE_FILTER 单独关闭。"""
    if os.getenv("EVIDENCE_DEVICE_FILTER") is not None:
        return _env_flag_enabled("EVIDENCE_DEVICE_FILTER")
    return deep_fetch_device_filter_enabled()


def detect_application_domain(user_query: str) -> str:
    q = (user_query or "").lower()
    if any(
        tok in q
        for tok in (
            "photodetector",
            "photo detector",
            "photodiode",
            "探测器",
            "光电探测器",
            "d*",
            "detectivity",
            "1550",
            "responsivity",
        )
    ):
        return "photodetector"
    if any(tok in q for tok in ("gas sensor", "gas sensing", "气敏", "气体传感器")):
        return "gas_sensor"
    return "generic"


def _field_text(row: dict, key: str) -> str:
    val = row.get(key)
    parts: List[str] = []
    if isinstance(val, str):
        parts.append(val)
    elif isinstance(val, list):
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.extend(str(v) for v in item.values() if v)
    return " ".join(parts)


def flatten_row_text(row: dict) -> str:
    chunks = [
        _field_text(row, "device_name"),
        _field_text(row, "system_name"),
        _field_text(row, "materials"),
        _field_text(row, "processes"),
        _field_text(row, "performances"),
        _field_text(row, "characterizations"),
        _field_text(row, "material_properties"),
    ]
    return " ".join(c for c in chunks if c).lower()


def _has_pd_signal(text: str) -> bool:
    low = text.lower()
    return any(tok.lower() in low for tok in _PD_POSITIVE)


def _photodetector_hard_block(
    text: str, name: str, qlow: str
) -> Optional[Dict[str, object]]:
    """在通用 PD 加分之前执行的硬拦截规则。"""
    if "1550" in qlow or "1310" in qlow:
        if re.search(r"\bzno\b", text) and not re.search(r"1550|1310|ingaas|inp", text):
            if "photodetector" in name or "photodetector" in text or "uv" in text:
                return {
                    "relevant": False,
                    "score": -1.2,
                    "reason": "blocked: ZnO UV photodetector for telecom wavelength query",
                }

    for tok in _PD_BLOCK_ANY:
        if tok in text:
            return {
                "relevant": False,
                "score": -2.0,
                "reason": f"blocked: {tok}",
            }

    if re.search(r"sn[o]?2", text) and (
        "ethanol" in text or "gas sensor" in text or "sensitivity" in text
    ):
        return {"relevant": False, "score": -2.0, "reason": "blocked: SnO2 gas sensing"}

    for tok in _PD_BLOCK_UNLESS_PD:
        if tok in text:
            return {"relevant": False, "score": -1.5, "reason": f"blocked: {tok}"}

    if any(m in text for m in _DLTS_ONLY_MARKERS):
        if not _has_pd_signal(text):
            return {
                "relevant": False,
                "score": -1.5,
                "reason": "blocked: DLTS/Schottky characterization without PD metrics",
            }

    if re.search(r"\bsec\b|, sec,", text) and "sensitivity" in text:
        return {"relevant": False, "score": -1.0, "reason": "blocked: seconds-scale gas sensitivity"}

    if ("1550" in qlow or "photodetector" in qlow) and re.search(
        r"\b(mos|fet|mosfet)\b", name
    ):
        if not _has_pd_signal(text):
            return {
                "relevant": False,
                "score": -1.0,
                "reason": "blocked: MOS/FET without photodetector metrics",
            }

    if "1550" in qlow or "1310" in qlow:
        if re.search(r"\bgaas\b", text) and not re.search(
            r"ingaas|inp|inasb|ingaasp|1550|1\.55", text
        ):
            if re.search(r"1300|1\.3\s*(?:µm|um)", text) or (
                "photodetector" in name and "gaas" in text
            ):
                return {
                    "relevant": False,
                    "score": -1.3,
                    "reason": "blocked: GaAs off-band for telecom wavelength query",
                }

    return None


def assess_device_relevance(row: dict, user_query: str) -> Dict[str, object]:
    """
    返回 {relevant: bool, score: float, reason: str}。
    score 越高越适合 deep-fetch（仅在同领域候选内排序）。
    """
    domain = detect_application_domain(user_query)
    text = flatten_row_text(row)
    name = (
        f"{row.get('device_name') or ''} {row.get('system_name') or ''}".lower()
    )

    if domain != "photodetector":
        return {"relevant": True, "score": 1.0, "reason": "no domain filter"}

    qlow = (user_query or "").lower()
    blocked = _photodetector_hard_block(text, name, qlow)
    if blocked is not None:
        return blocked

    if _has_pd_signal(name) or _has_pd_signal(text):
        boost = 2.0 if _has_pd_signal(name) else 1.2
        return {"relevant": True, "score": boost, "reason": "photodetector signals"}

    if any(tok in text for tok in ("infrared", "ingaas", "inp", "qw")):
        return {"relevant": True, "score": 0.8, "reason": "weak IR/optical material match"}

    return {"relevant": True, "score": 0.3, "reason": "unclassified (kept)"}


def is_relevant_for_deep_fetch(row: dict, user_query: str) -> bool:
    if not deep_fetch_device_filter_enabled():
        return True
    return bool(assess_device_relevance(row, user_query).get("relevant"))


def is_relevant_for_evidence_pool(row: dict, user_query: str) -> bool:
    if not evidence_pool_device_filter_enabled():
        return True
    return bool(assess_device_relevance(row, user_query).get("relevant"))


def filter_evidence_pool(
    rows: Sequence[dict],
    user_query: str,
    *,
    lang: str = "en",
) -> tuple[List[dict], List[str]]:
    """
    过滤主证据池；若全部被剔除则保留原池并记录 bypass，避免空结果。
    """
    if not evidence_pool_device_filter_enabled() or not rows:
        return list(rows), []

    kept: List[dict] = []
    notes: List[str] = []
    for row in rows:
        verdict = assess_device_relevance(row, user_query)
        if verdict.get("relevant"):
            kept.append(row)
            continue
        sid = row.get("sys_id") or row.get("doi") or "?"
        reason = verdict.get("reason") or "blocked"
        notes.append(
            f"Excluded `{sid}` ({reason})"
            if lang == "en"
            else f"已排除 `{sid}`（{reason}）"
        )

    if not kept:
        notes.append(
            "device_filter_bypassed: all rows blocked; keeping original pool"
            if lang == "en"
            else "器件过滤已全部剔除，保留原证据池"
        )
        return list(rows), notes
    return kept, notes


def _row_key(row: dict) -> Tuple[str, str]:
    return str(row.get("doi") or ""), str(row.get("sys_id") or "")


def filter_deep_fetch_selections(
    selections: Sequence[dict],
    evidence: Sequence[dict],
    user_query: str,
    *,
    deep_n: int,
    lang: str = "en",
) -> tuple[List[dict], List[str]]:
    """
    过滤深查 selections；不足 deep_n 时从 evidence 按相关性回填。
    返回 (filtered_selections, exclusion_notes)。
    """
    if not deep_fetch_device_filter_enabled():
        return list(selections)[:deep_n], []

    index = {_row_key(r): r for r in evidence}
    kept: List[dict] = []
    excluded: List[str] = []
    seen: set[Tuple[str, str]] = set()

    def _try_add(sel: dict) -> None:
        key = (str(sel.get("doi") or ""), str(sel.get("sys_id") or ""))
        if not key[0] or key in seen or len(kept) >= deep_n:
            return
        row = index.get(key, sel)
        verdict = assess_device_relevance(row, user_query)
        if not verdict.get("relevant"):
            note = (
                f"Excluded `{key[1]}` ({verdict.get('reason')})"
                if lang == "en"
                else f"已排除 `{key[1]}`（{verdict.get('reason')}）"
            )
            excluded.append(note)
            return
        seen.add(key)
        kept.append(sel)

    for sel in selections:
        _try_add(sel)

    if len(kept) < deep_n:
        ranked = sorted(
            evidence,
            key=lambda r: (
                -float(assess_device_relevance(r, user_query).get("score") or 0),
                -float(r.get("semantic_score") or 0),
            ),
            reverse=False,
        )
        for row in ranked:
            if len(kept) >= deep_n:
                break
            key = _row_key(row)
            if key in seen or not key[0]:
                continue
            if not is_relevant_for_deep_fetch(row, user_query):
                continue
            kept.append(
                {
                    "rank": len(kept) + 1,
                    "doi": row.get("doi"),
                    "sys_id": row.get("sys_id"),
                    "relevance_score": 60,
                    "metrics_covered": [],
                    "metrics_missing": [],
                    "critical_gaps": [],
                    "rationale": (
                        "Backfill after device-relevance filter"
                        if lang == "en"
                        else "器件相关性过滤后回填"
                    ),
                }
            )
            seen.add(key)

    for i, sel in enumerate(kept, start=1):
        sel["rank"] = i
    return kept[:deep_n], excluded
