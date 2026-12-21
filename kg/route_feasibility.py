"""
器件路线物理可行性：在 KG 审计排序之外，对 QD / MWIR QDIP / PL-only 等降权。

兼容性规则仅禁止「同栈异质集成」，不禁止 GeSn 或商用 III-V 作为独立工程路线。
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from kg.device_relevance import detect_application_domain, flatten_row_text

_QD_MARKERS = (
    "quantum dot",
    "quantum dots",
    "qdot",
    "qdip",
    "self-assembled",
    "stranski",
)
_MWIR_MARKERS = (
    "mid-infrared",
    "mid infrared",
    "mwir",
    "long-wave",
    "lwir",
    "10 µm",
    "10 um",
    "5 µm",
)
_PL_ONLY_MARKERS = ("photoluminescence", "pl peak", "pl emission", "pl spectrum")
_SLOW_HETERO_MARKERS = (
    "mxene",
    "graphene",
    "heterojunction",
    "schottky",
    "2d",
    "mos2",
    "wse2",
)


def _target_response_time_ps(objectives: Sequence[dict]) -> Optional[float]:
    for obj in objectives or []:
        if str(obj.get("metric") or "").lower() != "response time":
            continue
        try:
            val = float(obj.get("value"))
        except (TypeError, ValueError):
            continue
        unit = str(obj.get("unit") or "").lower()
        if "ms" in unit:
            return val * 1e9
        if "ns" in unit:
            return val * 1e3
        return val
    return None


def _target_wavelength_nm(objectives: Sequence[dict], user_query: str = "") -> Optional[float]:
    for obj in objectives or []:
        if str(obj.get("metric") or "").lower() == "wavelength":
            try:
                return float(obj.get("value"))
            except (TypeError, ValueError):
                pass
    m = re.search(r"1550|1310|1\.55\s*µm", user_query or "", re.I)
    if m:
        return 1550.0 if "1550" in m.group(0) or "1.55" in m.group(0) else 1310.0
    return None


def row_blob(row: dict) -> str:
    return flatten_row_text(row).lower()


def is_quantum_dot_system(row: dict) -> bool:
    blob = row_blob(row)
    return any(tok in blob for tok in _QD_MARKERS)


def is_mwir_qdip_system(row: dict) -> bool:
    blob = row_blob(row)
    return "qdip" in blob and any(tok in blob for tok in _MWIR_MARKERS)


def is_pl_only_photodetector_claim(row: dict) -> bool:
    perfs = row.get("performances") or []
    if perfs:
        return False
    blob = row_blob(row)
    return any(m in blob for m in _PL_ONLY_MARKERS)


def is_slow_heterojunction_system(row: dict) -> bool:
    blob = row_blob(row)
    return any(tok in blob for tok in _SLOW_HETERO_MARKERS)


def is_qdip_for_swir_mismatch(row: dict, wl_tgt: Optional[float]) -> bool:
    blob = row_blob(row)
    if "qdip" not in blob:
        return False
    if wl_tgt and wl_tgt < 2000:
        return True
    return is_mwir_qdip_system(row)


def row_engineering_penalty(
    row: dict,
    objectives: Sequence[dict],
    user_query: str = "",
) -> Tuple[float, List[str]]:
    """
    越大越不适合作为「流片首选」。0 = 无额外惩罚。
    返回 (penalty, reasons)。
    """
    penalty = 0.0
    reasons: List[str] = []
    domain = detect_application_domain(user_query)
    if domain != "photodetector":
        return penalty, reasons

    tau_tgt = _target_response_time_ps(objectives)
    wl_tgt = _target_wavelength_nm(objectives, user_query)

    if is_quantum_dot_system(row):
        if tau_tgt is not None and tau_tgt < 200.0:
            penalty += 2.5
            reasons.append(f"QD unlikely for response time < {tau_tgt:.0f} ps (ns–µs typical)")
        else:
            penalty += 0.5
            reasons.append("QD route: verify speed vs target")

    if is_qdip_for_swir_mismatch(row, wl_tgt):
        penalty += 3.5
        reasons.append(
            "QDIP/MWIR leader ≠ 1550 nm; D* does not transfer when rescaling QD to SWIR"
        )
    elif is_mwir_qdip_system(row) and wl_tgt and wl_tgt < 2000:
        penalty += 3.0
        reasons.append("MWIR QDIP ≠ 1550 nm without QD redesign")

    if is_pl_only_photodetector_claim(row):
        penalty += 1.5
        reasons.append("PL only — not characterized as photodetector")

    blob = row_blob(row)
    if is_slow_heterojunction_system(row):
        if tau_tgt is not None and tau_tgt < 500.0:
            penalty += 2.5
            reasons.append(
                "MXene/graphene/2D heterojunction: µs–ms response typical; not <50 ps class"
            )

    if wl_tgt and wl_tgt < 2000:
        if "perovskite" in blob and tau_tgt and tau_tgt < 500.0:
            penalty += 2.0
            reasons.append("Perovskite PD typically ms-scale; incompatible with ps target")

    return penalty, reasons


def should_demote_for_engineering_priority(
    row: dict,
    objectives: Sequence[dict],
    user_query: str = "",
    *,
    threshold: float = 1.0,
) -> Tuple[bool, List[str]]:
    pen, reasons = row_engineering_penalty(row, objectives, user_query)
    return pen >= threshold, reasons
