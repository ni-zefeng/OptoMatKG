"""
物理可行性门控：波长/带隙粗筛，用于证据排序与 hypothesis 过滤。
与器件无关：由 objectives 中的波长推导光子能量，再判断材料是否可能作吸收层。
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from kg.material_universe import target_wavelength_nm

# 室温近似带隙 (eV)；合金/可调材料用 None 表示需结合成分判断
_MATERIAL_GAP_EV: dict[str, Optional[float]] = {
    "ge": 0.66,
    "sn": 0.0,
    "gesn": None,
    "gesisn": None,
    "gesisi": None,
    "si": 1.12,
    "ingaas": 0.35,
    "gainas": 0.35,
    "gainsb": 0.50,
    "inas": 0.35,
    "inp": 1.35,
    "gaas": 1.42,
    "algaas": 1.80,
    "alas": 2.16,
    "gaasbi": 0.83,
    "gan": 3.4,
    "zno": 3.3,
    "sic": 3.0,
    "wse2": 1.60,
    "mos2": 1.80,
    "insb": 0.17,
    "hgcdte": None,
}

_IR_ABSORBER_TOKENS = (
    "gesn",
    "ge1-xsn",
    "ingaas",
    "gainas",
    "inas",
    "insb",
    "inassb",
    "hgcdte",
    "wse2",
    "mos2",
    "ge si",
)

_WIDE_GAP_ONLY_TOKENS = (
    "gaas",
    "algaas",
    "alas",
    "gan",
    "zno",
    "sic",
    "gaasbi",
    "lt-gaas",
)


def _normalize_material_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def photon_energy_ev(wl_nm: float) -> float:
    return 1240.0 / max(float(wl_nm), 1.0)


def material_bandgap_ev(material: str) -> Optional[float]:
    key = _normalize_material_token(material)
    if not key:
        return None
    if key in _MATERIAL_GAP_EV:
        return _MATERIAL_GAP_EV[key]
    for k, v in _MATERIAL_GAP_EV.items():
        if k in key or key in k:
            return v
    if "gesn" in key or ("ge" in key and "sn" in key):
        return None
    return None


def is_tunable_alloy(material: str) -> bool:
    key = _normalize_material_token(material)
    if not key:
        return False
    if material_bandgap_ev(material) is None:
        return True
    return any(tok in key for tok in ("gesn", "gesisi", "hgcdte", "ingaas", "gainsb"))


def material_absorber_feasible(material: str, wl_nm: float) -> Tuple[bool, str]:
    """材料作为吸收层在 wl_nm 是否物理上可能（粗筛）。"""
    if wl_nm <= 0:
        return True, ""
    if is_tunable_alloy(material):
        return True, "tunable_alloy"
    eg = material_bandgap_ev(material)
    if eg is None:
        return True, "unknown_gap"
    e_ph = photon_energy_ev(wl_nm)
    # 吸收需 Eg ≤ 光子能量 × 容差
    if eg <= e_ph * 1.12 + 0.08:
        return True, "gap_ok"
    return False, f"Eg≈{eg:.2f} eV > photon {e_ph:.2f} eV @ {wl_nm:.0f} nm"


def _row_material_strings(row: dict) -> List[str]:
    mats: List[str] = []
    for m in row.get("materials") or []:
        if isinstance(m, str) and m.strip():
            mats.append(m.strip())
    return mats


def row_passes_physics_gate(
    row: dict,
    objectives: Sequence[dict],
    user_query: str = "",
) -> Tuple[bool, str]:
    wl = target_wavelength_nm(objectives, user_query)
    if wl is None or wl < 1400:
        return True, ""

    blob = " ".join(_row_material_strings(row)).lower()
    if any(tok.replace(" ", "") in blob.replace(" ", "") for tok in _IR_ABSORBER_TOKENS):
        return True, "ir_absorber_present"

    mats = _row_material_strings(row)
    if not mats:
        return True, "no_materials"

    feasible = [material_absorber_feasible(m, wl) for m in mats[:4]]
    if any(ok for ok, _ in feasible):
        return True, "at_least_one_feasible"

    only_wide = all(
        any(w in _normalize_material_token(m) for w in _WIDE_GAP_ONLY_TOKENS)
        for m in mats[:3]
    )
    if only_wide:
        reasons = "; ".join(r for _, r in feasible[:2])
        return False, f"wide_gap_only @ {wl} nm ({reasons})"
    return True, "uncertain"


def filter_rows_physics(
    rows: Sequence[dict],
    objectives: Sequence[dict],
    user_query: str = "",
) -> Tuple[List[dict], List[str]]:
    kept: List[dict] = []
    notes: List[str] = []
    for row in rows:
        ok, reason = row_passes_physics_gate(row, objectives, user_query)
        if ok:
            kept.append(row)
        else:
            notes.append(
                f"{row.get('doi')}/{row.get('sys_id')}: {reason}"
            )
    return kept, notes
