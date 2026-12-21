"""
可配置带隙代理模型（Vegard、应变修正等），供 GA 适应度与设计空间解码共用。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def resolve_bandgap_model(space: Any) -> dict:
    """从 design_space.bandgap_model 或 metadata 读取配置。"""
    if getattr(space, "bandgap_model", None):
        return dict(space.bandgap_model)
    meta = space.metadata or {}
    if meta.get("bandgap_model"):
        return dict(meta["bandgap_model"])
    return {"type": "vegard_binary"}


def vegard_binary_gap(x: float, endmembers: List[dict]) -> float:
    x = max(0.0, min(1.0, float(x)))
    if len(endmembers) < 2:
        return 0.0
    eg_a = float(endmembers[0].get("band_gap_ev") or 0.0)
    eg_b = float(endmembers[1].get("band_gap_ev") or 0.0)
    return (1.0 - x) * eg_a + x * eg_b


def _pick_variable(
    decoded_vars: dict,
    space: Any,
    *,
    name_hint: str,
    fallbacks: tuple[str, ...] = (),
) -> Optional[float]:
    if name_hint and name_hint in decoded_vars:
        return float(decoded_vars[name_hint])
    for key in fallbacks:
        if key in decoded_vars:
            return float(decoded_vars[key])
    # 组成模式：第一个变量通常为合金分数
    if space.variables:
        return float(decoded_vars.get(space.variables[0].name, 0.0))
    return None


def _strain_shift_ev(strain_percent: float, model: dict) -> float:
    """
    线性应变修正：Eg += coeff * strain_percent。
    strain_percent < 0 表示双轴压缩；coeff < 0 时压缩增大带隙。
    """
    coeff = float(model.get("strain_to_eg_ev_per_percent", -0.08))
    return coeff * float(strain_percent)


def compute_bandgap_proxy(
    decoded_vars: dict,
    space: Any,
) -> dict:
    """
    根据 design_space 配置计算带隙代理。

    返回字段：
      band_gap_bulk_ev, band_gap_strain_shift_ev, band_gap_proxy_ev
    """
    model = resolve_bandgap_model(space)
    model_type = str(model.get("type") or "vegard_binary").lower()
    clamp_min = float(model.get("clamp_min_ev", 0.0))
    clamp_max = float(model.get("clamp_max_ev", 3.0))

    bulk = None
    strain_shift = 0.0
    alloy_x = None
    strain_percent = 0.0

    if model_type in ("vegard_binary", "strained_vegard", "strained_vegard_binary"):
        alloy_name = str(model.get("alloy_variable") or "")
        alloy_x = _pick_variable(
            decoded_vars,
            space,
            name_hint=alloy_name,
            fallbacks=("x_sn", "x", "alloy_fraction"),
        )
        if alloy_x is not None:
            bulk = vegard_binary_gap(alloy_x, space.vegard_endmembers)

    if model_type in ("strained_vegard", "strained_vegard_binary"):
        strain_name = str(model.get("strain_variable") or "eps_biaxial_percent")
        raw = _pick_variable(
            decoded_vars,
            space,
            name_hint=strain_name,
            fallbacks=("eps_biaxial_percent", "strain_percent", "eps"),
        )
        strain_percent = float(raw or 0.0)
        strain_shift = _strain_shift_ev(strain_percent, model)

    bulk_offset = float(model.get("bulk_offset_ev", 0.0))
    if bulk is not None:
        bulk = bulk + bulk_offset

    proxy = None
    if bulk is not None:
        proxy = max(clamp_min, min(clamp_max, bulk + strain_shift))

    return {
        "band_gap_bulk_ev": bulk,
        "band_gap_strain_shift_ev": strain_shift,
        "band_gap_proxy_ev": proxy,
        "alloy_fraction": alloy_x,
        "strain_percent": strain_percent,
        "bandgap_model_type": model_type,
    }


def format_formula_label(
    space: Any,
    decoded_vars: dict,
    bg: dict,
) -> str:
    """生成带应变信息的可读标签。"""
    model = resolve_bandgap_model(space)
    if space.composition_mode == "vegard_binary" and len(space.vegard_endmembers) >= 2:
        x = bg.get("alloy_fraction")
        if x is None:
            return ", ".join(f"{k}={v}" for k, v in decoded_vars.items())
        a = space.vegard_endmembers[0].get("formula", "A")
        b = space.vegard_endmembers[1].get("formula", "B")
        eg_a = float(space.vegard_endmembers[0].get("band_gap_ev") or 0)
        eg_b = float(space.vegard_endmembers[1].get("band_gap_ev") or 0)
        bulk = bg.get("band_gap_bulk_ev")
        proxy = bg.get("band_gap_proxy_ev")
        strain = bg.get("strain_percent", 0.0)
        parts = [
            f"binary alloy x={float(x):.3f} between {a} (Eg={eg_a}) and {b} (Eg={eg_b})",
        ]
        if model.get("type", "").startswith("strained"):
            parts.append(f"biaxial strain={float(strain):.2f}%")
            parts.append(f"Eg_bulk≈{bulk:.3f} eV" if bulk is not None else "Eg_bulk=n/a")
            parts.append(f"Eg_proxy≈{proxy:.3f} eV" if proxy is not None else "Eg_proxy=n/a")
        else:
            parts.append(f"Vegard Eg≈{proxy:.3f} eV" if proxy is not None else "")
        return "; ".join(parts)
    return ", ".join(f"{k}={v}" for k, v in decoded_vars.items())


def gesn_strained_bandgap_model(
    *,
    strain_coeff: float = -0.08,
    bulk_offset_ev: float = 0.0,
) -> dict:
    """GeSn 在 Ge 衬底上的默认应变带隙模型（筛查用，系数可经 DFT 标定）。"""
    return {
        "type": "strained_vegard",
        "alloy_variable": "x_sn",
        "strain_variable": "eps_biaxial_percent",
        "strain_to_eg_ev_per_percent": strain_coeff,
        "bulk_offset_ev": bulk_offset_ev,
        "clamp_min_ev": 0.0,
        "clamp_max_ev": 2.5,
        "note": "compressive strain (negative %) increases Eg when coeff < 0",
    }
