"""GA 设计空间预设（JSON 可加载）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from ga.bandgap_proxy import gesn_strained_bandgap_model

_PRESETS_DIR = Path(__file__).resolve().parent / "presets"


def gesn_strained_1550nm_design_space(
    *,
    strain_coeff: float = -0.08,
    bulk_offset_ev: float = 0.0,
) -> dict:
    """
    GeSn + 双轴应变设计空间（1550 nm 光电探测器筛查）。

    变量：
      x_sn: Sn 摩尔分数
      eps_biaxial_percent: 双轴应变（%），负值=压缩（Ge 衬底典型）
    """
    return {
        "composition_mode": "vegard_binary",
        "vegard_endmembers": [
            {"formula": "Ge", "band_gap_ev": 0.66},
            {"formula": "Sn", "band_gap_ev": 0.0},
        ],
        "variables": [
            {
                "name": "x_sn",
                "kind": "continuous",
                "low": 0.15,
                "high": 0.28,
                "unit": "fraction",
                "description": "Sn fraction in Ge1-xSnx absorber",
            },
            {
                "name": "eps_biaxial_percent",
                "kind": "continuous",
                "low": -3.5,
                "high": -0.2,
                "unit": "%",
                "description": "Biaxial strain; negative = compressive on Ge substrate",
            },
        ],
        "material_pool": ["Ge", "Sn"],
        "process_choices": ["MBE"],
        "bandgap_model": gesn_strained_bandgap_model(
            strain_coeff=strain_coeff,
            bulk_offset_ev=bulk_offset_ev,
        ),
        "metadata": {
            "system": "GeSn",
            "substrate": "Ge",
            "target_wavelength_nm": 1550,
            "preset": "gesn_strained_1550nm",
        },
    }


def gesn_waveguide_pd_design_space(
    *,
    x_sn_center: float = 0.20,
    strain_center: float = -3.0,
) -> dict:
    """
    GeSn 波导 PIN 探测器：材料 + 器件结构联合设计空间。
    锚定成分/应变在已优化解附近（默认 ~Ge0.8Sn0.2, ~-3% strain）。
    """
    x_lo = max(0.15, x_sn_center - 0.04)
    x_hi = min(0.28, x_sn_center + 0.04)
    eps_lo = max(-4.0, strain_center - 1.0)
    eps_hi = min(-0.5, strain_center + 1.0)

    base = gesn_strained_1550nm_design_space()
    base["variables"] = [
        {
            "name": "x_sn",
            "kind": "continuous",
            "low": x_lo,
            "high": x_hi,
            "unit": "fraction",
            "description": "Sn fraction in Ge1-xSnx absorber",
        },
        {
            "name": "eps_biaxial_percent",
            "kind": "continuous",
            "low": eps_lo,
            "high": eps_hi,
            "unit": "%",
            "description": "Biaxial compressive strain on Ge substrate",
        },
        {
            "name": "W_depl_nm",
            "kind": "continuous",
            "low": 80.0,
            "high": 280.0,
            "unit": "nm",
            "description": "Depletion width (speed vs absorption trade-off)",
        },
        {
            "name": "L_wg_um",
            "kind": "continuous",
            "low": 100.0,
            "high": 500.0,
            "unit": "um",
            "description": "Waveguide absorption length",
        },
        {
            "name": "A_active_um2",
            "kind": "continuous",
            "low": 5.0,
            "high": 200.0,
            "unit": "um^2",
            "description": "Active area (dark current scaling)",
        },
    ]
    meta = dict(base.get("metadata") or {})
    meta.update(
        {
            "preset": "gesn_waveguide_pd",
            "device_mode": "waveguide_pd",
            "structure": "waveguide_PIN",
            "anchor_x_sn": x_sn_center,
            "anchor_strain_percent": strain_center,
            "device_proxy_defaults": {
                "alpha0_cm": 3000.0,
                "J0_nA_per_um2": 2.0,
            },
            "proxy_note": "Order-of-magnitude; calibrate with TCAD/literature",
        }
    )
    base["metadata"] = meta
    return base


def load_preset(name: str) -> Dict[str, Any]:
    path = _PRESETS_DIR / f"{name}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if name == "gesn_strained_1550nm":
        return gesn_strained_1550nm_design_space()
    if name == "gesn_waveguide_pd":
        return gesn_waveguide_pd_design_space()
    raise FileNotFoundError(f"Unknown GA preset: {name}")
