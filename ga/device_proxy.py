"""
波导型光电探测器器件代理（量级模型，需文献/TCAD 标定）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

_Q = 1.602176634e-19


def gesn_absorption_coefficient_cm(
    x_sn: float,
    strain_percent: float = 0.0,
    *,
    alpha0: float = 3000.0,
) -> float:
    """1550 nm 附近 GeSn 吸收系数粗估 (cm⁻¹)。"""
    x = max(0.0, min(0.35, float(x_sn)))
    eps = float(strain_percent)
    return alpha0 * (1.0 + 1.1 * x) * (1.0 + 0.015 * abs(eps))


def absorption_efficiency(alpha_cm: float, length_um: float) -> float:
    L_cm = max(0.0, float(length_um)) * 1e-4
    a = max(0.0, float(alpha_cm))
    return 1.0 - math.exp(-a * L_cm)


def transit_time_ps(
    depletion_nm: float,
    v_sat_cm_s: float = 1.0e7,
) -> float:
    W_cm = max(1.0, float(depletion_nm)) * 1e-7
    v = max(1e5, float(v_sat_cm_s))
    return W_cm / v * 1e12


def rc_time_ps(area_um2: float, depletion_nm: float) -> float:
    """极简 RC 代理（未含波导电容细节）。"""
    A = max(1.0, float(area_um2))
    W = max(1.0, float(depletion_nm))
    C_fF = 0.08 * A + 0.5 * W  # 粗估
    R_ohm = 50.0
    return R_ohm * C_fF * 1e-3  # ps


def total_response_time_ps(
    depletion_nm: float,
    area_um2: float,
    *,
    v_sat_cm_s: float = 1.0e7,
) -> float:
    t_tr = transit_time_ps(depletion_nm, v_sat_cm_s=v_sat_cm_s)
    t_rc = rc_time_ps(area_um2, depletion_nm)
    return math.sqrt(t_tr * t_tr + t_rc * t_rc)


def dark_current_nA(
    area_um2: float,
    *,
    J0_nA_per_um2: float = 2.0,
    perimeter_factor: float = 0.15,
) -> float:
    """GeSn 失配体系默认偏大；系数应经文献标定。"""
    A = max(0.1, float(area_um2))
    bulk = J0_nA_per_um2 * A
    edge = perimeter_factor * math.sqrt(A) * J0_nA_per_um2
    return bulk + edge


def responsivity_A_per_W(
    eta_abs: float,
    wavelength_nm: float = 1550.0,
    *,
    iq_efficiency: float = 0.7,
) -> float:
    lam_m = max(400.0, float(wavelength_nm)) * 1e-9
    eta = max(0.0, min(1.0, float(eta_abs) * iq_efficiency))
    return eta * _Q * lam_m / (6.62607015e-34 * 299792458.0)


def detectivity_jones(
    responsivity_A_W: float,
    area_um2: float,
    dark_current_nA_val: float,
) -> float:
    A_m2 = max(1e-14, float(area_um2) * 1e-12)
    Id = max(1e-15, float(dark_current_nA_val) * 1e-9)
    R = max(0.0, float(responsivity_A_W))
    return R * math.sqrt(A_m2) / math.sqrt(2.0 * _Q * Id)


def compute_waveguide_pd_proxies(
    variables: Dict[str, Any],
    *,
    wavelength_nm: float = 1550.0,
    gesn_defaults: Optional[dict] = None,
) -> Dict[str, Optional[float]]:
    """从设计变量解码器件代理指标。"""
    cfg = gesn_defaults or {}
    x_sn = float(variables.get("x_sn", variables.get("x", 0.2)))
    strain = float(variables.get("eps_biaxial_percent", variables.get("strain_percent", -2.5)))
    W = float(variables.get("W_depl_nm", 150.0))
    L = float(variables.get("L_wg_um", 300.0))
    A = float(variables.get("A_active_um2", 25.0))

    alpha = gesn_absorption_coefficient_cm(
        x_sn,
        strain,
        alpha0=float(cfg.get("alpha0_cm", 3000.0)),
    )
    eta = absorption_efficiency(alpha, L)
    tau = total_response_time_ps(W, A)
    Id = dark_current_nA(
        A,
        J0_nA_per_um2=float(cfg.get("J0_nA_per_um2", 2.0)),
    )
    R = responsivity_A_per_W(eta, wavelength_nm=wavelength_nm)
    Dstar = detectivity_jones(R, A, Id)

    return {
        "alpha_cm": alpha,
        "absorption_efficiency": eta,
        "response_time_ps": tau,
        "dark_current_nA": Id,
        "responsivity_A_W": R,
        "detectivity_Jones": Dstar,
        "W_depl_nm": W,
        "L_wg_um": L,
        "A_active_um2": A,
    }


def targets_from_objectives(objectives: Sequence[dict]) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "wavelength_nm": None,
        "response_time_ps": None,
        "dark_current_nA": None,
        "detectivity_Jones": None,
    }
    for obj in objectives or []:
        metric = str(obj.get("metric") or "").lower()
        try:
            val = float(obj.get("value"))
        except (TypeError, ValueError):
            continue
        unit = str(obj.get("unit") or "").lower()
        if metric == "wavelength":
            out["wavelength_nm"] = val
        elif metric == "response time":
            if "ms" in unit:
                val *= 1e9
            elif "ns" in unit:
                val *= 1e3
            out["response_time_ps"] = val
        elif metric == "dark current":
            if "ua" in unit or "µa" in unit:
                val *= 1000.0
            elif "a" in unit and "na" not in unit and "pa" not in unit:
                val *= 1e9
            out["dark_current_nA"] = val
        elif metric in ("specific detectivity", "detectivity"):
            out["detectivity_Jones"] = val
    return out


def design_meets_device_targets(
    proxies: Dict[str, Optional[float]],
    targets: Dict[str, Optional[float]],
) -> Dict[str, bool]:
    checks: Dict[str, bool] = {}
    tau = proxies.get("response_time_ps")
    t_tgt = targets.get("response_time_ps")
    if t_tgt is not None and tau is not None:
        checks["response_time"] = tau <= t_tgt

    Id = proxies.get("dark_current_nA")
    i_tgt = targets.get("dark_current_nA")
    if i_tgt is not None and Id is not None:
        checks["dark_current"] = Id <= i_tgt

    Ds = proxies.get("detectivity_Jones")
    d_tgt = targets.get("detectivity_Jones")
    if d_tgt is not None and Ds is not None:
        checks["detectivity"] = Ds >= d_tgt
    return checks
