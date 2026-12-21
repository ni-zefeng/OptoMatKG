"""
器件级 GA 适应度：在材料带隙之外加入 PD 代理指标（波导 PIN）。
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence

from ga.bandgap_proxy import compute_bandgap_proxy
from ga.design_space import DesignSpace
from ga.device_proxy import (
    compute_waveguide_pd_proxies,
    design_meets_device_targets,
    targets_from_objectives,
)
from ga.fitness import (
    FitnessConfig,
    MaterialDesignFitness,
    bandgap_fit_score,
    estimate_bandgap,
)


class PhotodetectorDeviceFitness(MaterialDesignFitness):
    """
    波导 GeSn PD：最小化
      bandgap_mismatch, response_time_excess, dark_current_excess, detectivity_shortfall
    """

    def __init__(
        self,
        space: DesignSpace,
        config: FitnessConfig,
        kg_search_fn: Optional[Callable[..., str]] = None,
        *,
        objectives: Optional[Sequence[dict]] = None,
    ):
        super().__init__(space, config, kg_search_fn=kg_search_fn)
        self._device_targets = targets_from_objectives(objectives or [])
        self._device_objectives = self._build_device_objective_names()
        self.objective_names = self._device_objectives

    def _build_device_objective_names(self) -> List[str]:
        names = ["bandgap_mismatch"]
        if self._device_targets.get("response_time_ps") is not None:
            names.append("response_time_excess")
        if self._device_targets.get("dark_current_nA") is not None:
            names.append("dark_current_excess")
        if self._device_targets.get("detectivity_Jones") is not None:
            names.append("detectivity_shortfall")
        return names

    @property
    def n_obj(self) -> int:
        return len(self.objective_names)

    def evaluate_one(self, genes: Sequence[float]) -> tuple[List[float], dict]:
        decoded = self.space.decode_individual(genes)
        vars_ = decoded.get("variables") or {}
        eg = estimate_bandgap(decoded, self.space)
        if eg is None and self.space.bandgap_model:
            bg = compute_bandgap_proxy(vars_, self.space)
            eg = bg.get("band_gap_proxy_ev")
            decoded["band_gap_proxy_ev"] = eg

        wl = self.config.target_wavelength_nm or self._device_targets.get("wavelength_nm") or 1550.0
        bg_score = bandgap_fit_score(eg, wl)
        proxies = compute_waveguide_pd_proxies(
            vars_,
            wavelength_nm=wl,
            gesn_defaults=self.space.metadata.get("device_proxy_defaults"),
        )
        decoded.update({k: v for k, v in proxies.items() if v is not None})

        F: List[float] = [1.0 - bg_score]
        detail: dict = {
            "bandgap_fit": bg_score,
            "band_gap_ev": eg,
            "device_proxies": proxies,
        }

        tau_tgt = self._device_targets.get("response_time_ps")
        tau = proxies.get("response_time_ps")
        if tau_tgt is not None and tau is not None:
            excess = max(0.0, (tau - tau_tgt) / max(tau_tgt, 1.0))
            F.append(min(1.0, excess))
            detail["response_time_ps"] = tau
            detail["response_time_target_ps"] = tau_tgt

        i_tgt = self._device_targets.get("dark_current_nA")
        Id = proxies.get("dark_current_nA")
        if i_tgt is not None and Id is not None:
            excess = max(0.0, (Id - i_tgt) / max(i_tgt, 1e-6))
            F.append(min(1.0, excess))
            detail["dark_current_nA"] = Id
            detail["dark_current_target_nA"] = i_tgt

        d_tgt = self._device_targets.get("detectivity_Jones")
        Ds = proxies.get("detectivity_Jones")
        if d_tgt is not None and Ds is not None:
            shortfall = max(0.0, 1.0 - Ds / max(d_tgt, 1.0))
            F.append(min(1.0, shortfall))
            detail["detectivity_Jones"] = Ds
            detail["detectivity_target_Jones"] = d_tgt

        detail["meets_device_targets"] = design_meets_device_targets(proxies, self._device_targets)
        detail["all_device_targets_met"] = (
            bool(detail["meets_device_targets"])
            and all(detail["meets_device_targets"].values())
        )
        return F, detail


def build_fitness(
    space: DesignSpace,
    config: FitnessConfig,
    ctx: Any,
    kg_search_fn: Optional[Callable[..., str]] = None,
) -> MaterialDesignFitness:
    mode = str(space.metadata.get("device_mode") or "")
    if mode == "waveguide_pd":
        return PhotodetectorDeviceFitness(
            space,
            config,
            kg_search_fn=kg_search_fn,
            objectives=getattr(ctx, "objectives", None) or [],
        )
    return MaterialDesignFitness(space, config, kg_search_fn=kg_search_fn)
