"""
多目标适应度：带隙匹配、语义相似度、KG 工艺覆盖（均可插拔，材料无关）。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

from ga.bandgap_proxy import compute_bandgap_proxy
from ga.design_space import DesignSpace
from kg.mp_prescreen import band_gap_ev_range_for_wavelength, wavelength_nm_from_objectives

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def photon_energy_ev(wavelength_nm: float) -> float:
    return 1240.0 / max(float(wavelength_nm), 1.0)


def bandgap_fit_score(
    band_gap_ev: Optional[float],
    target_wavelength_nm: Optional[float],
    *,
    tolerance_ev: float = 0.25,
) -> float:
    """越大越好，[0,1]。"""
    if band_gap_ev is None or target_wavelength_nm is None:
        return 0.0
    target_eg = photon_energy_ev(target_wavelength_nm)
    diff = abs(float(band_gap_ev) - target_eg)
    return max(0.0, 1.0 - diff / max(tolerance_ev, 1e-6))


def estimate_bandgap(decoded: dict, space: DesignSpace) -> Optional[float]:
    if decoded.get("band_gap_proxy_ev") is not None:
        return float(decoded["band_gap_proxy_ev"])
    bg = compute_bandgap_proxy(decoded.get("variables") or {}, space)
    if bg.get("band_gap_proxy_ev") is not None:
        return float(bg["band_gap_proxy_ev"])
    formula = decoded.get("formula") or decoded.get("formula_label") or ""
    if not formula:
        return None
    if _env_bool("GA_USE_MP_BANDGAP", False):
        return _mp_bandgap_cached(formula)
    return None


_mp_cache: dict[str, Optional[float]] = {}


def _mp_bandgap_cached(formula: str) -> Optional[float]:
    key = formula.strip().lower()
    if key in _mp_cache:
        return _mp_cache[key]
    try:
        from config import MP_API
        if not MP_API:
            _mp_cache[key] = None
            return None
        from mp_api.client import MPRester

        with MPRester(MP_API, mute_progress_bars=True) as mpr:
            docs = mpr.materials.summary.search(
                formula=formula.split("_")[0][:20],
                fields=["band_gap"],
            )
        bg = None
        if docs:
            bg = getattr(docs[0], "band_gap", None)
            if bg is None and isinstance(docs[0], dict):
                bg = docs[0].get("band_gap")
        _mp_cache[key] = float(bg) if bg is not None else None
    except Exception as e:
        logger.debug("MP bandgap lookup failed for %s: %s", formula, e)
        _mp_cache[key] = None
    return _mp_cache[key]


def semantic_similarity_score(
    text: str,
    reference_query: str,
    *,
    use_index: bool = True,
) -> float:
    """与 reference_query 的 MatReason 向量相似度 [0,1]。"""
    if not text or not reference_query:
        return 0.0
    try:
        from kg.matreason_embedding import get_matreason_service

        svc = get_matreason_service()
        a = svc.encode_one(text)
        b = svc.encode_one(reference_query)
        sim = float(np.dot(a, b))
        return max(0.0, min(1.0, sim))
    except Exception as e:
        logger.debug("semantic score failed: %s", e)
        return 0.0


def kg_process_coverage_score(
    decoded: dict,
    metric_keywords: str,
    *,
    kg_search_fn: Optional[Callable[..., str]] = None,
) -> float:
    """KG 是否命中含该配方关键词的工艺/体系，[0,1]。"""
    if not _env_bool("GA_USE_KG_FITNESS", False):
        return 0.0
    label = decoded.get("formula") or decoded.get("formula_label") or ""
    if not label or kg_search_fn is None:
        return 0.0
    try:
        import json

        raw = kg_search_fn(
            {
                "metric_keywords": metric_keywords or "material",
                "material_keywords": str(label)[:40],
                "topk": 3,
            }
        )
        data = json.loads(raw or "[]")
        if not isinstance(data, list) or not data:
            return 0.0
        return min(1.0, len(data) / 3.0)
    except Exception:
        return 0.0


@dataclass
class FitnessConfig:
    target_wavelength_nm: Optional[float] = None
    semantic_query: str = ""
    metric_keywords: str = ""
    use_semantic: bool = True
    use_kg: bool = False
    objective_names: List[str] = field(default_factory=lambda: ["bandgap_mismatch", "semantic_loss"])

    @classmethod
    def from_context(cls, ctx: Any) -> "FitnessConfig":
        wl = wavelength_nm_from_objectives(getattr(ctx, "objectives", None) or [])
        return cls(
            target_wavelength_nm=wl,
            semantic_query=getattr(ctx, "semantic_query", "") or getattr(ctx, "user_query", ""),
            metric_keywords=getattr(ctx, "metric_keywords", "") or "",
            use_semantic=_env_bool("GA_USE_SEMANTIC_FITNESS", True),
            use_kg=_env_bool("GA_USE_KG_FITNESS", False),
        )


class MaterialDesignFitness:
    """
    pymoo 最小化向量 F：
      f0 = 1 - bandgap_fit
      f1 = 1 - semantic_sim  （若启用）
      f2 = 1 - kg_coverage   （若启用）
    """

    def __init__(
        self,
        space: DesignSpace,
        config: FitnessConfig,
        kg_search_fn: Optional[Callable[..., str]] = None,
    ):
        self.space = space
        self.config = config
        self.kg_search_fn = kg_search_fn
        self.objective_names = self._build_objective_names()

    def _build_objective_names(self) -> List[str]:
        names = ["bandgap_mismatch"]
        if self.config.use_semantic:
            names.append("semantic_loss")
        if self.config.use_kg:
            names.append("kg_coverage_loss")
        return names

    @property
    def n_obj(self) -> int:
        return len(self.objective_names)

    def evaluate_batch(self, x: Sequence[Sequence[float]]) -> List[List[float]]:
        return [self.evaluate_one(row)[0] for row in x]

    def evaluate_one(self, genes: Sequence[float]) -> tuple[List[float], dict]:
        decoded = self.space.decode_individual(genes)
        eg = estimate_bandgap(decoded, self.space)
        bg_score = bandgap_fit_score(eg, self.config.target_wavelength_nm)
        if eg is None and self.config.target_wavelength_nm:
            lo, hi = band_gap_ev_range_for_wavelength(self.config.target_wavelength_nm)
            proxy = decoded.get("variables", {}).get("x")
            if proxy is not None:
                mid = (lo + hi) / 2
                bg_score = max(0.0, 1.0 - abs(float(proxy) * (hi - lo) + lo - mid) / (hi - lo + 1e-6))

        sem_score = 0.0
        if self.config.use_semantic:
            text = decoded.get("formula_label") or decoded.get("formula") or ""
            sem_score = semantic_similarity_score(text, self.config.semantic_query)

        kg_score = 0.0
        if self.config.use_kg:
            kg_score = kg_process_coverage_score(
                decoded,
                self.config.metric_keywords,
                kg_search_fn=self.kg_search_fn,
            )

        detail = {
            "bandgap_fit": bg_score,
            "semantic_score": sem_score,
            "kg_score": kg_score,
            "band_gap_ev": eg,
            "band_gap_bulk_ev": decoded.get("band_gap_bulk_ev"),
            "band_gap_strain_shift_ev": decoded.get("band_gap_strain_shift_ev"),
            "strain_percent": decoded.get("strain_percent"),
            "formula_label": decoded.get("formula_label"),
        }
        F: List[float] = [1.0 - bg_score]
        if self.config.use_semantic:
            F.append(1.0 - sem_score)
        if self.config.use_kg:
            F.append(1.0 - kg_score)
        return F, detail

    def evaluate_decoded(self, decoded: dict, genes: Sequence[float]) -> dict:
        _, detail = self.evaluate_one(genes)
        decoded["scores"] = detail
        return decoded
