"""
Materials Project 预筛：根据用户问题动态推断化学式，再按带隙等本征物性过滤。
不依赖固定的「探测器材料」列表；可选带隙发现模式。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

_FORMULA_RE = re.compile(
    r"\b((?:[A-Z][a-z]?\d*(?:\.\d+)?){1,6}(?:[A-Z][a-z]?\d*(?:\.\d+)?)*)\b"
)

# 非化学式英文词（LLM/语义卡片误抽），勿发给 MP formula=
_MP_QUERY_BLOCKLIST = frozenset(
    {
        "photodetector",
        "photodetectors",
        "detector",
        "detectors",
        "infrared",
        "visible",
        "performance",
        "materials",
        "processes",
        "study",
        "empty",
    }
)


def is_plausible_mp_formula(term: str) -> bool:
    t = (term or "").strip()
    if not t or len(t) > 40:
        return False
    low = t.lower()
    if low in _MP_QUERY_BLOCKLIST:
        return False
    if low.isalpha() and low.isascii() and not any(c.isdigit() for c in t):
        # 纯英文单词（无元素大小写模式）→ 不是 MP formula
        if not re.match(r"^[A-Z][a-z]?(\d|$)", t):
            return False
    return True


@dataclass
class MPMaterialCandidate:
    formula: str
    material_id: str
    band_gap_ev: Optional[float]
    match_reason: str

    def as_dict(self) -> dict:
        return {
            "formula": self.formula,
            "mp_id": self.material_id,
            "band_gap_ev": self.band_gap_ev,
            "match_reason": self.match_reason,
            "source": "materials_project",
        }


def _env_bool(name: str, default: bool = True) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def extract_formulas_from_text(text: str, *, max_items: int = 15) -> List[str]:
    """从用户问题或材料关键词行中提取疑似化学式。"""
    if not text:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for m in _FORMULA_RE.findall(text):
        t = m.strip()
        if len(t) < 2 or len(t) > 30:
            continue
        if not any(c.islower() for c in t[1:]) and not any(c.isdigit() for c in t):
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
        if len(out) >= max_items:
            break
    return out


def collect_dynamic_search_formulas(
    user_query: str,
    *,
    llm_formulas: Optional[Sequence[str]] = None,
    material_keywords: str = "",
    semantic_texts: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    汇总 MP 要查询的化学式：LLM 推断 > 用户原文 > 材料关键词 > MatReason 语义卡片文本。
    """
    formulas: List[str] = []
    seen: set[str] = set()

    def _add(items: Optional[Sequence[str]]) -> None:
        for raw in items or []:
            t = (raw or "").strip()
            if not t:
                continue
            for part in re.split(r"[,;，、/|]", t):
                f = part.strip()
                if not f or not is_plausible_mp_formula(f):
                    continue
                key = f.lower()
                if key not in seen:
                    seen.add(key)
                    formulas.append(f)

    _add(llm_formulas)
    _add(extract_formulas_from_text(user_query))
    if material_keywords:
        _add(material_keywords.split(","))
    for blob in semantic_texts or []:
        _add(extract_formulas_from_text(str(blob)))

    return formulas[:20]


def wavelength_nm_from_objectives(objectives: Sequence[dict]) -> Optional[float]:
    for obj in objectives:
        if (obj.get("metric") or "").lower() != "wavelength":
            continue
        val = obj.get("value")
        if val is None:
            continue
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    for obj in objectives:
        unit = (obj.get("unit") or "").lower()
        if "nm" in unit:
            try:
                return float(obj.get("value"))
            except (TypeError, ValueError):
                pass
    return None


def _wavelength_from_query(text: str) -> Optional[float]:
    m = re.search(r"(\d{3,4})\s*nm", text or "", re.I)
    if m:
        v = float(m.group(1))
        if 400 <= v <= 5000:
            return v
    m = re.search(r"(\d\.\d+)\s*[μu]m", text or "", re.I)
    if m:
        return float(m.group(1)) * 1000.0
    return None


def band_gap_ev_range_for_wavelength(nm: float) -> tuple[float, float]:
    """光子能量 eV ≈ 1240/λ(nm)；吸收材料带隙通常略低于光子能量。"""
    e_ph = 1240.0 / max(nm, 1.0)
    lo = max(0.05, e_ph * 0.55)
    hi = min(4.0, e_ph * 1.35 + 0.25)
    return (round(lo, 3), round(hi, 3))


def mp_prescreen_enabled() -> bool:
    if not _env_bool("USE_MP_PRESCREEN", True):
        return False
    from config import MP_API

    return bool(MP_API and MP_API.strip())


def _mp_search_by_band_gap_only(
    mpr,
    eg_lo: float,
    eg_hi: float,
    *,
    max_total: int,
    reason_tpl: str,
    seen_mp: set[str],
) -> List[MPMaterialCandidate]:
    """无具体化学式时：在 MP 中按带隙窗口发现材料（完全由用户波长驱动）。"""
    if not _env_bool("USE_MP_BANDGAP_DISCOVERY", True):
        return []
    out: List[MPMaterialCandidate] = []
    try:
        docs = mpr.materials.summary.search(
            band_gap=(eg_lo, eg_hi),
            is_stable=True,
            fields=["material_id", "formula_pretty", "band_gap"],
        )
    except Exception as e:
        logger.debug("MP 带隙发现失败: %s", e)
        return []
    for doc in docs or []:
        if len(out) >= max_total:
            break
        mid = getattr(doc, "material_id", None) or (
            doc.get("material_id") if isinstance(doc, dict) else None
        )
        if not mid or mid in seen_mp:
            continue
        seen_mp.add(mid)
        bg = getattr(doc, "band_gap", None)
        if bg is None and isinstance(doc, dict):
            bg = doc.get("band_gap")
        fp = getattr(doc, "formula_pretty", None) or ""
        if isinstance(doc, dict) and doc.get("formula_pretty"):
            fp = doc["formula_pretty"]
        if not fp:
            continue
        out.append(
            MPMaterialCandidate(
                formula=str(fp),
                material_id=str(mid),
                band_gap_ev=float(bg) if bg is not None else None,
                match_reason=reason_tpl + "（MP 带隙发现）",
            )
        )
    return out


def mp_prescreen_materials(
    user_query: str,
    objectives: Optional[Sequence[dict]] = None,
    *,
    llm_formulas: Optional[Sequence[str]] = None,
    material_keywords: str = "",
    semantic_texts: Optional[Sequence[str]] = None,
    max_per_formula: int = 2,
    max_total: int = 12,
) -> List[MPMaterialCandidate]:
    """
    对动态化学式列表在 MP 中查 summary；列表为空且能推断波长时用带隙发现。
    """
    if not mp_prescreen_enabled():
        logger.info("MP 预筛跳过（USE_MP_PRESCREEN 关闭或 MP_API 未配置）")
        return []

    objectives = objectives or []
    wl = wavelength_nm_from_objectives(objectives) or _wavelength_from_query(user_query or "")
    if wl:
        eg_lo, eg_hi = band_gap_ev_range_for_wavelength(wl)
        reason_tpl = f"带隙 {eg_lo}–{eg_hi} eV（约 {wl:.0f} nm 应用）"
    else:
        eg_lo, eg_hi = 0.0, 4.0
        reason_tpl = "按化学式查询 MP（未从问题中解析波长）"

    formulas = collect_dynamic_search_formulas(
        user_query,
        llm_formulas=llm_formulas,
        material_keywords=material_keywords,
        semantic_texts=semantic_texts,
    )
    logger.info("MP 动态化学式 %d 个: %s", len(formulas), formulas[:8])

    from config import MP_API

    try:
        from mp_api.client import MPRester
    except ImportError:
        logger.warning("未安装 mp-api，跳过 MP 预筛")
        return []

    out: List[MPMaterialCandidate] = []
    seen_mp: set[str] = set()

    try:
        with MPRester(MP_API, mute_progress_bars=True) as mpr:
            for formula in formulas:
                if len(out) >= max_total:
                    break
                try:
                    kwargs = {
                        "formula": formula,
                        "fields": ["material_id", "formula_pretty", "band_gap"],
                    }
                    if wl:
                        kwargs["band_gap"] = (eg_lo, eg_hi)
                    docs = mpr.materials.summary.search(**kwargs)
                except Exception as e:
                    logger.debug("MP search %s: %s", formula, e)
                    continue
                n = 0
                for doc in docs or []:
                    if len(out) >= max_total or n >= max_per_formula:
                        break
                    mid = getattr(doc, "material_id", None) or (
                        doc.get("material_id") if isinstance(doc, dict) else None
                    )
                    if not mid or mid in seen_mp:
                        continue
                    seen_mp.add(mid)
                    bg = getattr(doc, "band_gap", None)
                    if bg is None and isinstance(doc, dict):
                        bg = doc.get("band_gap")
                    fp = getattr(doc, "formula_pretty", None) or formula
                    if isinstance(doc, dict) and doc.get("formula_pretty"):
                        fp = doc["formula_pretty"]
                    out.append(
                        MPMaterialCandidate(
                            formula=str(fp),
                            material_id=str(mid),
                            band_gap_ev=float(bg) if bg is not None else None,
                            match_reason=reason_tpl + f"（式: {formula}）",
                        )
                    )
                    n += 1

            if len(out) < max(3, max_total // 2) and wl:
                discovered = _mp_search_by_band_gap_only(
                    mpr,
                    eg_lo,
                    eg_hi,
                    max_total=max_total - len(out),
                    reason_tpl=reason_tpl,
                    seen_mp=seen_mp,
                )
                out.extend(discovered)
    except Exception as e:
        logger.warning("MP 预筛失败: %s", e)
        return []

    logger.info("MP 预筛命中 %d 条（动态化学式 %d）", len(out), len(formulas))
    return out
