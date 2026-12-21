"""
L3 材料提议流水线：LLM 假设 → MP/物理验证 → 聚类 → 设计空间推断。

不绑定单一 preset；GeSn 仅在「提议+验证」同时含 Ge/Sn 时作为应变 Vegard 空间出现。
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from ga.bandgap_proxy import gesn_strained_bandgap_model
from ga.design_space import DesignSpace, DesignVariable
from kg.material_universe import target_wavelength_nm, wavelength_band_material_hints
from kg.mp_prescreen import band_gap_ev_range_for_wavelength, mp_prescreen_enabled
from kg.physics_gate import material_absorber_feasible, photon_energy_ev

logger = logging.getLogger(__name__)

_PROPOSAL_SYSTEM = """你是材料科学逆向设计助手。根据用户器件需求，提出可能满足带隙/波段要求的候选材料（不是文献结论，是设计假设）。

输出唯一 JSON（不要 markdown）：
{
  "materials": [
    {
      "formula": "化学式或合金名，如 GeSn, InGaAs, WSe2",
      "family": "材料族简短标签，如 group_IV_alloy, III_V, 2D_TMD",
      "estimated_Eg_eV": 0.75,
      "rationale": "一两句英文：为何可能匹配目标波长/应用"
    }
  ]
}
要求：
- 提出 5–10 个**互不重复**的候选，覆盖不同材料路线（不要只列一种族）
- estimated_Eg_eV 为粗略估计，须与目标波长一致（eV ≈ 1240/λ_nm）
- 不要输出明显宽禁带且无法吸收目标波长的材料（如 bulk GaAs 用于 1550 nm）
- 合金写 GeSn、InGaAs 等，不要输出 Gb、Gr 等碎片"""


@dataclass
class MaterialProposal:
    formula: str
    family: str = ""
    estimated_eg_ev: Optional[float] = None
    rationale: str = ""
    source: str = "llm"

    def as_dict(self) -> dict:
        return {
            "formula": self.formula,
            "family": self.family,
            "estimated_Eg_eV": self.estimated_eg_ev,
            "rationale": self.rationale,
            "source": self.source,
        }


@dataclass
class ValidatedMaterial:
    proposal: MaterialProposal
    status: str  # pass | reject | uncertain
    mp_bandgap_ev: Optional[float] = None
    mp_id: str = ""
    physics_note: str = ""
    cluster: str = ""

    def as_dict(self) -> dict:
        d = self.proposal.as_dict()
        d.update(
            {
                "status": self.status,
                "mp_bandgap_ev": self.mp_bandgap_ev,
                "mp_id": self.mp_id,
                "physics_note": self.physics_note,
                "cluster": self.cluster,
            }
        )
        return d


def _env_bool(name: str, default: bool = True) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _extract_json(text: str) -> Optional[dict]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if "```" in raw:
            raw = raw[: raw.rfind("```")]
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _plausible_formula(name: str) -> bool:
    t = (name or "").strip()
    if len(t) < 2 or len(t) > 30:
        return False
    if t.lower() in ("gb", "gr", "empty", "nan"):
        return False
    return bool(re.search(r"[A-Za-z]", t))


def _family_key(formula: str) -> str:
    f = re.sub(r"[^a-z0-9]", "", (formula or "").lower())
    if "gesn" in f or ("ge" in f and "sn" in f):
        return "GeSn_alloy"
    if "ingaas" in f or "gainas" in f:
        return "III_V_InGaAs"
    if "inp" in f:
        return "III_V_InP"
    if "wse2" in f or "mos2" in f or "telluride" in f:
        return "2D_or_layered"
    if "graphene" in f:
        return "graphene"
    if f.startswith("ge") and "sn" not in f:
        return "Ge_based"
    if "gaas" in f or "algaas" in f:
        return "GaAs_family"
    return "other"


def heuristic_propose_materials(
    user_query: str,
    objectives: Sequence[dict],
) -> List[MaterialProposal]:
    """无 LLM 时的波段启发式提议（仍经后续验证，非最终推荐）。"""
    wl = target_wavelength_nm(objectives, user_query)
    e_ph = photon_energy_ev(wl) if wl else None
    hints = wavelength_band_material_hints(wl)
    out: List[MaterialProposal] = []
    for formula in hints:
        out.append(
            MaterialProposal(
                formula=formula,
                family=_family_key(formula),
                estimated_eg_ev=round(e_ph, 2) if e_ph else None,
                rationale="wavelength-band hint (heuristic)",
                source="heuristic",
            )
        )
    q = (user_query or "").lower()
    if "2d" in q or "graphene" in q:
        out.append(
            MaterialProposal(
                formula="WSe2",
                family="2D_or_layered",
                estimated_eg_ev=1.6,
                rationale="user mentioned 2D/graphene class",
                source="heuristic",
            )
        )
    seen: set[str] = set()
    deduped: List[MaterialProposal] = []
    for p in out:
        k = p.formula.lower()
        if k not in seen:
            seen.add(k)
            deduped.append(p)
    return deduped[:10]


def llm_propose_materials(
    user_query: str,
    objectives: Sequence[dict],
    *,
    use_llm: bool = True,
) -> List[MaterialProposal]:
    if not use_llm or not _env_bool("USE_LLM_MATERIAL_PROPOSAL", True):
        return heuristic_propose_materials(user_query, objectives)

    wl = target_wavelength_nm(objectives, user_query)
    obj_txt = json.dumps(list(objectives), ensure_ascii=False)
    user = (
        f"User query:\n{user_query}\n\n"
        f"Numeric objectives:\n{obj_txt}\n\n"
        f"Target wavelength (nm): {wl or 'unknown'}\n"
        "Propose candidate absorber/material systems for inverse design."
    )
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        from config import get_chat_model

        resp = get_chat_model(temperature=0).invoke(
            [SystemMessage(content=_PROPOSAL_SYSTEM), HumanMessage(content=user)]
        )
        content = resp.content if hasattr(resp, "content") else str(resp)
        data = _extract_json(str(content))
        if not data:
            raise ValueError("LLM proposal JSON parse failed")
        out: List[MaterialProposal] = []
        for item in data.get("materials") or []:
            if not isinstance(item, dict):
                continue
            formula = str(item.get("formula") or "").strip()
            if not _plausible_formula(formula):
                continue
            eg = item.get("estimated_Eg_eV")
            try:
                eg_f = float(eg) if eg is not None else None
            except (TypeError, ValueError):
                eg_f = None
            out.append(
                MaterialProposal(
                    formula=formula,
                    family=str(item.get("family") or _family_key(formula)),
                    estimated_eg_ev=eg_f,
                    rationale=str(item.get("rationale") or ""),
                    source="llm",
                )
            )
        if out:
            return out[:12]
    except Exception as exc:
        logger.warning("LLM material proposal failed: %s", exc)
    return heuristic_propose_materials(user_query, objectives)


def _mp_lookup_formula(formula: str) -> tuple[Optional[float], str]:
    if not mp_prescreen_enabled():
        return None, ""
    try:
        from config import MP_API
        from mp_api.client import MPRester

        with MPRester(MP_API, mute_progress_bars=True) as mpr:
            docs = mpr.materials.summary.search(
                formula=formula,
                fields=["material_id", "formula_pretty", "band_gap"],
                num_chunks=1,
            )
        if not docs:
            return None, ""
        doc = docs[0]
        bg = getattr(doc, "band_gap", None)
        mid = getattr(doc, "material_id", "") or ""
        return (float(bg) if bg is not None else None), str(mid)
    except Exception as exc:
        logger.debug("MP lookup %s: %s", formula, exc)
        return None, ""


def validate_proposals(
    proposals: Sequence[MaterialProposal],
    objectives: Sequence[dict],
    user_query: str = "",
) -> List[ValidatedMaterial]:
    wl = target_wavelength_nm(objectives, user_query)
    eg_lo, eg_hi = band_gap_ev_range_for_wavelength(wl) if wl else (0.0, 4.0)
    validated: List[ValidatedMaterial] = []

    for prop in proposals:
        ok_phy, phy_note = material_absorber_feasible(prop.formula, wl or 1550)
        mp_eg, mp_id = _mp_lookup_formula(prop.formula)

        status = "uncertain"
        if not ok_phy:
            status = "reject"
        elif mp_eg is not None:
            if eg_lo <= mp_eg <= eg_hi:
                status = "pass"
            elif mp_eg > eg_hi * 1.15:
                status = "reject"
                phy_note = phy_note or f"MP Eg={mp_eg:.2f} eV above window"
            else:
                status = "uncertain"
        elif prop.estimated_eg_ev is not None and wl:
            if eg_lo <= prop.estimated_eg_ev <= eg_hi:
                status = "pass"
            else:
                status = "uncertain"

        validated.append(
            ValidatedMaterial(
                proposal=prop,
                status=status,
                mp_bandgap_ev=mp_eg,
                mp_id=mp_id,
                physics_note=phy_note,
                cluster=_family_key(prop.formula),
            )
        )
    return validated


def cluster_validated_materials(
    validated: Sequence[ValidatedMaterial],
    *,
    keep_status: Sequence[str] = ("pass", "uncertain"),
) -> Dict[str, List[ValidatedMaterial]]:
    clusters: Dict[str, List[ValidatedMaterial]] = {}
    for v in validated:
        if v.status not in keep_status:
            continue
        clusters.setdefault(v.cluster, []).append(v)
    return clusters


def _has_ge_sn_pair(validated: Sequence[ValidatedMaterial]) -> bool:
    formulas = " ".join(v.proposal.formula.lower() for v in validated)
    if "gesn" in formulas.replace(" ", ""):
        return True
    has_ge = any(re.search(r"\bge\b|germanium", v.proposal.formula, re.I) for v in validated)
    has_sn = any("sn" in v.proposal.formula.lower() for v in validated)
    return has_ge and has_sn


def build_design_space_from_validated(
    validated: Sequence[ValidatedMaterial],
    objectives: Sequence[dict],
    user_query: str = "",
) -> Optional[DesignSpace]:
    """
    从验证通过的材料构建 GA 设计空间。
    优先：Ge+Sn 应变 Vegard；其次：MP 双端元 Vegard；再次：单簇代表 weighted。
    """
    passed = [v for v in validated if v.status in ("pass", "uncertain")]
    if not passed:
        return None

    wl = target_wavelength_nm(objectives, user_query)

    if _has_ge_sn_pair(passed):
        return DesignSpace(
            variables=[
                DesignVariable(
                    name="x_sn",
                    kind="continuous",
                    low=0.12,
                    high=0.30,
                    unit="fraction",
                    description="Sn fraction in Ge1-xSnx",
                ),
                DesignVariable(
                    name="eps_biaxial_percent",
                    kind="continuous",
                    low=-3.5,
                    high=-0.2,
                    unit="%",
                    description="Biaxial strain (negative = compressive on Ge substrate)",
                ),
            ],
            material_pool=["Ge", "Sn"],
            composition_mode="vegard_binary",
            vegard_endmembers=[
                {"formula": "Ge", "band_gap_ev": 0.66},
                {"formula": "Sn", "band_gap_ev": 0.0},
            ],
            bandgap_model=gesn_strained_bandgap_model(),
            metadata={
                "source": "validated_GeSn_strained",
                "target_wavelength_nm": wl,
            },
        )

    endmembers: List[dict] = []
    seen: set[str] = set()
    for v in passed:
        if v.mp_bandgap_ev is None:
            continue
        key = v.proposal.formula.lower()
        if key in seen:
            continue
        seen.add(key)
        endmembers.append(
            {"formula": v.proposal.formula, "band_gap_ev": float(v.mp_bandgap_ev)}
        )
    endmembers.sort(key=lambda x: float(x["band_gap_ev"]))
    if len(endmembers) >= 2:
        a, b = endmembers[0], endmembers[-1]
        if abs(float(a["band_gap_ev"]) - float(b["band_gap_ev"])) > 0.05:
            return DesignSpace(
                variables=[
                    DesignVariable(
                        name="x",
                        kind="continuous",
                        low=0.0,
                        high=1.0,
                        description=f"alloy fraction between {a['formula']} and {b['formula']}",
                    )
                ],
                material_pool=[a["formula"], b["formula"]],
                composition_mode="vegard_binary",
                vegard_endmembers=[a, b],
                bandgap_model={"type": "vegard_binary", "alloy_variable": "x"},
                metadata={"source": "validated_mp_vegard", "target_wavelength_nm": wl},
            )

    clusters = cluster_validated_materials(passed)
    if not clusters:
        return None
    best_cluster = max(clusters.items(), key=lambda kv: len(kv[1]))[1]
    pool = [v.proposal.formula for v in best_cluster[:4]]
    n = len(pool)
    return DesignSpace(
        variables=[
            DesignVariable(
                name=f"w{i+1}",
                kind="continuous",
                low=0.0,
                high=1.0,
                description=f"weight for {pool[i]}",
            )
            for i in range(n)
        ],
        material_pool=pool,
        composition_mode="weighted",
        metadata={
            "source": "validated_cluster_weighted",
            "cluster": best_cluster[0].cluster,
            "target_wavelength_nm": wl,
        },
    )


def run_material_proposal_pipeline(
    user_query: str,
    objectives: Sequence[dict],
    *,
    use_llm: bool = True,
) -> dict:
    """
    完整 L3 前置流水线。返回 proposals / validated / clusters / design_space 等。
    """
    proposals = llm_propose_materials(user_query, objectives, use_llm=use_llm)
    validated = validate_proposals(proposals, objectives, user_query)
    clusters = cluster_validated_materials(validated)
    space = build_design_space_from_validated(validated, objectives, user_query)
    passed = [v for v in validated if v.status == "pass"]
    return {
        "proposals": [p.as_dict() for p in proposals],
        "validated": [v.as_dict() for v in validated],
        "clusters": {k: [x.as_dict() for x in vs] for k, vs in clusters.items()},
        "n_pass": len(passed),
        "n_reject": sum(1 for v in validated if v.status == "reject"),
        "design_space": space.to_dict() if space else None,
        "design_space_source": (space.metadata.get("source") if space else None),
    }


def format_proposal_markdown(pipeline_result: dict, *, lang: str = "en") -> str:
    if lang != "en":
        lang = "en"
    lines = [
        "#### Material hypotheses (LLM → MP/physics validation)",
        "_Hypotheses only; survivors feed GA design space._",
        "",
        "| Material | Status | MP Eg (eV) | Cluster | Note |",
        "|----------|--------|------------|---------|------|",
    ]
    for v in pipeline_result.get("validated") or []:
        eg = v.get("mp_bandgap_ev")
        eg_txt = f"{eg:.2f}" if eg is not None else "—"
        note = (v.get("rationale") or v.get("physics_note") or "")[:60]
        lines.append(
            f"| {v.get('formula', '—')} | {v.get('status', '—')} | {eg_txt} | "
            f"{v.get('cluster', '—')} | {note} |"
        )
    src = pipeline_result.get("design_space_source")
    if src:
        lines.append(f"\n**GA design space source:** `{src}`")
    return "\n".join(lines)
