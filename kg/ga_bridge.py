"""
KG 检索结果 → GA 优化桥接（L3 设计层）。

设计空间来源优先级：
  1. 显式 preset 参数（脚本/调试）
  2. LLM 材料提议 → MP/物理验证 → 聚类推断的设计空间
  3. 从检索上下文推断（space_builder）
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from kg.design_context import InverseDesignContext
from kg.device_relevance import detect_application_domain
from kg.material_proposal_pipeline import (
    format_proposal_markdown,
    run_material_proposal_pipeline,
)

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = True) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def retrieval_result_to_context(result: Any) -> InverseDesignContext:
    plan = result.plan
    candidates = list(result.candidate_materials or [])
    for name in getattr(result, "material_universe", None) or []:
        n = (name or "").strip()
        if n:
            candidates.append({"material": n, "sources": ["material_universe"]})
    proposal = getattr(result, "material_proposal", None) or {}
    for v in proposal.get("validated") or []:
        if v.get("status") not in ("pass", "uncertain"):
            continue
        formula = (v.get("formula") or "").strip()
        if formula:
            candidates.append({"material": formula, "sources": ["llm_proposal_validated"]})
    return InverseDesignContext(
        user_query=plan.user_query,
        objectives=list(plan.objectives or []),
        candidate_materials=candidates,
        evidence=list(result.evidence or []),
        mp_prescreen=list(result.mp_prescreen or []),
        semantic_query=plan.semantic_query or plan.user_query,
        metric_keywords=plan.metric_keywords or "",
    )


def infer_ga_preset(ctx: InverseDesignContext) -> Optional[str]:
    """不再对电信 PD 查询盲绑 preset；仅保留显式 preset 参数路径。"""
    return None


def _is_gesn_design_space(space: Optional[dict]) -> bool:
    if not space:
        return False
    meta = space.get("metadata") or {}
    pool = " ".join(str(x).lower() for x in (space.get("material_pool") or []))
    src = str(meta.get("source") or meta.get("preset") or "")
    return "gesn" in src.lower() or ("ge" in pool and "sn" in pool)


def _upgrade_to_device_ga_if_applicable(
    ctx: InverseDesignContext,
    design_space: dict,
    space_source: str,
) -> tuple[dict, str]:
    """光电探测器 + GeSn 验证空间 → 波导器件级 GA。"""
    if not _env_bool("GA_DEVICE_MODE", True):
        return design_space, space_source
    if detect_application_domain(ctx.user_query) != "photodetector":
        return design_space, space_source
    if not _is_gesn_design_space(design_space):
        return design_space, space_source

    from ga.presets import gesn_waveguide_pd_design_space

    vars_ = {}
    for v in design_space.get("variables") or []:
        name = v.get("name")
        if name in ("x_sn", "eps_biaxial_percent"):
            vars_[name] = (float(v.get("low", 0)) + float(v.get("high", 1))) / 2.0
    upgraded = gesn_waveguide_pd_design_space(
        x_sn_center=float(vars_.get("x_sn", 0.20)),
        strain_center=float(vars_.get("eps_biaxial_percent", -3.0)),
    )
    return upgraded, "gesn_waveguide_pd"


def run_ga_after_retrieval(
    result: Any,
    *,
    preset: Optional[str] = None,
    population_size: int = 16,
    generations: int = 12,
    algorithm: str = "",
    use_llm_proposal: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    在检索上下文上运行 GA，返回 pareto / best_single 等。
    无合适设计空间时返回 {"status": "skipped", "reason": "..."}。
    """
    ctx = retrieval_result_to_context(result)
    use_llm = (
        use_llm_proposal
        if use_llm_proposal is not None
        else _env_bool("USE_LLM_MATERIAL_PROPOSAL", True)
    )

    proposal_pack = getattr(result, "material_proposal", None)
    if not proposal_pack and use_llm:
        proposal_pack = run_material_proposal_pipeline(
            ctx.user_query,
            ctx.objectives,
            use_llm=use_llm,
        )

    chosen = preset or infer_ga_preset(ctx)
    space_source = chosen or "inferred"

    try:
        if chosen:
            from ga.presets import load_preset

            ctx.design_space = load_preset(chosen)
            space_source = chosen
        elif proposal_pack and proposal_pack.get("design_space"):
            ctx.design_space = proposal_pack["design_space"]
            space_source = proposal_pack.get("design_space_source") or "validated"
        else:
            from ga.space_builder import infer_design_space_from_context

            space = infer_design_space_from_context(ctx)
            if space.metadata.get("source") == "default":
                return {
                    "status": "skipped",
                    "reason": "no validated materials for design space (run LLM proposal first)",
                    "material_proposal": proposal_pack,
                }
            ctx.design_space = space.to_dict()
            space_source = space.metadata.get("source") or "inferred"

        ctx.design_space, space_source = _upgrade_to_device_ga_if_applicable(
            ctx, ctx.design_space, space_source
        )

        from tools.ga_inverse_design import run_ga_from_context

        out = run_ga_from_context(
            ctx,
            population_size=population_size,
            generations=generations,
            algorithm=algorithm,
        )
        out["status"] = "ok"
        out["preset"] = space_source
        out["material_proposal"] = proposal_pack
        logger.info(
            "GA after retrieval space=%s pareto=%d proposals_pass=%s",
            out.get("preset"),
            len(out.get("pareto_front") or []),
            (proposal_pack or {}).get("n_pass"),
        )
        return out
    except Exception as exc:
        logger.warning("GA after retrieval failed: %s", exc)
        return {
            "status": "error",
            "reason": str(exc),
            "material_proposal": proposal_pack,
        }


def format_ga_proposal_markdown(ga_result: Dict[str, Any], *, lang: str = "en") -> str:
    parts: List[str] = []
    proposal = ga_result.get("material_proposal")
    if proposal:
        parts.append(format_proposal_markdown(proposal, lang=lang))
        parts.append("\n---\n")

    if ga_result.get("status") != "ok":
        reason = ga_result.get("reason") or "unknown"
        if lang == "en":
            parts.append(f"_Design optimization skipped: {reason}_")
        else:
            parts.append(f"_设计优化已跳过：{reason}_")
        return "\n".join(parts)

    best = ga_result.get("best_single") or {}
    design = best.get("design") or {}
    scores = best.get("scores") or {}
    formula = design.get("formula") or design.get("formula_label") or "—"
    if (
        ga_result.get("preset") in ("inferred", "validated_cluster_weighted", "gesn_waveguide_pd")
        and design.get("formula_label")
        and len(str(design.get("formula") or "")) <= 4
    ):
        formula = design.get("formula_label")
    proxy = design.get("band_gap_proxy_ev")
    proxy_txt = f"{proxy:.3f} eV" if proxy is not None else "—"
    preset = ga_result.get("preset") or "—"
    pareto_n = len(ga_result.get("pareto_front") or [])
    device_px = scores.get("device_proxies") or {}
    meets = scores.get("meets_device_targets") or {}
    all_met = scores.get("all_device_targets_met")

    if lang == "en":
        lines = [
            "#### Design proposal (GA — **device proxies**, needs TCAD/experiment)",
            f"- **Design space source**: `{preset}`",
            f"- **Best formula**: `{formula}`",
            f"- **Bandgap proxy**: {proxy_txt}",
            f"- **Pareto front size**: {pareto_n}",
        ]
        if device_px:
            lines.append(
                f"- **τ_proxy**: {device_px.get('response_time_ps', 0):.1f} ps | "
                f"**I_dark_proxy**: {device_px.get('dark_current_nA', 0):.2f} nA | "
                f"**D*_proxy**: {device_px.get('detectivity_Jones', 0):.2e} Jones"
            )
            lines.append(
                f"- **Structure proxy**: W={device_px.get('W_depl_nm', '—')} nm, "
                f"L_wg={device_px.get('L_wg_um', '—')} μm, "
                f"A={device_px.get('A_active_um2', '—')} μm²"
            )
        if meets:
            status = ", ".join(f"{k}={'✓' if v else '✗'}" for k, v in meets.items())
            lines.append(f"- **Device target check (proxy)**: {status}")
        if all_met is False:
            lines.append(
                "- ⚠ **No Pareto point meets all device targets simultaneously (proxy model).**"
            )
        lines.append("- _Not literature-evidenced; complements KG gap audit above._")
        vars_ = design.get("variables") or {}
        if vars_:
            var_txt = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in vars_.items()
            )
            lines.append(f"- **Variables**: {var_txt}")
        parts.extend(lines)
        return "\n".join(parts)

    lines = [
        "#### 设计建议（GA **器件代理**，需 TCAD/实验验证）",
        f"- **设计空间来源**: `{preset}`",
        f"- **推荐化学式**: `{formula}`",
        f"- **带隙代理**: {proxy_txt}",
        f"- **Pareto 解数**: {pareto_n}",
    ]
    if device_px:
        lines.append(
            f"- **τ_proxy**: {device_px.get('response_time_ps', 0):.1f} ps；"
            f"**暗电流代理**: {device_px.get('dark_current_nA', 0):.2f} nA；"
            f"**D*_proxy**: {device_px.get('detectivity_Jones', 0):.2e} Jones"
        )
    if all_met is False:
        lines.append("- ⚠ **代理模型下无解同时满足全部器件指标。**")
    parts.extend(lines)
    return "\n".join(parts)
