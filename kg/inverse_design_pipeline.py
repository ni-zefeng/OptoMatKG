"""
逆向设计检索（v2）：
  BM25 词法召回与图证据融合 → MP 预筛（可选）→ 语义召回
  → 汇总候选成分 → KG 按材料反查工艺/性能 → KG 关键词补充。
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from kg.candidate_materials import build_candidate_materials, material_terms_for_kg
from kg.matdetector_service import (
    MatDetectorEntities,
    MatDetectorService,
    heuristic_metric_terms,
    matdetector_available,
    parse_numeric_objectives,
)
from kg.evidence_quality import (
    RETRIEVAL_ADEQUATE,
    assess_retrieval_mode,
    build_partial_match_report,
)
from kg.matreason_embedding import SemanticHit, index_available, semantic_search_systems
from kg.per_metric_retrieval import (
    diversify_evidence_topk,
    per_metric_retrieval_enabled,
    supplement_evidence_per_metric,
)
from kg.device_relevance import filter_evidence_pool
from kg.strict_pd_retrieval import (
    build_strict_retrieval_summary,
    is_strict_telecom_pd_query,
    strict_finalize_topk,
    supplement_strict_conjunctive_kg,
)
from kg.analog_discovery import discover_analog_candidates
from kg.mp_prescreen import (
    collect_dynamic_search_formulas,
    extract_formulas_from_text,
    mp_prescreen_enabled,
    mp_prescreen_materials,
)
from kg.material_universe import (
    build_material_universe,
    enriched_semantic_query,
    merge_material_keywords,
)
from kg.evidence_quality import annotate_evidence_tiers
from kg.physics_gate import filter_rows_physics

logger = logging.getLogger(__name__)

KGSearchFn = Callable[..., str]


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class InverseDesignPlan:
    user_query: str
    metric_keywords: str
    material_keywords: str
    topk: int = 20
    semantic_query: str = ""
    mp_search_formulas: List[str] = field(default_factory=list)
    objectives: List[dict] = field(default_factory=list)

    @classmethod
    def from_user_query(
        cls,
        user_query: str,
        *,
        metric_keywords: str = "",
        material_keywords: str = "",
        semantic_query: str = "",
        topk: int = 20,
    ) -> "InverseDesignPlan":
        metrics = heuristic_metric_terms(user_query)
        if metric_keywords:
            metrics.extend(t.strip() for t in metric_keywords.split(",") if t.strip())
        metrics = list(dict.fromkeys(metrics))
        return cls(
            user_query=user_query,
            metric_keywords=",".join(metrics) if metrics else "photodetector,detectivity",
            material_keywords=material_keywords or "",
            semantic_query=semantic_query or user_query.strip(),
            mp_search_formulas=extract_formulas_from_text(user_query),
            topk=topk,
            objectives=parse_numeric_objectives(user_query),
        )


@dataclass
class InverseDesignRetrievalResult:
    plan: InverseDesignPlan
    evidence: List[dict]
    evidence_json: str
    stages: List[str] = field(default_factory=list)
    matdetector_entities: Optional[MatDetectorEntities] = None
    semantic_hits: List[dict] = field(default_factory=list)
    semantic_context: List[dict] = field(default_factory=list)
    semantic_context_json: str = "[]"
    retrieval_mode: str = RETRIEVAL_ADEQUATE
    follow_up_agents: List[str] = field(default_factory=list)
    candidate_materials: List[dict] = field(default_factory=list)
    candidate_materials_json: str = "[]"
    mp_prescreen: List[dict] = field(default_factory=list)
    mp_prescreen_json: str = "[]"
    strict_summary: Optional[Dict[str, Any]] = None
    analog_candidates: List[dict] = field(default_factory=list)
    material_universe: List[str] = field(default_factory=list)
    material_proposal: Optional[Dict[str, Any]] = None

    @property
    def hit_count(self) -> int:
        return len(self.evidence)

    @property
    def use_hybrid_answer(self) -> bool:
        return self.retrieval_mode != RETRIEVAL_ADEQUATE


def _merge_material_keywords(base: str, extra: List[str]) -> str:
    parts: List[str] = []
    seen: set[str] = set()
    for chunk in (base or "").split(","):
        t = chunk.strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            parts.append(t)
    for t in extra:
        t = (t or "").strip()
        if t and t.lower() not in seen:
            seen.add(t.lower())
            parts.append(t)
    return ",".join(parts)


def suggest_follow_up_agents(
    evidence: List[dict],
    entities: Optional[MatDetectorEntities],
    objectives: List[dict],
    mp_used: bool = False,
    candidate_materials: Optional[List[dict]] = None,
) -> List[str]:
    agents: List[str] = []
    if not evidence:
        agents.append("KGInverseDesignAgent")
        return agents

    if objectives:
        agents.append("KGInverseDesignAgent")

    if objectives and candidate_materials:
        agents.append("GAAgent")

    return list(dict.fromkeys(agents))


def _build_semantic_context(hits: List[SemanticHit], limit: int = 10) -> List[dict]:
    out: List[dict] = []
    for h in hits[:limit]:
        out.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "cosine_score": round(h.score, 4),
                "semantic_index_card": h.text,
            }
        )
    return out


def _should_use_semantic() -> bool:
    mode = (
        os.getenv("USE_MATREASON_SEMANTIC")
        or os.getenv("USE_MATSCI_SEMANTIC")
        or "auto"
    ).strip().lower()
    if mode in ("0", "false", "no", "off"):
        return False
    if mode in ("1", "true", "yes", "on"):
        return index_available()
    return index_available()


def _enriched_semantic_query(
    plan: InverseDesignPlan,
    user_query: str,
    mp_prescreen_rows: List[dict],
) -> str:
    parts = [plan.semantic_query or user_query]
    mp_formulas = [r.get("formula") for r in mp_prescreen_rows if r.get("formula")][:8]
    if mp_formulas:
        parts.append("materials: " + ", ".join(mp_formulas))
    if plan.material_keywords:
        parts.append(plan.material_keywords)
    qlow = (user_query or "").lower()
    if any(tok in qlow for tok in ("1550", "1310", "photodetector", "探测器")):
        parts.append("InGaAs InP GaInAs 1550 nm telecom photodiode QWIP APD")
    text = " | ".join(p for p in parts if p)
    return text[:2000]


def _merge_evidence_rows(
    base: List[dict],
    extra: List[dict],
    *,
    max_rows: int,
) -> List[dict]:
    seen = {(r.get("doi"), r.get("sys_id")) for r in base}
    for row in extra:
        key = (row.get("doi"), row.get("sys_id"))
        if key in seen or not key[0] or not key[1]:
            continue
        base.append(row)
        seen.add(key)

    def _sort_key(r: dict) -> tuple:
        src = r.get("retrieval_source") or ""
        lex_boost = 8.0 if src in ("bm25_lexical", "bm25_neo4j", "hybrid_rrf") else 0.0
        mat_boost = 0.2 if src == "material_kg" and r.get("material_match_terms") else 0.0
        return (
            -(float(r.get("semantic_score") or 0.0) + mat_boost + lex_boost),
            src not in ("bm25_lexical", "bm25_neo4j", "material_kg"),
        )

    base.sort(key=_sort_key)
    return base[:max_rows]


def _bm25_fusion_rows(query: str, topk: int, use_reranker: bool = False) -> List[dict]:
    """词法召回，保证改写题能找回源文献；失败时返回空列表。"""
    if not _env_bool("USE_BM25_FUSION", True):
        return []
    try:
        from kg.bm25_retrieval import (
            bm25_hits_to_evidence,
            bm25_index_available,
            bm25_search_systems,
        )
    except Exception as exc:
        logger.warning("BM25 fusion import failed: %s", exc)
        return []
    if not bm25_index_available():
        return []
    try:
        # Fetch more candidates if using reranker
        pool_size = max(topk * 5, 50) if use_reranker else max(topk * 2, 20)
        hits = bm25_search_systems(query, topk=pool_size)
        rows = bm25_hits_to_evidence(hits, hydrate_neo4j=True, topk=pool_size)
        for row in rows:
            row["retrieval_source"] = row.get("retrieval_source") or "bm25_lexical"
        
        # Apply reranker if enabled
        if use_reranker and rows:
            try:
                from kg.reranker import rerank_evidence
                rows = rerank_evidence(query, rows, topk=max(topk, 10), rerank_pool=min(len(rows), 50))
                for row in rows:
                    row["retrieval_source"] = row.get("retrieval_source", "bm25_lexical") + "_reranked"
                logger.info("Reranked BM25 fusion rows: %d -> %d", len(hits), len(rows))
            except Exception as exc:
                logger.warning("Reranker failed, keeping BM25 order: %s", exc)
        
        return rows[:max(topk, 10)]
    except Exception as exc:
        logger.warning("BM25 fusion failed: %s", exc)
        return []


def run_inverse_design_retrieval(
    user_query: str,
    *,
    plan: Optional[InverseDesignPlan] = None,
    kg_search: Optional[KGSearchFn] = None,
    matdetector: Optional[MatDetectorService] = None,
    min_kg_hits: int = 1,
    use_matdetector_fallback: Optional[bool] = None,
    use_llm_normalizer: Optional[bool] = None,
    use_reranker: Optional[bool] = None,
) -> InverseDesignRetrievalResult:
    from tools.neo4j_kg import (
        kg_fetch_systems_by_candidates,
        kg_search_by_materials,
        kg_search_inverse_design,
    )

    if use_matdetector_fallback is None:
        use_matdetector_fallback = _env_bool("USE_MATDETECTOR", False)
    if use_llm_normalizer is None:
        use_llm_normalizer = _env_bool("USE_LLM_QUERY_NORMALIZER", True)
    if use_reranker is None:
        use_reranker = _env_bool("USE_RERANKER", False)

    search = kg_search or kg_search_inverse_design.invoke
    stages: List[str] = []
    entities: Optional[MatDetectorEntities] = None
    semantic_hits: List[dict] = []
    semantic_context: List[dict] = []
    mp_prescreen_rows: List[dict] = []
    mp_used = False
    material_universe: List[str] = []

    if plan is None:
        if use_llm_normalizer:
            stages.append("llm_query_normalize")
            try:
                from agents.inverse_design_query_agent import (
                    normalize_inverse_design_query,
                    plan_from_normalized,
                )

                norm = normalize_inverse_design_query(user_query, use_llm=True)
                plan = plan_from_normalized(user_query, norm)
            except Exception as e:
                logger.warning("LLM 规范化失败: %s", e)
                plan = InverseDesignPlan.from_user_query(user_query)
        else:
            plan = InverseDesignPlan.from_user_query(user_query)

    evidence: List[dict] = []
    early_semantic_texts: List[str] = []
    material_proposal_pack: Optional[Dict[str, Any]] = None

    # —— 0) LLM 材料假设 → MP/物理验证（种子化检索池，非最终推荐）——
    if _env_bool("USE_LLM_MATERIAL_PROPOSAL", True):
        stages.append("llm_material_proposal")
        try:
            from kg.material_proposal_pipeline import run_material_proposal_pipeline

            material_proposal_pack = run_material_proposal_pipeline(
                user_query,
                plan.objectives,
                use_llm=True,
            )
            seeds = [
                v["formula"]
                for v in material_proposal_pack.get("validated") or []
                if v.get("status") in ("pass", "uncertain") and v.get("formula")
            ]
            if seeds:
                plan.material_keywords = merge_material_keywords(
                    plan.material_keywords, seeds
                )
                plan.mp_search_formulas = list(
                    dict.fromkeys(list(plan.mp_search_formulas) + seeds)
                )
                stages.append(f"llm_proposal_seeds:{len(seeds)}")
        except Exception as e:
            logger.warning("LLM 材料提议失败: %s", e)
            stages.append(f"llm_proposal_failed:{e!s}")

    # —— 1) 语义轻量预查：为 MP / 材料词提供动态上下文（与主检索共用结果）——
    semantic_query = plan.semantic_query or user_query
    early_hits: List[SemanticHit] = []
    if _should_use_semantic():
        stages.append("matreason_semantic_prescan")
        try:
            early_hits = semantic_search_systems(
                semantic_query,
                topk=max(plan.topk * 2, 30),
            )
            early_semantic_texts = [h.text for h in early_hits if h.text]
        except Exception as e:
            logger.warning("MatReason 语义预查失败: %s", e)

    # —— 2) MP 预筛：LLM/用户/语义卡片推断化学式，必要时按带隙发现 ——
    if mp_prescreen_enabled():
        stages.append("mp_prescreen_dynamic")
        if not plan.mp_search_formulas:
            plan.mp_search_formulas = collect_dynamic_search_formulas(
                user_query,
                material_keywords=plan.material_keywords,
                semantic_texts=early_semantic_texts,
            )
        mp_list = mp_prescreen_materials(
            user_query,
            plan.objectives,
            llm_formulas=plan.mp_search_formulas,
            material_keywords=plan.material_keywords,
            semantic_texts=early_semantic_texts,
        )
        mp_prescreen_rows = [c.as_dict() for c in mp_list]
        mp_used = bool(mp_prescreen_rows)
        if mp_prescreen_rows:
            plan.material_keywords = merge_material_keywords(
                plan.material_keywords,
                [r["formula"] for r in mp_prescreen_rows],
            )
            logger.info("MP 预筛 %d 条（动态化学式）", len(mp_prescreen_rows))

    prelim_universe = build_material_universe(
        plan,
        mp_prescreen_rows=mp_prescreen_rows,
        candidate_materials=[],
    )
    if prelim_universe:
        plan.material_keywords = merge_material_keywords(
            plan.material_keywords, prelim_universe
        )

    semantic_query = enriched_semantic_query(
        plan, user_query, mp_prescreen_rows, prelim_universe
    )

    # —— 3) MatReason 语义主检索：复用预查命中，避免重复编码 ——
    if _should_use_semantic():
        stages.append("matreason_semantic_search")
        try:
            hits = early_hits if early_hits else semantic_search_systems(
                semantic_query,
                topk=max(plan.topk * 2, 30),
            )
            semantic_context = _build_semantic_context(hits)
            semantic_hits = [
                {
                    "doi": h.doi,
                    "sys_id": h.sys_id,
                    "score": round(h.score, 4),
                    "text_preview": (h.text or "")[:120],
                }
                for h in hits
            ]
            if hits:
                raw = kg_fetch_systems_by_candidates(
                    [h.as_candidate() for h in hits],
                    limit=plan.topk,
                )
                evidence = json.loads(raw or "[]")
                for row in evidence:
                    row["retrieval_source"] = "semantic_system"
                    sid = row.get("sys_id")
                    for h in hits:
                        if h.sys_id == sid:
                            row["semantic_score"] = round(h.score, 4)
                            break
                logger.info("MatReason 语义体系 %d 条", len(evidence))
        except Exception as e:
            logger.warning("MatReason 语义检索失败: %s", e)
            stages.append(f"matreason_failed:{e!s}")

    # —— 3) 候选成分汇总（MP + 语义体系材料 + 索引卡片）——
    stages.append("candidate_materials_merge")
    candidate_materials = build_candidate_materials(
        mp_candidates=mp_prescreen_rows,
        evidence=evidence,
        semantic_context=semantic_context,
        plan_material_keywords=plan.material_keywords,
        semantic_hits=semantic_hits,
    )
    material_terms = material_terms_for_kg(candidate_materials)
    material_universe = build_material_universe(
        plan,
        mp_prescreen_rows=mp_prescreen_rows,
        candidate_materials=candidate_materials,
    )
    if material_universe:
        plan.material_keywords = merge_material_keywords(
            plan.material_keywords, material_universe
        )

    # —— 4) KG 按候选成分反查工艺/性能 ——
    if material_terms:
        stages.append("kg_search_by_materials")
        try:
            raw_mat = kg_search_by_materials(
                material_terms,
                metric_keywords=plan.metric_keywords,
                topk=plan.topk,
            )
            mat_rows = json.loads(raw_mat or "[]")
            if not mat_rows and plan.metric_keywords:
                stages.append("kg_material_search_relaxed")
                raw_mat = kg_search_by_materials(
                    material_terms,
                    metric_keywords="",
                    topk=plan.topk,
                )
                mat_rows = json.loads(raw_mat or "[]")
            evidence = _merge_evidence_rows(
                evidence,
                mat_rows if isinstance(mat_rows, list) else [],
                max_rows=max(plan.topk * 2, 30),
            )
            logger.info("材料反查 KG 追加后共 %d 条", len(evidence))
        except Exception as e:
            logger.warning("KG 材料反查失败: %s", e)
            stages.append(f"kg_material_failed:{e!s}")

    # —— 4b) 分指标 KG 补检索（每个 objective 独立关键词 + 材料提示）——
    if plan.objectives and per_metric_retrieval_enabled():
        stages.append("per_metric_kg_supplement")
        try:
            per_k = max(4, min(plan.topk // 2, 8))
            evidence, per_stages = supplement_evidence_per_metric(
                evidence,
                plan,
                kg_search=search,
                per_metric_topk=per_k,
                max_pool=max(plan.topk * 2, 40),
            )
            stages.extend(per_stages)
            logger.info("分指标补检索后证据池 %d 条", len(evidence))
        except Exception as e:
            logger.warning("分指标补检索失败: %s", e)
            stages.append(f"per_metric_failed:{e!s}")

    # —— 4c) 电信 PD 定向合取检索（材料池来自 material_universe）——
    if is_strict_telecom_pd_query(user_query, plan.objectives):
        stages.append("strict_telecom_pd_mode")
        try:
            evidence, strict_stages = supplement_strict_conjunctive_kg(
                evidence,
                plan,
                kg_search=search,
                topk=max(plan.topk + 10, 30),
                max_pool=max(plan.topk * 3, 50),
            )
            stages.extend(strict_stages)
        except Exception as e:
            logger.warning("定向合取检索失败: %s", e)
            stages.append(f"strict_conjunctive_failed:{e!s}")

    def _keyword_search(material_kw: str) -> List[dict]:
        stages.append("kg_keyword_search")
        raw = search(
            {
                "metric_keywords": plan.metric_keywords,
                "material_keywords": material_kw,
                "topk": plan.topk,
            }
        )
        try:
            data = json.loads(raw or "[]")
        except json.JSONDecodeError:
            data = []
        if isinstance(data, list):
            for row in data:
                if not row.get("retrieval_source"):
                    row["retrieval_source"] = "metric_keyword"
        return data if isinstance(data, list) else []

    # —— 5) 仍不足：指标关键词检索 ——
    if len(evidence) < min_kg_hits:
        kw_hits = _keyword_search(plan.material_keywords)
        evidence = _merge_evidence_rows(
            evidence,
            kw_hits,
            max_rows=max(plan.topk * 2, 30),
        )

    # —— 6) MatDetector 回退（默认关）——
    if (
        len(evidence) < min_kg_hits
        and use_matdetector_fallback
        and matdetector_available()
    ):
        stages.append("matdetector_expand_materials")
        try:
            svc = matdetector or MatDetectorService()
            entities = svc.extract_entities(user_query)
            merged = merge_material_keywords(
                plan.material_keywords, entities.all_material_terms()
            )
            if merged != plan.material_keywords:
                plan.material_keywords = merged
                candidate_materials = build_candidate_materials(
                    mp_candidates=mp_prescreen_rows,
                    evidence=evidence,
                    semantic_context=semantic_context,
                    plan_material_keywords=plan.material_keywords,
                )
                terms = material_terms_for_kg(candidate_materials)
                if terms:
                    raw_mat = kg_search_by_materials(terms, topk=plan.topk)
                    mat_rows = json.loads(raw_mat or "[]")
                    evidence = _merge_evidence_rows(
                        evidence,
                        mat_rows if isinstance(mat_rows, list) else [],
                        max_rows=max(plan.topk * 2, 30),
                    )
                extra = _keyword_search(plan.material_keywords)
                evidence = _merge_evidence_rows(evidence, extra, max_rows=max(plan.topk * 2, 30))
        except Exception as e:
            logger.warning("MatDetector 回退失败: %s", e)
            stages.append(f"matdetector_failed:{e!s}")

    evidence, pool_notes = filter_evidence_pool(evidence, user_query)
    lexical_rows = _bm25_fusion_rows(user_query, plan.topk, use_reranker=use_reranker)
    if lexical_rows:
        stage_tag = "bm25_reranked_fusion" if use_reranker else "bm25_lexical_fusion"
        stages.append(f"{stage_tag}:{len(lexical_rows)}")
        evidence = _merge_evidence_rows(
            lexical_rows,
            evidence,
            max_rows=max(plan.topk * 3, 40),
        )
    evidence = annotate_evidence_tiers(evidence, plan.objectives)
    if pool_notes:
        stages.append(f"device_filter_excluded:{len(pool_notes)}")
        for note in pool_notes[:6]:
            stages.append(f"device_filter:{note[:120]}")

    evidence_trimmed: List[dict]
    strict_summary = None
    if is_strict_telecom_pd_query(user_query, plan.objectives):
        evidence_trimmed = strict_finalize_topk(
            evidence,
            plan.objectives,
            user_query,
            plan.topk,
        )
        strict_summary = build_strict_retrieval_summary(
            evidence_trimmed, plan.objectives, user_query
        )
        stages.append(
            f"strict_dual_field:{strict_summary.get('with_both_fields_count', 0)}"
        )
    else:
        evidence_trimmed = diversify_evidence_topk(
            evidence,
            plan.objectives,
            plan.topk,
            user_query=user_query,
        )
    retrieval_mode = assess_retrieval_mode(
        evidence_trimmed,
        objectives=plan.objectives,
        semantic_hits=semantic_hits,
        semantic_context=semantic_context,
    )

    analog_candidates: List[dict] = []
    try:
        partial_for_analog = build_partial_match_report(
            evidence_trimmed,
            plan.objectives,
            user_query=user_query,
        )
        analog_candidates = discover_analog_candidates(
            evidence_trimmed,
            partial_for_analog,
            plan.objectives,
            user_query,
            max_candidates=5,
            hydrate=True,
        )
        if analog_candidates:
            stages.append(f"analog_hypothesis:{len(analog_candidates)}")
        analog_candidates, phy_dropped = filter_rows_physics(
            analog_candidates, plan.objectives, user_query
        )
        if phy_dropped:
            stages.append(f"analog_physics_filtered:{len(phy_dropped)}")
            for note in phy_dropped[:4]:
                stages.append(f"analog_physics:{note[:100]}")
    except Exception as e:
        logger.warning("类比发现失败: %s", e)
        stages.append(f"analog_discovery_failed:{e!s}")

    if retrieval_mode != RETRIEVAL_ADEQUATE:
        stages.append(f"hybrid_answer:{retrieval_mode}")
    logger.info(
        "检索完成 mode=%s 证据=%d 候选成分=%d MP=%d",
        retrieval_mode,
        len(evidence_trimmed),
        len(candidate_materials),
        len(mp_prescreen_rows),
    )

    follow = suggest_follow_up_agents(
        evidence_trimmed,
        entities,
        plan.objectives,
        mp_used=mp_used,
        candidate_materials=candidate_materials,
    )
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence_trimmed,
        evidence_json=json.dumps(evidence_trimmed, ensure_ascii=False),
        stages=stages,
        matdetector_entities=entities,
        semantic_hits=semantic_hits,
        semantic_context=semantic_context,
        semantic_context_json=json.dumps(semantic_context, ensure_ascii=False),
        retrieval_mode=retrieval_mode,
        follow_up_agents=follow,
        candidate_materials=candidate_materials,
        candidate_materials_json=json.dumps(candidate_materials, ensure_ascii=False),
        mp_prescreen=mp_prescreen_rows,
        mp_prescreen_json=json.dumps(mp_prescreen_rows, ensure_ascii=False),
        strict_summary=strict_summary,
        analog_candidates=analog_candidates,
        material_universe=material_universe,
        material_proposal=material_proposal_pack,
    )
