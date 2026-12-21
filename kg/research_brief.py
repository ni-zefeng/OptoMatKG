"""
检索后三阶段研究简报：Top-N 筛选 → 深查图谱 → LLM 可行动建议（证据锚定）。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_chat_model
from kg.analog_discovery import discover_analog_candidates, format_analog_candidates_markdown
from kg.device_compatibility import (
    build_compatibility_report,
    filter_analog_by_compatibility,
    format_compatibility_markdown,
)
from kg.engineering_routes import (
    build_engineering_routes,
    format_engineering_routes_markdown,
)
from kg.device_relevance import filter_deep_fetch_selections
from kg.evidence_quality import (
    audit_selection_metrics,
    build_partial_match_report,
    pick_deep_fetch_candidates,
    summarize_objectives_for_prompt,
)
from kg.graph_reasoning import format_paths_markdown, run_graph_reasoning

logger = logging.getLogger(__name__)

ANALYZE_TOP_N = 10
DEEP_FETCH_N = 3
MAX_GAPS_PER_SYSTEM = 2
MAX_UNIFIED_GAP_BULLETS = 5

_SCREEN_ZH = """你是材料文献检索筛选助手。根据用户性能需求，从给定的证据列表中选出最值得进一步研究的体系。

只输出一个 JSON 对象（不要 markdown），格式：
{{
  "selections": [
    {{
      "rank": 1,
      "doi": "必须与输入 evidence 中某条 doi 完全一致",
      "sys_id": "必须与输入 evidence 中某条 sys_id 完全一致",
      "relevance_score": 0-100,
      "metrics_covered": ["仅限 KG 数值达标的指标名，最多3个"],
      "metrics_missing": ["未达标/未报告/仅提及的指标，最多3个"],
      "critical_gaps": ["阻断级缺口，最多{max_gaps}条，每条不超过25字"],
      "rationale": "1-2句中文，说明为何优先跟进"
    }}
  ],
  "unified_gap_summary": ["跨体系合并后的关键缺口，最多{max_unified}条"],
  "screening_note": "一句总体评价"
}}

规则：
- selections 最多 {max_select} 条；critical_gaps 每条体系最多 {max_gaps} 条；
- unified_gap_summary 合并同类缺口（如多条都缺 D*），不要重复；
- **优先**选择 PARTIAL_MATCH_JSON 中分指标领先或多指标覆盖度高的体系；
- 用户问**光电探测器**时，不要选气体传感器、气敏电阻或仅 DLTS/肖特基表征的体系（除非证据明确为 photodetector）；
- 若没有任何体系满足全部指标，仍须选出 {max_select} 条「分指标最有价值」的体系；**metrics_covered 只写数值达标项**，未达标写入 metrics_missing；
- 只能从输入 evidence 里选；禁止编造 doi/sys_id 与性能数值。"""

_SCREEN_EN = """You screen literature-backed material systems for a user's performance requirements.

Output one JSON object only (no markdown):
{{
  "selections": [
    {{
      "rank": 1,
      "doi": "must match an input evidence doi exactly",
      "sys_id": "must match an input evidence sys_id exactly",
      "relevance_score": 0-100,
      "metrics_covered": ["at most 3 metrics that **numerically meet** the user target in KG"],
      "metrics_missing": ["at most 3 metrics absent, mention-only, or off-target in KG"],
      "critical_gaps": ["blocker gaps, at most {max_gaps}, each <= 15 words"],
      "rationale": "1-2 sentences"
    }}
  ],
  "unified_gap_summary": ["merged cross-system gaps, at most {max_unified} bullets"],
  "screening_note": "one-sentence overview"
}}

Rules:
- at most {max_select} selections; at most {max_gaps} critical_gaps per system;
- merge duplicate gap themes in unified_gap_summary;
- **Prioritize** systems in PARTIAL_MATCH_JSON (per-metric leaders or best multi-cover);
- if the user asks for a **photodetector**, do **not** select gas sensors, chemiresistors, or DLTS-only Schottky diodes unless the evidence explicitly says photodetector;
- if user needs **response time < 100 ps**, do **not** rank InAs QD / QDIP systems as #1 unless KG shows ps-scale **device** data; note QD ns–µs typical in critical_gaps;
- **Priority systems = KG literature audit only**; do not treat them as fabrication recommendation when ENGINEERING_ROUTES_JSON lists GeSn or commercial InGaAs;
- if no system meets all targets, still pick {max_select} partial leaders; **metrics_covered = meets-target only** (device Performance numeric; PL/tier-3 characterization does NOT count); put below/off-target under metrics_missing;
- select only from input evidence; do not invent DOIs or measured values."""

_BRIEF_ZH = """你是光电材料领域的研究规划助手。根据用户问题、筛选结果与图谱深查 JSON，撰写**简洁**的研究简报。

【硬性规则】
1. 使用简体中文。
2. 性能数值必须来自 DEEP_EVIDENCE_JSON；没有则写「图谱未记录」。
3. 每条推荐标注 DOI 与 sys_id。
4. 不得声称已满足全部用户指标。

【缺口撰写—必须遵守】
- 每条体系「阻断级缺口」最多 {max_gaps} 条，只写阻碍直接采用该文献的关键问题；
- 未报告指标用一行「待验证：…」概括，不要逐条展开；
- **禁止**从间接指标（增益带宽积等）推算 D*、响应时间等，除非标注「推断（非图谱实测）」且全篇仅 1 次；
- 不要写长段落「主要缺口」列表。

【输出结构（Markdown）】
## 分指标领先体系（来自 KG）
按 PARTIAL_MATCH_JSON.per_metric 列出：每个用户指标 → 最佳 DOI/sys_id → KG 原文片段 → 相对目标（满足/未达/仅提及/未报告）
## 文献内图谱路径（Phase 1）
使用 PATHS_JSON.intra_study_paths：每条锚点列出 Material/Process/Performance 跳数路径（仅同一 DOI，不得编造跨文献边）
## 跨体系综合方向
2-4 句：**仅**组合 COMPATIBILITY_JSON.compatible_pairs 中标记 compatible 的材料/工艺；
对 incompatible_pairs 明确写「不可同栈集成」；禁止将 InAs QD / 钙钛矿 / GeSn 写成单一外延栈；
可引用氧化钝化（Al₂O₃/HfO₂）与 GeSn 或 III-V 的表面钝化；标明 KG 实测 vs 待验证
## 执行摘要
3-5 句
## 优先推荐体系（{n} 条）
**仅 KG 文献审计**（非流片首选）；流片/采购见 ENGINEERING_ROUTES_JSON
用 Markdown 表格，列：体系 | DOI | 达标项（≤2条，KG审计）| 阻断缺口（≤{max_gaps}条）| 待验证（1句）
## 指标对照表
表格：指标 | 用户目标 | 图谱报告 | 状态（满足/未报告/不满足）
## 后续研究建议
≤5 条可执行建议（仿真/补检索/MP）
## 关键缺口摘要
放在**最后**：说明尚无单一 KG 记录同时满足全部目标；使用 SCREENING_JSON.unified_gap_summary，≤{max_unified} 条 bullet
## 数据说明
一句说明数值来源"""

_BRIEF_EN = """You are a research planning assistant for optoelectronic materials. Write a **concise** brief from screening and KG deep-fetch JSON.

Rules:
1. Write in English.
2. Performance values must come from DEEP_EVIDENCE_JSON; otherwise state "not reported in KG".
3. Cite DOI and sys_id per recommendation.
4. Do not claim all user metrics are met.

Gap rules (mandatory):
- At most {max_gaps} blocker gaps per system;
- Unreported metrics: one "To verify: …" line per system, no bullet spam;
- Do NOT infer D* or response time from indirect metrics unless labeled "inference (not in KG)" once in the whole brief;
- No long "main gaps" paragraphs.

Structure (Markdown):
## Partial metric leaders (from KG)
For each user metric in PARTIAL_MATCH_JSON.per_metric: list leaders **only when KG has a parseable numeric value**; cite DOI/sys_id, snippet, vs target. If no numeric leader exists, write "no numeric KG value in Top-N".
## Intra-study graph paths (Phase 1)
Use PATHS_JSON.intra_study_paths only: cite Material/Process/Performance hops within the same DOI; do not invent cross-study edges.
## Cross-system synthesis
2-4 sentences: combine **only** pairs marked compatible in COMPATIBILITY_JSON.compatible_pairs;
for incompatible_pairs state they cannot share one epitaxy stack; never propose InAs QD + GeSn + perovskite as one integrated flow;
oxide passivation (Al2O3/HfO2) with GeSn or III-V is allowed; label KG-measured vs to-be-verified
## Executive summary
3-5 sentences
## Priority systems ({n})
**KG literature audit only** (not fab recommendation); see ENGINEERING_ROUTES_JSON for L3 paths
Table: System | DOI | Meets target (≤2, KG-audited) | Blockers (≤{max_gaps}) | To verify (1 line)
## Engineering routes (L3)
Summarize ENGINEERING_ROUTES_JSON: GeSn waveguide GA path + commercial InGaAs benchmark; state KG absence does not block these
## Metric checklist
Table: Metric | User target | KG report | Status
## Next steps
≤5 actionable items
## Critical gap summary
**Last section**: state that no single KG record satisfies all targets; ≤{max_unified} bullets from unified_gap_summary
## Data note
One sentence on provenance"""


def _screen_system(lang: str, max_select: int) -> str:
    tpl = _SCREEN_EN if lang == "en" else _SCREEN_ZH
    return tpl.format(
        max_select=max_select,
        max_gaps=MAX_GAPS_PER_SYSTEM,
        max_unified=MAX_UNIFIED_GAP_BULLETS,
    )


def _brief_system(lang: str, n: int) -> str:
    tpl = _BRIEF_EN if lang == "en" else _BRIEF_ZH
    return tpl.format(
        n=n,
        max_gaps=MAX_GAPS_PER_SYSTEM,
        max_unified=MAX_UNIFIED_GAP_BULLETS,
    )


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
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


def _evidence_key(row: dict) -> tuple[str, str]:
    return str(row.get("doi") or ""), str(row.get("sys_id") or "")


def _compact_evidence_row(row: dict) -> dict:
    return {
        "doi": row.get("doi"),
        "sys_id": row.get("sys_id"),
        "semantic_score": row.get("semantic_score"),
        "retrieval_source": row.get("retrieval_source"),
        "materials": row.get("materials"),
        "processes": row.get("processes"),
        "performances": row.get("performances"),
        "characterizations": row.get("characterizations"),
        "material_properties": row.get("material_properties"),
    }


def _trim_gaps(sel: dict) -> dict:
    gaps = sel.get("critical_gaps")
    if isinstance(gaps, list):
        sel["critical_gaps"] = [str(g).strip() for g in gaps if str(g).strip()][:MAX_GAPS_PER_SYSTEM]
    elif gaps:
        sel["critical_gaps"] = [str(gaps).strip()][:MAX_GAPS_PER_SYSTEM]
    else:
        sel["critical_gaps"] = []
    for key, limit in (("metrics_covered", 3), ("metrics_missing", 3)):
        vals = sel.get(key)
        if isinstance(vals, list):
            sel[key] = [str(v).strip() for v in vals if str(v).strip()][:limit]
    return sel


def _fallback_screening(pool: List[dict], max_select: int, lang: str) -> dict:
    msg = (
        "Fallback to retrieval order Top-3."
        if lang == "en"
        else "已回退为语义/检索顺序 Top-3。"
    )
    rat = (
        "LLM screen unavailable; fallback order."
        if lang == "en"
        else "LLM 筛选不可用，按检索顺序回退。"
    )
    return {
        "selections": [
            _trim_gaps({
                "rank": i + 1,
                "doi": pool[i].get("doi"),
                "sys_id": pool[i].get("sys_id"),
                "relevance_score": 50,
                "metrics_covered": [],
                "metrics_missing": [],
                "critical_gaps": [],
                "rationale": rat,
            })
            for i in range(min(max_select, len(pool)))
        ],
        "unified_gap_summary": [],
        "screening_note": msg,
    }


def screen_top_evidence(
    user_query: str,
    evidence: Sequence[dict],
    *,
    objectives: Optional[Sequence[dict]] = None,
    partial_match: Optional[Dict[str, Any]] = None,
    max_select: int = DEEP_FETCH_N,
    analyze_n: int = ANALYZE_TOP_N,
    lang: str = "en",
) -> Dict[str, Any]:
    """Phase A: LLM 从 Top-N 证据中筛选最值得深查的体系。"""
    pool = [_compact_evidence_row(r) for r in list(evidence)[:analyze_n]]
    empty_note = "No evidence to screen." if lang == "en" else "无证据可筛选。"
    if not pool:
        return {"selections": [], "unified_gap_summary": [], "screening_note": empty_note}

    fallback = _fallback_screening(pool, max_select, lang)
    obj_summary = summarize_objectives_for_prompt(objectives or [])
    partial_block = ""
    if partial_match:
        partial_block = (
            f"\n[PARTIAL_MATCH_JSON]\n"
            f"{json.dumps(partial_match, ensure_ascii=False, indent=2)}\n"
        )
    human = (
        f"[USER_QUERY]\n{user_query}\n\n"
        f"[OBJECTIVES]\n{obj_summary or '(none)'}\n\n"
        f"{partial_block}"
        f"[EVIDENCE_TOP_{len(pool)}]\n"
        f"{json.dumps(pool, ensure_ascii=False, indent=2)}\n"
    )
    try:
        llm = get_chat_model(temperature=0)
        resp = llm.invoke(
            [
                SystemMessage(content=_screen_system(lang, max_select)),
                HumanMessage(content=human),
            ]
        )
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        parsed = _extract_json(content)
        if not parsed or not isinstance(parsed.get("selections"), list):
            logger.warning("筛选 JSON 解析失败，使用顺序回退")
            return fallback

        valid_keys = {_evidence_key(r) for r in pool}
        cleaned: List[dict] = []
        for sel in parsed["selections"]:
            if not isinstance(sel, dict):
                continue
            key = (str(sel.get("doi") or ""), str(sel.get("sys_id") or ""))
            if key not in valid_keys or not key[0]:
                continue
            cleaned.append(_trim_gaps(sel))
            if len(cleaned) >= max_select:
                break
        if not cleaned:
            return fallback
        parsed["selections"] = cleaned
        summary = parsed.get("unified_gap_summary")
        if isinstance(summary, list):
            parsed["unified_gap_summary"] = [
                str(s).strip() for s in summary if str(s).strip()
            ][:MAX_UNIFIED_GAP_BULLETS]
        else:
            parsed["unified_gap_summary"] = []
        parsed["selections"] = audit_selection_metrics(
            parsed["selections"],
            evidence,
            objectives or [],
        )
        return parsed
    except Exception:
        logger.exception("screen_top_evidence failed")
        return fallback


def deep_fetch_systems(selections: Sequence[dict]) -> List[dict]:
    """Phase B: 对选中 (doi, sys_id) 深查 Neo4j。"""
    from tools.neo4j_kg import kg_fetch_systems_by_candidates

    candidates = [
        {"doi": s.get("doi"), "sys_id": s.get("sys_id")}
        for s in selections
        if s.get("doi") and s.get("sys_id")
    ]
    if not candidates:
        return []
    raw = kg_fetch_systems_by_candidates(candidates, limit=len(candidates))
    try:
        rows = json.loads(raw)
        return rows if isinstance(rows, list) else []
    except json.JSONDecodeError:
        return []


def _merge_seed_selections(
    llm_selections: List[dict],
    seed_candidates: Sequence[dict],
    *,
    max_select: int,
    lang: str,
) -> List[dict]:
    """Ensure KG partial-match leaders are represented in deep-fetch picks."""
    merged: List[dict] = []
    seen: set[tuple[str, str]] = set()

    def _append(sel: dict) -> None:
        key = (str(sel.get("doi") or ""), str(sel.get("sys_id") or ""))
        if not key[0] or key in seen or len(merged) >= max_select:
            return
        seen.add(key)
        merged.append(_trim_gaps(sel))

    for sel in llm_selections:
        _append(sel)
    seed_reason = (
        "KG partial-match leader"
        if lang == "en"
        else "KG 分指标领先"
    )
    for seed in seed_candidates:
        _append(
            {
                "rank": len(merged) + 1,
                "doi": seed.get("doi"),
                "sys_id": seed.get("sys_id"),
                "relevance_score": 70,
                "metrics_covered": [],
                "metrics_missing": [],
                "critical_gaps": [],
                "rationale": seed.get("pick_reason") or seed_reason,
            }
        )
    for i, sel in enumerate(merged, start=1):
        sel["rank"] = i
    return merged[:max_select]


def generate_research_brief(
    user_query: str,
    *,
    screening: Dict[str, Any],
    deep_rows: Sequence[dict],
    partial_match: Optional[Dict[str, Any]] = None,
    graph_reasoning: Optional[Dict[str, Any]] = None,
    objectives: Optional[Sequence[dict]] = None,
    retrieval_stages: Optional[Sequence[str]] = None,
    evidence: Optional[Sequence[dict]] = None,
    analyze_n: int = ANALYZE_TOP_N,
    compatibility_report: Optional[Dict[str, Any]] = None,
    engineering_routes: Optional[Dict[str, Any]] = None,
    lang: str = "en",
) -> str:
    """Phase C: 基于筛选与深查结果生成研究简报 Markdown。"""
    n = len(deep_rows) or DEEP_FETCH_N
    obj_summary = summarize_objectives_for_prompt(objectives or [])
    partial_block = ""
    if partial_match:
        partial_block = (
            f"[PARTIAL_MATCH_JSON]\n"
            f"{json.dumps(partial_match, ensure_ascii=False, indent=2)}\n\n"
        )
    paths_block = ""
    if graph_reasoning:
        paths_block = (
            f"[PATHS_JSON]\n"
            f"{json.dumps(graph_reasoning, ensure_ascii=False, indent=2)}\n\n"
        )
    compat_report = compatibility_report or build_compatibility_report(
        list(deep_rows) + list(evidence or [])[:analyze_n],
        partial_match=partial_match,
    )
    compat_block = format_compatibility_markdown(compat_report, lang=lang)

    eng = engineering_routes or build_engineering_routes(
        user_query, objectives or [], lang=lang
    )
    eng_block = format_engineering_routes_markdown(eng, lang=lang)

    human = (
        f"[USER_QUERY]\n{user_query}\n\n"
        f"[OBJECTIVES]\n{obj_summary or '(none)'}\n\n"
        f"{partial_block}"
        f"[ENGINEERING_ROUTES_JSON]\n{json.dumps(eng, ensure_ascii=False, indent=2)}\n\n"
        f"[COMPATIBILITY_JSON]\n{json.dumps(compat_report, ensure_ascii=False, indent=2)}\n\n"
        f"{paths_block}"
        f"[SCREENING_JSON]\n{json.dumps(screening, ensure_ascii=False, indent=2)}\n\n"
        f"[DEEP_EVIDENCE_JSON]\n{json.dumps(list(deep_rows), ensure_ascii=False, indent=2)}\n\n"
        f"[RETRIEVAL_STAGES]\n{list(retrieval_stages or [])}\n"
    )
    fail = (
        f"**Research brief failed**: {{err}}\n\nCheck LLM API settings."
        if lang == "en"
        else "**研究简报生成失败**：{{err}}\n\n请检查 LLM API 配置。"
    )
    empty = "_Brief not generated._" if lang == "en" else "_未能生成研究简报。_"
    try:
        llm = get_chat_model(temperature=0)
        resp = llm.invoke(
            [
                SystemMessage(content=_brief_system(lang, n)),
                HumanMessage(content=human),
            ]
        )
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        body = (content or "").strip() or empty
        return body + "\n\n---\n" + eng_block + "\n\n---\n" + compat_block
    except Exception as exc:
        logger.exception("generate_research_brief failed")
        return fail.format(err=exc)


def run_research_brief_pipeline(
    user_query: str,
    evidence: Sequence[dict],
    *,
    objectives: Optional[Sequence[dict]] = None,
    retrieval_stages: Optional[Sequence[str]] = None,
    analyze_n: int = ANALYZE_TOP_N,
    deep_n: int = DEEP_FETCH_N,
    lang: str = "en",
) -> Dict[str, Any]:
    """运行完整三阶段，返回 screening、deep_rows、brief_markdown、partial_match。"""
    partial_match = build_partial_match_report(
        evidence, objectives or [], user_query=user_query
    )
    seed_candidates = pick_deep_fetch_candidates(
        evidence,
        objectives or [],
        partial_match,
        deep_n=deep_n,
        user_query=user_query,
    )
    screening = screen_top_evidence(
        user_query,
        evidence,
        objectives=objectives,
        partial_match=partial_match,
        max_select=deep_n,
        analyze_n=analyze_n,
        lang=lang,
    )
    llm_selections = screening.get("selections") or []
    screening["selections"] = _merge_seed_selections(
        llm_selections,
        seed_candidates,
        max_select=deep_n,
        lang=lang,
    )
    filtered, excluded = filter_deep_fetch_selections(
        screening.get("selections") or [],
        evidence,
        user_query,
        deep_n=deep_n,
        lang=lang,
    )
    if excluded:
        screening["device_filter_excluded"] = excluded
        note_en = "Device-relevance filter applied before deep-fetch."
        note_zh = "深查前已应用器件相关性过滤。"
        screening["screening_note"] = (
            (screening.get("screening_note") or "")
            + (" " if screening.get("screening_note") else "")
            + (note_en if lang == "en" else note_zh)
        )
    screening["selections"] = filtered
    screening["selections"] = audit_selection_metrics(
        screening["selections"],
        evidence,
        objectives or [],
    )
    selections = screening["selections"]
    deep_rows = deep_fetch_systems(selections)
    graph_pack = run_graph_reasoning(
        [{"doi": s.get("doi"), "sys_id": s.get("sys_id")} for s in selections],
        user_query=user_query,
    )
    compat_report = build_compatibility_report(
        list(deep_rows) + list(evidence)[:analyze_n],
        partial_match=partial_match,
    )
    eng_routes = build_engineering_routes(
        user_query,
        objectives or [],
        material_proposal=None,
        lang=lang,
    )
    compat_block = format_compatibility_markdown(compat_report, lang=lang)
    brief = generate_research_brief(
        user_query,
        screening=screening,
        deep_rows=deep_rows,
        partial_match=partial_match,
        graph_reasoning=graph_pack,
        objectives=objectives,
        retrieval_stages=retrieval_stages,
        evidence=evidence,
        analyze_n=analyze_n,
        compatibility_report=compat_report,
        engineering_routes=eng_routes,
        lang=lang,
    )
    analog_candidates = discover_analog_candidates(
        evidence,
        partial_match,
        objectives or [],
        user_query,
        max_candidates=5,
        hydrate=True,
    )
    analog_filtered = filter_analog_by_compatibility(analog_candidates, evidence)
    if len(analog_filtered) < len(analog_candidates):
        screening.setdefault("analog_compat_filtered", len(analog_candidates) - len(analog_filtered))

    return {
        "screening": screening,
        "deep_rows": deep_rows,
        "brief_markdown": brief,
        "partial_match": partial_match,
        "graph_reasoning": graph_pack,
        "graph_paths_markdown": format_paths_markdown(graph_pack, lang=lang),
        "compatibility_report": compat_report,
        "compatibility_markdown": compat_block,
        "engineering_routes": eng_routes,
        "analog_candidates": analog_filtered,
        "analog_markdown": format_analog_candidates_markdown(
            analog_filtered, lang=lang
        ),
    }
