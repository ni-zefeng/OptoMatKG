"""
OptoMatKG literature retrieval UI (Streamlit, English-only for manuscript screenshots).

Run:
  streamlit run ui_streamlit.py
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, List

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

import streamlit as st

from kg.doi_normalize import normalize_study_doi
from kg.research_brief import ANALYZE_TOP_N, DEEP_FETCH_N, run_research_brief_pipeline
from kg.strict_pd_retrieval import format_strict_summary_markdown
from kg.analog_discovery import format_analog_candidates_markdown
from kg.ga_bridge import format_ga_proposal_markdown, run_ga_after_retrieval
from kg.engineering_routes import (
    build_engineering_routes,
    format_engineering_routes_markdown,
)
from kg.ui_i18n import UI_LANG, t


def _canonical_doi(doi: str) -> str:
    """KG 内部常为无斜杠文件名 stem；展示/外链前还原为标准 DOI。"""
    raw = str(doi or "").strip()
    if raw.lower().startswith("https://doi.org/"):
        raw = raw.split("doi.org/", 1)[-1]
    return normalize_study_doi(raw)


def _doi_markdown_link(doi: str) -> str:
    canonical = _canonical_doi(doi)
    if not canonical:
        return "—"
    return f"[{canonical}](https://doi.org/{canonical})"


def _short_sys_label(row: dict) -> str:
    """证据卡片标题：优先系统名，否则仅显示 sys 后缀（如 sys0）。"""
    name = (row.get("system_name") or row.get("device_name") or "").strip()
    if name:
        return name
    sys_id = str(row.get("sys_id") or "").strip()
    if "#" in sys_id:
        return sys_id.split("#", 1)[-1]
    return sys_id or "(system)"


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    for name in ("httpx", "httpcore", "urllib3", "watchfiles"):
        logging.getLogger(name).setLevel(logging.WARNING)


@st.cache_resource
def _init_app() -> bool:
    _configure_logging()
    return True


@st.cache_data(show_spinner=False)
def _cached_retrieval(query: str, topk: int):
    """Same query + top-K returns the same retrieval within a Streamlit server session."""
    return _run_retrieval(query, topk=topk)


@st.cache_data(show_spinner=False)
def _cached_research_brief(
    query: str,
    evidence_json: str,
    objectives_json: str,
    stages_json: str,
):
    """Cache brief for identical retrieval output (avoids LLM re-phrasing on re-render)."""
    evidence = json.loads(evidence_json)
    objectives = json.loads(objectives_json)
    stages = json.loads(stages_json)
    return run_research_brief_pipeline(
        query,
        evidence,
        objectives=objectives,
        retrieval_stages=stages,
        lang=UI_LANG,
    )


def _run_retrieval(query: str, *, topk: int):
    from kg.inverse_design_pipeline import InverseDesignPlan, run_inverse_design_retrieval
    from tools.neo4j_kg import kg_search_inverse_design

    plan = None
    try:
        from agents.inverse_design_query_agent import (
            normalize_inverse_design_query,
            plan_from_normalized,
        )

        norm = normalize_inverse_design_query(query, use_llm=True)
        plan = plan_from_normalized(query, norm)
        plan.topk = topk
    except Exception:
        logging.warning("LLM query normalization failed, using heuristic plan", exc_info=True)
        plan = InverseDesignPlan.from_user_query(query, topk=topk)

    return run_inverse_design_retrieval(
        query,
        plan=plan,
        kg_search=kg_search_inverse_design.invoke,
        use_llm_normalizer=False,
    )


def _fmt_list(items: Any, *, limit: int = 12) -> str:
    if not items:
        return "—"
    if isinstance(items, str):
        return items[:500]
    out: List[str] = []
    for it in items[:limit]:
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, dict):
            parts = [str(v) for v in it.values() if v]
            out.append(", ".join(parts) if parts else json.dumps(it, ensure_ascii=False))
        else:
            out.append(str(it))
    return "; ".join(out) if out else "—"


def _format_plan_summary(plan) -> str:
    mp_formulas = getattr(plan, "mp_search_formulas", None) or []
    lines = [
        f"- **metric_keywords**: `{plan.metric_keywords or t('plan_empty')}`",
        f"- **material_keywords**: `{plan.material_keywords or t('plan_empty')}`",
        f"- **semantic_query**: {(plan.semantic_query or '')[:120]}",
        f"- **MP**: {', '.join(mp_formulas[:8]) or t('plan_none')}",
        f"- **topk**: {plan.topk}",
    ]
    if plan.objectives:
        lines.append(f"- **{t('plan_objectives')}**: `{plan.objectives}`")
    return "\n".join(lines)


def _format_unified_gaps(screening: dict) -> str:
    gaps = screening.get("unified_gap_summary") or []
    if not gaps:
        return ""
    return t("hdr_unified_gaps") + "\n" + "\n".join(f"- {g}" for g in gaps)


def _format_screening_table(screening: dict, *, compact: bool = False) -> str:
    lines: List[str] = []
    if not compact:
        unified = _format_unified_gaps(screening)
        if unified:
            lines.append(unified + "\n")
    note = screening.get("screening_note") or ""
    if note and not compact:
        lines.append(f"> {note}\n")
    excluded = screening.get("device_filter_excluded") or []
    if excluded and compact:
        lines.append("**Excluded before deep-fetch:**\n" + "\n".join(f"- {x}" for x in excluded[:5]))
    for sel in screening.get("selections") or []:
        if compact:
            partial = sel.get("metrics_partial") or []
            partial_txt = ", ".join(partial) if partial else ""
            block = (
                f"**#{sel.get('rank', '?')}** `{sel.get('sys_id')}` "
                f"({_doi_markdown_link(str(sel.get('doi') or ''))}) "
                f"— {t('scr_relevance')} {sel.get('relevance_score', '?')}/100  \n"
                f"- {t('scr_covered')}: {', '.join(sel.get('metrics_covered') or []) or '—'}  \n"
            )
            if partial_txt:
                block += f"- {t('scr_partial')}: {partial_txt}  \n"
            block += (
                f"- {t('scr_missing')}: {', '.join(sel.get('metrics_missing') or []) or '—'}  \n"
                f"- {t('scr_reason')}: {sel.get('rationale') or '—'}"
            )
            lines.append(block)
        else:
            gaps = sel.get("critical_gaps") or []
            gap_txt = "; ".join(gaps) if gaps else "—"
            block = (
                f"**#{sel.get('rank', '?')}** `{sel.get('sys_id')}` "
                f"({_doi_markdown_link(str(sel.get('doi') or ''))}) "
                f"— {t('scr_relevance')} {sel.get('relevance_score', '?')}/100  \n"
                f"- {t('scr_covered')}: {', '.join(sel.get('metrics_covered') or []) or '—'}  \n"
            )
            if sel.get("metrics_partial"):
                block += f"- {t('scr_partial')}: {', '.join(sel.get('metrics_partial') or [])}  \n"
            block += (
                f"- {t('scr_missing')}: {', '.join(sel.get('metrics_missing') or []) or '—'}  \n"
                f"- {t('scr_gap')}: {gap_txt}  \n"
                f"- {t('scr_reason')}: {sel.get('rationale') or '—'}"
            )
            lines.append(block)
    return "\n\n".join(lines) if lines else t("no_screening")


def _format_deep_rows(deep_rows: List[dict]) -> str:
    if not deep_rows:
        return t("no_deep")
    blocks: List[str] = []
    for i, row in enumerate(deep_rows, start=1):
        doi = row.get("doi") or ""
        sys_id = row.get("sys_id") or ""
        name = row.get("system_name") or row.get("device_name") or sys_id
        blocks.append(
            f"### {t('deep_n')} {i}. {name}\n"
            f"**DOI** {_doi_markdown_link(doi)} | **sys_id** `{sys_id}`  \n"
            f"**{t('field_materials')}** {_fmt_list(row.get('materials'))}  \n"
            f"**{t('field_processes')}** {_fmt_list(row.get('processes'))}  \n"
            f"**{t('field_perf')}** {_fmt_list(row.get('performances'), limit=20)}  \n"
            f"**{t('field_char')}** {_fmt_list(row.get('characterizations'))}  \n"
            f"**{t('field_prop')}** {_fmt_list(row.get('material_properties'), limit=15)}"
        )
    return "\n\n".join(blocks)


def _format_evidence_cards(evidence: List[dict]) -> str:
    if not evidence:
        return t("no_evidence")

    blocks: List[str] = []
    for i, row in enumerate(evidence, start=1):
        doi = row.get("doi") or ""
        sys_id = row.get("sys_id") or ""
        score = row.get("semantic_score")
        source = row.get("retrieval_source") or ""
        score_txt = f" | score {score}" if score is not None else ""
        tier = row.get("evidence_tier_label") or ""
        tier_txt = f" | {t('field_evidence_tier')}: `{tier}`" if tier else ""
        blocks.append(
            f"### {i}. {_short_sys_label(row)}{score_txt}{tier_txt}\n"
            f"**DOI** {_doi_markdown_link(doi)}  \n"
            f"**sys_id** `{sys_id}`  \n"
            f"**{t('field_source')}** `{source}`  \n"
            f"**{t('field_materials')}** {_fmt_list(row.get('materials'))}  \n"
            f"**{t('field_processes')}** {_fmt_list(row.get('processes'))}  \n"
            f"**{t('field_perf')}** {_fmt_list(row.get('performances'))}  \n"
            f"**{t('field_char')}** {_fmt_list(row.get('characterizations'))}  \n"
            f"**{t('field_prop')}** {_fmt_list(row.get('material_properties'))}"
        )
    return "\n\n".join(blocks)


def _partial_status_label(vs: str) -> str:
    return {
        "meets_target": t("partial_vs_meets"),
        "below_target": t("partial_vs_below"),
        "above_target": t("partial_vs_above"),
        "reported_unclear": t("partial_vs_unclear"),
        "mentioned_only": t("partial_vs_mentioned"),
        "off_target": t("partial_vs_off"),
    }.get(vs, vs or "—")


def _format_partial_match_block(partial: dict) -> str:
    if not partial or not partial.get("any_partial_match"):
        return t("partial_none")
    lines: List[str] = [t("hdr_partial_note", n=ANALYZE_TOP_N)]
    for block in partial.get("per_metric") or []:
        metric = block.get("metric") or "?"
        target = block.get("target") or ""
        leaders = block.get("leaders") or []
        if not leaders:
            lines.append(f"- **{metric}** ({target}): _not reported in Top-{ANALYZE_TOP_N}_")
            continue
        for leader in leaders:
            doi = leader.get("doi") or ""
            sys_id = leader.get("sys_id") or ""
            vs = _partial_status_label(str(leader.get("vs_target") or ""))
            snips = leader.get("kg_snippets") or []
            snip_txt = snips[0][:120] + "…" if snips and len(snips[0]) > 120 else (snips[0] if snips else "—")
            parsed = leader.get("parsed_value")
            parsed_unit = leader.get("parsed_unit") or ""
            val_txt = f" ({parsed:.2e} {parsed_unit})" if parsed is not None else ""
            lines.append(
                f"- **{metric}** ({target}): `{sys_id}` "
                f"({_doi_markdown_link(doi)}) — **{vs}**{val_txt}  \n"
                f"  KG: {snip_txt}"
            )
    clusters = partial.get("material_clusters") or []
    if clusters:
        lines.append("\n**Material clusters (by KG materials field):**")
        for c in clusters:
            metrics = ", ".join(c.get("metrics_present") or []) or "—"
            lines.append(f"- {c.get('label')}: metrics touched — {metrics}")
    return "\n".join(lines)


def _format_retrieval_plan_block(result) -> str:
    """Plan and pipeline metadata shown before evidence."""
    plan = result.plan
    parts = [
        t("hdr_plan"),
        _format_plan_summary(plan),
    ]
    if result.stages:
        parts.append(f"\n{t('hdr_stages')}: `{' → '.join(result.stages)}`")
    if result.mp_prescreen:
        mp_top = ", ".join(
            f"{r.get('formula')} (Eg={r.get('band_gap_ev')} eV)"
            for r in result.mp_prescreen[:5]
        )
        parts.append(f"\n{t('hdr_mp')}: {mp_top}")
    universe = getattr(result, "material_universe", None) or []
    if universe:
        parts.append(f"\n{t('hdr_material_universe')}: `{', '.join(universe[:12])}`")
    if result.semantic_hits:
        parts.append(f"\n{t('hdr_sem')}: `{result.semantic_hits[:3]}`")
    parts.append(
        f"\n{t('hdr_hits')}: {result.hit_count}  \n"
        f"{t('hdr_mode')}: `{result.retrieval_mode}`"
    )
    if getattr(result, "strict_summary", None):
        parts.append("\n---\n" + format_strict_summary_markdown(result.strict_summary))
    return "\n".join(parts)


def _format_retrieval_reply(
    result,
    *,
    brief_pack: dict | None = None,
    include_brief: bool = True,
    ga_pack: dict | None = None,
    include_ga: bool = False,
    engineering_routes_md: str = "",
) -> str:
    plan = result.plan
    parts: List[str] = []

    # 1. Retrieval plan
    parts.append(_format_retrieval_plan_block(result))
    parts.append("\n---")

    # 2. KG evidence cards
    parts.append(t("hdr_results"))
    parts.append(t("hdr_cards", k=plan.topk))
    parts.append(_format_evidence_cards(result.evidence))

    analogs = getattr(result, "analog_candidates", None) or []
    if analogs:
        parts.append("\n---")
        parts.append(t("hdr_analog"))
        parts.append(t("hdr_analog_note"))
        parts.append(format_analog_candidates_markdown(analogs, lang=UI_LANG))

    if include_ga and ga_pack:
        parts.append("\n---")
        parts.append(t("hdr_ga"))
        parts.append(t("hdr_ga_note"))
        parts.append(format_ga_proposal_markdown(ga_pack, lang=UI_LANG))

    if engineering_routes_md:
        parts.append("\n---")
        parts.append(engineering_routes_md)

    # 3. Deep-fetch on priority systems
    if include_brief and brief_pack:
        partial = brief_pack.get("partial_match") or {}
        if partial:
            parts.append("\n---")
            parts.append(t("hdr_partial"))
            parts.append(_format_partial_match_block(partial))
        brief_analogs = brief_pack.get("analog_candidates") or []
        if brief_analogs and not analogs:
            parts.append("\n---")
            parts.append(t("hdr_analog"))
            parts.append(brief_pack.get("analog_markdown") or format_analog_candidates_markdown(
                brief_analogs, lang=UI_LANG
            ))
        parts.append("\n---")
        parts.append(t("hdr_priority", n=ANALYZE_TOP_N, d=DEEP_FETCH_N))
        parts.append(_format_screening_table(brief_pack.get("screening") or {}, compact=True))
        parts.append("\n" + t("hdr_deep"))
        parts.append(_format_deep_rows(brief_pack.get("deep_rows") or []))

        graph_md = brief_pack.get("graph_paths_markdown") or ""
        if graph_md and "_No intra-study" not in graph_md:
            parts.append("\n---")
            parts.append(t("hdr_graph_paths"))
            parts.append(t("hdr_graph_note"))
            parts.append(graph_md)
            parts.append(f"\n*{t('graph_fig_hint')}*")

        # 4. Gap analysis and next steps (last)
        parts.append("\n---")
        parts.append(t("hdr_brief"))
        parts.append(t("hdr_brief_note"))
        parts.append(brief_pack.get("brief_markdown") or "_")

    return "\n".join(parts)


def _sidebar_status() -> tuple[int, bool, bool]:
    st.subheader(t("sidebar_status"))
    st.markdown(t("sidebar_flow"))
    st.divider()
    topk = st.slider(t("slider_topk"), min_value=5, max_value=50, value=20, step=5)
    enable_brief = st.checkbox(
        t("checkbox_brief", n=ANALYZE_TOP_N, d=DEEP_FETCH_N),
        value=True,
    )
    enable_ga = st.checkbox(t("checkbox_ga"), value=True)
    return topk, enable_brief, enable_ga


def main() -> None:
    _init_app()

    st.set_page_config(
        page_title=t("page_title"),
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title(t("page_title"))
    st.markdown(t("page_intro"))
    st.caption(t("page_caption"))

    with st.sidebar:
        topk, enable_brief, enable_ga = _sidebar_status()
        if st.button(t("btn_example"), use_container_width=True):
            st.session_state["pending_prompt"] = t("example_query")
        if st.button(t("btn_clear_chat"), use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input(t("chat_input"))
    if st.session_state.get("pending_prompt"):
        prompt = st.session_state.pop("pending_prompt")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            progress = st.status(t("status_processing"), expanded=True)
            full = ""
            try:
                progress.write(t("step_retrieve"))
                result = _cached_retrieval(prompt, topk)

                brief_pack = None
                ga_pack = None
                if enable_ga and result.evidence:
                    progress.write("Running GA design optimization (device proxies)…")
                    ga_pack = run_ga_after_retrieval(
                        result,
                        population_size=12,
                        generations=8,
                    )

                if enable_brief and result.evidence:
                    progress.write(t("step_brief", n=ANALYZE_TOP_N, d=DEEP_FETCH_N))
                    brief_pack = _cached_research_brief(
                        prompt,
                        json.dumps(result.evidence, ensure_ascii=False, sort_keys=True),
                        json.dumps(result.plan.objectives, ensure_ascii=False, sort_keys=True),
                        json.dumps(result.stages, ensure_ascii=False),
                    )
                    progress.write(t("step_report"))

                eng_md = format_engineering_routes_markdown(
                    build_engineering_routes(
                        prompt,
                        result.plan.objectives,
                        ga_pack=ga_pack,
                        material_proposal=getattr(result, "material_proposal", None),
                        lang=UI_LANG,
                    ),
                    lang=UI_LANG,
                )

                full = _format_retrieval_reply(
                    result,
                    brief_pack=brief_pack,
                    include_brief=enable_brief and bool(result.evidence),
                    ga_pack=ga_pack,
                    include_ga=enable_ga and bool(result.evidence),
                    engineering_routes_md=eng_md,
                )
                placeholder.markdown(full)
                progress.update(label=t("status_done"), state="complete", expanded=False)
            except Exception as e:
                progress.update(label=t("status_error"), state="error", expanded=True)
                full = t("error_body", err=e)
                placeholder.markdown(full)
                logging.exception("retrieval failed")

            st.session_state.messages.append({"role": "assistant", "content": full})


def _launch_streamlit() -> None:
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", __file__, *sys.argv[1:]],
        check=False,
    )


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        main()
    else:
        _launch_streamlit()
