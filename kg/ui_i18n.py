"""Streamlit UI strings (English only, for manuscript screenshots)."""

from __future__ import annotations

from typing import Dict

UI_LANG = "en"

_STRINGS: Dict[str, str] = {
    "page_title": "OptoMatKG Literature Retrieval",
    "page_intro": (
        "**Literature-grounded retrieval** for optoelectronic materials: map natural-language "
        "requirements to OptoMatKG records with **DOI-traceable** evidence cards; optional "
        "**research brief** for prioritization and next-step planning."
    ),
    "page_caption": "First query may take tens of seconds (MatBERT, Neo4j, LLM).",
    "sidebar_status": "System status",
    "sidebar_flow": (
        "**Pipeline**  \n"
        "Query normalization → MP prescreen → MatBERT → per-metric KG → "
        "evidence cards → optional multi-anchor analogy"
    ),
    "sidebar_brief": (
        "**Research brief (optional)**  \n"
        "Top-{n} LLM screen → deep-fetch {d} → next-step plan"
    ),
    "index_ready": "✅ Ready",
    "index_missing": "⚠️ Missing (run build_system_embeddings.py first)",
    "slider_topk": "Top-K candidates",
    "checkbox_brief": "Enable research brief (Top-{n} screen, deep-fetch {d})",
    "btn_example": "Load example (1550 nm photodetector)",
    "btn_clear_chat": "Clear chat",
    "chat_input": "Enter performance requirements or a retrieval query…",
    "status_processing": "OptoMatKG processing…",
    "step_retrieve": "① Parse query and retrieve from KG…",
    "step_brief": "② LLM screens Top-{n}, deep-fetches {d}…",
    "step_report": "③ Generate research brief…",
    "status_done": "Done",
    "status_error": "Error",
    "error_body": "**Error**: {err}\n\nCheck Neo4j, LLM API, and semantic index settings.",
    "hdr_brief": "#### Analysis and research brief",
    "hdr_brief_note": (
        "_Gap assessment and next-step suggestions (LLM; performance values from "
        "KG deep-fetch only)._"
    ),
    "hdr_results": "#### Retrieval results",
    "hdr_partial": "#### Partial metric leaders (KG-scored)",
    "hdr_analog": "#### Hypothesis candidates (MatBERT multi-anchor)",
    "hdr_analog_note": (
        "_Systems similar to per-metric KG leaders but missing key fields; "
        "not counted as graph-evidenced performance._"
    ),
    "hdr_partial_note": (
        "_Per-metric best matches from Top-{n} evidence; "
        "no single record may satisfy all targets._"
    ),
    "partial_none": "_No metric-level matches in retrieved evidence._",
    "partial_vs_meets": "meets target",
    "partial_vs_below": "below target",
    "partial_vs_above": "above target",
    "partial_vs_unclear": "reported (value unclear)",
    "partial_vs_mentioned": "mentioned only",
    "partial_vs_off": "off-target band",
    "hdr_graph_paths": "#### Intra-study graph paths (Phase 1)",
    "hdr_graph_note": (
        "_Cypher-expanded Material/Process/Performance chains within each deep-fetch anchor (same DOI)._"
    ),
    "graph_fig_hint": (
        "To export path figures for the manuscript, set env `GRAPH_REASONING_EXPORT_FIG=1` "
        "(saved under `figures/manuscript/graph_reasoning/`)."
    ),
    "hdr_priority": "#### Priority systems selected for deep-fetch (Top-{n} → {d})",
    "hdr_deep": "#### KG deep-fetch details",
    "hdr_plan": "#### Retrieval plan",
    "hdr_stages": "**Stages**",
    "hdr_mp": "**MP prescreen**",
    "hdr_material_universe": "**Material universe (dynamic)**",
    "hdr_ga": "#### Design proposal (GA optimization)",
    "hdr_ga_note": (
        "_Proxy bandgap from evolutionary search; **not** literature-evidenced. "
        "Use when KG shows performance gaps._"
    ),
    "checkbox_ga": "Run GA design optimization after retrieval (proxy bandgap)",
    "field_evidence_tier": "Evidence tier",
    "hdr_sem": "**Semantic top-3**",
    "hdr_hits": "**Hits**",
    "hdr_mode": "**Evidence mode**",
    "hdr_cards": "#### Evidence cards (Top-{k} from KG; values not rewritten by LLM)",
    "hdr_unified_gaps": "**Critical gaps (merged)**",
    "scr_covered": "Meets target (KG)",
    "scr_partial": "Reported off-target (KG)",
    "scr_missing": "Missing metrics",
    "scr_gap": "Critical gaps",
    "scr_reason": "Rationale",
    "scr_relevance": "Relevance",
    "no_screening": "_No screening results_",
    "no_deep": "_Deep-fetch returned no rows (check Neo4j)._",
    "no_evidence": "No DOI-linked evidence found. Check Neo4j, index, or rephrase the query.",
    "deep_n": "Deep-fetch",
    "field_materials": "Materials",
    "field_processes": "Processes",
    "field_perf": "Performance",
    "field_char": "Characterization",
    "field_prop": "Properties",
    "field_source": "Source",
    "plan_empty": "(empty)",
    "plan_none": "(none)",
    "plan_objectives": "Numeric objectives",
    "example_query": (
        "I need a photodetector operating at 300 K and 1550 nm with specific detectivity "
        "D* > 5×10^11 Jones, response time < 50 ps, and dark current < 1 nA. "
        "Suggest composition, structure, and process candidates from the knowledge graph "
        "with DOI citations."
    ),
}


def t(key: str, **fmt) -> str:
    text = _STRINGS.get(key, key)
    return text.format(**fmt) if fmt else text
