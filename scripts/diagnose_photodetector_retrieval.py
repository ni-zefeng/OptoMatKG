#!/usr/bin/env python
"""
1550 nm photodetector 检索排查脚本（五层责任链）。

用法:
  python scripts/diagnose_photodetector_retrieval.py
  python scripts/diagnose_photodetector_retrieval.py --no-pipeline   # 跳过完整管线（无 Neo4j 时）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

QUERY = (
    "I need a photodetector operating at 300 K and 1550 nm with specific detectivity "
    "D* > 5×10^11 Jones, response time < 50 ps, and dark current < 1 nA. "
    "Suggest composition, structure, and process candidates from the knowledge graph "
    "with DOI citations."
)

# 用户反馈的典型噪声证据（用于 device_relevance 复现）
SAMPLE_ROWS = [
    {
        "label": "SnO2 gas (user #1)",
        "row": {
            "doi": "10.1002adem.200700086",
            "sys_id": "10.1002adem.200700086#sys0",
            "device_name": "Nanostructures and Heterostructures",
            "materials": ["SnO2"],
            "performances": [
                "1.6, Sensitivity, 1.6, towards Ethanol at 250 °C",
                "sec, 10.0, Response time, 10",
            ],
            "retrieval_source": "per_metric:specific detectivity",
        },
    },
    {
        "label": "Si APD (user #2)",
        "row": {
            "doi": "10.10022016JA022559",
            "sys_id": "10.10022016JA022559#sys1",
            "materials": ["Silicon (Z=14)"],
            "performances": ["keV, 1.0, Energy resolution, ~1, of avalanche photodiodes"],
            "retrieval_source": "per_metric:response time",
        },
    },
    {
        "label": "ZnO UV (semantic top)",
        "row": {
            "doi": "10.1016j.sna.2016.07.026",
            "sys_id": "10.1016j.sna.2016.07.026#sys0",
            "device_name": "ZnO UV Photodetector",
            "materials": ["ZnO Thin Film"],
            "performances": ["UV photodetector"],
            "retrieval_source": "semantic_system",
        },
    },
    {
        "label": "GaInAs QWIP (expected good)",
        "row": {
            "doi": "10.111712.382122",
            "sys_id": "10.111712.382122#sys1",
            "device_name": "Photodetector",
            "materials": ["GaInAs Contact Layer"],
            "performances": ["Detectivity, 3.5 x 10^10, Specific"],
            "retrieval_source": "per_metric:specific detectivity",
        },
    },
]


def _sep(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def layer1_query_plan() -> dict:
    _sep("Layer 1 — Query normalization / plan")
    out: dict = {"ok": False}
    try:
        from agents.inverse_design_query_agent import (
            normalize_inverse_design_query,
            plan_from_normalized,
        )

        norm = normalize_inverse_design_query(QUERY, use_llm=True)
        plan = plan_from_normalized(QUERY, norm)
        out["ok"] = True
        out["objectives"] = plan.objectives
        out["material_keywords"] = plan.material_keywords
        out["metric_keywords"] = plan.metric_keywords
        out["mp_search_formulas"] = getattr(plan, "mp_search_formulas", None)
        print("objectives:", json.dumps(plan.objectives, ensure_ascii=False, indent=2))
        print("material_keywords:", plan.material_keywords)
        print("metric_keywords:", plan.metric_keywords)
        print("mp_search_formulas:", getattr(plan, "mp_search_formulas", None))
        d_star = next(
            (o for o in (plan.objectives or []) if "detectivity" in str(o.get("metric", "")).lower()),
            None,
        )
        if d_star and float(d_star.get("value", 0)) < 1e10:
            print("⚠ WARN: D* value may be under-parsed:", d_star)
    except Exception as exc:
        print(f"SKIP/FAILED: {exc}")
        out["error"] = str(exc)
    return out


def layer2_semantic_prescan() -> dict:
    _sep("Layer 2 — MatSciBERT semantic prescan (top 10)")
    out: dict = {"ok": False, "hits": []}
    try:
        from kg.matreason_embedding import index_available, semantic_search_systems

        if not index_available():
            print("SKIP: semantic index not available (embeddings/meta missing)")
            out["skip"] = "index_missing"
            return out
        hits = semantic_search_systems(QUERY, topk=10)
        out["ok"] = True
        uv_like = 0
        telecom_like = 0
        for i, h in enumerate(hits, 1):
            preview = (h.text or "")[:90].replace("\n", " ")
            low = preview.lower()
            if any(x in low for x in ("zno", "uv ", "algan", "gan ", "mos ")):
                uv_like += 1
            if any(x in low for x in ("ingaas", "inp", "qw", "1550", "1310")):
                telecom_like += 1
            print(f"  {i:2d}. score={h.score:.4f}  {h.doi}  | {preview}")
            out["hits"].append({"score": h.score, "doi": h.doi, "preview": preview})
        print(f"\nHeuristic: UV/off-band-like={uv_like}/10, telecom-like={telecom_like}/10")
        out["uv_like"] = uv_like
        out["telecom_like"] = telecom_like
        if uv_like >= 5 and telecom_like <= 1:
            print("⚠ DIAGNOSIS: semantic prescan dominated by off-band systems")
    except Exception as exc:
        print(f"FAILED: {exc}")
        out["error"] = str(exc)
    return out


def layer3_per_metric_queries() -> dict:
    _sep("Layer 3 — per-metric KG query terms (no Neo4j call)")
    out: dict = {"ok": False}
    try:
        from kg.per_metric_retrieval import build_per_metric_queries
        from agents.inverse_design_query_agent import (
            normalize_inverse_design_query,
            plan_from_normalized,
        )

        norm = normalize_inverse_design_query(QUERY, use_llm=False)
        plan = plan_from_normalized(QUERY, norm)
        if not plan.objectives:
            from kg.inverse_design_pipeline import InverseDesignPlan

            plan = InverseDesignPlan.from_user_query(QUERY)
        queries = build_per_metric_queries(plan, plan.objectives or [])
        out["ok"] = True
        out["queries"] = queries
        for q in queries:
            print(
                f"  metric={q.get('metric')!r}  "
                f"terms={q.get('metric_keywords')!r}  "
                f"materials={q.get('material_keywords')!r}"
            )
        print(
            "\nNote: broad terms like 'sensitivity' / 'response time' without unit gates "
            "can match gas-sensor rows in KG."
        )
    except Exception as exc:
        print(f"FAILED: {exc}")
        out["error"] = str(exc)
    return out


def layer4_device_filter_on_samples() -> dict:
    _sep("Layer 4 — device_relevance on sample evidence rows")
    from kg.device_relevance import assess_device_relevance, deep_fetch_device_filter_enabled

    print(f"DEEP_FETCH_DEVICE_FILTER enabled: {deep_fetch_device_filter_enabled()}")
    print("(Filter applies to deep-fetch by default, NOT main Top-20 evidence pool)\n")

    out: dict = {"ok": True, "verdicts": []}
    blocked_in_pool = 0
    for item in SAMPLE_ROWS:
        v = assess_device_relevance(item["row"], QUERY)
        rel = bool(v.get("relevant"))
        if not rel:
            blocked_in_pool += 1
        print(
            f"  [{item['label']}] relevant={rel}  score={v.get('score')}  "
            f"reason={v.get('reason')}"
        )
        out["verdicts"].append({"label": item["label"], **v})
    print(
        f"\n{blocked_in_pool}/{len(SAMPLE_ROWS)} sample rows would be BLOCKED by filter, "
        "but still appear in Top-20 today (filter not wired to main pool)."
    )
    out["blocked_count"] = blocked_in_pool
    return out


def layer5_full_pipeline(run_pipeline: bool) -> dict:
    _sep("Layer 5 — Full pipeline (if Neo4j + deps available)")
    out: dict = {"ok": False}
    if not run_pipeline:
        print("SKIP: --no-pipeline")
        out["skip"] = True
        return out
    try:
        from kg.inverse_design_pipeline import InverseDesignPlan, run_inverse_design_retrieval

        plan = InverseDesignPlan.from_user_query(QUERY, topk=20)
        result = run_inverse_design_retrieval(QUERY, plan=plan)
        out["ok"] = True
        out["retrieval_mode"] = result.retrieval_mode
        out["stages"] = result.stages
        print("stages:", " → ".join(result.stages))
        print("retrieval_mode:", result.retrieval_mode)
        print("hit_count:", result.hit_count)
        print("\nSemantic top-3:")
        for h in (result.semantic_hits or [])[:3]:
            print(f"  {h}")

        src_ctr = Counter(r.get("retrieval_source") or "?" for r in result.evidence)
        print("\nEvidence retrieval_source counts:", dict(src_ctr))
        print("\nTop-10 evidence (doi | source | device filter):")
        from kg.device_relevance import assess_device_relevance

        blocked = 0
        for i, row in enumerate(result.evidence[:10], 1):
            v = assess_device_relevance(row, QUERY)
            rel = bool(v.get("relevant"))
            if not rel:
                blocked += 1
            doi = row.get("doi", "")
            print(
                f"  {i:2d}. {doi}  src={row.get('retrieval_source')}  "
                f"filter_relevant={rel}  ({v.get('reason')})"
            )
        out["top10_blocked_by_filter"] = blocked
        print(f"\nTop-10中若启用主池过滤将剔除: {blocked}/10")
    except Exception as exc:
        print(f"FAILED: {exc}")
        out["error"] = str(exc)
    return out


def print_summary(results: dict) -> None:
    _sep("SUMMARY — root causes & recommended fixes")
    issues = []
    if results.get("l2", {}).get("uv_like", 0) >= 5:
        issues.append("L2 semantic prescan: off-band UV/GaN/Si dominate Top-10")
    if results.get("l4", {}).get("blocked_count", 0) >= 2:
        issues.append(
            "L4 device filter would block noise rows but is NOT applied to main evidence pool"
        )
    if results.get("l5", {}).get("top10_blocked_by_filter", 0) >= 3:
        issues.append(
            f"L5 live pipeline: {results['l5']['top10_blocked_by_filter']}/10 Top hits "
            "are filter-blocked for photodetector@1550nm"
        )
    src = results.get("l5", {}).get("evidence_sources") if "evidence_sources" in results.get("l5", {}) else None
    if not issues and results.get("l5", {}).get("ok"):
        issues.append("Run completed; inspect per_metric:* share in source counts above")

    if not issues:
        issues.append("Could not run full pipeline; see Layer 1–4 outputs above")

    for i, msg in enumerate(issues, 1):
        print(f"  {i}. {msg}")

    print("\nRecommended fix order:")
    print("  P0  Wire assess_device_relevance into inverse_design_pipeline before diversify_evidence_topk")
    print("  P0  per_metric: block gas-sensor patterns + require telecom materials for 1550nm queries")
    print("  P1  Enrich semantic_query with InGaAs/InP/1550nm; MP band-gap prescreen earlier")
    print("  P1  UI: show gap/partial-match above raw evidence cards")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-pipeline", action="store_true", help="Skip Layer 5 (no Neo4j)")
    args = parser.parse_args()

    results = {
        "l1": layer1_query_plan(),
        "l2": layer2_semantic_prescan(),
        "l3": layer3_per_metric_queries(),
        "l4": layer4_device_filter_on_samples(),
        "l5": layer5_full_pipeline(not args.no_pipeline),
    }
    print_summary(results)


if __name__ == "__main__":
    main()
