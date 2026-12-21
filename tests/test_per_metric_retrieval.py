"""Tests for per-metric KG supplement (no Neo4j required)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from kg.per_metric_retrieval import (
    build_per_metric_queries,
    diversify_evidence_topk,
    supplement_evidence_per_metric,
)


@dataclass
class _Plan:
    user_query: str
    material_keywords: str = ""
    mp_search_formulas: List[str] = field(default_factory=list)
    objectives: List[dict] = field(default_factory=list)
    topk: int = 20


def test_build_per_metric_queries_telecom():
    plan = _Plan(
        user_query="1550 nm photodetector D* response time dark current 300K",
        material_keywords="",
        mp_search_formulas=["InGaAs"],
        objectives=[
            {"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"},
            {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"},
        ],
    )
    queries = build_per_metric_queries(plan, plan.objectives)
    assert len(queries) == 2
    d_star = next(q for q in queries if q["metric"] == "specific detectivity")
    assert "detectivity" in d_star["metric_keywords"]
    assert "InGaAs" in d_star["material_keywords"]
    assert "GeSn" in d_star["material_keywords"]
    wl = next(q for q in queries if q["metric"] == "wavelength")
    assert "1550" in wl["metric_keywords"]
    assert "InGaAs" in wl["material_keywords"]


def test_diversify_reserves_per_metric_slots():
    rows = [
        {"doi": "a", "sys_id": "a#0", "semantic_score": 0.99, "retrieval_source": "semantic_system"},
        {"doi": "b", "sys_id": "b#0", "semantic_score": 0.95, "retrieval_source": "semantic_system"},
        {
            "doi": "c",
            "sys_id": "c#0",
            "semantic_score": 0.58,
            "retrieval_source": "per_metric:dark current",
            "per_metric_target": "dark current",
            "device_name": "Photodetector",
            "materials": ["InGaAs"],
            "performances": ["Detectivity, 1e11, Specific"],
        },
    ]
    objs = [{"metric": "dark current"}]
    out = diversify_evidence_topk(rows, objs, topk=2)
    assert any(r.get("doi") == "c" for r in out)
    assert len(out) == 2


def test_diversify_skips_irrelevant_per_metric_slot():
    query = "1550 nm photodetector D* response time dark current 300K"
    rows = [
        {"doi": "a", "sys_id": "a#0", "semantic_score": 0.99, "retrieval_source": "semantic_system"},
        {
            "doi": "gas",
            "sys_id": "gas#0",
            "semantic_score": 0.70,
            "retrieval_source": "per_metric:temperature",
            "per_metric_target": "temperature",
            "materials": ["SnO2"],
            "performances": ["towards Ethanol at 250 °C", "sec, 10.0, Response time, 10"],
        },
        {
            "doi": "pd",
            "sys_id": "pd#0",
            "semantic_score": 0.65,
            "retrieval_source": "per_metric:dark current",
            "per_metric_target": "dark current",
            "device_name": "Photodetector",
            "materials": ["InGaAs"],
            "performances": ["Dark current, 1 nA"],
        },
    ]
    objs = [{"metric": "temperature"}, {"metric": "dark current"}]
    out = diversify_evidence_topk(rows, objs, topk=2, user_query=query)
    dois = [r.get("doi") for r in out]
    assert "gas" not in dois
    assert "pd" in dois


def test_supplement_merges_mock_kg():
    plan = _Plan(
        user_query="photodetector",
        objectives=[{"metric": "response time", "op": "<", "value": 50, "unit": "ps"}],
        topk=10,
    )

    def fake_kg(params):
        assert "response time" in params["metric_keywords"]
        return '[{"doi":"10.1/x","sys_id":"x#0","materials":["InGaAs"]}]'

    merged, stages = supplement_evidence_per_metric(
        [],
        plan,
        kg_search=fake_kg,
        per_metric_topk=5,
        max_pool=20,
    )
    assert merged[0]["retrieval_source"] == "per_metric:response time"
    assert any(s.startswith("per_metric_kg:") for s in stages)
