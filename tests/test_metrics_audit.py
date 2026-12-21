"""KG-audited Matches vs inflated LLM metrics_covered."""

from __future__ import annotations

from kg.evidence_quality import (
    RETRIEVAL_WEAK_PARTIAL,
    assess_retrieval_mode,
    audit_metrics_for_row,
    audit_selection_metrics,
)


def _qwip_row():
    return {
        "doi": "10.1/b",
        "sys_id": "b#0",
        "performances": ["Detectivity, 3.5 x 10^10, Specific"],
    }


OBJECTIVES = [
    {"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"},
    {"metric": "response time", "op": "<", "value": 50, "unit": "ps"},
]


def test_audit_does_not_count_below_target_as_covered():
    audited = audit_metrics_for_row(_qwip_row(), OBJECTIVES)
    assert audited["metrics_covered"] == []
    assert any("below target" in p for p in audited["metrics_partial"])
    assert "response time" in audited["metrics_missing"]


def test_audit_selection_overwrites_llm_inflated_matches():
    evidence = [_qwip_row()]
    selections = [
        {
            "rank": 1,
            "doi": "10.1/b",
            "sys_id": "b#0",
            "metrics_covered": ["specific detectivity", "response time"],
            "metrics_missing": [],
        }
    ]
    out = audit_selection_metrics(selections, evidence, OBJECTIVES)
    assert out[0]["metrics_covered"] == []
    assert out[0].get("metrics_audited") is True


def test_weak_mode_when_only_off_target_numeric():
    row = {
        "doi": "10.1/x",
        "sys_id": "x#0",
        "performances": ["Detectivity, 3.5 x 10^10, Specific"],
        "semantic_score": 0.9,
    }
    mode = assess_retrieval_mode([row], objectives=OBJECTIVES, semantic_hits=[])
    assert mode == RETRIEVAL_WEAK_PARTIAL
