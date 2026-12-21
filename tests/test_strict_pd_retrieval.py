"""Strict telecom photodetector conjunctive retrieval (no Neo4j)."""

from __future__ import annotations

from kg.strict_pd_retrieval import (
    build_strict_retrieval_summary,
    is_strict_telecom_pd_query,
    row_covers_wavelength,
    row_has_dual_core_fields,
    row_off_band_gaas,
    strict_finalize_topk,
)

QUERY = "1550 nm photodetector D* > 5e11 Jones, response time < 50 ps, dark current < 1 nA, 300 K"
OBJECTIVES = [
    {"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"},
    {"metric": "response time", "op": "<", "value": 50, "unit": "ps"},
    {"metric": "dark current", "op": "<", "value": 1, "unit": "nA"},
    {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"},
    {"metric": "temperature", "op": "=", "value": 300, "unit": "K"},
]


def _ingaasp_band_only():
    return {
        "doi": "10.1/a",
        "sys_id": "a#0",
        "device_name": "Photodetector",
        "materials": ["GaInAsP", "InAs", "InP"],
        "performances": ["Wavelength range, 1556 nm ~ 1401 nm, Low Temperature"],
        "semantic_score": 0.6,
    }


def _qwip_partial():
    return {
        "doi": "10.1/b",
        "sys_id": "b#0",
        "device_name": "Photodetector",
        "materials": ["GaInAs"],
        "performances": ["Detectivity, 3.5 x 10^10, Specific"],
        "semantic_score": 0.7,
    }


def _dual_field_weak_d():
    return {
        "doi": "10.1/c",
        "sys_id": "c#0",
        "device_name": "Photodetector",
        "materials": ["InGaAs"],
        "performances": [
            "Detectivity, 6.0 x 10^11, Specific",
            "Response time, 42 ps",
            "Wavelength, 1550 nm",
        ],
        "semantic_score": 0.55,
    }


def _gaas_1300():
    return {
        "doi": "10.1/d",
        "sys_id": "d#0",
        "device_name": "Photodetector",
        "materials": ["GaAs"],
        "performances": ["Carrier lifetime, 79 ps", "Wavelength, 1300 nm"],
        "semantic_score": 0.95,
    }


def test_detects_strict_query():
    assert is_strict_telecom_pd_query(QUERY, OBJECTIVES)


def test_band_only_not_dual_field():
    assert row_covers_wavelength(_ingaasp_band_only(), 1550)
    assert not row_has_dual_core_fields(_ingaasp_band_only())


def test_gaas_off_band():
    assert row_off_band_gaas(_gaas_1300(), 1550)


def test_strict_finalize_prefers_dual_field_over_gaas():
    rows = [_gaas_1300(), _ingaasp_band_only(), _qwip_partial(), _dual_field_weak_d()]
    out = strict_finalize_topk(rows, OBJECTIVES, QUERY, topk=3)
    dois = [r["doi"] for r in out]
    assert dois[0] == "10.1/c"
    assert "10.1/d" not in dois


def test_summary_counts_gaps():
    rows = [_ingaasp_band_only(), _qwip_partial(), _gaas_1300()]
    summary = build_strict_retrieval_summary(rows, OBJECTIVES, QUERY)
    assert summary["wavelength_match_count"] >= 1
    assert summary["with_both_fields_count"] == 0
    assert summary["meets_all_targets_count"] == 0
    assert summary["gaps"]
