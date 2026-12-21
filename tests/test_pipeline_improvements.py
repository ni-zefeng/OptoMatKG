"""Tests for material universe, physics gate, evidence tier."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from kg.evidence_quality import (
    EVIDENCE_TIER_CHARACTERIZATION,
    EVIDENCE_TIER_DEVICE_NUMERIC,
    classify_evidence_tier,
)
from kg.material_universe import build_material_universe, wavelength_band_material_hints
from kg.physics_gate import material_absorber_feasible, row_passes_physics_gate


@dataclass
class _Plan:
    user_query: str = ""
    material_keywords: str = ""
    mp_search_formulas: List[str] = field(default_factory=list)
    objectives: List[dict] = field(default_factory=list)


def test_wavelength_band_includes_gesn():
    hints = wavelength_band_material_hints(1550)
    assert "GeSn" in hints
    assert "InGaAs" in hints


def test_build_material_universe_merges_sources():
    plan = _Plan(
        user_query="1550 nm photodetector",
        material_keywords="InP",
        mp_search_formulas=["InGaAs"],
        objectives=[{"metric": "wavelength", "value": 1550, "unit": "nm"}],
    )
    universe = build_material_universe(
        plan,
        mp_prescreen_rows=[{"formula": "Ge"}],
        candidate_materials=[{"material": "GeSn"}],
    )
    assert "InP" in universe
    assert "InGaAs" in universe
    assert "Ge" in universe
    assert "GeSn" in universe


def test_infer_preset_no_blind_telecom_gesn():
    from kg.design_context import InverseDesignContext
    from kg.ga_bridge import infer_ga_preset

    ctx = InverseDesignContext(
        user_query="I need a photodetector at 300 K and 1550 nm with D* > 5e11 Jones",
        objectives=[{"metric": "wavelength", "value": 1550, "unit": "nm"}],
        candidate_materials=[{"material": "InGaAs"}, {"material": "GaAs"}],
    )
    assert infer_ga_preset(ctx) is None


def test_material_proposal_heuristic_validates_gesn_at_1550():
    from kg.material_proposal_pipeline import (
        build_design_space_from_validated,
        heuristic_propose_materials,
        validate_proposals,
    )

    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm"}]
    q = "1550 nm photodetector at 300 K"
    props = heuristic_propose_materials(q, objs)
    validated = validate_proposals(props, objs, q)
    passed = [v for v in validated if v.status in ("pass", "uncertain")]
    assert any("gesn" in p.formula.lower() for p in props)
    space = build_design_space_from_validated(passed, objs, q)
    assert space is not None
    assert space.metadata.get("source") == "validated_GeSn_strained"


def test_physics_gate_blocks_gaas_only_at_1550():
    row = {
        "materials": ["GaAs"],
        "performances": ["Wavelength, 1300 nm"],
    }
    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm"}]
    ok, reason = row_passes_physics_gate(row, objs, "1550 nm photodetector")
    assert not ok
    assert "wide_gap" in reason or "GaAs" in reason or reason


def test_physics_gate_allows_gesn():
    row = {"materials": ["GeSn"], "performances": []}
    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm"}]
    ok, _ = row_passes_physics_gate(row, objs, "1550 nm")
    assert ok


def test_material_absorber_gaas_infeasible_1550():
    ok, _ = material_absorber_feasible("GaAs", 1550)
    assert not ok


def test_pl_wavelength_not_meets_target():
    from kg.evidence_quality import evaluate_row_objective

    row = {
        "performances": [],
        "characterizations": ["PL peak 1560 nm at 300 K"],
        "materials": ["GeSn"],
    }
    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm", "op": "="}]
    ev = evaluate_row_objective(row, objs[0])
    assert ev["vs_target"] == "characterization_indirect"
    assert ev["evidence_tier"] == 3


def test_performance_wavelength_can_meet_target():
    from kg.evidence_quality import evaluate_row_objective

    row = {
        "performances": ["Cutoff wavelength 1560 nm at 300 K"],
        "materials": ["InGaAs"],
    }
    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm", "op": "="}]
    ev = evaluate_row_objective(row, objs[0])
    assert ev["vs_target"] in ("meets_target", "off_target", "below_target", "above_target")


def test_device_compatibility_gesn_iii_v_incompatible():
    from kg.device_compatibility import FAMILY_GESN, FAMILY_III_V, FAMILY_OXIDE, pair_compatible

    assert not pair_compatible(FAMILY_GESN, FAMILY_III_V)
    assert pair_compatible(FAMILY_GESN, FAMILY_OXIDE)


def test_waveguide_pd_fitness_multi_objective():
    from ga.design_space import DesignSpace
    from ga.fitness import FitnessConfig
    from ga.device_fitness import PhotodetectorDeviceFitness
    from ga.presets import gesn_waveguide_pd_design_space

    space = DesignSpace.from_dict(gesn_waveguide_pd_design_space())
    objectives = [
        {"metric": "wavelength", "value": 1550, "unit": "nm"},
        {"metric": "response time", "value": 50, "unit": "ps", "op": "<"},
        {"metric": "dark current", "value": 1, "unit": "nA", "op": "<"},
        {"metric": "specific detectivity", "value": 5e11, "unit": "Jones", "op": ">"},
    ]
    fit = PhotodetectorDeviceFitness(
        space,
        FitnessConfig(target_wavelength_nm=1550),
        objectives=objectives,
    )
    assert fit.n_obj >= 3
    F, detail = fit.evaluate_one([0.5] * space.n_var)
    assert "device_proxies" in detail
    assert detail.get("all_device_targets_met") is False


def test_qd_penalized_for_50ps_target():
    from kg.route_feasibility import row_engineering_penalty

    row = {
        "materials": ["InAs quantum dots", "GaInAsP"],
        "performances": ["Photoluminescence 1560 nm"],
    }
    objs = [{"metric": "response time", "value": 50, "unit": "ps", "op": "<"}]
    pen, reasons = row_engineering_penalty(row, objs, "1550 nm photodetector")
    assert pen >= 1.5
    assert any("QD" in r for r in reasons)


def test_engineering_routes_include_gesn_and_commercial():
    from kg.engineering_routes import build_engineering_routes

    q = "1550 nm photodetector D* > 5e11, response time < 50 ps"
    objs = [
        {"metric": "wavelength", "value": 1550, "unit": "nm"},
        {"metric": "response time", "value": 50, "unit": "ps", "op": "<"},
    ]
    pack = build_engineering_routes(q, objs)
    ids = [r["id"] for r in pack.get("routes") or []]
    assert "gesn_waveguide_l3" in ids
    assert "commercial_ingaas_apd" in ids


def test_mxene_iii_v_not_compatible():
    from kg.device_compatibility import FAMILY_III_V, FAMILY_MXENE, pair_compatible, stack_compatible

    assert not pair_compatible(FAMILY_MXENE, FAMILY_III_V)
    ok, reason = stack_compatible([FAMILY_MXENE, FAMILY_III_V])
    assert not ok


def test_mxene_graphene_slow_for_50ps():
    from kg.route_feasibility import row_engineering_penalty

    row = {"materials": ["MXene", "GaAs"], "performances": ["Dark current 0.6 nA"]}
    objs = [{"metric": "response time", "value": 50, "unit": "ps", "op": "<"}]
    pen, reasons = row_engineering_penalty(row, objs, "1550 nm photodetector")
    assert pen >= 2.0
    assert any("µs" in r or "ms" in r or "heterojunction" in r.lower() for r in reasons)


def test_qdip_penalized_at_1550():
    from kg.route_feasibility import row_engineering_penalty

    row = {"materials": ["InAs QDIP"], "performances": ["Detectivity 2.1e11 Jones MWIR"]}
    objs = [{"metric": "wavelength", "value": 1550, "unit": "nm"}]
    pen, reasons = row_engineering_penalty(row, objs, "1550 nm photodetector")
    assert pen >= 3.0


def test_evidence_tier_numeric_vs_pl():
    numeric_row = {
        "performances": ["Detectivity, 6.0 x 10^11, Specific"],
        "materials": ["InGaAs"],
    }
    pl_row = {
        "characterizations": ["PL peak 1560 nm"],
        "material_properties": ["bandgap 0.8 eV"],
    }
    objs = [{"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"}]
    assert classify_evidence_tier(numeric_row, objs) == EVIDENCE_TIER_DEVICE_NUMERIC
    assert classify_evidence_tier(pl_row, objs) == EVIDENCE_TIER_CHARACTERIZATION
