"""Wavelength / temperature parsing guards for partial metric leaders."""

from __future__ import annotations

from kg.evidence_quality import build_partial_match_report, evaluate_row_objective

QUERY = "1550 nm photodetector D* response time dark current 300K"


def test_trap_depth_not_wavelength_leader():
    row = {
        "doi": "10.1016j.physb.2005.12.131",
        "sys_id": "10.1016j.physb.2005.12.131#sys0",
        "characterizations": [
            "Flat profile in the measured depth range (80–220 nm) Trap Concentration"
        ],
    }
    ev = evaluate_row_objective(row, {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"})
    assert ev["vs_target"] == "not_reported"


def test_hbt_emitter_not_wavelength_leader():
    row = {
        "doi": "10.110922.17440",
        "sys_id": "10.110922.17440#sys1",
        "processes": ["HBT IC fabrication process based on a 3 µm emitter"],
    }
    ev = evaluate_row_objective(row, {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"})
    assert ev["vs_target"] == "not_reported"


def test_qd_emission_wavelength_parsed():
    row = {
        "doi": "10.1002adfm.200500120",
        "sys_id": "10.1002adfm.200500120#sys1",
        "performances": ["nm, 1556.0, Wavelength range, 1556 nm to 1401 nm, Low Temperature"],
    }
    ev = evaluate_row_objective(row, {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"})
    assert ev["vs_target"] in ("off_target", "meets_target")


def test_sno2_not_temperature_leader_for_pd_query():
    row = {
        "doi": "10.1002adem.200700086",
        "sys_id": "10.1002adem.200700086#sys0",
        "materials": ["SnO2"],
        "performances": ["conductivity kΩ 44.1 44.1 at room temperature"],
    }
    r = build_partial_match_report(
        [row],
        [{"metric": "temperature", "op": "=", "value": 300, "unit": "K"}],
        user_query=QUERY,
    )
    assert not r["per_metric"][0]["leaders"]


def test_qwip_still_detectivity_leader():
    row = {
        "doi": "10.111712.382122",
        "sys_id": "10.111712.382122#sys1",
        "device_name": "Photodetector",
        "performances": ["Detectivity, 3.5 x 10^10, Specific, at 0.75 V bias"],
    }
    r = build_partial_match_report(
        [row],
        [{"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"}],
        user_query=QUERY,
    )
    assert r["per_metric"][0]["leaders"]
