"""Device relevance filter for deep-fetch (no Neo4j)."""

from __future__ import annotations

from kg.device_relevance import (
    assess_device_relevance,
    filter_deep_fetch_selections,
    filter_evidence_pool,
    is_relevant_for_deep_fetch,
    is_relevant_for_evidence_pool,
)


def _sno2_gas_row():
    return {
        "doi": "10.1002adem.200700086",
        "sys_id": "10.1002adem.200700086#sys0",
        "device_name": "Nanostructures and Heterostructures",
        "materials": ["SnO2"],
        "performances": ["1.6, Sensitivity, 1.6, towards Ethanol at 250 °C", "sec, 10.0, Response time, 10"],
    }


def _qwip_row():
    return {
        "doi": "10.111712.382122",
        "sys_id": "10.111712.382122#sys1",
        "device_name": "Photodetector",
        "materials": ["GaInAs Contact Layer"],
        "performances": ["Detectivity, 3.5 x 10^10, Specific"],
    }


def _gan_dlts_row():
    return {
        "doi": "10.1016j.physb.2005.12.131",
        "sys_id": "10.1016j.physb.2005.12.131#sys0",
        "device_name": "Diode",
        "materials": ["n-type GaN layer"],
        "processes": ["Deep-level transient spectroscopy (DLTS) measurements"],
        "performances": ["Ideality factor, 1.1", "Barrier height, 0.88"],
    }


QUERY = "1550 nm photodetector D* response time dark current 300K"


def test_blocks_sno2_gas_sensor():
    assert not is_relevant_for_deep_fetch(_sno2_gas_row(), QUERY)


def test_keeps_qwip():
    assert is_relevant_for_deep_fetch(_qwip_row(), QUERY)


def test_blocks_gan_dlts_only():
    assert not is_relevant_for_deep_fetch(_gan_dlts_row(), QUERY)


def test_filter_replaces_excluded_with_backfill():
    evidence = [_sno2_gas_row(), _qwip_row(), _gan_dlts_row()]
    selections = [
        {"doi": evidence[0]["doi"], "sys_id": evidence[0]["sys_id"], "rank": 1},
        {"doi": evidence[2]["doi"], "sys_id": evidence[2]["sys_id"], "rank": 2},
    ]
    kept, notes = filter_deep_fetch_selections(
        selections, evidence, QUERY, deep_n=2, lang="en"
    )
    keys = {(r["doi"], r["sys_id"]) for r in kept}
    assert (_qwip_row()["doi"], _qwip_row()["sys_id"]) in keys
    assert len(notes) >= 1
    assert all("10.1002adem" not in f"{k[0]}" for k in keys if k[0] == _sno2_gas_row()["doi"]) or (
        _sno2_gas_row()["doi"], _sno2_gas_row()["sys_id"]
    ) not in keys


def test_zno_uv_blocked_for_1550_query():
    row = {
        "doi": "10.1016j.sna.2016.07.026",
        "sys_id": "10.1016j.sna.2016.07.026#sys0",
        "device_name": "Photodetector",
        "materials": ["ZnO Thin Film"],
        "performances": ["ms, 0.82, Response time, 0.82"],
    }
    assert not is_relevant_for_deep_fetch(row, QUERY)


def test_gaas_1300_blocked_for_1550_query():
    row = {
        "doi": "10.1/d",
        "sys_id": "d#0",
        "device_name": "Photodetector",
        "materials": ["GaAs"],
        "performances": ["Carrier lifetime, 79 ps", "Wavelength, 1300 nm"],
    }
    assert not is_relevant_for_deep_fetch(row, QUERY)


def test_gas_block_before_photodetector_name_boost():
    row = {
        "doi": "10.1/x",
        "sys_id": "x#0",
        "device_name": "Photodetector",
        "materials": ["SnO2"],
        "performances": ["towards Ethanol at 250 °C", "sec, 10.0, Response time, 10"],
    }
    assert not assess_device_relevance(row, QUERY).get("relevant")


def test_filter_evidence_pool_drops_gas_sensor():
    rows = [_sno2_gas_row(), _qwip_row(), _gan_dlts_row()]
    kept, notes = filter_evidence_pool(rows, QUERY)
    keys = {(r["doi"], r["sys_id"]) for r in kept}
    assert (_sno2_gas_row()["doi"], _sno2_gas_row()["sys_id"]) not in keys
    assert (_qwip_row()["doi"], _qwip_row()["sys_id"]) in keys
    assert any("Excluded" in n for n in notes)


def test_is_relevant_for_evidence_pool_matches_deep_fetch():
    assert is_relevant_for_evidence_pool(_sno2_gas_row(), QUERY) == is_relevant_for_deep_fetch(
        _sno2_gas_row(), QUERY
    )
