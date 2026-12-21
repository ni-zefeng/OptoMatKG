"""Multi-anchor MatSciBERT analogy discovery (no Neo4j / no GPU required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kg.analog_discovery import (
    build_material_process_card,
    build_metric_anchor_card,
    discover_analog_candidates,
    extract_metric_anchors,
    format_analog_candidates_markdown,
)


def _row_a():
    return {
        "doi": "10.1/a",
        "sys_id": "a#0",
        "device_name": "Photodetector",
        "materials": ["InGaAs"],
        "performances": ["Detectivity, 6.0 x 10^11, Specific"],
    }


def _row_b():
    return {
        "doi": "10.1/b",
        "sys_id": "b#0",
        "device_name": "Photodetector",
        "materials": ["InGaAs"],
        "performances": ["Response time, 42 ps"],
    }


def _partial_match():
    return {
        "no_single_system_meets_all": True,
        "any_partial_match": True,
        "per_metric": [
            {
                "metric": "specific detectivity",
                "target": "specific detectivity > 5e11 Jones",
                "leaders": [
                    {
                        "doi": "10.1/a",
                        "sys_id": "a#0",
                        "vs_target": "meets_target",
                        "kg_snippets": ["Detectivity, 6.0 x 10^11, Specific"],
                    }
                ],
            },
            {
                "metric": "response time",
                "target": "response time < 50 ps",
                "leaders": [
                    {
                        "doi": "10.1/b",
                        "sys_id": "b#0",
                        "vs_target": "meets_target",
                        "kg_snippets": ["Response time, 42 ps"],
                    }
                ],
            },
        ],
    }


OBJECTIVES = [
    {"metric": "specific detectivity", "op": ">", "value": 5e11, "unit": "Jones"},
    {"metric": "response time", "op": "<", "value": 50, "unit": "ps"},
    {"metric": "wavelength", "op": "=", "value": 1550, "unit": "nm"},
]

QUERY = "1550 nm photodetector D* response time 300K"


def test_extract_metric_anchors():
    evidence = [_row_a(), _row_b()]
    anchors = extract_metric_anchors(_partial_match(), evidence)
    assert len(anchors) == 2
    metrics = {a["metric"] for a in anchors}
    assert "specific detectivity" in metrics
    assert "response time" in metrics


def test_material_process_card_omits_performance():
    card = build_material_process_card(_row_a())
    assert "InGaAs" in card
    assert "Detectivity" not in card


def test_metric_anchor_card_includes_snippet():
    card = build_metric_anchor_card(_row_a(), "specific detectivity", ["Detectivity, 6e11"])
    assert "Detectivity" in card
    assert "InGaAs" in card


def test_discover_with_mock_index(tmp_path, monkeypatch):
    """用固定向量索引验证多锚点交集逻辑。"""
    n = 8
    dim = 16
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((n, dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    # 候选 C：索引 5，与锚点 0、1 方向一致
    target = emb[5]
    emb[0] = target
    emb[1] = target
    emb[0] /= np.linalg.norm(emb[0])
    emb[1] /= np.linalg.norm(emb[1])

    meta = []
    for i in range(n):
        meta.append(
            {
                "doi": f"10.9/{i}",
                "sys_id": f"c{i}#0",
                "text": f"study 10.9/{i} | materials: InGaAs | performance: placeholder {i}",
                "device_name": "Photodetector",
                "sys_name": f"sys{i}",
                "materials": ["InGaAs"],
            }
        )

    index_dir = tmp_path / "idx"
    index_dir.mkdir()
    np.save(index_dir / "embeddings.npy", emb)
    with open(index_dir / "meta.jsonl", "w", encoding="utf-8") as f:
        for row in meta:
            f.write(json.dumps(row) + "\n")

    class _FakeSvc:
        def encode_one(self, text: str) -> np.ndarray:
            if "Detectivity" in text or "10.1/a" in text:
                return emb[0]
            if "Response time" in text or "10.1/b" in text:
                return emb[1]
            return emb[2]

    monkeypatch.setenv("ANALOG_DISCOVERY", "1")
    monkeypatch.setenv("ANALOG_MIN_COMBINED_SIM", "0.5")
    monkeypatch.setenv("MATREASON_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("EVIDENCE_DEVICE_FILTER", "0")
    monkeypatch.setattr("kg.analog_discovery.get_matreason_service", lambda: _FakeSvc())
    monkeypatch.setattr("kg.matreason_embedding.get_matreason_service", lambda: _FakeSvc())

    evidence = [_row_a(), _row_b()]
    out = discover_analog_candidates(
        evidence,
        _partial_match(),
        OBJECTIVES,
        QUERY,
        max_candidates=3,
        pool_size=8,
        hydrate=False,
    )
    assert out
    assert any(c["sys_id"] == "c5#0" for c in out)


def test_format_analog_markdown():
    md = format_analog_candidates_markdown(
        [
            {
                "doi": "10.9/5",
                "sys_id": "c5#0",
                "combined_similarity": 0.81,
                "missing_metrics": ["response time"],
                "materials": ["InGaAs"],
                "anchor_similarities": [
                    {"metric": "specific detectivity", "similarity": 0.85, "anchor_sys_id": "a#0"}
                ],
            }
        ]
    )
    assert "Hypothesis candidates" in md
    assert "c5#0" in md
