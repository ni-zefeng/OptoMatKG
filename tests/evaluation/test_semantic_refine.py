"""Unit tests for semantic retrieval refinement helpers."""
from __future__ import annotations

import numpy as np

from kg.matreason_embedding import (
    calibrate_cosine_scores,
    card_text_has_performance,
    _dedupe_candidates_by_doi,
)


def test_calibrate_minmax_spreads_scores():
    raw = np.array([0.91, 0.93, 0.95, 0.96])
    cal = calibrate_cosine_scores(raw, method="minmax")
    assert cal.min() == 0.0
    assert cal.max() == 1.0
    assert cal[2] > cal[1] > cal[0]


def test_card_text_has_performance():
    assert card_text_has_performance("study x | performance: Band gap, Mobility")
    assert not card_text_has_performance("study x | performance:")
    assert not card_text_has_performance("study x | materials: ZnO")


def test_dedupe_by_doi_keeps_first():
    cands = [
        {"doi": "10.1/a", "score_rank": 0.9},
        {"doi": "10.1/a", "score_rank": 0.8},
        {"doi": "10.2/b", "score_rank": 0.7},
    ]
    out = _dedupe_candidates_by_doi(cands)
    assert len(out) == 2
    assert out[0]["doi"] == "10.1/a"
