"""Reciprocal Rank Fusion (Cormack, Clarke, Buettcher, SIGIR 2009)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from kg.matreason_embedding import SemanticHit

RRF_K = 60


def rrf_fuse(
    ranked_lists: Sequence[Sequence[SemanticHit]],
    *,
    topk: int = 10,
    k: int = RRF_K,
) -> List[SemanticHit]:
    scores: Dict[Tuple[str, str], float] = {}
    keep: Dict[Tuple[str, str], SemanticHit] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            key = (hit.doi or "", hit.sys_id or "")
            if not key[0] and not key[1]:
                continue
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            prev = keep.get(key)
            if prev is None or hit.score > prev.score:
                keep[key] = hit
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    out: List[SemanticHit] = []
    for key, fused in ordered[:topk]:
        src = keep[key]
        out.append(
            SemanticHit(
                doi=src.doi,
                sys_id=src.sys_id,
                score=round(fused, 6),
                text=src.text,
                score_raw=fused,
            )
        )
    return out
