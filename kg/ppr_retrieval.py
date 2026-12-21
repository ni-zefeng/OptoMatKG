"""
Personalized PageRank / RWR-style system ranking on OptoMatKG.

Uses seed matching on Material / Performance / System names (no Neo4j GDS).
This is the GraftNet-style subgraph retrieval baseline, not link prediction.
"""

from __future__ import annotations

import json
import logging
import re
from typing import List

from kg.matreason_embedding import SemanticHit

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\\-]{2,}")

QUERIES = [
    """
    MATCH (m:Material)
    WHERE any(t IN $terms WHERE toLower(coalesce(m.matName, '')) CONTAINS t)
    WITH m LIMIT $seed_limit
    MATCH (sy:System)-[:CONSIST_OF]->(m)
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
    RETURN st.studyId AS doi, sy.sysId AS sys_id,
           coalesce(sy.originalName, sy.sysName, '') AS system_name, 1.0 AS w
    """,
    """
    MATCH (pf:Performance)
    WHERE any(t IN $terms WHERE toLower(coalesce(pf.perfName, '')) CONTAINS t)
    WITH pf LIMIT $seed_limit
    MATCH (sy:System)-[:HAS_PERFORMANCE]->(pf)
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
    RETURN st.studyId AS doi, sy.sysId AS sys_id,
           coalesce(sy.originalName, sy.sysName, '') AS system_name, 1.0 AS w
    """,
    """
    MATCH (sy:System)
    WHERE any(t IN $terms WHERE
          toLower(coalesce(sy.sysName, sy.originalName, '')) CONTAINS t)
    WITH sy LIMIT $seed_limit
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
    RETURN st.studyId AS doi, sy.sysId AS sys_id,
           coalesce(sy.originalName, sy.sysName, '') AS system_name, 0.75 AS w
    """,
]


def _query_terms(query: str, max_terms: int = 12) -> List[str]:
    try:
        from kg.mp_prescreen import extract_formulas_from_text

        formulas = [f.lower() for f in extract_formulas_from_text(query, max_items=8)]
    except Exception:
        formulas = []
    toks = [t.lower() for t in _TOKEN_RE.findall(query or "")]
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "using", "into",
        "high", "low", "need", "looking", "device", "material", "system",
        "thin", "film", "based", "application", "applications", "layer",
        "optical", "temperature", "substrate", "growth", "deposited",
        "produced", "exhibits", "requires", "specific", "suitable",
        "gap", "range", "type", "room", "via", "must",
    }
    out: List[str] = []
    seen = set()
    for t in formulas + toks:
        if t in stop or t in seen or len(t) < 3:
            continue
        seen.add(t)
        out.append(t)
        if len(out) >= max_terms:
            break
    return out


def ppr_search_systems(query: str, *, topk: int = 10) -> List[SemanticHit]:
    terms = _query_terms(query)
    if not terms:
        return []
    from tools.neo4j_kg import _get_graph

    g = _get_graph()
    scores: dict[tuple[str, str], float] = {}
    names: dict[tuple[str, str], str] = {}
    params = {"terms": terms, "seed_limit": 40}
    for cypher in QUERIES:
        try:
            for row in g.run(cypher, parameters=params):
                doi = str(row.get("doi") or "")
                sys_id = str(row.get("sys_id") or "")
                if not doi:
                    continue
                key = (doi, sys_id)
                scores[key] = scores.get(key, 0.0) + float(row.get("w") or 0.0)
                names[key] = str(row.get("system_name") or "")
        except Exception as exc:
            logger.warning("PPR subquery failed: %s", exc)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    hits: List[SemanticHit] = []
    for key, score in ordered[:topk]:
        hits.append(
            SemanticHit(
                doi=key[0],
                sys_id=key[1],
                score=round(score, 4),
                text=names.get(key, ""),
                score_raw=score,
            )
        )
    return hits


def ppr_hits_to_evidence(hits: List[SemanticHit], *, topk: int) -> List[dict]:
    if not hits:
        return []
    try:
        from tools.neo4j_kg import kg_fetch_systems_by_candidates

        raw = kg_fetch_systems_by_candidates(
            [h.as_candidate() for h in hits[:topk]],
            limit=topk,
        )
        rows = json.loads(raw or "[]")
        if not isinstance(rows, list):
            return []
        score_by_id = {(h.doi, h.sys_id): h.score for h in hits[:topk]}
        for row in rows:
            key = (str(row.get("doi") or ""), str(row.get("sys_id") or ""))
            row["semantic_score"] = score_by_id.get(key, 0.0)
            row["retrieval_source"] = "ppr_rwr"
        rows.sort(key=lambda r: float(r.get("semantic_score") or 0.0), reverse=True)
        return rows[:topk]
    except Exception as exc:
        logger.warning("PPR Neo4j hydrate failed: %s", exc)
    return [
        {
            "doi": h.doi,
            "sys_id": h.sys_id,
            "semantic_score": h.score,
            "retrieval_source": "ppr_rwr",
            "system_name": h.text,
        }
        for h in hits[:topk]
    ]
