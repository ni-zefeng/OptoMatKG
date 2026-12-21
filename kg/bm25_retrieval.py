"""
BM25 lexical retrieval over MatSciKG system profile cards (meta.jsonl).

Uses the same indexed corpus as MatSciBERT semantic search for fair comparison.
Optional Elasticsearch backend when ELASTICSEARCH_URL is set and elasticsearch is installed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kg.matreason_embedding import SemanticHit, default_index_dir

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """Okapi BM25 with inverted index for fast top-k retrieval."""

    def __init__(
        self,
        corpus_tokens: Sequence[Sequence[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.N = len(corpus_tokens)
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(d) for d in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.N if self.N else 1.0

        df: Counter[str] = Counter()
        postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for doc_id, tokens in enumerate(corpus_tokens):
            tf = Counter(tokens)
            for term, freq in tf.items():
                df[term] += 1
                postings[term].append((doc_id, freq))

        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            self.idf[term] = math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)
        self.postings = dict(postings)

    def score_query(self, query_tokens: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        if not query_tokens:
            return scores
        q_terms = list(dict.fromkeys(query_tokens))
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings.get(term, []):
                dl = self.doc_lens[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_id] += idf * tf * (self.k1 + 1.0) / denom
        return scores

    def topk(self, query: str, k: int) -> List[Tuple[int, float]]:
        tokens = tokenize(query)
        scores = self.score_query(tokens)
        if k >= self.N:
            order = np.argsort(-scores)
        else:
            pool = min(max(k * 8, k), self.N)
            part = np.argpartition(-scores, pool - 1)[:pool]
            order = part[np.argsort(-scores[part])]
        out: List[Tuple[int, float]] = []
        for idx in order:
            s = float(scores[idx])
            if s <= 0:
                break
            out.append((int(idx), s))
            if len(out) >= k:
                break
        return out


@lru_cache(maxsize=1)
def _load_bm25_pack(index_dir: str) -> Tuple[BM25Index, List[dict]]:
    path = Path(index_dir)
    meta_path = path / "meta.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"BM25 index requires meta.jsonl under {index_dir}")
    meta: List[dict] = []
    texts: List[str] = []
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            meta.append(row)
            texts.append(str(row.get("text") or ""))
    tokens = [tokenize(t) for t in texts]
    logger.info("BM25 index built: %d documents from %s", len(meta), meta_path)
    return BM25Index(tokens), meta


def bm25_index_available(index_dir: Optional[str] = None) -> bool:
    d = Path(index_dir or default_index_dir())
    return (d / "meta.jsonl").is_file()


def bm25_search_systems(
    query: str,
    *,
    topk: int = 10,
    index_dir: Optional[str] = None,
    backend: Optional[str] = None,
) -> List[SemanticHit]:
    """
    Rank system profile cards by BM25. backend: 'local' (default) or 'elasticsearch'.
    """
    backend = (backend or os.getenv("BM25_BACKEND") or "local").strip().lower()
    if backend == "elasticsearch":
        hits = _bm25_search_elasticsearch(query, topk=topk, index_dir=index_dir)
        if hits is not None:
            return hits
        logger.warning("Elasticsearch BM25 failed; falling back to local BM25")

    idx_dir = index_dir or default_index_dir()
    index, meta = _load_bm25_pack(idx_dir)
    ranked = index.topk(query, topk)
    hits: List[SemanticHit] = []
    for doc_id, score in ranked:
        row = meta[doc_id]
        hits.append(
            SemanticHit(
                doi=str(row.get("doi") or ""),
                sys_id=str(row.get("sys_id") or ""),
                score=round(score, 4),
                text=str(row.get("text") or ""),
                score_raw=score,
            )
        )
    return hits


def _bm25_search_elasticsearch(
    query: str,
    *,
    topk: int,
    index_dir: Optional[str],
) -> Optional[List[SemanticHit]]:
    url = (os.getenv("ELASTICSEARCH_URL") or "").strip()
    if not url:
        return None
    try:
        from elasticsearch import Elasticsearch
    except ImportError:
        logger.warning("elasticsearch package not installed (pip install elasticsearch)")
        return None

    index_name = os.getenv("ELASTICSEARCH_INDEX", "matscikg_system_profiles")
    client = Elasticsearch(url)
    if not client.ping():
        logger.warning("Elasticsearch not reachable at %s", url)
        return None

    try:
        resp = client.search(
            index=index_name,
            query={"match": {"text": {"query": query}}},
            size=topk,
            _source=["doi", "sys_id", "text"],
        )
    except Exception as exc:
        logger.warning("Elasticsearch search error: %s", exc)
        return None

    hits: List[SemanticHit] = []
    for rank, doc in enumerate(resp.get("hits", {}).get("hits", []), start=1):
        src = doc.get("_source") or {}
        hits.append(
            SemanticHit(
                doi=str(src.get("doi") or ""),
                sys_id=str(src.get("sys_id") or ""),
                score=round(float(doc.get("_score") or 0.0), 4),
                text=str(src.get("text") or ""),
                score_raw=float(doc.get("_score") or 0.0),
            )
        )
    return hits


def bm25_hits_to_evidence(
    hits: Sequence[SemanticHit],
    *,
    hydrate_neo4j: bool = False,
    topk: int = 10,
) -> List[dict]:
    """Convert BM25 hits to evidence rows; optional Neo4j hydration (like B3)."""
    if not hits:
        return []
    if hydrate_neo4j:
        try:
            from tools.neo4j_kg import kg_fetch_systems_by_candidates

            raw = kg_fetch_systems_by_candidates(
                [h.as_candidate() for h in hits[:topk]],
                limit=topk,
            )
            rows = json.loads(raw or "[]")
            for i, row in enumerate(rows):
                if i < len(hits):
                    row["semantic_score"] = round(hits[i].score, 4)
                row["retrieval_source"] = "bm25_neo4j"
            return rows if isinstance(rows, list) else []
        except Exception as exc:
            logger.warning("BM25 Neo4j hydration failed: %s", exc)

    evidence: List[dict] = []
    for h in hits[:topk]:
        evidence.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "semantic_score": round(h.score, 4),
                "retrieval_source": "bm25_lexical",
                "system_name": (h.text or "").split(" | ")[1] if " | " in (h.text or "") else "",
                "performances": [(h.text or "")[:400]],
            }
        )
    return evidence
