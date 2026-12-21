"""
Cross-encoder reranker for OptoMatKG evidence rows.

Uses BGE-reranker-v2-m3 or similar cross-encoder to rerank BM25 Top-K candidates.
Query-passage pairs are scored jointly, more accurate than dual-tower similarity.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_ID = "BAAI/bge-reranker-v2-m3"
DEFAULT_RERANKER_LOCAL = Path(__file__).resolve().parents[1] / "bge-reranker-v2-m3"


def reranker_model_id() -> str:
    env = (os.getenv("RERANKER_MODEL_ID") or "").strip()
    if env:
        return env
    if (DEFAULT_RERANKER_LOCAL / "config.json").is_file():
        return str(DEFAULT_RERANKER_LOCAL)
    return DEFAULT_RERANKER_ID


def reranker_available() -> bool:
    """Check if reranker model is available (local or can download)."""
    model_id = reranker_model_id()
    if Path(model_id).is_dir() and (Path(model_id) / "config.json").is_file():
        return True
    # Can still download from HF if network available
    return True


@lru_cache(maxsize=1)
def _load_reranker():
    """Load cross-encoder reranker model."""
    model_id = reranker_model_id()
    is_local = Path(model_id).is_dir()
    
    try:
        from FlagEmbedding import FlagReranker
        
        # Try FlagEmbedding first (optimized for BGE)
        # If model is local, pass path directly to avoid HF API calls
        reranker = FlagReranker(model_id, use_fp16=True)
        logger.info("Loaded reranker from %s via FlagEmbedding (local=%s)", model_id, is_local)
        return reranker, "flag"
    except Exception as e1:
        logger.warning("FlagEmbedding not available: %s", e1)
        try:
            # Fallback to sentence-transformers CrossEncoder
            from sentence_transformers import CrossEncoder
            import torch
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # CrossEncoder auto-detects local models
            reranker = CrossEncoder(model_id, device=device)
            logger.info("Loaded reranker from %s via CrossEncoder on %s (local=%s)", 
                       model_id, device, is_local)
            return reranker, "cross"
        except Exception as e2:
            logger.error("Failed to load reranker: %s", e2)
            raise RuntimeError(f"Cannot load reranker: FlagEmbedding={e1}, CrossEncoder={e2}")


def rerank_evidence(
    query: str,
    rows: Sequence[dict],
    *,
    topk: Optional[int] = None,
    rerank_pool: int = 50,
) -> List[dict]:
    """
    Rerank evidence rows using cross-encoder.
    
    Args:
        query: User query text
        rows: Evidence rows (already sorted by BM25 or other method)
        topk: Keep top-k after reranking (default: keep all)
        rerank_pool: Only rerank top N from input (default: 50)
    
    Returns:
        Reranked evidence rows with 'rerank_score' field added
    """
    if not rows:
        return []
    
    try:
        reranker, backend = _load_reranker()
    except Exception as exc:
        logger.warning("Reranker unavailable, returning original order: %s", exc)
        return list(rows)
    
    # Build passages from evidence rows
    pool = list(rows[:rerank_pool])
    passages = []
    for row in pool:
        # Concatenate available fields into passage text
        parts = []
        if row.get("system_name"):
            parts.append(f"System: {row['system_name']}")
        
        materials = row.get("materials")
        if materials:
            if isinstance(materials, str):
                parts.append(f"Materials: {materials}")
            elif isinstance(materials, list):
                parts.append(f"Materials: {', '.join(str(m) for m in materials)}")
        
        processes = row.get("processes")
        if processes:
            if isinstance(processes, str):
                parts.append(f"Process: {processes}")
            elif isinstance(processes, list):
                parts.append(f"Process: {', '.join(str(p) for p in processes)}")
        
        performances = row.get("performances")
        if performances:
            if isinstance(performances, str):
                parts.append(f"Performance: {performances}")
            elif isinstance(performances, list):
                perf_str = "; ".join(str(p) for p in performances if p)
                if perf_str:
                    parts.append(f"Performance: {perf_str}")
        
        passage = " | ".join(parts) if parts else row.get("doi", "")
        passages.append(passage)
    
    # Score query-passage pairs
    try:
        if backend == "flag":
            # FlagReranker expects [[query, passage], ...]
            pairs = [[query, p] for p in passages]
            scores = reranker.compute_score(pairs, normalize=True)
        else:
            # CrossEncoder expects list of (query, passage) tuples
            pairs = [(query, p) for p in passages]
            scores = reranker.predict(pairs)
        
        # Handle single-item case
        if not isinstance(scores, list):
            scores = [float(scores)]
        else:
            scores = [float(s) for s in scores]
        
        logger.info("Reranked %d candidates, score range: [%.3f, %.3f]",
                   len(scores), min(scores) if scores else 0, max(scores) if scores else 0)
    except Exception as exc:
        logger.error("Reranker scoring failed: %s", exc)
        return list(rows)
    
    # Attach scores and resort
    for i, row in enumerate(pool):
        row["rerank_score"] = scores[i]
    
    pool.sort(key=lambda r: r.get("rerank_score", -999.0), reverse=True)
    
    # Keep topk if specified
    if topk is not None and topk < len(pool):
        pool = pool[:topk]
    
    # Append remaining rows that weren't reranked
    if len(rows) > rerank_pool:
        pool.extend(rows[rerank_pool:])
    
    return pool


def rerank_evidence_batch(
    queries: Sequence[str],
    rows_list: Sequence[Sequence[dict]],
    *,
    topk: Optional[int] = None,
    rerank_pool: int = 50,
) -> List[List[dict]]:
    """Batch rerank multiple query-evidence pairs."""
    results = []
    for query, rows in zip(queries, rows_list):
        reranked = rerank_evidence(query, rows, topk=topk, rerank_pool=rerank_pool)
        results.append(reranked)
    return results
