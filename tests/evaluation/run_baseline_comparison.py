#!/usr/bin/env python
"""
Table 1 baseline comparison for inverse-design retrieval.

Methods:
  B0  llm_only        — no retrieval (metrics N/A for retrieval columns)
  B1  keyword_kg      — structured KG keyword/material search, semantic off
  B2  semantic_only   — MatSciBERT Top-K cards only, no Neo4j expansion
  B3  full            — full MatReason hybrid pipeline (default)
  BM25 bm25           — BM25 lexical search on system profile cards (external baseline)
  e5                  — E5 dense retrieval (intfloat/e5-base-v2); build index first
  hybrid              — BM25 + E5 (fallback: BM25 + MatSciBERT) with RRF
  ppr                 — Personalized PageRank / 2-hop RWR on Neo4j
  naive_rag           — E5 retrieve-then-generate setting (no schema subgraph)

Usage (project root):
  python tests/evaluation/run_baseline_comparison.py
  python tests/evaluation/run_baseline_comparison.py --methods b1,b3,bm25 --topk 10
  python tests/evaluation/run_baseline_comparison.py --output tests/evaluation/results

Requires: Neo4j (B1/B3), vector index (B2/B3), optional LLM (normalizer).

PyCharm 直接 Run 本文件即可（参数见下方 RUN_* 默认值）；命令行参数会覆盖默认值。
Working directory 建议设为项目根目录 D:\\github_project\\MatSci-LLM-Agents。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv

load_dotenv(_ROOT / ".env")

from kg.bm25_retrieval import (
    bm25_hits_to_evidence,
    bm25_index_available,
    bm25_search_systems,
)
from kg.evidence_quality import assess_retrieval_mode
from kg.inverse_design_pipeline import (
    InverseDesignPlan,
    InverseDesignRetrievalResult,
    run_inverse_design_retrieval,
)
from kg.matreason_embedding import index_available, semantic_search_systems
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from metrics import (
    aggregate,
    build_gold_keys,
    metric_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieved_keys_from_rows,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EVAL_DIR = Path(__file__).resolve().parent

# =============================================================================
# PyCharm 直接运行 — 改这里即可（命令行传参会覆盖）
# 主表已在 20260817_101103 跑完。不要用 b1/ppr/hybrid_bert 去回答 TKDE/KDD 意见。
# =============================================================================
RUN_DATASET = EVAL_DIR / "eval_combined_benchmark.jsonl"
RUN_OUTPUT = EVAL_DIR / "results"
RUN_METHODS = "bm25,e5,hybrid,b2,b3"
RUN_TOPK = 10
RUN_LIMIT = 0  # 0 = 全部 500 题
RUN_USE_LLM_NORMALIZER = False  # False = 不用 LLM 规范化（更快、更稳）
RUN_B1_USE_MP_PRESCREEN = False   # B1 纯 Keyword KG 对比时应关 MP
RUN_B3_USE_MP_PRESCREEN = True    # B3 Full 可开 MP
RUN_B3_USE_LLM_PROPOSAL = False   # 检索表默认关 LLM 材料提议，避免和 BM25 比“谁调了 LLM”
RUN_BM25_HYDRATE_NEO4J = False    # BM25 默认仅词法卡片（对齐 B2）；设 True 则 Neo4j 展开
RUN_B3_USE_RERANKER = True        # Ours 是否使用交叉编码器重排 BM25 Top-50
# =============================================================================

DEFAULT_DATASET = RUN_DATASET

METHOD_LABELS = {
    "b0": "B0 LLM-only",
    "b1": "B1 Keyword KG",
    "b2": "Dense-MatSciBERT",
    "b3": "Ours (OptoMatKG)",
    "bm25": "BM25",
    "e5": "Dense-E5",
    "hybrid": "Hybrid BM25+E5 (RRF)",
    "hybrid_bert": "Hybrid BM25+MatSciBERT (RRF)",
    "ppr": "Keyword-seeded 1-hop KG",
    "naive_rag": "Naive RAG (E5 retrieve)",
}


def _bm25_hydrate_enabled() -> bool:
    v = (os.getenv("BM25_HYDRATE_NEO4J") or "").strip().lower()
    if v:
        return v in ("1", "true", "yes", "on")
    return RUN_BM25_HYDRATE_NEO4J


@dataclass
class EvalItem:
    id: str
    query: str
    gold_doi: List[str] = field(default_factory=list)
    gold_sys_id: List[str] = field(default_factory=list)
    target_metrics: List[str] = field(default_factory=list)
    subset: str = ""


@dataclass
class RunRecord:
    id: str
    method: str
    method_label: str
    query: str
    subset: str
    recall_at_k: Optional[float]
    mrr: Optional[float]
    hit: int
    metric_coverage: Optional[float]
    evidence_count: int
    retrieval_mode: str
    stages: str
    latency_sec: float
    has_gold: int
    precision_at_k: Optional[float] = None
    ndcg_at_k: Optional[float] = None
    error: str = ""


@contextmanager
def env_override(overrides: Dict[str, str]) -> Iterator[None]:
    backup = {k: os.environ.get(k) for k in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, old in backup.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def load_dataset(path: Path, limit: int = 0) -> List[EvalItem]:
    items: List[EvalItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            items.append(
                EvalItem(
                    id=str(row["id"]),
                    query=str(row["query"]),
                    gold_doi=list(row.get("gold_doi") or []),
                    gold_sys_id=list(row.get("gold_sys_id") or []),
                    target_metrics=list(row.get("target_metrics") or []),
                    subset=str(row.get("subset") or ""),
                )
            )
    if limit > 0:
        items = items[:limit]
    return items


def _plan_for_query(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignPlan:
    if use_llm_normalizer:
        try:
            from agents.inverse_design_query_agent import (
                normalize_inverse_design_query,
                plan_from_normalized,
            )

            norm = normalize_inverse_design_query(query, use_llm=True)
            return plan_from_normalized(query, norm)
        except Exception as e:
            logger.warning("LLM normalizer failed for eval, fallback heuristic: %s", e)
    return InverseDesignPlan.from_user_query(query, topk=topk)


def run_b0_llm_only(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=[],
        evidence_json="[]",
        stages=["llm_only_eval"],
        retrieval_mode="empty",
    )


def run_b1_keyword_kg(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    mp_flag = "true" if RUN_B1_USE_MP_PRESCREEN else "false"
    with env_override(
        {
            "USE_MATREASON_SEMANTIC": "off",
            "USE_MATSCI_SEMANTIC": "off",
            "USE_MP_PRESCREEN": mp_flag,
        }
    ):
        return run_inverse_design_retrieval(
            query,
            use_llm_normalizer=use_llm_normalizer,
            use_matdetector_fallback=False,
        )


def _card_style_query(query: str, plan) -> str:
    """把自然语言 query 收成与索引卡片相近的格式，减轻 CLS 向量错位。"""
    metrics = []
    for obj in getattr(plan, "objectives", None) or []:
        m = (obj.get("metric") or "").strip()
        if m:
            metrics.append(m)
    mats = (getattr(plan, "material_keywords", None) or "").strip()
    parts = [query]
    if mats:
        parts.append(f"materials: {mats}")
    if metrics:
        parts.append(f"performance: {', '.join(metrics)}")
    return " | ".join(parts)


def run_b2_semantic_only(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    plan = _plan_for_query(query, topk, use_llm_normalizer)
    stages = ["semantic_only_eval"]
    semantic_hits: List[dict] = []
    semantic_context: List[dict] = []
    evidence: List[dict] = []

    if not index_available():
        stages.append("semantic_index_missing")
        mode = assess_retrieval_mode([], semantic_hits=[], semantic_context=[])
        return InverseDesignRetrievalResult(
            plan=plan,
            evidence=[],
            evidence_json="[]",
            stages=stages,
            semantic_hits=[],
            semantic_context=[],
            semantic_context_json="[]",
            retrieval_mode=mode,
        )

    query_text = _card_style_query(plan.semantic_query or query, plan)
    stages.append("card_style_query")
    hits = semantic_search_systems(query_text, topk=max(topk * 2, 20))
    for h in hits:
        semantic_hits.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "score": round(h.score, 4),
                "text_preview": (h.text or "")[:120],
            }
        )
        semantic_context.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "cosine_score": round(h.score, 4),
                "semantic_index_card": h.text,
            }
        )
        evidence.append(
            {
                "doi": h.doi,
                "sys_id": h.sys_id,
                "semantic_score": round(h.score, 4),
                "retrieval_source": "semantic_only_eval",
                "system_name": (h.text or "").split(" | ")[1] if " | " in (h.text or "") else "",
                "performances": [(h.text or "")[:240]],
            }
        )

    evidence = evidence[:topk]
    mode = assess_retrieval_mode(
        evidence,
        objectives=plan.objectives,
        semantic_hits=semantic_hits,
        semantic_context=semantic_context,
    )
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        semantic_hits=semantic_hits,
        semantic_context=semantic_context,
        semantic_context_json=json.dumps(semantic_context, ensure_ascii=False),
        retrieval_mode=mode,
    )


def run_b3_full(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    mp_flag = "true" if RUN_B3_USE_MP_PRESCREEN else "false"
    proposal_flag = "true" if RUN_B3_USE_LLM_PROPOSAL else "false"
    reranker_flag = "true" if RUN_B3_USE_RERANKER else "false"
    with env_override(
        {
            "USE_MATREASON_SEMANTIC": "on",
            "USE_MATSCI_SEMANTIC": "on",
            "USE_MP_PRESCREEN": mp_flag,
            "USE_LLM_MATERIAL_PROPOSAL": proposal_flag,
            "USE_RERANKER": reranker_flag,
        }
    ):
        plan = _plan_for_query(query, topk, use_llm_normalizer)
        plan.topk = topk
        return run_inverse_design_retrieval(
            query,
            plan=plan,
            use_llm_normalizer=use_llm_normalizer,
            use_matdetector_fallback=False,
            use_reranker=RUN_B3_USE_RERANKER,
        )


def _hits_from_matscibert(query: str, topk: int):
    from kg.matreason_embedding import semantic_search_systems

    return semantic_search_systems(query, topk=max(topk * 2, 20))


def run_e5_dense(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    from kg.e5_retrieval import e5_index_available, e5_search_systems, hits_to_evidence

    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    stages = ["e5_dense_eval"]
    if not e5_index_available():
        stages.append("e5_index_missing")
        return InverseDesignRetrievalResult(
            plan=plan,
            evidence=[],
            evidence_json="[]",
            stages=stages,
            retrieval_mode="empty",
        )
    hits = e5_search_systems(query, topk=max(topk * 2, 20))
    evidence = hits_to_evidence(hits, source="e5_dense", topk=topk)
    mode = assess_retrieval_mode(evidence, objectives=plan.objectives)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        retrieval_mode=mode,
    )


def run_hybrid_rrf(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    from kg.bm25_retrieval import bm25_hits_to_evidence, bm25_index_available, bm25_search_systems
    from kg.e5_retrieval import e5_index_available, e5_search_systems
    from kg.rrf_fusion import rrf_fuse

    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    stages = ["hybrid_rrf_eval"]
    lists = []
    if bm25_index_available():
        lists.append(bm25_search_systems(query, topk=max(topk * 4, 40)))
        stages.append("rrf:bm25")
    if e5_index_available():
        lists.append(e5_search_systems(query, topk=max(topk * 4, 40)))
        stages.append("rrf:e5")
    if not lists:
        stages.append("hybrid_indexes_missing")
        return InverseDesignRetrievalResult(
            plan=plan,
            evidence=[],
            evidence_json="[]",
            stages=stages,
            retrieval_mode="empty",
        )
    fused = rrf_fuse(lists, topk=topk)
    evidence = bm25_hits_to_evidence(fused, hydrate_neo4j=False, topk=topk)
    for row in evidence:
        row["retrieval_source"] = "hybrid_rrf"
    mode = assess_retrieval_mode(evidence, objectives=plan.objectives)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        retrieval_mode=mode,
    )


def run_hybrid_bert_rrf(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    """BM25 + MatSciBERT RRF：领域编码器融合对照，不替代 E5 Hybrid。"""
    from kg.bm25_retrieval import bm25_hits_to_evidence, bm25_index_available, bm25_search_systems
    from kg.rrf_fusion import rrf_fuse

    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    stages = ["hybrid_bert_rrf_eval"]
    lists = []
    if bm25_index_available():
        lists.append(bm25_search_systems(query, topk=max(topk * 4, 40)))
        stages.append("rrf:bm25")
    if index_available():
        lists.append(_hits_from_matscibert(query, topk))
        stages.append("rrf:matscibert")
    if not lists:
        stages.append("hybrid_bert_indexes_missing")
        return InverseDesignRetrievalResult(
            plan=plan,
            evidence=[],
            evidence_json="[]",
            stages=stages,
            retrieval_mode="empty",
        )
    fused = rrf_fuse(lists, topk=topk)
    evidence = bm25_hits_to_evidence(fused, hydrate_neo4j=False, topk=topk)
    for row in evidence:
        row["retrieval_source"] = "hybrid_bert_rrf"
    mode = assess_retrieval_mode(evidence, objectives=plan.objectives)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        retrieval_mode=mode,
    )


def run_ppr_subgraph(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    from kg.ppr_retrieval import ppr_hits_to_evidence, ppr_search_systems

    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    stages = ["ppr_rwr_eval"]
    try:
        hits = ppr_search_systems(query, topk=max(topk * 2, 20))
    except Exception as exc:
        logger.warning("PPR failed: %s", exc)
        stages.append(f"ppr_error:{exc}")
        hits = []
    evidence = ppr_hits_to_evidence(hits, topk=topk)
    mode = assess_retrieval_mode(evidence, objectives=plan.objectives)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        retrieval_mode=mode,
    )


def run_naive_rag(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    """Retrieve-then-generate setting: E5 cards only, no schema subgraph."""
    result = run_e5_dense(query, topk, use_llm_normalizer)
    result.stages = ["naive_rag_e5_retrieve"] + list(result.stages)
    for row in result.evidence:
        row["retrieval_source"] = "naive_rag"
    return result


def run_bm25_lexical(
    query: str,
    topk: int,
    use_llm_normalizer: bool,
) -> InverseDesignRetrievalResult:
    plan = _plan_for_query(query, topk, use_llm_normalizer=False)
    stages = ["bm25_lexical_eval"]
    backend = (os.getenv("BM25_BACKEND") or "local").strip().lower()
    if backend == "elasticsearch":
        stages.append("bm25_backend:elasticsearch")
    else:
        stages.append("bm25_backend:local")

    if not bm25_index_available():
        stages.append("bm25_index_missing")
        return InverseDesignRetrievalResult(
            plan=plan,
            evidence=[],
            evidence_json="[]",
            stages=stages,
            retrieval_mode="empty",
        )

    hits = bm25_search_systems(query, topk=max(topk * 2, 20))
    hydrate = _bm25_hydrate_enabled()
    if hydrate:
        stages.append("bm25_hydrate_neo4j")
    evidence = bm25_hits_to_evidence(hits, hydrate_neo4j=hydrate, topk=topk)
    mode = assess_retrieval_mode(evidence, objectives=plan.objectives)
    return InverseDesignRetrievalResult(
        plan=plan,
        evidence=evidence,
        evidence_json=json.dumps(evidence, ensure_ascii=False),
        stages=stages,
        retrieval_mode=mode,
    )


RUNNERS = {
    "b0": run_b0_llm_only,
    "b1": run_b1_keyword_kg,
    "b2": run_b2_semantic_only,
    "b3": run_b3_full,
    "bm25": run_bm25_lexical,
    "e5": run_e5_dense,
    "hybrid": run_hybrid_rrf,
    "hybrid_bert": run_hybrid_bert_rrf,
    "ppr": run_ppr_subgraph,
    "naive_rag": run_naive_rag,
}


def evaluate_one(
    item: EvalItem,
    method: str,
    topk: int,
    use_llm_normalizer: bool,
) -> RunRecord:
    runner = RUNNERS[method]
    t0 = time.perf_counter()
    error = ""
    try:
        result = runner(item.query, topk=topk, use_llm_normalizer=use_llm_normalizer)
    except Exception as e:
        logger.exception("Failed %s %s", method, item.id)
        result = InverseDesignRetrievalResult(
            plan=InverseDesignPlan.from_user_query(item.query, topk=topk),
            evidence=[],
            evidence_json="[]",
            stages=[f"error:{e!s}"],
            retrieval_mode="empty",
        )
        error = str(e)

    latency = time.perf_counter() - t0
    gold = build_gold_keys(item.gold_doi, item.gold_sys_id)
    retrieved = retrieved_keys_from_rows(result.evidence, limit=topk)

    r_at_k = recall_at_k(retrieved, gold, k=topk) if method != "b0" else None
    mrr = reciprocal_rank(retrieved, gold) if method != "b0" else None
    p_at_k = precision_at_k(retrieved, gold, k=topk) if method != "b0" else None
    ndcg = ndcg_at_k(retrieved, gold, k=topk) if method != "b0" else None
    mcov = (
        metric_coverage(result.evidence[:topk], item.target_metrics)
        if method != "b0"
        else None
    )
    # Hit@K = gold 是否出现在 Top-K（不是“有没有返回结果”）
    hit = 1 if (r_at_k or 0.0) >= 1.0 else 0

    return RunRecord(
        id=item.id,
        method=method,
        method_label=METHOD_LABELS[method],
        query=item.query,
        subset=item.subset,
        recall_at_k=r_at_k,
        mrr=mrr,
        precision_at_k=p_at_k,
        ndcg_at_k=ndcg,
        hit=hit,
        metric_coverage=mcov,
        evidence_count=result.hit_count,
        retrieval_mode=result.retrieval_mode,
        stages=";".join(result.stages),
        latency_sec=round(latency, 3),
        has_gold=1 if gold else 0,
        error=error,
    )


def write_csv(path: Path, rows: Sequence[RunRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rows[0]).keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def summarize_table(rows: Sequence[RunRecord], topk: int) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    method_order = (
        "bm25",
        "b2",
        "e5",
        "hybrid",
        "hybrid_bert",
        "ppr",
        "b1",
        "naive_rag",
        "b3",
        "b0",
    )
    for method in method_order:
        subset = [r for r in rows if r.method == method]
        if not subset:
            continue
        with_gold = [r for r in subset if r.has_gold]
        summary.append(
            {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "n_queries": len(subset),
                "n_with_gold": len(with_gold),
                f"R@{topk}": aggregate(r.recall_at_k for r in with_gold),
                "MRR": aggregate(r.mrr for r in with_gold),
                f"P@{topk}": aggregate(r.precision_at_k for r in with_gold),
                f"NDCG@{topk}": aggregate(r.ndcg_at_k for r in with_gold),
                "Hit%": aggregate(float(r.hit) for r in with_gold),
                "MCov": aggregate(r.metric_coverage for r in with_gold),
                "AvgEvidence": aggregate(float(r.evidence_count) for r in subset),
                "AvgLatencySec": aggregate(r.latency_sec for r in subset),
            }
        )
    return summary


def parse_methods(raw: str) -> List[str]:
    methods = [m.strip().lower() for m in raw.split(",") if m.strip()]
    unknown = [m for m in methods if m not in RUNNERS]
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}. Choose from {list(RUNNERS)}")
    return methods


def main() -> int:
    parser = argparse.ArgumentParser(description="Table 1 baseline comparison (inverse design)")
    parser.add_argument("--dataset", type=Path, default=RUN_DATASET)
    parser.add_argument("--output", type=Path, default=RUN_OUTPUT)
    parser.add_argument("--methods", type=str, default=RUN_METHODS)
    parser.add_argument("--topk", type=int, default=RUN_TOPK)
    parser.add_argument("--limit", type=int, default=RUN_LIMIT, help="Max queries from dataset")
    parser.add_argument(
        "--use-llm-normalizer",
        action="store_true",
        help="Enable LLM query normalizer",
    )
    parser.add_argument(
        "--no-llm-normalizer",
        action="store_true",
        help="Disable LLM query normalizer",
    )
    args = parser.parse_args()

    if not args.dataset.is_file():
        logger.error("Dataset not found: %s", args.dataset)
        return 1

    methods = parse_methods(args.methods)
    if any(m in methods for m in ("e5", "hybrid")):
        from kg.e5_retrieval import e5_index_available as _e5_ready

        if not _e5_ready():
            skipped = [m for m in methods if m in ("e5", "hybrid")]
            methods = [m for m in methods if m not in ("e5", "hybrid")]
            logger.warning(
                "E5 index missing — skip %s for this smoke run. "
                "After kg/e5_retrieval.py finishes, re-run to include them. "
                "Continuing with: %s",
                skipped,
                methods,
            )
            if not methods:
                logger.error("Nothing left to run.")
                return 1
    items = load_dataset(args.dataset, limit=args.limit)
    if not items:
        logger.error("Empty dataset: %s", args.dataset)
        return 1

    if args.no_llm_normalizer:
        use_norm = False
    elif args.use_llm_normalizer:
        use_norm = True
    else:
        use_norm = RUN_USE_LLM_NORMALIZER
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.output / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Dataset: %s (%d queries)", args.dataset, len(items))
    logger.info("Methods: %s | topk=%d | llm_normalizer=%s", methods, args.topk, use_norm)
    from kg.e5_retrieval import e5_index_available as _e5_ok

    logger.info(
        "Baseline config: B1 MP=%s | B3 MP=%s | B3 LLM proposal=%s | BM25 hydrate=%s | "
        "semantic index=%s | BM25 index=%s | E5 index=%s",
        RUN_B1_USE_MP_PRESCREEN,
        RUN_B3_USE_MP_PRESCREEN,
        RUN_B3_USE_LLM_PROPOSAL,
        _bm25_hydrate_enabled(),
        index_available(),
        bm25_index_available(),
        _e5_ok(),
    )

    all_rows: List[RunRecord] = []
    for method in methods:
        for item in items:
            logger.info("Running %s on %s", method, item.id)
            record = evaluate_one(
                item,
                method=method,
                topk=args.topk,
                use_llm_normalizer=use_norm,
            )
            all_rows.append(record)

    detail_csv = out_dir / "baseline_runs.csv"
    write_csv(detail_csv, all_rows)

    summary = summarize_table(all_rows, topk=args.topk)
    summary_path = out_dir / "table1_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    summary_csv = out_dir / "table1_summary.csv"
    if summary:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    print("\n=== Table 1 Summary ===")
    for row in summary:
        r_key = f"R@{args.topk}"
        print(
            f"{row['method_label']:18}  "
            f"{r_key}={row.get(r_key)!s}  MRR={row.get('MRR')!s}  "
            f"P@{args.topk}={row.get(f'P@{args.topk}')!s}  "
            f"NDCG@{args.topk}={row.get(f'NDCG@{args.topk}')!s}  "
            f"Hit%={row.get('Hit%')!s}  MCov={row.get('MCov')!s}"
        )
    print(f"\nDetailed runs : {detail_csv}")
    print(f"Summary JSON  : {summary_path}")
    print(f"Summary CSV   : {summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
