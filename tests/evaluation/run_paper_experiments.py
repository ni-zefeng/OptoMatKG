#!/usr/bin/env python
"""
小论文补充实验：检索扩展指标 + KG 证据质量 + Neo4j 统计

用法（项目根目录）:
  python tests/evaluation/run_paper_experiments.py
  python tests/evaluation/run_paper_experiments.py --section retrieval --limit 20
  python tests/evaluation/run_paper_experiments.py --section evidence
  python tests/evaluation/run_paper_experiments.py --section kg_stats
  python tests/evaluation/run_paper_experiments.py --section all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_SUB = EVAL_DIR / "results"
ROOT = EVAL_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
if str(RESULTS_SUB) not in sys.path:
    sys.path.insert(0, str(RESULTS_SUB))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from kg.evidence_quality import RETRIEVAL_ADEQUATE, row_has_performance_fields
from metrics import (
    aggregate,
    build_gold_keys,
    doi_hit_rate,
    metric_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieved_keys_from_rows,
)

# 复用 Table1 评测逻辑
import run_table1_fixed as t1  # noqa: E402

DEFAULT_DATASET = EVAL_DIR / "eval_combined_benchmark.jsonl"
DEFAULT_INDEX = ROOT / "kg" / "embeddings" / "system_index"
DEFAULT_METHODS = "b1,b2,b3"
DEFAULT_KS = [10, 20, 50]


@dataclass
class ExtendedRecord:
    id: str
    benchmark: str
    method: str
    recall_at_10: Optional[float]
    precision_at_10: Optional[float]
    ndcg_at_10: Optional[float]
    mrr: Optional[float]
    metric_coverage: Optional[float]
    doi_hit_rate: float
    perf_field_rate: float
    retrieval_mode: str
    evidence_count: int
    latency_sec: float
    error: str = ""


def _evaluate_extended(
    item: t1.EvalItem,
    method: str,
    query: str,
    benchmark: str,
    topk: int,
    use_norm: bool,
) -> tuple[ExtendedRecord, list[dict]]:
    plan = t1.build_fixed_plan(item, query, topk=topk)
    t0 = time.perf_counter()
    error = ""
    evidence: list[dict] = []
    retrieval_mode = "empty"

    try:
        if method == "b1":
            result = t1.run_b1(query, plan, use_norm)
        elif method == "b2":
            result = t1.run_b2(query, plan)
        elif method == "b3":
            result = t1.run_b3(query, plan, use_norm)
        else:
            raise ValueError(method)
        evidence = list(result.evidence)
        retrieval_mode = result.retrieval_mode
    except Exception as exc:
        error = str(exc)

    latency = time.perf_counter() - t0
    gold = build_gold_keys(item.gold_doi, item.gold_sys_id)
    retrieved = retrieved_keys_from_rows(evidence, limit=topk)
    subset = evidence[:topk]
    perf_rate = (
        sum(1 for r in subset if row_has_performance_fields(r)) / len(subset)
        if subset else 0.0
    )

    rec = ExtendedRecord(
        id=item.id,
        benchmark=benchmark,
        method=method,
        recall_at_10=recall_at_k(retrieved, gold, k=10),
        precision_at_10=precision_at_k(retrieved, gold, k=10),
        ndcg_at_10=ndcg_at_k(retrieved, gold, k=10),
        mrr=reciprocal_rank(retrieved, gold),
        metric_coverage=metric_coverage(evidence, item.target_metrics),
        doi_hit_rate=doi_hit_rate(evidence, limit=topk),
        perf_field_rate=perf_rate,
        retrieval_mode=retrieval_mode,
        evidence_count=len(evidence),
        latency_sec=round(latency, 3),
        error=error,
    )
    return rec, evidence


def _summarize_extended(rows: Sequence[ExtendedRecord]) -> dict[str, Any]:
    by_method: dict[str, list[ExtendedRecord]] = defaultdict(list)
    for r in rows:
        by_method[r.method].append(r)

    summary: dict[str, Any] = {}
    for method, group in sorted(by_method.items()):
        summary[method] = {
            "n": len(group),
            "R@10": aggregate(r.recall_at_10 for r in group),
            "P@10": aggregate(r.precision_at_10 for r in group),
            "NDCG@10": aggregate(r.ndcg_at_10 for r in group),
            "MRR": aggregate(r.mrr for r in group),
            "MCov": aggregate(r.metric_coverage for r in group),
            "DOI_rate": aggregate(r.doi_hit_rate for r in group),
            "Perf_field_rate": aggregate(r.perf_field_rate for r in group),
            "Adequate_rate": aggregate(
                1.0 if r.retrieval_mode == RETRIEVAL_ADEQUATE else 0.0 for r in group
            ),
            "avg_evidence": aggregate(float(r.evidence_count) for r in group),
            "avg_latency_s": aggregate(r.latency_sec for r in group),
            "errors": sum(1 for r in group if r.error),
        }
    return summary


def run_retrieval_section(
    items: List[t1.EvalItem],
    methods: List[str],
    topk: int,
    use_norm: bool,
    benchmark: str,
) -> tuple[list[ExtendedRecord], dict]:
    query_fn = (
        (lambda it: it.template_query.strip())
        if benchmark == "template"
        else (lambda it: it.card_query.strip())
    )
    rows: list[ExtendedRecord] = []
    total = len(methods) * len(items)
    done = 0
    for method in methods:
        for item in items:
            q = query_fn(item)
            if not q:
                continue
            done += 1
            print(
                f"  [{done}/{total}] {method} / {item.id} ...",
                end=" ",
                flush=True,
            )
            rec, _ = _evaluate_extended(item, method, q, benchmark, topk, use_norm)
            if rec.error:
                print(f"ERR ({rec.error[:50]})")
            else:
                print(
                    f"OK R@10={rec.recall_at_10} "
                    f"ev={rec.evidence_count} "
                    f"{rec.latency_sec}s"
                )
            rows.append(rec)
    return rows, _summarize_extended(rows)


def run_kg_stats_section(sample_limit: int = 500) -> dict[str, Any]:
    """Neo4j：证据链跳数分布（Study→System→叶子）。"""
    try:
        from tools.neo4j_kg import _get_graph
    except Exception as exc:
        return {"error": f"Neo4j unavailable: {exc}"}

    g = _get_graph()
    cypher = """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)
    WITH st, sy LIMIT $limit
    OPTIONAL MATCH p1 = (sy)-[:CONSIST_OF]->(:Material)
    OPTIONAL MATCH p2 = (sy)-[:HAS_PERFORMANCE]->(:Performance)
    OPTIONAL MATCH p3 = (sy)-[:HAS_CHARACTERIZATION]->(:Characterization)
    WITH st,
         CASE WHEN p1 IS NOT NULL THEN 2 ELSE 1 END AS mat_hops,
         CASE WHEN p2 IS NOT NULL OR p3 IS NOT NULL THEN 1 ELSE 0 END AS perf_link
    RETURN mat_hops + perf_link AS chain_depth
    """
    depths: list[int] = []
    try:
        for row in g.run(cypher, parameters={"limit": sample_limit}):
            d = row.get("chain_depth")
            if d is not None:
                depths.append(int(d))
    except Exception as exc:
        return {"error": str(exc)}

    if not depths:
        return {"error": "no paths returned"}

    depths.sort()
    n = len(depths)
    return {
        "sample_studies": n,
        "chain_depth_mean": sum(depths) / n,
        "chain_depth_median": depths[n // 2],
        "chain_depth_p90": depths[int(n * 0.9)],
        "distribution": dict(Counter(depths)),
    }


def _write_markdown_report(
    out_path: Path,
    retrieval_summaries: dict[str, dict],
    evidence_summaries: dict[str, dict],
    kg_stats: dict[str, Any],
) -> None:
    lines = [
        "# Paper Experiments Report",
        f"\nGenerated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n",
    ]

    for bench, summ in retrieval_summaries.items():
        lines.append(f"## Retrieval — {bench}\n")
        lines.append("| Method | R@10 | P@10 | NDCG@10 | MRR | MCov | DOI% | Perf% | Adequate% |")
        lines.append("|--------|------|------|---------|-----|------|------|-------|-----------|")
        for method, s in sorted(summ.items()):
            lines.append(
                f"| {t1.METHOD_LABELS.get(method, method)} "
                f"| {s.get('R@10', 0):.3f} "
                f"| {s.get('P@10', 0):.3f} "
                f"| {s.get('NDCG@10', 0):.3f} "
                f"| {s.get('MRR', 0):.3f} "
                f"| {s.get('MCov', 0):.3f} "
                f"| {s.get('DOI_rate', 0):.3f} "
                f"| {s.get('Perf_field_rate', 0):.3f} "
                f"| {s.get('Adequate_rate', 0):.3f} |"
            )
        lines.append("")

    if evidence_summaries:
        lines.append("## Evidence quality (same runs)\n")
        lines.append("See retrieval table columns DOI%, Perf%, Adequate%.\n")

    if kg_stats and "error" not in kg_stats:
        lines.append("## KG chain depth (Neo4j sample)\n")
        lines.append(f"- Studies sampled: {kg_stats.get('sample_studies')}")
        lines.append(f"- Mean depth: {kg_stats.get('chain_depth_mean', 0):.2f}")
        lines.append(f"- Median depth: {kg_stats.get('chain_depth_median')}")
        lines.append(f"- P90 depth: {kg_stats.get('chain_depth_p90')}")
        lines.append(f"- Distribution: `{kg_stats.get('distribution')}`\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Small-paper supplementary experiments")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--methods", type=str, default=DEFAULT_METHODS)
    parser.add_argument("--benchmark", choices=("template", "card", "both"), default="template")
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="0 = full benchmark")
    parser.add_argument("--section", choices=("retrieval", "evidence", "kg_stats", "all"),
                        default="all")
    parser.add_argument("--kg-sample", type=int, default=500)
    args = parser.parse_args()

    if args.section in ("retrieval", "evidence", "all") and not args.dataset.is_file():
        print(f"[ERROR] Dataset not found: {args.dataset}")
        return 1

    methods = [m for m in t1.parse_methods(args.methods) if m in ("b1", "b2", "b3")]
    if not methods:
        methods = ["b1", "b2", "b3"]

    out_dir = RESULTS_SUB / f"paper_experiments_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    retrieval_summaries: dict[str, dict] = {}
    all_rows: list[ExtendedRecord] = []
    kg_stats: dict[str, Any] = {}

    if args.section in ("retrieval", "evidence", "all"):
        card_index = t1.load_card_index(args.index_dir)
        items = t1.load_dataset(args.dataset, card_index, limit=args.limit)
        benchmarks = ["template", "card"] if args.benchmark == "both" else [args.benchmark]

        for bench in benchmarks:
            print(f"\n=== Running {bench} ({len(items)} items, methods={methods}) ===")
            print(
                "  提示: 首次进入 B2/B3 会加载 MatSciBERT（约 1–3 分钟），"
                "之后每条 query 在 CPU 上约 2–10 秒，请耐心等待。\n"
            )
            rows, summ = run_retrieval_section(
                items, methods, args.topk, t1.RUN_LLM_NORMALIZER, bench,
            )
            all_rows.extend(rows)
            retrieval_summaries[bench] = summ
            for method, s in summ.items():
                print(
                    f"  {t1.METHOD_LABELS.get(method, method):30s} "
                    f"R@10={s.get('R@10', 0):.3f} P@10={s.get('P@10', 0):.3f} "
                    f"NDCG@10={s.get('NDCG@10', 0):.3f} MCov={s.get('MCov', 0):.3f}"
                )

        with open(out_dir / "extended_runs.json", "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in all_rows], f, ensure_ascii=False, indent=2)
        with open(out_dir / "retrieval_summary.json", "w", encoding="utf-8") as f:
            json.dump(retrieval_summaries, f, ensure_ascii=False, indent=2)

    if args.section in ("kg_stats", "all"):
        print("\n=== Neo4j KG chain stats ===")
        kg_stats = run_kg_stats_section(args.kg_sample)
        print(json.dumps(kg_stats, ensure_ascii=False, indent=2))
        with open(out_dir / "kg_stats.json", "w", encoding="utf-8") as f:
            json.dump(kg_stats, f, ensure_ascii=False, indent=2)

    _write_markdown_report(
        out_dir / "paper_experiments_report.md",
        retrieval_summaries,
        retrieval_summaries,
        kg_stats,
    )
    print(f"\nSaved to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
