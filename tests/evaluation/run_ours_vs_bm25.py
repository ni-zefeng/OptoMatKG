#!/usr/bin/env python
"""
一键对比：本文方法 (B3) vs BM25 词法检索 vs MatSciBERT 语义 (B2)

这就是论文要的「外部全文检索基线」准确度对比：
  - 同一 benchmark（eval_combined_benchmark.jsonl）
  - 同一语料（meta.jsonl 的 210,188 条 system profile）
  - 同一 gold 标准（gold_doi + gold_sys_id）
  - 同一指标：R@10 / R@20 / R@50、MRR、MCov

用法（项目根目录，需已配置 Neo4j + 向量索引）:
  python tests/evaluation/run_ours_vs_bm25.py
  python tests/evaluation/run_ours_vs_bm25.py --limit 50
  python tests/evaluation/run_ours_vs_bm25.py --methods bm25,b3

可选 Elasticsearch（先 build_elasticsearch_index.py）:
  set BM25_BACKEND=elasticsearch
  set ELASTICSEARCH_URL=http://localhost:9200
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXED = ROOT / "tests" / "evaluation" / "results" / "run_table1_fixed.py"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare B3 (Ours) vs BM25 vs B2 on the same retrieval benchmark",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--methods", type=str, default="bm25,b2,b3")
    parser.add_argument("--topk-retrieve", type=int, default=50)
    args, extra = parser.parse_known_args()

    cmd = [
        sys.executable,
        str(FIXED),
        "--benchmark", "template",
        "--methods", args.methods,
        "--topk-retrieve", str(args.topk_retrieve),
        "--no-llm-normalizer",
        "--latex",
    ]
    if args.limit > 0:
        cmd.extend(["--limit", str(args.limit)])
    cmd.extend(extra)

    print("=" * 60)
    print("检索准确度对比实验")
    print("  BM25  = 经典词法检索（BM25 / 可选 Elasticsearch）")
    print("  B2    = MatSciBERT 语义向量（无 KG 流水线）")
    print("  B3    = 本文完整流水线（KG + 语义 + MP + per-metric）")
    print("指标：R@K = 标准答案是否出现在 Top-K；MRR = 排名质量；MCov = 是否提到目标性能字段")
    print("=" * 60)
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
