#!/usr/bin/env python
"""
合并两批检索评测结果（例如 500 + 1500 = 2000），计算统一的 macro 平均指标。

前提：
  - 两批 query ID 不重叠、合起来是完整 benchmark（如 C001–C500 + C501–C2000）
  - 同一 methods、benchmark 模式、topk、LLM normalizer 设置
  - R@K / MCov 均为 query 级 0/1 再 macro 平均 → 合并后取全量平均 = 按 batch 样本数加权平均

用法:
  python tests/evaluation/merge_retrieval_batches.py \\
    --batch1 tests/evaluation/results/paper_experiments_20260623_154752/extended_runs.json \\
    --batch2 tests/evaluation/results/<新跑输出>/fixed_runs_template.csv \\
    --out tests/evaluation/results/merged_2000_summary.json

  # 若 batch2 也是 extended_runs 风格 JSON，同样支持
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _load_batch(path: Path) -> List[dict]:
    if path.suffix.lower() == ".csv":
        with open(path, encoding="utf-8") as f:
            return list(csv.DictReader(f))
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported JSON shape: {path}")


def _f(row: dict, *keys: str) -> Optional[float]:
    for k in keys:
        v = row.get(k)
        if v is None or v == "":
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            continue
    return None


def _agg(rows: Iterable[dict], *keys: str) -> Optional[float]:
    vals = [_f(r, *keys) for r in rows]
    nums = [v for v in vals if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def summarize_rows(rows: List[dict], eval_ks: List[int]) -> List[Dict[str, Any]]:
    methods = sorted({str(r.get("method") or "") for r in rows if r.get("method")})
    out: List[Dict[str, Any]] = []
    for method in methods:
        subset = [r for r in rows if r.get("method") == method]
        if not subset:
            continue
        entry: Dict[str, Any] = {
            "method": method,
            "n_queries": len(subset),
        }
        for k in eval_ks:
            entry[f"R@{k}"] = _agg(subset, f"recall_at_{k}", f"R@{k}")
        entry["MRR"] = _agg(subset, "mrr", "MRR")
        entry["MCov"] = _agg(subset, "metric_coverage", "MCov")
        entry["AvgLatencySec"] = _agg(subset, "latency_sec", "AvgLatencySec")
        out.append(entry)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge two retrieval eval batches")
    parser.add_argument("--batch1", type=Path, required=True)
    parser.add_argument("--batch2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-ks", type=str, default="10,20,50")
    args = parser.parse_args()

    eval_ks = [int(x) for x in args.eval_ks.split(",") if x.strip()]
    b1 = _load_batch(args.batch1)
    b2 = _load_batch(args.batch2)

    ids1 = {(r.get("id"), r.get("method"), r.get("benchmark", "template")) for r in b1}
    overlap = sum(
        1 for r in b2
        if (r.get("id"), r.get("method"), r.get("benchmark", "template")) in ids1
    )
    if overlap:
        print(f"[WARN] batch2 与 batch1 有 {overlap} 条 (id, method, benchmark) 重叠")

    merged = b1 + b2
    summary = summarize_rows(merged, eval_ks)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_batch1": len(b1),
        "n_batch2": len(b2),
        "n_merged": len(merged),
        "eval_ks": eval_ks,
        "summary": summary,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"batch1 rows: {len(b1)}")
    print(f"batch2 rows: {len(b2)}")
    print(f"merged rows: {len(merged)}")
    print(f"written: {args.out}")
    print()
    for row in summary:
        ks = "  ".join(f"R@{k}={row.get(f'R@{k}', '—'):.4f}" if row.get(f'R@{k}') is not None else f"R@{k}=—"
                       for k in eval_ks)
        print(f"  {row['method']:<6} n={row['n_queries']:<5} {ks}  MRR={row.get('MRR')}  MCov={row.get('MCov')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
