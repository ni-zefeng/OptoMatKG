#!/usr/bin/env python
"""
PyCharm 第二步：合并 500 + 1500 = 2000 条检索评测结果。

步骤：
  1. 先 Run：tests/evaluation/results/run_table1_fixed.py  （续跑 1500 条）
  2. 再 Run：本文件  （自动找最新 fixed_runs_template.csv 与旧 500 条合并）

输出：tests/evaluation/results/merged_2000_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_EVAL_DIR = Path(__file__).resolve().parent
_RESULTS_DIR = _EVAL_DIR / "results"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from merge_retrieval_batches import summarize_rows, _load_batch  # noqa: E402

# =============================================================================
# PyCharm 直接运行 — 一般不用改（batch2 留空则自动用最新一次续跑结果）
# =============================================================================
RUN_BATCH1 = _RESULTS_DIR / "paper_experiments_20260623_154752" / "extended_runs.json"
RUN_BATCH2 = ""   # 例: results/20260710_060700/fixed_runs_template.csv；空 = 自动最新
RUN_OUT = _RESULTS_DIR / "merged_2000_summary.json"
RUN_EVAL_KS = [10, 20, 50]
# =============================================================================


def _find_latest_batch2_csv() -> Path:
    candidates = sorted(
        _RESULTS_DIR.glob("*/fixed_runs_template.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "未找到 fixed_runs_template.csv。请先 Run run_table1_fixed.py 完成续跑。"
        )
    return candidates[0]


def main() -> int:
    batch1 = Path(RUN_BATCH1)
    if not batch1.is_file():
        print(f"[ERROR] batch1 不存在: {batch1}")
        return 1

    if RUN_BATCH2:
        batch2 = Path(RUN_BATCH2)
        if not batch2.is_file():
            print(f"[ERROR] batch2 不存在: {batch2}")
            return 1
    else:
        batch2 = _find_latest_batch2_csv()
        print(f"[INFO] 自动选用最新续跑结果: {batch2}")

    b1_rows = _load_batch(batch1)
    b2_rows = _load_batch(batch2)

    ids1 = {(r.get("id"), r.get("method"), r.get("benchmark", "template")) for r in b1_rows}
    overlap = sum(
        1 for r in b2_rows
        if (r.get("id"), r.get("method"), r.get("benchmark", "template")) in ids1
    )
    if overlap:
        print(f"[WARN] batch2 与 batch1 有 {overlap} 条重叠，请确认未重跑 C001–C500")

    merged = b1_rows + b2_rows
    summary = summarize_rows(merged, RUN_EVAL_KS)

    RUN_OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "batch1": str(batch1),
        "batch2": str(batch2),
        "n_batch1": len(b1_rows),
        "n_batch2": len(b2_rows),
        "n_merged_rows": len(merged),
        "n_queries_per_method": summary[0]["n_queries"] if summary else 0,
        "eval_ks": RUN_EVAL_KS,
        "summary": summary,
    }
    RUN_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  合并完成：500 + 1500 → 2000 条 macro 平均")
    print("=" * 72)
    print(f"  batch1 (已有 500): {batch1.name}  ({len(b1_rows)} rows)")
    print(f"  batch2 (续跑 1500): {batch2}  ({len(b2_rows)} rows)")
    print(f"  输出: {RUN_OUT}")
    print()
    for row in summary:
        ks = "  ".join(
            f"R@{k}={row[f'R@{k}']:.4f}" if row.get(f"R@{k}") is not None else f"R@{k}=—"
            for k in RUN_EVAL_KS
        )
        mrr = row.get("MRR")
        mcov = row.get("MCov")
        mrr_s = f"{mrr:.4f}" if mrr is not None else "—"
        mcov_s = f"{mcov:.4f}" if mcov is not None else "—"
        print(f"  {row['method']:<6} n={row['n_queries']:<5} {ks}  MRR={mrr_s}  MCov={mcov_s}")
    print("=" * 72)
    print("\n下一步：把 summary 里的数字更新到 plot_table1.py，或发给我帮你改图。\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
