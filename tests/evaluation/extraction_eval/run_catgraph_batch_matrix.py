#!/usr/bin/env python
"""
CatGraph 批量抽取 + PDF 金标准混淆矩阵。

1. 对 RUN_PAPER_IDS 跑完整 CatGraph 管线
2. 将 05_extraction_final.json 扁平化后与 PDF gold 做 fuzzy 匹配
3. 输出 pooled / per-paper / per-category 混淆矩阵
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from catgraph_pipeline import flatten_catgraph_extraction  # noqa: E402
from extraction_metrics import (  # noqa: E402
    aggregate_micro_summaries,
    build_confusion_matrix,
    format_confusion_matrix_md,
    match_by_category,
    micro_macro_f1,
    prepare_eval_sets,
)
from run_catgraph_pipeline_test import (  # noqa: E402
    RUN_PAPER_DIR,
    RUN_PAPER_IDS,
    run_pipeline,
)

# =============================================================================
PDF_GOLD_CACHE = Path(
    r"D:\github_project\MatSci-LLM-Agents\tests\evaluation\results\extraction_batch_20260701_101903"
)
RUN_OUTPUT_DIR: Optional[Path] = None
SKIP_PIPELINE_IF_FINAL_EXISTS = False
# =============================================================================


def _load_gold(paper_id: str) -> List[dict]:
    path = PDF_GOLD_CACHE / paper_id / "gold_items.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _eval_one(paper_id: str, pred: List[dict], gold: List[dict]) -> dict:
    pe, ge = prepare_eval_sets(pred, gold, bilateral=True)
    by_cat = match_by_category(pe, ge, mode="fuzzy")
    micro, macro = micro_macro_f1(by_cat)
    matrix = build_confusion_matrix(by_cat)
    return {
        "paper_id": paper_id,
        "pred_raw": len(pred),
        "gold_raw": len(gold),
        "pred_eval": len(pe),
        "gold_eval": len(ge),
        "micro": micro,
        "macro": macro,
        "confusion_matrix": matrix,
    }


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = RUN_OUTPUT_DIR or (_PKG.parent / "results" / f"catgraph_batch_{stamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    print("=== CatGraph Batch + Confusion Matrix ===")
    print(f"  papers: {len(RUN_PAPER_IDS)}")
    print(f"  out   : {out_root}")

    pipeline_summaries: List[dict] = []
    eval_summaries: List[dict] = []
    failures: List[str] = []

    for i, pid in enumerate(RUN_PAPER_IDS, 1):
        print(f"\n[{i}/{len(RUN_PAPER_IDS)}] {pid}")
        paper_dir = out_root / pid
        final_path = paper_dir / "05_extraction_final.json"
        jp = RUN_PAPER_DIR / f"{pid}.json"
        pp = RUN_PAPER_DIR / f"{pid}.pdf"
        if not jp.is_file():
            failures.append(f"{pid}: json missing")
            continue
        pdf = pp if pp.is_file() else None

        try:
            if SKIP_PIPELINE_IF_FINAL_EXISTS and final_path.is_file():
                print("  pipeline: skip (final exists)")
            else:
                pipeline_summaries.append(run_pipeline(jp, pdf, paper_dir))

            extraction = json.loads(final_path.read_text(encoding="utf-8"))
            pred = flatten_catgraph_extraction(extraction)
            (paper_dir / "pred_flat.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in pred),
                encoding="utf-8",
            )
            gold = _load_gold(pid)
            ev = _eval_one(pid, pred, gold)
            eval_summaries.append(ev)
            (paper_dir / "confusion_matrix.json").write_text(
                json.dumps(ev["confusion_matrix"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            m = ev["micro"]
            print(
                f"  eval: pred={ev['pred_eval']} gold={ev['gold_eval']} "
                f"TP={m['tp']} FP={m['fp']} FN={m['fn']} F1={m['f1']:.3f}"
            )
        except Exception as exc:
            failures.append(f"{pid}: {exc}")
            print(f"  [ERROR] {exc}")

    if not eval_summaries:
        print("\n[ERROR] No papers evaluated.")
        return 1

    pooled_micro = aggregate_micro_summaries(eval_summaries)
    per_cat_pooled: dict = {}
    for cat in sorted({
        c for e in eval_summaries for c in (e["confusion_matrix"].get("per_category") or {})
    }):
        per_cat_pooled[cat] = {
            "tp": sum(
                (e["confusion_matrix"].get("per_category") or {}).get(cat, {}).get("tp", 0)
                for e in eval_summaries
            ),
            "fp": sum(
                (e["confusion_matrix"].get("per_category") or {}).get(cat, {}).get("fp", 0)
                for e in eval_summaries
            ),
            "fn": sum(
                (e["confusion_matrix"].get("per_category") or {}).get(cat, {}).get("fn", 0)
                for e in eval_summaries
            ),
        }
    pooled_matrix = {
        "overall": {
            "tp": pooled_micro["tp"],
            "fp": pooled_micro["fp"],
            "fn": pooled_micro["fn"],
            "precision": pooled_micro["precision"],
            "recall": pooled_micro["recall"],
            "f1": pooled_micro["f1"],
        },
        "per_category": per_cat_pooled,
    }

    batch = {
        "paper_count": len(eval_summaries),
        "failures": failures,
        "pooled_micro": pooled_micro,
        "pooled_confusion_matrix": pooled_matrix,
        "per_paper": eval_summaries,
        "pipeline_summaries": pipeline_summaries,
    }
    (out_root / "batch_eval.json").write_text(
        json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_parts = [
        "# CatGraph Batch — Confusion Matrix",
        "",
        f"Papers: {len(eval_summaries)} | Gold: PDF cache",
        "",
        format_confusion_matrix_md(pooled_matrix, title="Pooled Confusion Matrix"),
        "",
        "## Per paper",
        "",
        "| Paper | pred | gold | TP | FP | FN | F1 |",
        "|-------|-----:|-----:|---:|---:|---:|---:|",
    ]
    for e in eval_summaries:
        m = e["micro"]
        md_parts.append(
            f"| {e['paper_id']} | {e['pred_eval']} | {e['gold_eval']} | "
            f"{m['tp']} | {m['fp']} | {m['fn']} | {m['f1']:.3f} |"
        )
    for e in eval_summaries:
        md_parts.extend([
            "",
            format_confusion_matrix_md(
                e["confusion_matrix"],
                title=f"Paper: {e['paper_id']}",
            ),
        ])
    if failures:
        md_parts.extend(["", "## Failures", ""] + [f"- {f}" for f in failures])

    (out_root / "confusion_matrix_report.md").write_text("\n".join(md_parts), encoding="utf-8")

    print("\n" + "=" * 60)
    print("POOLED:", json.dumps(pooled_micro, ensure_ascii=False))
    print(format_confusion_matrix_md(pooled_matrix, title="Pooled"))
    print(f"\nReport: {out_root / 'confusion_matrix_report.md'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
