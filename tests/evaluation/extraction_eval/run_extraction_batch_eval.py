#!/usr/bin/env python
"""
多篇文献抽取质量批量评估（每篇 export_pred + gold + eval，并汇总 micro F1）。

PyCharm：修改 RUN_PAPER_DIR / RUN_PAPER_IDS 后直接 Run。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

_PKG_DIR = Path(__file__).resolve().parent
EVAL_ROOT = _PKG_DIR.parent
ROOT = EVAL_ROOT.parent.parent  # MatSci-LLM-Agents 仓库根
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from extraction_metrics import (  # noqa: E402
    aggregate_micro_summaries,
    match_by_category,
    match_items,
    micro_macro_f1,
    passes_threshold,
    prepare_eval_sets,
    prepare_items_for_eval,
)
from extraction_schema import dedupe_items, flatten_structured_output, load_extraction_json  # noqa: E402
from run_extraction_quality_eval import (  # noqa: E402
    GOLD_CHUNK_CHARS,
    GOLD_MAX_TOKENS,
    PDF_MAX_CHARS,
    RUN_MATCH_MODE,
    TARGET_F1,
    build_gold_from_pdf,
    export_pred,
    run_eval,
)

# =============================================================================
RUN_PAPER_DIR = Path(r"D:\2025年文献")
RUN_PAPER_IDS = [
    "10.1002adem.200700086",
    "10.1002adem.201000043",
    "10.1002adem.201200298",
]
RUN_OUTPUT_DIR: Optional[Path] = None  # None → extraction_batch_<ts>/
RUN_SKIP_GOLD = True     # pdf 模式默认复用 PDF_GOLD_CACHE_DIR 中已生成 gold
RUN_REGEN_PAPER_IDS: Optional[List[str]] = []  # 空列表=全部复用 PDF_GOLD_CACHE_DIR
# 主 Pass 门槛：pdf=PDF 独立金标准（论文主指标）；json=JSON 扁平化一致性（管线自检）
RUN_GOLD_MODE = "pdf"   # json | pdf
PDF_GOLD_CACHE_DIR = Path(
    r"D:\github_project\MatSci-LLM-Agents\tests\evaluation\results\extraction_batch_20260701_101903"
)
# =============================================================================


def _paper_paths(paper_id: str) -> tuple[Path, Path]:
    return (
        RUN_PAPER_DIR / f"{paper_id}.json",
        RUN_PAPER_DIR / f"{paper_id}.pdf",
    )


def _system_hints_from_pred(pred: List[dict]) -> List[str]:
    return sorted({str(x.get("system") or "").strip() for x in pred if str(x.get("system") or "").strip()})


def _gold_from_json(json_path: Path) -> List[dict]:
    data = load_extraction_json(json_path)
    return [it.to_dict() for it in dedupe_items(flatten_structured_output(data))]


def _eval_quick(pred: List[dict], gold: List[dict], match_mode: str, *, gold_mode: str) -> dict:
    pe, ge = prepare_eval_sets(pred, gold, bilateral=(gold_mode == "pdf"))
    by_cat = match_by_category(pe, ge, mode=match_mode)  # type: ignore[arg-type]
    micro, _ = micro_macro_f1(by_cat)
    return {"micro": micro, "pred_eval": len(pe), "gold_eval": len(ge)}


def run_one_paper(paper_id: str, out_root: Path) -> dict:
    json_path, pdf_path = _paper_paths(paper_id)
    if not json_path.is_file():
        raise FileNotFoundError(f"JSON not found: {json_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    paper_dir = out_root / paper_id
    paper_dir.mkdir(parents=True, exist_ok=True)
    pred_path = paper_dir / "pred_items.jsonl"
    gold_path = paper_dir / "gold_items.jsonl"

    print(f"\n{'=' * 60}")
    print(f"  Paper: {paper_id}")
    print(f"  json  : {json_path}")
    print(f"  pdf   : {pdf_path}")
    print(f"  out   : {paper_dir}")

    pred = export_pred(json_path, pred_path)
    regen = RUN_REGEN_PAPER_IDS is None or paper_id in RUN_REGEN_PAPER_IDS
    if RUN_GOLD_MODE == "json":
        gold = _gold_from_json(json_path)
        gold_path.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gold), encoding="utf-8",
        )
        print(f"  Gold (json anchor): {len(gold)} items")
    elif RUN_SKIP_GOLD:
        cache_gold = PDF_GOLD_CACHE_DIR / paper_id / "gold_items.jsonl"
        if cache_gold.is_file() and not regen:
            gold = [
                json.loads(line)
                for line in cache_gold.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            gold_path.write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in gold), encoding="utf-8",
            )
            print(f"  Gold (pdf cache): {len(gold)} items ← {cache_gold}")
        elif gold_path.is_file() and not regen:
            gold = [
                json.loads(line)
                for line in gold_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            print(f"  Gold (cached): {len(gold)} items")
        else:
            gold = build_gold_from_pdf(
                pdf_path, gold_path, PDF_MAX_CHARS, GOLD_CHUNK_CHARS, GOLD_MAX_TOKENS,
                system_hints=_system_hints_from_pred(pred),
            )
    else:
        gold = build_gold_from_pdf(
            pdf_path, gold_path, PDF_MAX_CHARS, GOLD_CHUNK_CHARS, GOLD_MAX_TOKENS,
            system_hints=_system_hints_from_pred(pred),
        )

    summary = run_eval(
        pred, gold, paper_dir, TARGET_F1, match_mode=RUN_MATCH_MODE, gold_mode=RUN_GOLD_MODE,
    )
    if RUN_GOLD_MODE == "json" and pdf_path.is_file():
        cache_gold = PDF_GOLD_CACHE_DIR / paper_id / "gold_items.jsonl"
        if cache_gold.is_file():
            pdf_gold = [
                json.loads(line)
                for line in cache_gold.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            summary["pdf_crosscheck"] = _eval_quick(
                pred, pdf_gold, RUN_MATCH_MODE, gold_mode="pdf",
            )
        else:
            summary["pdf_crosscheck_note"] = f"no cache at {cache_gold}"
    summary["paper_id"] = paper_id
    summary["json_path"] = str(json_path)
    summary["pdf_path"] = str(pdf_path)
    (paper_dir / "paper_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    status = "PASS" if summary["passes_target"] else "FAIL"
    print(
        f"  => F1={summary['micro']['f1']:.3f} "
        f"P={summary['micro']['precision']:.3f} R={summary['micro']['recall']:.3f} [{status}]"
    )
    return summary


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = RUN_OUTPUT_DIR or (EVAL_ROOT / "results" / f"extraction_batch_{stamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    print("=== Extraction Batch Eval ===")
    print(f"  papers : {len(RUN_PAPER_IDS)}")
    print(f"  dir    : {RUN_PAPER_DIR}")
    print(f"  out    : {out_root}")
    print(f"  target : F1 >= {TARGET_F1:.0%}")
    print(f"  match  : {RUN_MATCH_MODE}")
    print(f"  gold   : {RUN_GOLD_MODE}")

    summaries: List[dict] = []
    failures: List[str] = []
    for i, pid in enumerate(RUN_PAPER_IDS, 1):
        print(f"\n[{i}/{len(RUN_PAPER_IDS)}]", end="")
        try:
            summaries.append(run_one_paper(pid, out_root))
        except Exception as exc:
            failures.append(f"{pid}: {exc}")
            print(f"  [ERROR] {exc}")

    if not summaries:
        print("\n[ERROR] No papers evaluated.")
        return 1

    pooled = aggregate_micro_summaries(summaries)
    batch = {
        "target_f1": TARGET_F1,
        "match_mode": RUN_MATCH_MODE,
        "paper_count": len(summaries),
        "failures": failures,
        "pooled_micro": pooled,
        "passes_target": pooled["f1"] >= TARGET_F1,
        "per_paper": [
            {
                "paper_id": s["paper_id"],
                "f1": s["micro"]["f1"],
                "precision": s["micro"]["precision"],
                "recall": s["micro"]["recall"],
                "passes": s["passes_target"],
                "pred_eval": s["pred_items_evaluated"],
                "gold_eval": s["gold_items_evaluated"],
                "pdf_f1": (s.get("pdf_crosscheck") or {}).get("micro", {}).get("f1"),
            }
            for s in summaries
        ],
        "gold_mode": RUN_GOLD_MODE,
    }
    (out_root / "batch_summary.json").write_text(
        json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Extraction Batch Report",
        "",
        f"Papers: {len(summaries)} | Target F1: {TARGET_F1:.0%} | Gold: {RUN_GOLD_MODE} | Match: {RUN_MATCH_MODE}",
        "",
        "> **pdf 模式（主指标）**：PDF 独立金标准 + 双边锚定评估范围；Pass 门槛 F1≥90%。",
        "> **json 模式**：gold 与 pred 同源，仅用于管线自检；pdf_crosscheck 为 PDF 交叉验证。",
        "",
        "## Pooled (micro)",
        "",
        f"| TP | FP | FN | P | R | F1 | Pass |",
        f"|----|----|-----|---|---|-----|------|",
        f"| {pooled['tp']} | {pooled['fp']} | {pooled['fn']} | "
        f"{pooled['precision']:.3f} | {pooled['recall']:.3f} | {pooled['f1']:.3f} | "
        f"{'YES' if batch['passes_target'] else 'NO'} |",
        "",
        "## Per paper",
        "",
        "| Paper | P | R | F1 | Pass | pred | gold | pdf_F1 |",
        "|-------|---|---|-----|------|------|------|--------|",
    ]
    for row in batch["per_paper"]:
        pdf_f1 = row.get("pdf_f1")
        pdf_cell = f"{pdf_f1:.3f}" if pdf_f1 is not None else "—"
        lines.append(
            f"| {row['paper_id']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {'YES' if row['passes'] else 'NO'} | "
            f"{row['pred_eval']} | {row['gold_eval']} | {pdf_cell} |"
        )
    if failures:
        lines.extend(["", "## Failures", ""] + [f"- {f}" for f in failures])
    (out_root / "batch_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 60)
    print("BATCH POOLED:", json.dumps(pooled, ensure_ascii=False))
    print(f"Pass (>={TARGET_F1:.0%}): {'YES' if batch['passes_target'] else 'NO'}")
    print(f"Report: {out_root / 'batch_report.md'}")
    for row in batch["per_paper"]:
        if not row["passes"]:
            print(f"  [WARN] {row['paper_id']} F1={row['f1']:.3f}")
    return 0 if batch["passes_target"] and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
