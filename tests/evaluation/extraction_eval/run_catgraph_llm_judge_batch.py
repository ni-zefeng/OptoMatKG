#!/usr/bin/env python
"""
CatGraph 批量评估：DeepSeek 抽取 + Qwen 评判（无人工 gold）。

评判模型即金标准：未判错 → TP；判错/幻觉 → FP；原文有但未抽 → FN。

输出：每篇 judge 分数、entity_coverage、issues、LLM 混淆矩阵 + pooled 汇总。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from catgraph_pipeline import count_entities  # noqa: E402
from extraction_metrics import aggregate_micro_summaries, format_confusion_matrix_md  # noqa: E402
from run_catgraph_pipeline_test import (  # noqa: E402
    RUN_PAPER_DIR,
    RUN_PAPER_IDS,
    discover_paper_ids,
    _client_judge,
    _parse_json_obj,
    _run_judge,
    build_judge_eval_record,
    run_pipeline,
)

# =============================================================================
RUN_OUTPUT_DIR: Optional[Path] = None
SKIP_PIPELINE_IF_FINAL_EXISTS = False
JUDGE_ONLY_MODE = False  # True：仅对 RUN_OUTPUT_DIR 下已有抽取结果重跑 judge
# 已完成单篇测试时可复用目录，仅重跑 judge（需有 02_context + 05_extraction_final）
REUSE_PIPELINE_DIRS: Dict[str, Path] = {}
JUDGE_ONLY_PAPER_IDS: List[str] = []  # 非空时只对这些 ID 重跑 judge
# =============================================================================


def _pool_confusion_matrix(eval_summaries: List[dict]) -> dict:
    per_cat_pooled: dict = {}
    cats = sorted({
        c
        for e in eval_summaries
        for c in (e.get("confusion_matrix", {}).get("per_category") or {})
    })
    for cat in cats:
        per_cat_pooled[cat] = {
            "tp": sum(
                (e.get("confusion_matrix", {}).get("per_category") or {})
                .get(cat, {})
                .get("tp", 0)
                for e in eval_summaries
            ),
            "fp": sum(
                (e.get("confusion_matrix", {}).get("per_category") or {})
                .get(cat, {})
                .get("fp", 0)
                for e in eval_summaries
            ),
            "fn": sum(
                (e.get("confusion_matrix", {}).get("per_category") or {})
                .get(cat, {})
                .get("fn", 0)
                for e in eval_summaries
            ),
        }
    pooled_micro = aggregate_micro_summaries(
        [{"micro": e["confusion_matrix"]["overall"]} for e in eval_summaries]
    )
    return {
        "overall": {
            "tp": pooled_micro["tp"],
            "fp": pooled_micro["fp"],
            "fn": pooled_micro["fn"],
            "precision": pooled_micro["precision"],
            "recall": pooled_micro["recall"],
            "f1": pooled_micro["f1"],
        },
        "per_category": per_cat_pooled,
        "eval_mode": "llm_judge",
    }


def _judge_only(paper_dir: Path) -> dict:
    context = (paper_dir / "02_context.txt").read_text(encoding="utf-8")
    extraction = json.loads((paper_dir / "05_extraction_final.json").read_text(encoding="utf-8"))
    stats = count_entities(extraction)
    j_client, j_model = _client_judge()
    judge = _run_judge(j_client, j_model, context, extraction, paper_dir, "rejudge")
    judge_eval = build_judge_eval_record(judge, stats)
    (paper_dir / "judge_eval.json").write_text(
        json.dumps(judge_eval, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "paper_id": paper_dir.name,
        "judge_model": j_model,
        "stats_final": stats,
        **judge_eval,
    }


def _format_issues_table(issues: List[dict]) -> str:
    if not issues:
        return "_（无 issues）_"
    lines = ["| Severity | Item | Suggestion |", "|----------|------|------------|"]
    for i in issues:
        lines.append(
            f"| {i.get('severity', '')} | {i.get('item', '')} | {i.get('suggestion', '')} |"
        )
    return "\n".join(lines)


def _write_report(out_root: Path, rows: List[dict], pooled: dict) -> None:
    md = [
        "# CatGraph LLM-as-Judge 批量评估",
        "",
        "评估口径：**评判模型（Qwen）对照原文裁决**；无人工 gold。",
        "未判错 = TP；判错/幻觉 = FP；原文重要事实缺失 = FN。",
        "",
        "## 汇总表",
        "",
        "| Paper | Score | Pass | Nodes | Systems | Metrics | TP | FP | FN | F1 |",
        "|-------|------:|:----:|------:|--------:|--------:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cm = r["confusion_matrix"]["overall"]
        st = r.get("stats_final") or {}
        md.append(
            f"| {r['paper_id']} | {r.get('score', '—')} | "
            f"{'✓' if r.get('overall_pass') else '✗'} | "
            f"{st.get('nodes', '—')} | {st.get('systems', '—')} | "
            f"{st.get('metrics_with_values', '—')} | "
            f"{cm['tp']} | {cm['fp']} | {cm['fn']} | {cm['f1']:.3f} |"
        )

    md.extend([
        "",
        "## 实体覆盖（entity_coverage）",
        "",
        "| Paper | Study | Systems | Materials | Processes | Devices | Structures | "
        "Properties | Char. | Perf. | Meas. |",
        "|-------|:-----:|--------:|----------:|----------:|--------:|-----------:|"
        "----------:|------:|------:|------:|",
    ])
    for r in rows:
        ec = r.get("entity_coverage") or {}
        md.append(
            f"| {r['paper_id']} | "
            f"{'✓' if ec.get('study') else '✗'} | "
            f"{ec.get('systems', '—')} | {ec.get('materials', '—')} | "
            f"{ec.get('processes', '—')} | {ec.get('devices', '—')} | "
            f"{ec.get('structures', '—')} | {ec.get('properties', '—')} | "
            f"{ec.get('characterizations', '—')} | {ec.get('performances', '—')} | "
            f"{ec.get('measurements', '—')} |"
        )

    md.extend([
        "",
        format_confusion_matrix_md(pooled, title="Pooled 混淆矩阵（LLM-as-Judge）"),
    ])

    for r in rows:
        md.extend([
            "",
            f"## {r['paper_id']}",
            "",
            f"**Score:** {r.get('score')} | **Pass:** {r.get('overall_pass')}",
            "",
            f"**Summary:** {r.get('summary', '')}",
            "",
            "### Issues",
            "",
            _format_issues_table(r.get("issues") or []),
            "",
            format_confusion_matrix_md(
                r["confusion_matrix"],
                title=f"混淆矩阵 — {r['paper_id']}",
            ),
        ])

    (out_root / "llm_judge_report.md").write_text("\n".join(md), encoding="utf-8")


def _discover_judge_only_ids(out_root: Path) -> List[str]:
    return sorted(
        p.name
        for p in out_root.iterdir()
        if p.is_dir() and (p / "05_extraction_final.json").is_file() and (p / "02_context.txt").is_file()
    )


def main() -> int:
    global RUN_PAPER_IDS
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = RUN_OUTPUT_DIR or (_PKG.parent / "results" / f"catgraph_llm_judge_{stamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    if JUDGE_ONLY_MODE and RUN_OUTPUT_DIR:
        RUN_PAPER_IDS = _discover_judge_only_ids(out_root)
    else:
        RUN_PAPER_IDS = discover_paper_ids()

    print("=== CatGraph LLM-as-Judge Batch ===")
    print(f"  mode  : {'judge-only' if JUDGE_ONLY_MODE else 'full pipeline'}")
    print(f"  papers: {len(RUN_PAPER_IDS)}")
    print(f"  out   : {out_root}")

    rows: List[dict] = []
    failures: List[str] = []

    for i, pid in enumerate(RUN_PAPER_IDS, 1):
        print(f"\n[{i}/{len(RUN_PAPER_IDS)}] {pid}")
        paper_dir = out_root / pid
        jp = RUN_PAPER_DIR / f"{pid}.json"
        pp = RUN_PAPER_DIR / f"{pid}.pdf"
        if not pp.is_file() and not jp.is_file():
            failures.append(f"{pid}: pdf/json missing")
            continue
        entry = jp if jp.is_file() else pp

        try:
            if JUDGE_ONLY_MODE and (paper_dir / "05_extraction_final.json").is_file():
                print("  mode: judge-only (10-category)")
                row = _judge_only(paper_dir)
            elif pid in JUDGE_ONLY_PAPER_IDS and (paper_dir / "05_extraction_final.json").is_file():
                print("  mode: judge-only")
                row = _judge_only(paper_dir)
            elif pid in REUSE_PIPELINE_DIRS:
                src = REUSE_PIPELINE_DIRS[pid]
                print(f"  mode: reuse pipeline from {src.name}")
                paper_dir.mkdir(parents=True, exist_ok=True)
                for name in (
                    "02_context.txt",
                    "05_extraction_final.json",
                    "pipeline_summary.json",
                ):
                    sp = src / name
                    if sp.is_file():
                        (paper_dir / name).write_text(sp.read_text(encoding="utf-8"), encoding="utf-8")
                row = _judge_only(paper_dir)
                row["stats_final"] = count_entities(
                    json.loads((paper_dir / "05_extraction_final.json").read_text(encoding="utf-8"))
                )
            elif SKIP_PIPELINE_IF_FINAL_EXISTS and (paper_dir / "judge_eval.json").is_file():
                print("  mode: skip (judge_eval exists)")
                row = json.loads((paper_dir / "judge_eval.json").read_text(encoding="utf-8"))
                row["paper_id"] = pid
                ps = paper_dir / "pipeline_summary.json"
                if ps.is_file():
                    row["stats_final"] = json.loads(ps.read_text(encoding="utf-8")).get("stats_final") or {}
            else:
                pdf = pp if pp.is_file() else None
                summary = run_pipeline(entry, pdf, paper_dir)
                row = json.loads((paper_dir / "judge_eval.json").read_text(encoding="utf-8"))
                row["paper_id"] = pid
                row["stats_final"] = summary.get("stats_final") or {}

            rows.append(row)
            cm = row["confusion_matrix"]["overall"]
            print(
                f"  score={row.get('score')} pass={row.get('overall_pass')} "
                f"TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} F1={cm['f1']:.3f}"
            )
        except Exception as exc:
            failures.append(f"{pid}: {exc}")
            print(f"  [ERROR] {exc}")

    if not rows:
        print("\n[ERROR] No papers evaluated.")
        return 1

    pooled = _pool_confusion_matrix(rows)
    batch = {
        "eval_mode": "llm_judge",
        "paper_count": len(rows),
        "failures": failures,
        "pooled_confusion_matrix": pooled,
        "per_paper": rows,
    }
    (out_root / "llm_judge_batch.json").write_text(
        json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_report(out_root, rows, pooled)

    o = pooled["overall"]
    print("\n" + "=" * 60)
    print(f"POOLED: TP={o['tp']} FP={o['fp']} FN={o['fn']} F1={o['f1']:.3f}")
    print(format_confusion_matrix_md(pooled, title="Pooled"))
    print(f"\nReport: {out_root / 'llm_judge_report.md'}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
