#!/usr/bin/env python
"""
B3 增量证据（B3 \\ B1）相关性评估

目的
----
量化 MatSciBERT 语义通道在 B3 中「多补出来」的证据，有多少对逆向设计真正有用。

流程
  1. export  — 跑 B1/B3，导出「B3 多出的证据」供人工或 LLM 评判
  2. judge   — LLM-as-Judge 批量标注每条增量证据的相关性
  3. summarize — 汇总相关率、分层分布，对比 B1-only vs B3-extra

PyCharm 直接运行
----------------
  打开本文件 → 修改下方「PyCharm 直接运行 — 改这里」区块 → Run。
  无需配置命令行参数。需要命令行时仍可用 --mode / --limit 等覆盖。

用法（命令行，可选）:
  python tests/evaluation/run_b3_extra_evidence_eval.py
  python tests/evaluation/run_b3_extra_evidence_eval.py --mode all --limit 50

人工抽检：打开 results/b3_extra_eval_*/human_review.md，在 [ ] 中打 Y/N。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
for _pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_pv, None)

import run_table1_fixed as t1  # noqa: E402
from kg.matreason_embedding import card_text_has_performance
from metrics import build_gold_keys, recall_at_k, retrieved_keys_from_rows

# =============================================================================
# PyCharm 直接运行 — 改这里（Run 即可，不用配命令行）
# =============================================================================
RUN_MODE = "export"          # export | judge | summarize | all
RUN_DATASET = EVAL_DIR / "eval_combined_benchmark.jsonl"
RUN_INDEX_DIR = ROOT / "kg" / "embeddings" / "system_index"
RUN_LIMIT = 20               # 0 = 全 benchmark（500 题很慢）；建议先 20/50
RUN_TOPK = 50                # B3 检索条数，与 Table1 一致
RUN_OUTPUT_DIR: Optional[Path] = None   # None → 自动 results/b3_extra_eval_<时间戳>/
RUN_INPUT: Optional[Path] = None        # judge/summarize 时用；None 且 mode=judge 会报错提示
# 若已有 export 目录，可填绝对路径，例如：
# RUN_INPUT = EVAL_DIR / "results" / "b3_extra_eval_20260624_023350" / "export.jsonl"
RUN_JUDGE_MAX_EXTRAS = 20    # 每题最多 LLM 评几条 extra（按语义分从高到低）
RUN_JUDGE_SLEEP = 0.5        # 两次 Judge API 间隔（秒）
# =============================================================================

# ── LLM Judge ────────────────────────────────────────────────────────────────
JUDGE_SYSTEM = """\
You are a materials-science expert reviewing retrieved evidence for inverse design.

Task: For each evidence card below, judge whether it would help a materials engineer \
answer the design query — as an alternative system, comparable benchmark, or process reference.

Labels (pick exactly one per item):
  - highly_relevant   : same application class AND overlapping target metrics; directly usable
  - partially_relevant: related material/metric/process but not a direct substitute
  - weakly_related    : same broad field (e.g. optoelectronics) with weak metric overlap
  - irrelevant        : no meaningful connection to the query

Also set design_useful (true/false): true if an engineer would cite this card while drafting a design.

Output ONLY a JSON array (no markdown fences), one object per item:
[{"idx":0,"label":"highly_relevant|partially_relevant|weakly_related|irrelevant",\
"design_useful":true,"score":1-5,"reason":"one sentence"}]

score rubric: 5=highly_relevant, 4=partially (strong), 3=partially (weak), 2=weakly_related, 1=irrelevant
"""

USEFUL_LABELS = frozenset({"highly_relevant", "partially_relevant"})
SCORE_MAP = {
    "highly_relevant": 5,
    "partially_relevant": 3,
    "weakly_related": 2,
    "irrelevant": 1,
}


@dataclass
class ExtraItem:
    extra_idx: int
    rank_in_b3: int
    doi: str
    sys_id: str
    card_text: str
    semantic_score: Optional[float]
    semantic_score_raw: Optional[float]
    has_performance: bool
    retrieval_source: str
    is_gold: bool


@dataclass
class QueryExport:
    id: str
    query: str
    target_metrics: List[str]
    gold_doi: List[str]
    gold_sys_id: List[str]
    b1_count: int
    b3_count: int
    extra_count: int
    b1_recall_at_10: Optional[float]
    b3_recall_at_10: Optional[float]
    extra_items: List[ExtraItem] = field(default_factory=list)


def _evidence_key(row: dict) -> Tuple[str, str]:
    return (str(row.get("doi") or ""), str(row.get("sys_id") or ""))


def _card_text(row: dict, card_index: Dict[Tuple[str, str], str]) -> str:
    key = _evidence_key(row)
    if key in card_index:
        return card_index[key]
    perf = row.get("performances") or row.get("performance") or []
    if isinstance(perf, list):
        return " | ".join(str(p) for p in perf[:3])
    return str(perf or row.get("text") or "")[:500]


def _is_gold(key: Tuple[str, str], gold_keys: Sequence[Tuple[str, str]]) -> bool:
    from metrics import _matches_gold
    return any(_matches_gold(key, g) for g in gold_keys)


def _diff_extra(
    b1_rows: List[dict],
    b3_rows: List[dict],
    card_index: Dict[Tuple[str, str], str],
    gold_keys: Sequence[Tuple[str, str]],
) -> List[ExtraItem]:
    b1_keys = {_evidence_key(r) for r in b1_rows if _evidence_key(r)[0]}
    extras: List[ExtraItem] = []
    extra_idx = 0
    for rank, row in enumerate(b3_rows, start=1):
        key = _evidence_key(row)
        if not key[0] or key in b1_keys:
            continue
        sem = row.get("semantic_score")
        if sem is None and isinstance(row.get("score"), (int, float)):
            sem = float(row["score"])
        sem_raw = row.get("semantic_score_raw")
        if sem_raw is None:
            sem_raw = sem
        text = _card_text(row, card_index)
        extras.append(
            ExtraItem(
                extra_idx=extra_idx,
                rank_in_b3=rank,
                doi=key[0],
                sys_id=key[1],
                card_text=text,
                semantic_score=float(sem) if sem is not None else None,
                semantic_score_raw=float(sem_raw) if sem_raw is not None else None,
                has_performance=card_text_has_performance(text),
                retrieval_source=str(row.get("retrieval_source") or "semantic_fill"),
                is_gold=_is_gold(key, gold_keys),
            )
        )
        extra_idx += 1
    return extras


def _run_one_query(
    item: t1.EvalItem,
    card_index: Dict[Tuple[str, str], str],
    topk: int,
    use_norm: bool,
) -> QueryExport:
    query = item.template_query.strip()
    plan = t1.build_fixed_plan(item, query, topk=topk)
    b1_result = t1.run_b1(query, plan, use_norm)
    b3_result = t1.run_b3(query, plan, use_norm)
    b1_rows = list(b1_result.evidence)
    b3_rows = list(b3_result.evidence)
    gold = build_gold_keys(item.gold_doi, item.gold_sys_id)
    b1_keys = retrieved_keys_from_rows(b1_rows, limit=topk)
    b3_keys = retrieved_keys_from_rows(b3_rows, limit=topk)
    extras = _diff_extra(b1_rows, b3_rows, card_index, gold)
    return QueryExport(
        id=item.id,
        query=query,
        target_metrics=list(item.target_metrics),
        gold_doi=list(item.gold_doi),
        gold_sys_id=list(item.gold_sys_id),
        b1_count=len(b1_rows),
        b3_count=len(b3_rows),
        extra_count=len(extras),
        b1_recall_at_10=recall_at_k(b1_keys, gold, k=10),
        b3_recall_at_10=recall_at_k(b3_keys, gold, k=10),
        extra_items=extras,
    )


def _serialize_export(q: QueryExport) -> dict:
    d = asdict(q)
    d["extra_items"] = [asdict(x) for x in q.extra_items]
    return d


def _write_export_bundle(out_dir: Path, exports: List[QueryExport]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    export_path = out_dir / "export.jsonl"
    flat_path = out_dir / "items_flat.jsonl"
    md_path = out_dir / "human_review.md"

    with open(export_path, "w", encoding="utf-8") as f:
        for q in exports:
            f.write(json.dumps(_serialize_export(q), ensure_ascii=False) + "\n")

    with open(flat_path, "w", encoding="utf-8") as f:
        for q in exports:
            for it in q.extra_items:
                f.write(
                    json.dumps(
                        {
                            "query_id": q.id,
                            "query": q.query,
                            "target_metrics": q.target_metrics,
                            "gold_doi": q.gold_doi,
                            "extra_idx": it.extra_idx,
                            "rank_in_b3": it.rank_in_b3,
                            "doi": it.doi,
                            "sys_id": it.sys_id,
                            "semantic_score": it.semantic_score,
                            "semantic_score_raw": it.semantic_score_raw,
                            "has_performance": it.has_performance,
                            "card_text": it.card_text,
                            "human_relevant": None,
                            "human_notes": "",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    lines = [
        "# B3 Extra Evidence — Human Review",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Instructions: For each **extra** item (in B3 but not B1), mark:",
        "- `[Y]` = useful for inverse design (alternative / benchmark / process reference)",
        "- `[N]` = not useful / irrelevant",
        "",
        "---",
        "",
    ]
    total_extra = 0
    unique_dois: set[str] = set()
    perf_extra = 0
    for q in exports:
        if not q.extra_items:
            continue
        total_extra += len(q.extra_items)
        for it in q.extra_items:
            unique_dois.add(it.doi)
            if it.has_performance:
                perf_extra += 1
        lines.append(f"## {q.id}")
        lines.append("")
        lines.append(f"**Query:** {q.query}")
        lines.append("")
        lines.append(f"**Target metrics:** {', '.join(q.target_metrics)}")
        lines.append("")
        lines.append(f"**Gold DOI:** {q.gold_doi[0] if q.gold_doi else '—'}")
        lines.append("")
        lines.append(f"B1={q.b1_count} | B3={q.b3_count} | **Extra={q.extra_count}**")
        lines.append("")
        for it in q.extra_items:
            cal = f"{it.semantic_score:.3f}" if it.semantic_score is not None else "—"
            raw = f"{it.semantic_score_raw:.3f}" if it.semantic_score_raw is not None else "—"
            perf = "Y" if it.has_performance else "N"
            lines.append(
                f"### Extra #{it.extra_idx + 1} (B3 rank {it.rank_in_b3}, "
                f"cal={cal}, raw={raw}, perf={perf})"
            )
            lines.append("")
            lines.append(f"- DOI: `{it.doi}`")
            lines.append(f"- Human: [ ] Y  [ ] N")
            lines.append("")
            lines.append(f"> {it.card_text[:600]}{'…' if len(it.card_text) > 600 else ''}")
            lines.append("")
        lines.append("---")
        lines.append("")

    lines.insert(6, f"**Queries with extras:** {sum(1 for q in exports if q.extra_items)} / {len(exports)}")
    lines.insert(7, f"**Total extra items:** {total_extra}")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    meta = {
        "n_queries": len(exports),
        "n_with_extras": sum(1 for q in exports if q.extra_items),
        "total_extra_items": total_extra,
        "unique_extra_dois": len(unique_dois),
        "extra_with_performance_rate": round(perf_extra / max(total_extra, 1), 4),
        "avg_extra_per_query": round(
            total_extra / max(sum(1 for q in exports if q.extra_items), 1), 2
        ),
        "semantic_refine": "semantic_search_for_merge (pool+calibrate+doi_dedup+perf+mmr)",
    }
    (out_dir / "export_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Export: {export_path}")
    print(f"Flat  : {flat_path}")
    print(f"Review: {md_path}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


def _load_exports(path: Path) -> List[QueryExport]:
    rows: List[QueryExport] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        extras = [ExtraItem(**x) for x in d.pop("extra_items", [])]
        rows.append(QueryExport(extra_items=extras, **d))
    return rows


def _get_judge_client():
    from openai import OpenAI

    api_key = os.getenv("JUDGE_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("JUDGE_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model = os.getenv("JUDGE_MODEL", "deepseek-chat")
    if not api_key:
        raise RuntimeError("Set JUDGE_API_KEY or DEEPSEEK_API_KEY in .env")
    kwargs: dict = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs), model


def _build_judge_user(q: QueryExport, items: Sequence[ExtraItem]) -> str:
    blocks = [
        "### Design query",
        q.query,
        "",
        "### Target metrics",
        ", ".join(q.target_metrics) or "(none)",
        "",
        "### Gold reference (ground truth, do NOT score as extra)",
        f"DOI: {q.gold_doi[0] if q.gold_doi else '—'}",
        "",
        "### Extra evidence items (B3 minus B1)",
        "",
    ]
    for it in items:
        blocks.append(f"--- idx={it.extra_idx} ---")
        blocks.append(it.card_text[:800])
        blocks.append("")
    blocks.append(f"Judge all {len(items)} items. Return JSON array only.")
    return "\n".join(blocks)


def _parse_judge_array(raw: str, n: int) -> List[dict]:
    raw = raw.strip()
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if m:
        raw = m.group(0)
    try:
        arr = json.loads(raw)
        if isinstance(arr, list):
            return arr
    except json.JSONDecodeError:
        pass
    return [{"idx": i, "label": "irrelevant", "design_useful": False, "score": 1, "reason": "parse_error"} for i in range(n)]


def _judge_query_extras(
    client,
    model: str,
    q: QueryExport,
    max_extras: int,
) -> List[dict]:
    if not q.extra_items:
        return []

    items = sorted(
        q.extra_items,
        key=lambda x: (-(x.semantic_score or 0), x.rank_in_b3),
    )[:max_extras]

    user = _build_judge_user(q, items)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=2048,
        )
        raw = (resp.choices[0].message.content or "").strip()
        judgments = _parse_judge_array(raw, len(items))
    except Exception as exc:
        judgments = [
            {"idx": it.extra_idx, "label": "irrelevant", "design_useful": False,
             "score": 1, "reason": f"judge_error: {exc}"}
            for it in items
        ]

    by_idx = {int(j.get("idx", i)): j for i, j in enumerate(judgments)}
    out: List[dict] = []
    for it in items:
        j = by_idx.get(it.extra_idx, {})
        label = str(j.get("label") or "irrelevant").lower().replace(" ", "_")
        if label not in SCORE_MAP:
            label = "irrelevant"
        useful = bool(j.get("design_useful", label in USEFUL_LABELS))
        out.append(
            {
                "query_id": q.id,
                "extra_idx": it.extra_idx,
                "rank_in_b3": it.rank_in_b3,
                "doi": it.doi,
                "sys_id": it.sys_id,
                "semantic_score": it.semantic_score,
                "card_text": it.card_text[:400],
                "label": label,
                "design_useful": useful,
                "score": int(j.get("score") or SCORE_MAP[label]),
                "reason": str(j.get("reason") or "")[:300],
            }
        )
    return out


def _run_judge(
    exports: List[QueryExport],
    out_dir: Path,
    max_extras: int,
    sleep_sec: float,
) -> List[dict]:
    client, model = _get_judge_client()
    all_judged: List[dict] = []
    todo = [q for q in exports if q.extra_items]
    print(f"Judging {len(todo)} queries (max {max_extras} extras/query), model={model}")

    for i, q in enumerate(todo, 1):
        print(f"  [{i}/{len(todo)}] {q.id} ({q.extra_count} extras) …", flush=True)
        judged = _judge_query_extras(client, model, q, max_extras)
        for row in judged:
            row["query"] = q.query
            row["target_metrics"] = q.target_metrics
        all_judged.extend(judged)
        if sleep_sec > 0 and i < len(todo):
            time.sleep(sleep_sec)

    judged_path = out_dir / "judged.jsonl"
    with open(judged_path, "w", encoding="utf-8") as f:
        for row in all_judged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Judged: {judged_path} ({len(all_judged)} items)")
    return all_judged


def _load_judged(path: Path) -> List[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _summarize(judged: List[dict], export_meta: Optional[dict], out_dir: Path) -> dict:
    if not judged:
        summary = {"error": "no judged items"}
    else:
        n = len(judged)
        useful = sum(1 for r in judged if r.get("design_useful"))
        by_label = {}
        for r in judged:
            lb = r.get("label", "unknown")
            by_label[lb] = by_label.get(lb, 0) + 1
        scores = [r.get("score", 1) for r in judged]
        sem_bins = {"high": [], "mid": [], "low": [], "none": []}
        for r in judged:
            s = r.get("semantic_score")
            sc = r.get("score", 1)
            if s is None:
                sem_bins["none"].append(sc)
            elif s >= 0.5:
                sem_bins["high"].append(sc)
            elif s >= 0.35:
                sem_bins["mid"].append(sc)
            else:
                sem_bins["low"].append(sc)

        def _avg(xs):
            return round(sum(xs) / len(xs), 3) if xs else None

        summary = {
            "n_judged_items": n,
            "design_useful_count": useful,
            "design_useful_rate": round(useful / n, 4),
            "highly_relevant_rate": round(by_label.get("highly_relevant", 0) / n, 4),
            "partially_relevant_rate": round(by_label.get("partially_relevant", 0) / n, 4),
            "weakly_related_rate": round(by_label.get("weakly_related", 0) / n, 4),
            "irrelevant_rate": round(by_label.get("irrelevant", 0) / n, 4),
            "mean_judge_score": round(sum(scores) / n, 3),
            "label_distribution": by_label,
            "avg_score_by_semantic_bin": {k: _avg(v) for k, v in sem_bins.items()},
            "export_meta": export_meta,
        }

        by_query: dict[str, list] = {}
        for r in judged:
            by_query.setdefault(r["query_id"], []).append(r)
        q_rates = []
        for qid, items in by_query.items():
            u = sum(1 for x in items if x.get("design_useful"))
            q_rates.append(u / len(items))
        summary["mean_useful_rate_per_query"] = round(sum(q_rates) / len(q_rates), 4) if q_rates else 0
        summary["n_queries_judged"] = len(by_query)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# B3 Extra Evidence — LLM Judge Summary",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]
    if "error" in summary:
        md_lines.append(f"Error: {summary['error']}")
    else:
        md_lines.extend([
            "## Headline",
            "",
            f"- Judged items: **{summary['n_judged_items']}** ({summary['n_queries_judged']} queries)",
            f"- **Design-useful rate:** {summary['design_useful_rate']:.1%}",
            f"- Highly relevant: {summary['highly_relevant_rate']:.1%}",
            f"- Partially relevant: {summary['partially_relevant_rate']:.1%}",
            f"- Weakly related: {summary['weakly_related_rate']:.1%}",
            f"- Irrelevant: {summary['irrelevant_rate']:.1%}",
            f"- Mean judge score (1–5): {summary['mean_judge_score']:.2f}",
            "",
            "## Interpretation for paper",
            "",
            "Compare **design_useful_rate** on B3 extras (MatSciBERT fill) against the baseline "
            "that B2 alone achieves R@10=0 on requirement queries. A moderate useful rate (e.g. 30–60%) "
            "supports the claim that semantic retrieval **enriches** the evidence pool with on-topic "
            "alternatives even when it cannot retrieve the single gold system.",
            "",
            "## Label distribution",
            "",
            "```json",
            json.dumps(summary["label_distribution"], ensure_ascii=False, indent=2),
            "```",
            "",
            "## Score vs semantic similarity",
            "",
            "```json",
            json.dumps(summary["avg_score_by_semantic_bin"], ensure_ascii=False, indent=2),
            "```",
        ])
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Summary: {summary_path}")
    print(f"Report : {report_path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="B3 extra evidence relevance eval")
    parser.add_argument("--mode", choices=("export", "judge", "summarize", "all"), default=RUN_MODE)
    parser.add_argument("--dataset", type=Path, default=RUN_DATASET)
    parser.add_argument("--index-dir", type=Path, default=RUN_INDEX_DIR)
    parser.add_argument("--output-dir", type=Path, default=RUN_OUTPUT_DIR)
    parser.add_argument("--input", type=Path, default=RUN_INPUT)
    parser.add_argument("--limit", type=int, default=RUN_LIMIT)
    parser.add_argument("--topk", type=int, default=RUN_TOPK)
    parser.add_argument("--judge-max-extras", type=int, default=RUN_JUDGE_MAX_EXTRAS)
    parser.add_argument("--judge-sleep", type=float, default=RUN_JUDGE_SLEEP)
    args = parser.parse_args()

    print("=== B3 Extra Evidence Eval ===")
    print(f"  mode    : {args.mode}")
    print(f"  dataset : {args.dataset}")
    print(f"  limit   : {args.limit or 'ALL'}")
    print(f"  topk    : {args.topk}")
    if args.input:
        print(f"  input   : {args.input}")
    print()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (RESULTS_SUB / f"b3_extra_eval_{stamp}")

    if args.mode in ("export", "all"):
        if not args.dataset.is_file():
            print(f"[ERROR] Dataset not found: {args.dataset}")
            return 1
        card_index = t1.load_card_index(args.index_dir)
        items = t1.load_dataset(args.dataset, card_index, limit=args.limit)
        if not items:
            print("[ERROR] Empty dataset")
            return 1
        print(f"Exporting B3 extras for {len(items)} queries …")
        exports: List[QueryExport] = []
        for i, item in enumerate(items, 1):
            print(f"  [{i}/{len(items)}] {item.id} …", flush=True)
            exports.append(_run_one_query(item, card_index, args.topk, t1.RUN_LLM_NORMALIZER))
        _write_export_bundle(out_dir, exports)

    if args.mode in ("judge", "all"):
        if args.mode == "judge":
            in_path = args.input
            if in_path is None:
                print("[ERROR] mode=judge 需要设置 RUN_INPUT 或 --input 指向 export.jsonl")
                print("  示例: RUN_INPUT = EVAL_DIR / 'results' / 'b3_extra_eval_xxx' / 'export.jsonl'")
                return 1
            if not in_path.is_file():
                print(f"[ERROR] Input not found: {in_path}")
                return 1
            exports = _load_exports(in_path)
            if args.output_dir is None:
                out_dir = in_path.parent
        elif args.mode == "all":
            exports = _load_exports(out_dir / "export.jsonl")
        _run_judge(exports, out_dir, args.judge_max_extras, args.judge_sleep)

    if args.mode in ("summarize", "all"):
        if args.mode == "summarize":
            in_path = args.input
            if in_path is None:
                print("[ERROR] mode=summarize 需要设置 RUN_INPUT 或 --input 指向 judged.jsonl")
                return 1
            if not in_path.is_file():
                print(f"[ERROR] Input not found: {in_path}")
                return 1
            out_dir = in_path.parent if args.output_dir is None else out_dir
        else:
            in_path = out_dir / "judged.jsonl"
        meta_path = out_dir / "export_meta.json"
        export_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        judged = _load_judged(in_path)
        summary = _summarize(judged, export_meta, out_dir)
        if "error" not in summary:
            print(json.dumps(summary, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
