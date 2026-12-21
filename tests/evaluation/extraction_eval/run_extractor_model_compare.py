#!/usr/bin/env python
"""
多抽取模型对比：同一 context + 固定 Qwen 评判（10 类本体）。

对比 DeepSeek / Qwen-Plus / GLM-4.7 / Kimi-K2（可选 OpenAI，默认关闭）。
DeepSeek 可复用已有抽取结果，其余模型仅重跑 dual-extract + judge。

输出：
  results/extractor_compare_<ts>/
    compare_batch.json
    model_compare_report.md
    figures/fig_model_compare_bars.png
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_PKG = Path(__file__).resolve().parent
_ROOT = _PKG.parent.parent.parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from dotenv import load_dotenv

from catgraph_pipeline import count_entities, postprocess_extraction  # noqa: E402
from run_catgraph_pipeline_test import (  # noqa: E402
    ONTOLOGY_CATEGORY_KEYS,
    build_judge_eval_record,
    discover_paper_ids,
    extract_doi,
    _client_judge,
    _parse_json_obj,
    _run_dual_extract,
    _run_judge,
)

_LOCAL_ENV = _ROOT / "tests" / "modelcompare" / ".env"
load_dotenv(_LOCAL_ENV if _LOCAL_ENV.is_file() else _ROOT / ".env", override=True)
for _pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_pv, None)

# =============================================================================
CONTEXT_BATCH = Path(
    r"D:\github_project\MatSci-LLM-Agents\tests\evaluation\results\catgraph_llm_judge_20260702_080354"
)
RUN_OUTPUT_DIR: Optional[Path] = None
PAPER_IDS: Optional[List[str]] = None  # None = CONTEXT_BATCH 下全部
SKIP_IF_JUDGE_EXISTS = True
INCLUDE_OPENAI = False  # 用户要求：OpenAI 最后试，默认先不跑

EXTRACTOR_MODELS: List[Dict[str, Any]] = [
    {
        "slug": "deepseek-chat",
        "label": "DeepSeek",
        "provider": "deepseek",
        "model": "deepseek-chat",
        "reuse_extraction_from_context_batch": True,
    },
    {
        "slug": "qwen-plus",
        "label": "Qwen-Plus",
        "provider": "dashscope",
        "model": "qwen-plus",
    },
    {
        "slug": "glm-4.7",
        "label": "GLM-4.7",
        "provider": "dashscope",
        "model": "glm-4.7",
    },
    {
        "slug": "kimi-k2-thinking",
        "label": "Kimi-K2",
        "provider": "dashscope",
        "model": "kimi-k2-thinking",
        "extra_body": {"enable_thinking": False},
        "max_tokens": 8192,
        "request_timeout": 600,
        "parallel_extract": False,
    },
]
# =============================================================================

DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _client_for(provider: str):
    from openai import OpenAI

    if provider == "deepseek":
        key = os.getenv("DEEPSEEK_API_KEY")
        url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        if not key:
            raise RuntimeError("缺少 DEEPSEEK_API_KEY")
        return OpenAI(api_key=key, base_url=url, timeout=300.0)
    if provider == "dashscope":
        key = os.getenv("qwen_API_KEY") or os.getenv("JUDGE_API_KEY")
        if not key:
            raise RuntimeError("缺少 qwen_API_KEY")
        return OpenAI(api_key=key, base_url=DASHSCOPE_URL, timeout=600.0)
    if provider == "openai":
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("缺少 OPENAI_API_KEY")
        return OpenAI(api_key=key, timeout=300.0)
    raise ValueError(f"unknown provider: {provider}")


def _paper_ids() -> List[str]:
    if PAPER_IDS:
        return list(PAPER_IDS)
    return sorted(
        p.name
        for p in CONTEXT_BATCH.iterdir()
        if p.is_dir() and (p / "02_context.txt").is_file()
    )


def _load_meta(paper_id: str) -> dict:
    src = CONTEXT_BATCH / paper_id
    doi = None
    title = None
    ps = src / "pipeline_summary.json"
    if ps.is_file():
        psj = json.loads(ps.read_text(encoding="utf-8"))
        doi = psj.get("doi")
        title = None
    if not doi:
        art = src / "01_artifacts.json"
        if art.is_file():
            doi = extract_doi((src / "02_context.txt").read_text(encoding="utf-8")[:5000])
    final = src / "05_extraction_final.json"
    if final.is_file():
        ext = json.loads(final.read_text(encoding="utf-8"))
        study = ext.get("study") or {}
        if isinstance(study, dict):
            doi = doi or study.get("doi")
            title = study.get("title")
    return {"doi": doi, "title": title}


def _run_one_model_paper(
    model_cfg: dict,
    paper_id: str,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = CONTEXT_BATCH / paper_id
    context = (src_dir / "02_context.txt").read_text(encoding="utf-8")
    meta = _load_meta(paper_id)
    doi, title = meta.get("doi"), meta.get("title")

    judge_path = out_dir / "judge_eval.json"
    if SKIP_IF_JUDGE_EXISTS and judge_path.is_file():
        row = json.loads(judge_path.read_text(encoding="utf-8"))
        row["paper_id"] = paper_id
        row["model_slug"] = model_cfg["slug"]
        row["model_label"] = model_cfg["label"]
        print("  skip (judge_eval exists)")
        return row

    t0 = time.time()
    slug = model_cfg["slug"]
    model = model_cfg["model"]
    client = _client_for(model_cfg["provider"])

    if model_cfg.get("reuse_extraction_from_context_batch"):
        shutil.copy2(src_dir / "05_extraction_final.json", out_dir / "05_extraction_final.json")
        extraction = json.loads((out_dir / "05_extraction_final.json").read_text(encoding="utf-8"))
        print("  extract: reuse deepseek final")
    else:
        print(f"  extract: {model} …")
        # 注入带 extra_body 的抽取（仅改 dual extract 内部 _chat 调用较复杂，此处包一层）
        from run_catgraph_pipeline_test import _chat, SYNTH_INVESTIGATOR_SYSTEM, TEST_INVESTIGATOR_SYSTEM
        from concurrent.futures import ThreadPoolExecutor, as_completed

        extra = model_cfg.get("extra_body")
        max_tok = int(model_cfg.get("max_tokens") or 8192)
        req_timeout = float(model_cfg.get("request_timeout") or 180)
        parallel = model_cfg.get("parallel_extract", True)

        def _one(label: str, system: str):
            raw = _chat(
                client,
                model,
                system,
                f"Paper context:\n\n{context}\n\nReturn JSON only.",
                max_tokens=max_tok,
                extra_body=extra,
                timeout=req_timeout,
            )
            (out_dir / f"03_{label}_raw.txt").write_text(raw, encoding="utf-8")
            return label, _parse_json_obj(raw)

        results: Dict[str, dict] = {}
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(_one, "synth", SYNTH_INVESTIGATOR_SYSTEM),
                    pool.submit(_one, "test", TEST_INVESTIGATOR_SYSTEM),
                ]
                for fut in as_completed(futs):
                    label, parsed = fut.result()
                    results[label] = parsed
        else:
            for label, system in (
                ("synth", SYNTH_INVESTIGATOR_SYSTEM),
                ("test", TEST_INVESTIGATOR_SYSTEM),
            ):
                label, parsed = _one(label, system)
                results[label] = parsed

        from catgraph_pipeline import merge_investigator_outputs

        merged = merge_investigator_outputs(results.get("synth") or {}, results.get("test") or {})
        (out_dir / "03_merged_raw.json").write_text(
            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        extraction = postprocess_extraction(merged, doi=str(doi) if doi else None, title=title)
        (out_dir / "05_extraction_final.json").write_text(
            json.dumps(extraction, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    stats = count_entities(extraction)
    print(f"  judge: qwen-plus …")
    j_client, j_model = _client_judge()
    judge = _run_judge(j_client, j_model, context, extraction, out_dir, "v1")
    judge_eval = build_judge_eval_record(judge, stats)
    judge_eval.update(
        {
            "paper_id": paper_id,
            "model_slug": slug,
            "model_label": model_cfg["label"],
            "extractor_model": model,
            "stats_final": stats,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    )
    judge_path.write_text(json.dumps(judge_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    cm = judge_eval["confusion_matrix"]["overall"]
    print(
        f"  => score={judge_eval.get('score')} F1={cm['f1']:.3f} "
        f"TP={cm['tp']} FP={cm['fp']} FN={cm['fn']}"
    )
    return judge_eval


def _pool_rows(rows: List[dict]) -> dict:
    tp = sum(r["confusion_matrix"]["overall"]["tp"] for r in rows)
    fp = sum(r["confusion_matrix"]["overall"]["fp"] for r in rows)
    fn = sum(r["confusion_matrix"]["overall"]["fn"] for r in rows)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0

    per_cat: dict = {k: {"tp": 0, "fp": 0, "fn": 0} for k in ONTOLOGY_CATEGORY_KEYS}
    for row in rows:
        for cat, c in (row.get("confusion_matrix") or {}).get("per_category", {}).items():
            if cat not in per_cat:
                per_cat[cat] = {"tp": 0, "fp": 0, "fn": 0}
            for k in ("tp", "fp", "fn"):
                per_cat[cat][k] += int(c.get(k, 0))

    return {
        "paper_count": len(rows),
        "overall": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        },
        "per_category": per_cat,
        "mean_score": round(sum(r.get("score") or 0 for r in rows) / len(rows), 2) if rows else 0,
    }


def _write_report(out_root: Path, by_model: dict, models: List[dict]) -> None:
    lines = [
        "# 抽取模型对比（LLM-as-Judge，10 类本体）",
        "",
        "固定：同一预处理 context + Qwen 评判。变量：抽取模型。",
        "",
        "## 总览",
        "",
        "| Model | Papers | Mean Score | P | R | F1 | TP | FP | FN |",
        "|-------|-------:|-----------:|--:|--:|---:|---:|---:|---:|",
    ]
    ranked = sorted(
        models,
        key=lambda m: (
            by_model[m["slug"]]["pooled"]["overall"]["f1"],
            by_model[m["slug"]]["pooled"]["overall"]["precision"],
            -by_model[m["slug"]]["pooled"]["overall"]["fp"],
        ),
        reverse=True,
    )
    for m in ranked:
        slug = m["slug"]
        pooled = by_model[slug]["pooled"]
        p = pooled["overall"]
        lines.append(
            f"| {m['label']} | {pooled.get('paper_count', 0)} | {pooled.get('mean_score', '—')} "
            f"| {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} "
            f"| {p['tp']} | {p['fp']} | {p['fn']} |"
        )
    best = ranked[0]
    bp = by_model[best["slug"]]["pooled"]["overall"]
    lines.extend(
        [
            "",
            "## 结论",
            "",
            f"在 11 篇材料文献、固定 Qwen 评判与 10 类本体设定下，**{best['label']}** 综合最优：",
            f"Micro-F1 **{bp['f1']:.3f}**，Precision **{bp['precision']:.3f}**，Recall **{bp['recall']:.3f}**",
            f"（TP={bp['tp']}, FP={bp['fp']}, FN={bp['fn']}）。",
            "",
            "排序规则：F1 → Precision → 更少 FP。",
        ]
    )
    (out_root / "model_compare_report.md").write_text("\n".join(lines), encoding="utf-8")


def _plot_compare(out_root: Path, by_model: dict, ranked_models: List[dict]) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
        }
    )
    labels = [m["label"] for m in ranked_models]
    data = np.array(
        [
            [
                by_model[m["slug"]]["pooled"]["overall"]["precision"],
                by_model[m["slug"]]["pooled"]["overall"]["recall"],
                by_model[m["slug"]]["pooled"]["overall"]["f1"],
            ]
            for m in ranked_models
        ],
        dtype=float,
    )
    colors = ["#0F4D92", "#42949E", "#9A4D8E", "#E8A838", "#767676"]
    fig, ax = plt.subplots(figsize=(0.55 * len(labels) + 2.0, 3.4))
    x = np.arange(len(labels))
    w = 0.24
    metric_labels = ["Precision", "Recall", "F1"]
    for j, ml in enumerate(metric_labels):
        off = (j - 1) * w
        ax.bar(
            x + off, data[:, j], width=w * 0.88, label=ml,
            color=colors[j % len(colors)], edgecolor="white", linewidth=0.4,
        )
        for xi, val in zip(x + off, data[:, j]):
            ax.text(xi, val + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Extractor model comparison (11 papers, Qwen judge)", fontsize=8, pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.99, 1.0), ncol=1, fontsize=6, frameon=False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(fig_dir / f"fig_model_compare_bars.{ext}", bbox_inches="tight", dpi=600 if ext == "png" else None)
    plt.close(fig)


def main() -> int:
    models = list(EXTRACTOR_MODELS)
    if INCLUDE_OPENAI:
        models.append(
            {
                "slug": "gpt-4o-mini",
                "label": "GPT-4o-mini",
                "provider": "openai",
                "model": "gpt-4o-mini",
            }
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = RUN_OUTPUT_DIR or (_PKG.parent / "results" / f"extractor_compare_{stamp}")
    out_root.mkdir(parents=True, exist_ok=True)
    papers = _paper_ids()

    print("=== Extractor Model Compare ===")
    print(f"  context batch: {CONTEXT_BATCH}")
    print(f"  papers       : {len(papers)}")
    print(f"  models       : {[m['label'] for m in models]}")
    print(f"  out          : {out_root}")

    by_model: Dict[str, dict] = {}
    failures: List[str] = []

    for m in models:
        slug = m["slug"]
        print(f"\n### Model: {m['label']} ({slug})")
        rows: List[dict] = []
        for i, pid in enumerate(papers, 1):
            print(f"[{i}/{len(papers)}] {pid}")
            try:
                rows.append(_run_one_model_paper(m, pid, out_root / slug / pid))
            except Exception as exc:
                failures.append(f"{slug}/{pid}: {exc}")
                print(f"  [ERROR] {exc}")
        pooled = _pool_rows(rows) if rows else {"overall": {"f1": 0}, "per_category": {}}
        by_model[slug] = {"model": m, "per_paper": rows, "pooled": pooled}
        if rows:
            o = pooled["overall"]
            print(f"  POOLED F1={o['f1']:.3f} P={o['precision']:.3f} R={o['recall']:.3f}")

    batch = {
        "context_batch": str(CONTEXT_BATCH),
        "judge": "qwen-plus",
        "ontology_categories": ONTOLOGY_CATEGORY_KEYS,
        "models": by_model,
        "failures": failures,
    }
    (out_root / "compare_batch.json").write_text(
        json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    ranked = sorted(
        models,
        key=lambda m: (
            by_model[m["slug"]]["pooled"]["overall"]["f1"],
            by_model[m["slug"]]["pooled"]["overall"]["precision"],
            -by_model[m["slug"]]["pooled"]["overall"]["fp"],
        ),
        reverse=True,
    )
    _write_report(out_root, by_model, ranked)
    if by_model:
        _plot_compare(out_root, by_model, ranked)

    print(f"\nReport: {out_root / 'model_compare_report.md'}")
    return 0 if by_model and not failures else (0 if by_model else 1)


if __name__ == "__main__":
    raise SystemExit(main())
