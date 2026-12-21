#!/usr/bin/env python
"""
CatGraph LLM-as-Judge: 11 篇按实体类型汇总 + 两张图。

口径：将 11 篇文献中同类实体（material、performance 等）的 TP/FP/FN 相加，
再计算该实体类型的 Precision / Recall / F1（非单篇文献准确率）。

输出：
  - papers_summary.csv / papers_summary.md        — 分文献汇总
  - entity_category_summary.csv / .md             — 分实体类型汇总（作图依据）
  - fig_entity_prf_heatmap  — 实体类型 × P/R/F1 热力图
  - fig_entity_prf_bars     — 实体类型分组柱状图
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))
RESULTS_ROOT = _PKG.parent / "results"

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#42949E",
    "green_3": "#8BCF8B",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
}

METRICS = ["precision", "recall", "f1"]
METRIC_LABELS = ["Precision", "Recall", "F1"]
BAR_COLORS = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["green_3"]]

# Publication font sizes (pt)
FS_BASE = 11
FS_TITLE = 12
FS_AXIS = 11
FS_TICK = 10
FS_XTICK_ROT = 9.5
FS_CELL = 9.5
FS_BAR_LABEL = 6.5
FS_LEGEND = 10
FS_CBAR = 10

from run_catgraph_pipeline_test import (  # noqa: E402
    ONTOLOGY_CATEGORY_KEYS,
    ONTOLOGY_CATEGORY_LABELS,
)

CAT_ORDER = list(ONTOLOGY_CATEGORY_KEYS)
CAT_LABELS = dict(ONTOLOGY_CATEGORY_LABELS)

# Entity types omitted from publication figures (still in CSV summaries).
EXCLUDE_CATEGORIES_FOR_FIG = {"device"}

# 旧版 6 类 → 10 类映射（读取历史 batch 时兼容）
LEGACY_CATEGORY_MAP = {
    "material_property": "property",
}


def setup_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": FS_BASE,
            "axes.labelsize": FS_AXIS,
            "axes.titlesize": FS_TITLE,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_LEGEND,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


def find_latest_batch_json() -> Path:
    candidates = sorted(RESULTS_ROOT.glob("catgraph_llm_judge_*/llm_judge_batch.json"))
    if candidates:
        return candidates[-1]
    compare = sorted(RESULTS_ROOT.glob("extractor_compare_*/compare_batch.json"))
    if compare:
        return compare[-1]
    raise FileNotFoundError(
        "No llm_judge_batch.json or compare_batch.json found under results/"
    )


def load_batch(batch_path: Path) -> dict:
    """加载 llm_judge_batch.json；兼容 extractor compare_batch.json（取 deepseek-chat）。"""
    raw = json.loads(batch_path.read_text(encoding="utf-8"))
    if "per_paper" in raw:
        return raw
    models = raw.get("models") or {}
    for key in ("deepseek-chat", "deepseek"):
        if key in models and models[key].get("per_paper"):
            return {"per_paper": models[key]["per_paper"]}
    for slug, block in models.items():
        if block.get("per_paper"):
            return {"per_paper": block["per_paper"]}
    raise ValueError(f"Unrecognized batch format: {batch_path}")


def short_label(paper_id: str) -> str:
    if paper_id.startswith("10.1002adem."):
        return paper_id.replace("10.1002adem.", "ADEM.")
    return paper_id[:16]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def aggregate_entity_categories(batch: dict) -> list[dict]:
    """11 篇 per_category TP/FP/FN 按 10 类本体求和，再算 P/R/F1。"""
    pooled: dict[str, dict[str, int]] = {k: {"tp": 0, "fp": 0, "fn": 0} for k in CAT_ORDER}
    for paper in batch["per_paper"]:
        per_cat = (paper.get("confusion_matrix") or {}).get("per_category") or {}
        for cat, counts in per_cat.items():
            key = LEGACY_CATEGORY_MAP.get(cat, cat)
            if key not in pooled:
                pooled[key] = {"tp": 0, "fp": 0, "fn": 0}
            for k in ("tp", "fp", "fn"):
                pooled[key][k] += int(counts.get(k, 0))

    rows: list[dict] = []
    for cat in CAT_ORDER:
        c = pooled[cat]
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prf = _prf(tp, fp, fn)
        rows.append(
            {
                "category": cat,
                "label": CAT_LABELS.get(cat, cat),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "total_pred": tp + fp,
                "total_relevant": tp + fn,
                "precision": round(prf["precision"], 4),
                "recall": round(prf["recall"], 4),
                "f1": round(prf["f1"], 4),
            }
        )
    # 未在 CAT_ORDER 中的额外类别
    for cat in sorted(set(pooled) - set(CAT_ORDER)):
        c = pooled[cat]
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        prf = _prf(tp, fp, fn)
        rows.append(
            {
                "category": cat,
                "label": CAT_LABELS.get(cat, cat),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "total_pred": tp + fp,
                "total_relevant": tp + fn,
                "precision": round(prf["precision"], 4),
                "recall": round(prf["recall"], 4),
                "f1": round(prf["f1"], 4),
            }
        )
    return rows


def build_paper_summary_rows(batch: dict) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(batch["per_paper"], key=lambda x: x["paper_id"]):
        cm = p["confusion_matrix"]["overall"]
        st = p.get("stats_final") or {}
        rows.append(
            {
                "paper_id": p["paper_id"],
                "label": short_label(p["paper_id"]),
                "judge_score": p.get("score"),
                "pass": p.get("overall_pass"),
                "nodes": st.get("nodes", ""),
                "systems": st.get("systems", ""),
                "metrics": st.get("metrics_with_values", ""),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "precision": round(cm["precision"], 4),
                "recall": round(cm["recall"], 4),
                "f1": round(cm["f1"], 4),
            }
        )
    return rows


def write_summaries(paper_rows: list[dict], entity_rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    paper_fields = [
        "paper_id", "label", "judge_score", "pass", "nodes", "systems", "metrics",
        "tp", "fp", "fn", "precision", "recall", "f1",
    ]
    with (out_dir / "papers_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=paper_fields)
        w.writeheader()
        w.writerows(paper_rows)

    entity_fields = [
        "category", "label", "tp", "fp", "fn",
        "total_pred", "total_relevant", "precision", "recall", "f1",
    ]
    with (out_dir / "entity_category_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=entity_fields)
        w.writeheader()
        w.writerows(entity_rows)

    pooled_tp = sum(r["tp"] for r in entity_rows)
    pooled_fp = sum(r["fp"] for r in entity_rows)
    pooled_fn = sum(r["fn"] for r in entity_rows)
    pooled_prf = _prf(pooled_tp, pooled_fp, pooled_fn)

    emd = [
        "# 实体类型汇总（11 篇合计，LLM-as-Judge）",
        "",
        "将 11 篇文献中同类实体的 TP / FP / FN 相加后，计算该类型的 Precision / Recall / F1。",
        "",
        "| Entity type | TP | FP | FN | Pred total | Relevant total | P | R | F1 |",
        "|-------------|---:|---:|---:|-----------:|---------------:|--:|--:|---:|",
    ]
    for r in entity_rows:
        emd.append(
            f"| {r['label']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['total_pred']} | {r['total_relevant']} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
        )
    emd.extend([
        "",
        f"**Micro pooled:** P={pooled_prf['precision']:.3f}, R={pooled_prf['recall']:.3f}, "
        f"F1={pooled_prf['f1']:.3f} (TP={pooled_tp}, FP={pooled_fp}, FN={pooled_fn})",
    ])
    (out_dir / "entity_category_summary.md").write_text("\n".join(emd), encoding="utf-8")

    pmd = [
        "# CatGraph 11 篇文献汇总（LLM-as-Judge）",
        "",
        "| # | Paper | Score | Pass | TP | FP | FN | P | R | F1 |",
        "|--:|-------|------:|:----:|---:|---:|---:|--:|--:|---:|",
    ]
    for i, r in enumerate(paper_rows, 1):
        pmd.append(
            f"| {i} | {r['paper_id']} | {r['judge_score']} | "
            f"{'✓' if r['pass'] else '✗'} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
        )
    (out_dir / "papers_summary.md").write_text("\n".join(pmd), encoding="utf-8")


def save_pub(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def plot_entity_heatmap(labels: list, data: np.ndarray, counts: list[dict], out_dir: Path) -> None:
    """实体类型 × P/R/F1 横向热力图（11 篇合计）。"""
    order = np.argsort(-data[:, 2])  # 按 F1 降序排列列
    labels = [labels[i] for i in order]
    data = data[order]
    counts = [counts[i] for i in order]
    # 行 = 指标，列 = 实体类型
    heat = data.T

    n_cat = len(labels)
    fig, ax = plt.subplots(figsize=(max(9.0, 0.76 * n_cat + 2.4), 3.5))
    vmin = max(0.0, float(heat.min()) - 0.05)
    im = ax.imshow(heat, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=1.0)
    ax.set_yticks(range(len(METRIC_LABELS)))
    ax.set_yticklabels(METRIC_LABELS)
    ax.set_xticks(range(n_cat))
    ax.set_xticklabels(
        [f"{lab}\n(n={c['total_relevant']}, TP={c['tp']})" for lab, c in zip(labels, counts)],
        rotation=40,
        ha="right",
        fontsize=FS_XTICK_ROT,
    )
    ax.set_ylabel("Metric", fontsize=FS_AXIS)
    ax.set_xlabel("Entity type (pooled over 11 papers)", fontsize=FS_AXIS)

    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat[i, j]
            color = "white" if val > (vmin + 0.55 * (1.0 - vmin)) else PALETTE["neutral_dark"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=FS_CELL, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Score", fontsize=FS_CBAR)
    cbar.ax.tick_params(labelsize=FS_TICK)
    ax.set_title(
        "Per-entity-type extraction quality (TP/FP/FN summed across 11 papers)",
        fontsize=FS_TITLE,
        pad=10,
    )
    fig.tight_layout()
    save_pub(fig, out_dir, "fig_entity_prf_heatmap")


def plot_entity_bars(labels: list, data: np.ndarray, counts: list[dict], out_dir: Path) -> None:
    """实体类型 P/R/F1 分组柱状图。"""
    n_cat = len(labels)
    fig, ax = plt.subplots(figsize=(0.62 * n_cat + 2.2, 4.1))
    x = np.arange(n_cat)
    w = 0.24

    for j, (ml, color) in enumerate(zip(METRIC_LABELS, BAR_COLORS)):
        offset = (j - 1) * w
        bars = ax.bar(
            x + offset,
            data[:, j],
            width=w * 0.88,
            label=ml,
            color=color,
            edgecolor="white",
            linewidth=0.4,
        )
        for b, val in zip(bars, data[:, j]):
            # 三根柱数值错开高度，避免 1.00 叠成一串
            y_off = 0.006 + j * 0.028
            ax.text(
                b.get_x() + b.get_width() / 2,
                min(val + y_off, 1.16),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=FS_BAR_LABEL,
                rotation=0,
                clip_on=True,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=FS_XTICK_ROT)
    ax.set_xlim(-0.42, n_cat - 0.58)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Score", fontsize=FS_AXIS)
    ax.set_title(
        "Precision / Recall / F1 by entity type (11 papers pooled)",
        fontsize=FS_TITLE,
        pad=10,
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.99, 1.0),
        ncol=1,
        fontsize=FS_LEGEND,
        frameon=False,
        borderaxespad=0,
        labelspacing=0.35,
        handlelength=1.2,
    )
    fig.tight_layout()
    fig.subplots_adjust(right=0.93, bottom=0.34)
    save_pub(fig, out_dir, "fig_entity_prf_bars")


def main(batch_json: Path | None = None) -> Path:
    setup_rc()
    batch_path = batch_json or find_latest_batch_json()
    batch = load_batch(batch_path)
    out_dir = batch_path.parent if batch_path.name == "compare_batch.json" else batch_path.parent
    fig_dir = out_dir / "figures"

    paper_rows = build_paper_summary_rows(batch)
    entity_rows = aggregate_entity_categories(batch)
    write_summaries(paper_rows, entity_rows, out_dir)

    fig_rows = [r for r in entity_rows if r["category"] not in EXCLUDE_CATEGORIES_FOR_FIG]
    labels = [r["label"] for r in fig_rows]
    data = np.array([[r[m] for m in METRICS] for r in fig_rows], dtype=float)

    plot_entity_heatmap(labels, data, fig_rows, fig_dir)
    plot_entity_bars(labels, data, fig_rows, fig_dir)

    print(f"Data    : {batch_path}")
    print(f"Entity  : {out_dir / 'entity_category_summary.md'}")
    print(f"Figures : {fig_dir}")
    print(f"  fig_entity_prf_heatmap")
    print(f"  fig_entity_prf_bars")
    for r in entity_rows:
        print(
            f"  {r['label']:20s} TP={r['tp']:3d} FP={r['fp']:2d} FN={r['fn']:2d} "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}"
        )
    return fig_dir


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
