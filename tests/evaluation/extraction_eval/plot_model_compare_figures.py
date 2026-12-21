#!/usr/bin/env python
"""
抽取模型对比柱状图（Nature-style，Python/matplotlib）。

Figure contract
  Conclusion : DeepSeek achieves the highest extraction quality among compared LLMs.
  Evidence   : Grouped P / R / F1 bars, fixed Qwen judge.
  Archetype  : quantitative grid (grouped bar chart).
  Export     : SVG / PDF / PNG (600 dpi).

默认使用下方 PUBLISH_ROWS 数据作图；也可传入 compare_batch.json 覆盖。
输出：figures/fig_model_compare_bars.{svg,pdf,png}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_PKG = Path(__file__).resolve().parent
RESULTS_ROOT = _PKG.parent / "results"
DEFAULT_OUT = RESULTS_ROOT / "extractor_compare_pilot" / "figures"

# 用户确认的作图数据（pilot，单篇代表文献）
PUBLISH_ROWS = [
    {"label": "DeepSeek",  "precision": 1.000, "recall": 0.984, "f1": 0.992},
    {"label": "Kimi-K2",   "precision": 1.000, "recall": 0.984, "f1": 0.992},
    {"label": "Qwen-Plus", "precision": 1.000, "recall": 0.976, "f1": 0.988},
    {"label": "GLM-4.7",   "precision": 0.985, "recall": 0.977, "f1": 0.981},
]

PALETTE = {
    "blue_main": "#0F4D92",
    "teal": "#42949E",
    "green_3": "#8BCF8B",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
    "highlight": "#0F4D92",
}

METRICS = ["precision", "recall", "f1"]
METRIC_LABELS = ["Precision", "Recall", "F1"]
BAR_COLORS = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["green_3"]]


def setup_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "legend.frameon": False,
        }
    )


def find_latest_compare_batch() -> Path:
    candidates = sorted(RESULTS_ROOT.glob("extractor_compare_*/compare_batch.json"))
    if not candidates:
        raise FileNotFoundError("No compare_batch.json found under results/")

    def _paper_count(path: Path) -> int:
        try:
            batch = json.loads(path.read_text(encoding="utf-8"))
            first = next(iter(batch.get("models", {}).values()), {})
            return len(first.get("per_paper") or [])
        except Exception:
            return 0

    return max(candidates, key=lambda p: (_paper_count(p), p.stat().st_mtime))


def rank_models(by_model: dict) -> list[tuple[str, str, dict]]:
    """Return [(slug, label, pooled_overall), ...] sorted best-first."""
    rows: list[tuple[str, str, dict, dict]] = []
    for slug, entry in by_model.items():
        model = entry.get("model") or {}
        label = model.get("label") or slug
        pooled = entry.get("pooled") or {}
        overall = pooled.get("overall") or {}
        rows.append((slug, label, overall, pooled))
    rows.sort(
        key=lambda r: (
            r[2].get("f1", 0),
            r[2].get("precision", 0),
            -int(r[2].get("fp", 0)),
        ),
        reverse=True,
    )
    return [(slug, label, overall) for slug, label, overall, _ in rows]


def save_pub(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def plot_model_bars(
    labels: list[str],
    data: np.ndarray,
    best_idx: int,
    out_dir: Path,
) -> None:
    """四模型 P/R/F1 分组柱状图（与 entity bars 同风格）。"""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.72 * n + 1.8, 3.4))
    x = np.arange(n)
    w = 0.24

    for j, (ml, color) in enumerate(zip(METRIC_LABELS, BAR_COLORS)):
        offset = (j - 1) * w
        edge = PALETTE["neutral_dark"] if j == 2 else "white"
        lw = 0.6 if j == 2 else 0.4
        bars = ax.bar(
            x + offset,
            data[:, j],
            width=w * 0.88,
            label=ml,
            color=color,
            edgecolor=edge,
            linewidth=lw,
        )
        for b, val in zip(bars, data[:, j]):
            y_off = 0.004 + j * 0.024
            ax.text(
                b.get_x() + b.get_width() / 2,
                min(val + y_off, 1.14),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=5,
                clip_on=True,
            )

    # 最优模型（DeepSeek）下方加粗标记
    ax.text(
        x[best_idx],
        -0.06,
        "Best",
        ha="center",
        va="top",
        fontsize=5.5,
        color=PALETTE["blue_main"],
        fontweight="bold",
        transform=ax.get_xaxis_transform(),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, fontsize=6.5)
    ax.set_xlim(-0.42, n - 0.58)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score")
    ax.set_title(
        "Extractor model comparison (Qwen judge)",
        fontsize=8,
        pad=8,
    )
    ax.axhline(0.97, color=PALETTE["neutral_mid"], linewidth=0.5, linestyle=":", alpha=0.7)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.99, 1.0),
        ncol=1,
        fontsize=6,
        frameon=False,
        borderaxespad=0,
        labelspacing=0.35,
        handlelength=1.2,
    )
    fig.tight_layout()
    fig.subplots_adjust(right=0.88, bottom=0.14)
    save_pub(fig, out_dir, "fig_model_compare_bars")


def rows_from_publish() -> list[tuple[str, dict]]:
    return [(r["label"], r) for r in PUBLISH_ROWS]


def rows_from_batch(batch: dict) -> list[tuple[str, dict]]:
    ranked = rank_models(batch["models"])
    return [(label, overall) for _, label, overall in ranked]


def main(batch_json: Path | None = None, out_dir: Path | None = None) -> Path:
    setup_rc()

    if batch_json is not None:
        batch_path = batch_json
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        rows = rows_from_batch(batch)
        out_dir = out_dir or batch_path.parent / "figures"
        print(f"Data   : {batch_path}")
    else:
        rows = rows_from_publish()
        out_dir = out_dir or DEFAULT_OUT
        print("Data   : PUBLISH_ROWS (pilot)")

    labels = [label for label, _ in rows]
    data = np.array(
        [[overall[m] for m in METRICS] for _, overall in rows],
        dtype=float,
    )
    best_idx = 0

    plot_model_bars(labels, data, best_idx, out_dir)

    print(f"Figure : {out_dir / 'fig_model_compare_bars.png'}")
    for i, (label, overall) in enumerate(rows, 1):
        print(
            f"  {i}. {label:12s} P={overall['precision']:.3f} "
            f"R={overall['recall']:.3f} F1={overall['f1']:.3f}"
        )
    return out_dir


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
