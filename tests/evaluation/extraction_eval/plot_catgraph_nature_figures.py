#!/usr/bin/env python
"""
Nature-style figures for CatGraph LLM-as-Judge evaluation (Methods / Results).

Fig 1 — Pipeline schematic (Methods)
Fig 2 — Per-paper judge score + confusion counts (Results)
Fig 3 — Pooled per-category confusion heatmap (Results)
Fig 4 — Entity coverage by paper (Results)

Data: llm_judge_batch.json from the latest catgraph_llm_judge run.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths (edit BATCH_JSON if re-running on a new eval folder)
# ---------------------------------------------------------------------------
_PKG = Path(__file__).resolve().parent
BATCH_JSON = _PKG.parent / "results" / "catgraph_llm_judge_20260702_065849" / "llm_judge_batch.json"
OUT_DIR = BATCH_JSON.parent / "figures"

# ---------------------------------------------------------------------------
# Nature publication rcParams (skill: python.md + api.md)
# ---------------------------------------------------------------------------
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "red_strong": "#B64342",
    "gold": "#E8A838",
    "neutral_light": "#CFCECE",
    "neutral_mid": "#767676",
    "neutral_dark": "#4D4D4D",
}

PAPER_LABELS = {
    "10.1002adem.200700086": r"SnO$_2$",
    "10.1002adem.201000043": "ZnO oxides",
    "10.1002adem.201200298": r"ZrB$_2$–SiC",
}

ENTITY_KEYS = [
    ("systems", "Systems"),
    ("materials", "Materials"),
    ("processes", "Processes"),
    ("devices", "Devices"),
    ("structures", "Structures"),
    ("properties", "Properties"),
    ("characterizations", "Char."),
    ("performances", "Perf."),
    ("measurements", "Meas."),
]

CAT_LABELS = {
    "material": "Material",
    "material_property": "Mat. property",
    "characterization": "Char.",
    "performance": "Performance",
    "process": "Process",
    "structure": "Structure",
}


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
            "figure.dpi": 150,
        }
    )


def save_pub(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext, kw in (
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 600}),
        ("tiff", {"dpi": 600}),
    ):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)


def load_batch() -> dict:
    return json.loads(BATCH_JSON.read_text(encoding="utf-8"))


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        va="top",
        ha="left",
    )


# ---------------------------------------------------------------------------
# Fig 1 — Pipeline schematic (Methods)
# ---------------------------------------------------------------------------
def plot_fig1_pipeline() -> None:
    """Schematic-led composite: PDF → preprocess → dual extract → judge."""
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    boxes = [
        (0.2, 1.6, 1.5, 1.1, "PDF\ntext", PALETTE["neutral_light"]),
        (2.1, 1.6, 1.7, 1.1, "Preprocess\n(DeepSeek)", PALETTE["blue_secondary"]),
        (4.2, 2.35, 1.8, 0.85, "Synthesis path\n(DeepSeek)", PALETTE["teal"]),
        (4.2, 1.0, 1.8, 0.85, "Testing path\n(DeepSeek)", PALETTE["violet"]),
        (6.4, 1.6, 1.5, 1.1, "Merge +\npostprocess", PALETTE["blue_main"]),
        (8.3, 1.6, 1.5, 1.1, "LLM judge\n(Qwen)", PALETTE["green_3"]),
    ]
    for x, y, w, h, text, color in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=0.8,
            edgecolor=PALETTE["neutral_dark"],
            facecolor=color,
            alpha=0.92,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color="#1a1a1a")

    arrows = [
        ((1.7, 2.15), (2.1, 2.15)),
        ((3.8, 2.15), (4.2, 2.75)),
        ((3.8, 2.15), (4.2, 1.45)),
        ((6.0, 2.75), (6.4, 2.35)),
        ((6.0, 1.45), (6.4, 1.85)),
        ((7.9, 2.15), (8.3, 2.15)),
    ]
    for p0, p1 in arrows:
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=0.9,
                color=PALETTE["neutral_dark"],
            )
        )

    ax.text(
        0.5,
        3.55,
        "CatGraph extraction pipeline",
        fontsize=9,
        fontweight="bold",
        ha="left",
    )
    ax.text(
        0.5,
        0.35,
        "Table/Figure blocks preserved · Sample-level systems · Lenient LLM-as-judge (no human gold)",
        fontsize=6,
        color=PALETTE["neutral_mid"],
        ha="left",
    )
    _panel_label(ax, "a")
    save_pub(fig, "fig1_pipeline_schematic")


# ---------------------------------------------------------------------------
# Fig 2 — Judge score + TP/FP/FN (Results)
# ---------------------------------------------------------------------------
def plot_fig2_judge_metrics(batch: dict) -> None:
    papers = batch["per_paper"]
    labels = [PAPER_LABELS.get(p["paper_id"], p["paper_id"][:12]) for p in papers]
    scores = [p["score"] for p in papers]
    tp = [p["confusion_matrix"]["overall"]["tp"] for p in papers]
    fp = [p["confusion_matrix"]["overall"]["fp"] for p in papers]
    fn = [p["confusion_matrix"]["overall"]["fn"] for p in papers]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.35]})

    # Panel a: judge score
    ax = axes[0]
    colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"]]
    bars = ax.bar(labels, scores, color=colors[: len(labels)], width=0.55, edgecolor="white", linewidth=0.5)
    ax.axhline(85, color=PALETTE["neutral_mid"], linestyle="--", linewidth=0.7, label="Pass threshold (85)")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Judge score")
    ax.set_title("LLM-as-judge quality score", fontsize=7, pad=6)
    for b, v in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=6)
    ax.legend(loc="lower right", fontsize=5.5)
    _panel_label(ax, "a")

    # Panel b: TP / FP / FN stacked groups
    ax = axes[1]
    x = np.arange(len(labels))
    w = 0.22
    ax.bar(x - w, tp, width=w, label="TP (accepted)", color=PALETTE["green_3"], edgecolor="white", linewidth=0.4)
    ax.bar(x, fp, width=w, label="FP (rejected)", color=PALETTE["red_strong"], edgecolor="white", linewidth=0.4)
    ax.bar(x + w, fn, width=w, label="FN (missing)", color=PALETTE["gold"], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fact count")
    ax.set_title("Per-paper confusion counts", fontsize=7, pad=6)
    ax.legend(loc="upper right", fontsize=5.5, ncol=3)
    _panel_label(ax, "b")

    fig.suptitle("Extraction quality on three materials-science papers (n = 3)", fontsize=8, y=1.02)
    fig.tight_layout()
    save_pub(fig, "fig2_judge_scores_confusion")


# ---------------------------------------------------------------------------
# Fig 3 — Pooled category heatmap (Results)
# ---------------------------------------------------------------------------
def plot_fig3_confusion_heatmap(batch: dict) -> None:
    per_cat = batch["pooled_confusion_matrix"]["per_category"]
    cats = list(per_cat.keys())
    cat_names = [CAT_LABELS.get(c, c) for c in cats]
    metrics = ["tp", "fp", "fn"]
    metric_names = ["TP", "FP", "FN"]
    data = np.array([[per_cat[c][m] for m in metrics] for c in cats], dtype=float)

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=max(data.max(), 1))
    ax.set_xticks(range(len(metric_names)))
    ax.set_xticklabels(metric_names)
    ax.set_yticks(range(len(cat_names)))
    ax.set_yticklabels(cat_names)
    ax.set_xlabel("LLM-judge verdict")
    ax.set_ylabel("Entity category")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = int(data[i, j])
            color = "white" if data[i, j] > data.max() * 0.55 else PALETTE["neutral_dark"]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=7, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count", fontsize=6)
    cbar.ax.tick_params(labelsize=5)

    pooled = batch["pooled_confusion_matrix"]["overall"]
    ax.set_title(
        f"Pooled (n=3): P={pooled['precision']:.2f}, R={pooled['recall']:.2f}, F1={pooled['f1']:.2f}",
        fontsize=7,
        pad=8,
    )
    _panel_label(ax, "a")
    fig.tight_layout()
    save_pub(fig, "fig3_pooled_confusion_heatmap")


# ---------------------------------------------------------------------------
# Fig 4 — Entity coverage (Results)
# ---------------------------------------------------------------------------
def plot_fig4_entity_coverage(batch: dict) -> None:
    papers = batch["per_paper"]
    labels = [PAPER_LABELS.get(p["paper_id"], p["paper_id"][:12]) for p in papers]
    entity_names = [e[1] for e in ENTITY_KEYS]
    keys = [e[0] for e in ENTITY_KEYS]

    data = np.array(
        [[p["entity_coverage"].get(k, 0) for k in keys] for p in papers],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(entity_names))
    n_papers = len(papers)
    total_w = 0.75
    bar_w = total_w / n_papers
    colors = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"]]

    for i, (lab, row) in enumerate(zip(labels, data)):
        offset = (i - (n_papers - 1) / 2) * bar_w
        ax.bar(x + offset, row, width=bar_w * 0.92, label=lab, color=colors[i % 3], edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(entity_names, rotation=35, ha="right")
    ax.set_ylabel("Count (judge-reported coverage)")
    ax.set_title("Ontology entity coverage per paper", fontsize=8, pad=8)
    ax.legend(loc="upper right", fontsize=6)
    _panel_label(ax, "a")
    fig.tight_layout()
    save_pub(fig, "fig4_entity_coverage")


def main() -> None:
    setup_rc()
    if not BATCH_JSON.is_file():
        raise FileNotFoundError(f"Batch JSON not found: {BATCH_JSON}")
    batch = load_batch()
    print(f"Data: {BATCH_JSON}")
    print(f"Output: {OUT_DIR}")

    plot_fig1_pipeline()
    print("  fig1_pipeline_schematic")
    plot_fig2_judge_metrics(batch)
    print("  fig2_judge_scores_confusion")
    plot_fig3_confusion_heatmap(batch)
    print("  fig3_pooled_confusion_heatmap")
    plot_fig4_entity_coverage(batch)
    print("  fig4_entity_coverage")
    print("Done.")


if __name__ == "__main__":
    main()
