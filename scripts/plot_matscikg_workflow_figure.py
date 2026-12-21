#!/usr/bin/env python
"""MatSciKG literature-grounded retrieval + Streamlit workflow figure (Nature-style)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "figures" / "manuscript"
PALETTE = {
    "blue": "#0F4D92",
    "teal": "#42949E",
    "green": "#8BCF8B",
    "gray": "#767676",
    "dark": "#4D4D4D",
    "bg_ui": "#EEF4FA",
    "bg_kg": "#E8F5F0",
}


def setup_rc() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
        }
    )


def _box(ax, xy, w, h, text, fc, ec=None, fs=6.5, bold=False):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0.7,
        edgecolor=ec or PALETTE["dark"],
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=PALETTE["dark"],
        fontweight="bold" if bold else "normal",
        wrap=True,
    )
    return (x + w, y + h / 2)


def _arrow(ax, p0, p1):
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.8,
            color=PALETTE["gray"],
            shrinkA=2,
            shrinkB=2,
        )
    )


def plot_workflow(out_dir: Path) -> None:
    setup_rc()
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # --- Streamlit UI (left) ---
    _box(
        ax,
        (0.3, 2.55),
        2.0,
        1.35,
        "Streamlit UI\nNatural-language\nquery",
        PALETTE["bg_ui"],
        ec=PALETTE["blue"],
        bold=True,
    )
    _box(
        ax,
        (0.3, 0.95),
        2.0,
        1.25,
        "Sidebar:\nindex status,\nretrieval stages",
        PALETTE["bg_ui"],
        ec=PALETTE["blue"],
    )

    # --- Retrieval pipeline ---
    steps = [
        (2.7, 2.85, 1.45, 0.9, "LLM query\nnormalization", PALETTE["blue"], "#ffffff"),
        (4.3, 2.85, 1.25, 0.9, "MP\nprescreen", PALETTE["teal"], "#ffffff"),
        (5.7, 2.85, 1.45, 0.9, "MatSciBERT\nsemantic recall", PALETTE["teal"], "#ffffff"),
        (7.3, 2.85, 1.35, 0.9, "Neo4j\nKG lookup", PALETTE["green"], PALETTE["dark"]),
        (8.8, 2.85, 1.35, 0.9, "MatDetector\nexpansion", PALETTE["green"], PALETTE["dark"]),
        (10.3, 2.85, 1.45, 0.9, "Evidence\naggregation", PALETTE["green"], PALETTE["dark"]),
    ]
    centers = []
    for x, y, w, h, txt, fc, _tc in steps:
        _box(ax, (x, y), w, h, txt, fc, ec=PALETTE["dark"], fs=5.8, bold=True)
        centers.append((x + w / 2, y + h / 2))

    _arrow(ax, (2.3, 3.2), (2.7, 3.3))
    for i in range(len(centers) - 1):
        _arrow(
            ax,
            (centers[i][0] + 0.68, centers[i][1]),
            (centers[i + 1][0] - 0.68, centers[i + 1][1]),
        )

    _box(
        ax,
        (5.2, 1.05),
        3.4,
        0.85,
        "Structured retrieval context\n(query, objectives, candidates, DOI evidence)",
        "#F5F5F5",
        ec=PALETTE["gray"],
        fs=6,
    )
    _arrow(ax, (11.0, 2.85), (8.5, 1.95))

    # --- Traceable output ---
    _box(
        ax,
        (11.5, 1.55),
        2.2,
        2.65,
        "Traceable output\n\nDOI\nMaterials\nProcess\nPerformance",
        PALETTE["bg_kg"],
        ec=PALETTE["blue"],
        fs=6,
        bold=True,
    )
    _arrow(ax, (8.6, 1.45), (11.5, 2.6))
    _arrow(ax, (11.0, 3.3), (11.5, 3.5))

    # --- Section labels ---
    ax.text(2.7, 4.05, "RETRIEVE", fontsize=6.5, fontweight="bold", color=PALETTE["blue"])
    ax.text(11.5, 4.05, "EXPLAIN", fontsize=6.5, fontweight="bold", color=PALETTE["teal"])

    ax.text(
        0.3,
        4.75,
        "MatSciKG literature-grounded retrieval workflow",
        fontsize=8,
        fontweight="bold",
        color=PALETTE["dark"],
    )
    ax.text(
        0.3,
        0.35,
        "All outputs are constrained by MatSciKG / MP evidence and linked to source DOIs.",
        fontsize=5.5,
        color=PALETTE["gray"],
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.06)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf", "png"):
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(out_dir / f"fig_matscikg_workflow.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved: {out_dir / 'fig_matscikg_workflow.png'}")


if __name__ == "__main__":
    plot_workflow(OUT)
