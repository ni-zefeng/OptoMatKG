"""
生成材料知识图谱本体图（PNG + SVG）。

- schema_v2：MatReason import_kg_to_neo4j.py schema v3 定稿（--variant v2 为历史别名）
- test0915_draft：大库草案（边为推断，核对 ONTOLOGY_QUERIES.cypher 后改 EDGES_TEST0915）

运行:
  python kg/generate_ontology_diagram.py
  python kg/generate_ontology_diagram.py --variant v2
  python kg/generate_ontology_diagram.py --variant test0915
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parent

# (from, rel, to) — Schema v3 定稿
EDGES_V2 = [
    ("Study", "HAS_PROCESS", "Process"),
    ("Study", "HAS_SYSTEM", "System"),
    ("Process", "ACT_ON", "System"),
    ("System", "CONSIST_OF", "Material"),
    ("Material", "HAS_STRUCTURE", "Structure"),
    ("Material", "HAS_PROPERTY", "Property"),
    ("Structure", "DETERMINES", "Property"),
    ("System", "HAS_PERFORMANCE", "Performance"),
    ("Property", "TESTED_BY", "Measurement"),
    ("Performance", "TESTED_BY", "Measurement"),
    ("Measurement", "OBTAINED_WITH", "Characterization"),
]

# test0915$ 论文用边（不含 Document；Device 经 Process 接入）
EDGES_TEST0915 = [
    ("Material", "HAS_PROPERTY", "Property"),
    ("Structure", "DETERMINES", "Performance"),
    ("Property", "TEST_BY", "Measurement"),
    ("System", "CONSIST_OF", "Material"),
    ("Device", "HAS_MATERIAL", "Material"),
    ("Device", "HAS_PERFORMANCE", "Performance"),
    ("System", "HAS_PERFORMANCE", "Performance"),
    ("Performance", "TEST_BY", "Measurement"),
    ("Device", "HAS_STRUCTURE", "Structure"),
    ("System", "HAS_CHARACTERIZATION", "Characterization"),
    ("Characterization", "TEST_BY", "Measurement"),
    ("Study", "HAS_PROCESS", "Process"),
    ("Study", "HAS_SYSTEM", "System"),
    ("Process", "APPLIES_TO", "System"),
    ("Process", "MANUFACTURES", "Device"),
    ("Process", "RAW_MATERIAL", "Material"),
]

# 库内完整统计（含 Document，仅文档记录，不出现在论文图）
EDGES_TEST0915_FULL = EDGES_TEST0915 + [
    ("Document", "HAS_PROCESS", "Process"),
    ("Document", "HAS_DEVICE", "Device"),
    ("Document", "MENTIONS_IN_OBJECTIVE", "Material"),
    ("Process", "AFFECTS", "Device"),
]

COLORS = {
    "Study": "#E8A4C8",
    "Document": "#FDE68A",
    "Process": "#F59E0B",
    "System": "#F5D033",
    "Device": "#67E8F9",
    "Material": "#EF4444",
    "Structure": "#FDA4AF",
    "Property": "#A855F7",
    "Characterization": "#3B82F6",
    "Performance": "#22C55E",
    "Measurement": "#C084FC",
}


def _layout_nodes(edges: list[tuple[str, str, str]]) -> dict[str, tuple[float, float]]:
    """按层级粗略排布节点坐标 (x, y)。"""
    layers = {
        "Study": (0.5, 0.92),
        "Process": (0.5, 0.76),
        "System": (0.72, 0.60),
        "Device": (0.28, 0.60),
        "Material": (0.5, 0.44),
        "Structure": (0.22, 0.44),
        "Property": (0.78, 0.28),
        "Characterization": (0.5, 0.28),
        "Performance": (0.22, 0.12),
        "Measurement": (0.78, 0.12),
    }
    nodes = {e[0] for e in edges} | {e[2] for e in edges}
    pos = {}
    used_y = {}
    for i, n in enumerate(sorted(nodes)):
        if n in layers:
            pos[n] = layers[n]
        else:
            pos[n] = (0.1 + (i % 5) * 0.18, 0.5)
    return pos


def draw_ontology(edges: list[tuple[str, str, str]], title: str, out_stem: str) -> None:
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.98, title, ha="center", va="top", fontsize=16, fontweight="bold")

    pos = _layout_nodes(edges)
    node_w, node_h = 0.14, 0.07

    for name, (x, y) in pos.items():
        color = COLORS.get(name, "#E5E7EB")
        patch = FancyBboxPatch(
            (x - node_w / 2, y - node_h / 2),
            node_w,
            node_h,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=color,
            edgecolor="#374151",
            linewidth=1.2,
            transform=ax.transAxes,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x, y, name, ha="center", va="center", fontsize=9, transform=ax.transAxes, zorder=3)

    for fr, rel, to in edges:
        if fr not in pos or to not in pos:
            continue
        x1, y1 = pos[fr]
        x2, y2 = pos[to]
        arr = FancyArrowPatch(
            (x1, y1 - node_h / 2 - 0.01),
            (x2, y2 + node_h / 2 + 0.01),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.2,
            color="#2563EB",
            transform=ax.transAxes,
            zorder=1,
            connectionstyle="arc3,rad=0.12",
        )
        ax.add_patch(arr)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my, rel, fontsize=6, ha="center", color="#1E40AF", transform=ax.transAxes, zorder=4)

    plt.tight_layout()
    png = OUT_DIR / f"{out_stem}.png"
    svg = OUT_DIR / f"{out_stem}.svg"
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {png}")
    print(f"Saved: {svg}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("v2", "test0915", "both"), default="both")
    args = p.parse_args()
    if args.variant in ("v2", "both"):
        draw_ontology(
            EDGES_V2,
            "MatReason Schema v2 本体（定稿）",
            "ontology_schema_v2",
        )
    if args.variant in ("test0915", "both"):
        draw_ontology(
            EDGES_TEST0915,
            "test0915$ 知识图谱本体（论文用 · 10 节点 · 16 关系）",
            "ontology_test0915",
        )


if __name__ == "__main__":
    main()
