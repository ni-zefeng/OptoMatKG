"""
Phase 1：文献内多跳路径展开（Material / Process / Performance）。

对 deep-fetch 锚点在同一 Study 内展开可审计路径，可选导出论文用路径图。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE_DIR = _PROJECT_ROOT / "figures" / "manuscript" / "graph_reasoning"

_INTRA_CYPHER = """
MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System {sysId: $sys_id})
OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
WITH st, sy, collect(DISTINCT {
    name: m.matName,
    mat_id: m.matId
})[0..6] AS materials
OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
WHERE (pr)-[:ACT_ON]->(sy) OR NOT (pr)-[:ACT_ON]->()
WITH st, sy, materials, collect(DISTINCT {
    step: pr.stepOrder,
    name: pr.procName
})[0..8] AS processes
OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m2:Material)-[:HAS_PROPERTY]->(prop:Property)
OPTIONAL MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_STRUCTURE]->(stn:Structure)
RETURN
    st.studyId AS doi,
    sy.sysId AS sys_id,
    coalesce(sy.originalName, sy.sysName, sy.sysId) AS system_name,
    materials AS materials,
    processes AS processes,
    collect(DISTINCT {
        name: pf.perfName,
        value: pf.perfValue,
        numeric: pf.perfValueNumeric,
        unit: pf.unit
    })[0..12] AS performances,
    collect(DISTINCT {
        name: prop.propName,
        value: prop.propValue,
        material: m2.matName
    })[0..6] AS properties,
    collect(DISTINCT {
        name: stn.structName,
        value: stn.structValue
    })[0..6] AS structures
"""


def graph_reasoning_enabled() -> bool:
    v = (os.getenv("GRAPH_REASONING") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def graph_reasoning_export_figures() -> bool:
    v = (os.getenv("GRAPH_REASONING_EXPORT_FIG") or "0").strip().lower()
    return v in ("1", "true", "yes", "on")


def default_figure_dir() -> Path:
    raw = os.getenv("GRAPH_REASONING_FIG_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_FIGURE_DIR


def _get_graph():
    from tools.neo4j_kg import _get_graph as get_g

    return get_g()


def _perf_label(p: dict) -> str:
    name = p.get("name") or "Performance"
    val = p.get("value")
    unit = p.get("unit") or ""
    if val:
        return f"{name}: {val} {unit}".strip()
    return str(name)


def _build_chains(record: dict) -> List[dict]:
    """由 Neo4j 行构建可读路径链。"""
    sys_name = record.get("system_name") or record.get("sys_id") or "System"
    chains: List[dict] = []
    materials = [m for m in (record.get("materials") or []) if m and m.get("name")]
    processes = sorted(
        [p for p in (record.get("processes") or []) if p and p.get("name")],
        key=lambda x: (x.get("step") is None, x.get("step") or 999),
    )
    performances = [p for p in (record.get("performances") or []) if p and (p.get("name") or p.get("value"))]

    for pr in processes[:4]:
        steps = [
            f"Process: {pr.get('name')}",
            "ACT_ON",
            f"System: {sys_name}",
        ]
        chains.append(
            {
                "type": "process_system",
                "steps": steps,
                "edges": ["ACT_ON"],
            }
        )

    for mat in materials[:4]:
        steps = [
            f"Material: {mat.get('name')}",
            "CONSIST_OF",
            f"System: {sys_name}",
        ]
        chains.append(
            {
                "type": "material_system",
                "steps": steps,
                "edges": ["CONSIST_OF"],
            }
        )

    for pf in performances[:6]:
        steps = [
            f"System: {sys_name}",
            "HAS_PERFORMANCE",
            _perf_label(pf),
        ]
        chains.append(
            {
                "type": "system_performance",
                "steps": steps,
                "edges": ["HAS_PERFORMANCE"],
            }
        )

    for mat in materials[:2]:
        for prop in (record.get("properties") or [])[:4]:
            if not prop or not prop.get("name"):
                continue
            steps = [
                f"Material: {mat.get('name')}",
                "HAS_PROPERTY",
                f"{prop.get('name')}: {prop.get('value') or '—'}",
            ]
            chains.append(
                {
                    "type": "material_property",
                    "steps": steps,
                    "edges": ["HAS_PROPERTY"],
                }
            )
            break

    return chains[:12]


def expand_intra_study_path(doi: str, sys_id: str) -> Optional[dict]:
    """单锚点文献内路径展开。"""
    if not doi or not sys_id:
        return None
    try:
        g = _get_graph()
        rows = list(g.run(_INTRA_CYPHER, parameters={"doi": doi, "sys_id": sys_id}))
        if not rows:
            return None
        rec = dict(rows[0])
        chains = _build_chains(rec)
        return {
            "doi": doi,
            "sys_id": sys_id,
            "system_name": rec.get("system_name"),
            "chains": chains,
            "materials": rec.get("materials") or [],
            "processes": rec.get("processes") or [],
            "performances": rec.get("performances") or [],
        }
    except Exception as exc:
        logger.warning("expand_intra_study_path failed %s %s: %s", doi, sys_id, exc)
        return None


def run_graph_reasoning(
    anchors: Sequence[dict],
    *,
    user_query: str = "",
) -> Dict[str, Any]:
    """
    Phase 1：对 deep-fetch / screening 锚点展开文献内路径。
    anchors: [{doi, sys_id}, ...]
    """
    if not graph_reasoning_enabled():
        return {"intra_study_paths": [], "stages": [], "figure_paths": []}

    paths: List[dict] = []
    stages: List[str] = []
    for anc in anchors:
        doi = str(anc.get("doi") or "")
        sys_id = str(anc.get("sys_id") or "")
        if not doi or not sys_id:
            continue
        stages.append(f"graph_intra:{sys_id}")
        block = expand_intra_study_path(doi, sys_id)
        if block:
            paths.append(block)

    figure_paths: List[str] = []
    if graph_reasoning_export_figures() and paths:
        figure_paths = export_path_figures(paths, default_figure_dir())

    return {
        "intra_study_paths": paths,
        "stages": stages,
        "figure_paths": figure_paths,
        "query_context": (user_query or "")[:200],
    }


def format_paths_markdown(graph_pack: dict, *, lang: str = "en") -> str:
    """UI 用：将路径 JSON 格式化为 Markdown。"""
    paths = graph_pack.get("intra_study_paths") or []
    if not paths:
        return "_No intra-study paths expanded._" if lang == "en" else "_未展开文献内路径。_"

    lines: List[str] = []
    figs = graph_pack.get("figure_paths") or []
    if figs:
        label = "Exported figures:" if lang == "en" else "已导出论文图："
        lines.append(f"*{label}*")
        for p in figs:
            lines.append(f"- `{p}`")
        lines.append("")

    for block in paths:
        lines.append(f"**`{block.get('sys_id')}`** ({block.get('doi')}) — {block.get('system_name') or ''}")
        for i, ch in enumerate(block.get("chains") or [], start=1):
            steps = ch.get("steps") or []
            if len(steps) >= 3:
                lines.append(f"{i}. `{steps[0]}` → `{steps[1]}` → `{steps[2]}`")
            elif steps:
                lines.append(f"{i}. " + " → ".join(f"`{s}`" for s in steps))
        lines.append("")
    return "\n".join(lines).strip()


def export_path_figures(paths: Sequence[dict], out_dir: Path) -> List[str]:
    """将每条锚点路径导出为 PNG/SVG（论文用）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        logger.warning("matplotlib not available; skip path figure export")
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    colors = {
        "Material": "#F39C12",
        "Process": "#2E86C1",
        "System": "#1E8449",
        "Performance": "#8E44AD",
        "Property": "#CB4335",
    }

    for block in paths:
        sys_id = str(block.get("sys_id") or "path").replace("#", "_").replace("/", "_")
        chains = block.get("chains") or []
        if not chains:
            continue

        fig, ax = plt.subplots(figsize=(7.5, max(2.5, 0.55 * len(chains) + 1.2)))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, len(chains) + 1)
        ax.axis("off")

        title = f"{block.get('system_name') or sys_id}\n{block.get('doi')}"
        ax.text(5, len(chains) + 0.55, title, ha="center", va="center", fontsize=9, fontweight="bold")

        for row_i, ch in enumerate(reversed(chains)):
            y = row_i + 0.35
            steps = ch.get("steps") or []
            if len(steps) < 3:
                continue
            labels = [steps[0], steps[1], steps[2]]
            xs = [0.8, 4.5, 8.2]
            for x, lab in zip(xs, labels):
                kind = lab.split(":")[0] if ":" in lab else lab
                fc = colors.get(kind, "#EEEEEE")
                box = FancyBboxPatch(
                    (x - 1.35, y - 0.22),
                    2.7,
                    0.44,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    linewidth=0.6,
                    edgecolor="#444444",
                    facecolor=fc,
                    alpha=0.85,
                )
                ax.add_patch(box)
                txt = lab if len(lab) <= 42 else lab[:39] + "…"
                ax.text(x, y, txt, ha="center", va="center", fontsize=6)
            ax.annotate(
                "",
                xy=(xs[1] - 0.5, y),
                xytext=(xs[0] + 0.5, y),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
            )
            ax.annotate(
                "",
                xy=(xs[2] - 0.5, y),
                xytext=(xs[1] + 0.5, y),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
            )

        for ext in ("png", "svg"):
            fp = out_dir / f"path_{sys_id}.{ext}"
            fig.savefig(fp, dpi=300, bbox_inches="tight", facecolor="white")
            saved.append(str(fp.resolve()))
        plt.close(fig)

    return saved
