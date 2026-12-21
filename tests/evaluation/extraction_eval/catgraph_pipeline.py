"""CatGraphExtraction 管线工具：表格保留、双路合并、后处理、评判修正。"""
from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

DOI_RE = re.compile(
    r"(?:DOI[:\s]*|doi\.org/|https?://(?:dx\.)?doi\.org/)?"
    r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)
TABLE_RE = re.compile(r"Table\s+\d+", re.IGNORECASE)
FIG_RE = re.compile(r"Fig(?:ure)?\.?\s+\d+", re.IGNORECASE)
SAMPLE_CODE_RE = re.compile(r"\b(\d{1,2}SiC|\d{1,2}[A-Z]\d+|Sample\s+S\d+|S\d+)\b", re.IGNORECASE)


def extract_doi(text: str) -> Optional[str]:
    m = DOI_RE.search(text or "")
    if not m:
        return None
    doi = m.group(1).rstrip(".,;)")
    return doi


def extract_preserved_artifacts(text: str) -> List[dict]:
    """强制保留 Table / Figure caption 块（逐行扫描，避免正则灾难性回溯）。"""
    artifacts: List[dict] = []
    seen: Set[str] = set()
    lines = (text or "").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s*(Table\s+\d+|Fig(?:ure)?\.?\s+\d+)", line, re.I)
        if not m:
            i += 1
            continue
        kind = "table" if line.lower().lstrip().startswith("table") else "figure"
        label = m.group(1)
        block_lines = [line]
        j = i + 1
        blank_run = 0
        while j < len(lines) and len("\n".join(block_lines)) < 8000:
            nxt = lines[j]
            if re.match(r"^\s*(Table\s+\d+|Fig(?:ure)?\.?\s+\d+|COMMUNICATION)\b", nxt, re.I) and j > i + 1:
                break
            block_lines.append(nxt)
            blank_run = blank_run + 1 if not nxt.strip() else 0
            if blank_run >= 3 and len(block_lines) > 8:
                break
            j += 1
        block = "\n".join(block_lines).strip()
        if len(block) >= 20 and block not in seen:
            seen.add(block)
            artifacts.append({"kind": kind, "label": label, "text": block[:8000]})
        i = j if j > i else i + 1
    return artifacts


def build_extraction_context(
    filtered_text: str,
    artifacts: List[dict],
    doi: Optional[str],
) -> str:
    parts = []
    if doi:
        parts.append(f"[METADATA] DOI: {doi}")
    if artifacts:
        parts.append("[PRESERVED TABLES AND FIGURES — do not omit numeric rows]")
        for a in artifacts:
            parts.append(f"--- {a['label']} ---\n{a['text']}")
    parts.append("[MAIN TEXT]")
    parts.append(filtered_text)
    return "\n\n".join(parts)


def _only_dicts(items: object) -> List[dict]:
    if not isinstance(items, list):
        return []
    return [x for x in items if isinstance(x, dict)]


def _count_metrics_in_systems(systems: List[dict]) -> int:
    n = 0
    for s in systems:
        if not isinstance(s, dict):
            continue
        for c in _only_dicts(s.get("components")):
            for p in _only_dicts(c.get("properties")):
                if p.get("value") or p.get("value_text"):
                    n += 1
        for key in ("characterizations", "performances", "measurements"):
            for item in _only_dicts(s.get(key)):
                if item.get("value") or item.get("value_text") or item.get("details"):
                    n += 1
    return n


def count_entities(extraction: dict) -> dict:
    nodes = extraction.get("nodes") or []
    edges = extraction.get("edges") or []
    systems = extraction.get("investigated_systems") or []
    by_type: Dict[str, int] = {}
    for node in nodes:
        t = str(node.get("type") or "unknown")
        by_type[t] = by_type.get(t, 0) + 1
    return {
        "nodes": len(nodes),
        "edges": len(edges),
        "systems": len(systems),
        "materials_in_systems": sum(len(s.get("components") or []) for s in systems),
        "metrics_with_values": _count_metrics_in_systems(systems),
        "nodes_by_type": by_type,
        "process_steps": len(extraction.get("synthesis") or []),
        "measurements": by_type.get("Measurement", 0),
    }


def _renumber_nodes(nodes: List[dict], prefix: str) -> Tuple[List[dict], Dict[str, str]]:
    id_map: Dict[str, str] = {}
    out: List[dict] = []
    for i, node in enumerate(nodes):
        old_id = str(node.get("id") or f"n{i+1}")
        new_id = f"{prefix}{i+1}"
        id_map[old_id] = new_id
        row = dict(node)
        row["id"] = new_id
        out.append(row)
    return out, id_map


def merge_investigator_outputs(synth: dict, test: dict) -> dict:
    """合并 Chemical/Synthesis 与 Testing/Characterization 两路抽取。"""
    syn_nodes, syn_map = _renumber_nodes(_only_dicts(synth.get("nodes")), "syn_")
    tst_nodes, tst_map = _renumber_nodes(_only_dicts(test.get("nodes")), "tst_")

    edges: List[dict] = []
    for e in _only_dicts(synth.get("edges")):
        edges.append(
            {
                "source": syn_map.get(str(e.get("source")), e.get("source")),
                "target": syn_map.get(str(e.get("target")), e.get("target")),
                "relation": e.get("relation"),
            }
        )
    for e in _only_dicts(test.get("edges")):
        edges.append(
            {
                "source": tst_map.get(str(e.get("source")), e.get("source")),
                "target": tst_map.get(str(e.get("target")), e.get("target")),
                "relation": e.get("relation"),
            }
        )

    study_raw = synth.get("study") if isinstance(synth.get("study"), dict) else {}
    if not study_raw and isinstance(test.get("study"), dict):
        study_raw = test.get("study")
    study = dict(study_raw or {})
    systems_map: Dict[str, dict] = {}

    def _merge_system(row: object) -> None:
        if not isinstance(row, dict):
            return
        name = str(row.get("system_name") or "").strip()
        if not name:
            return
        if name not in systems_map:
            systems_map[name] = {
                "system_name": name,
                "components": [],
                "characterizations": [],
                "performances": [],
                "measurements": [],
            }
        dst = systems_map[name]
        for key in ("components", "characterizations", "performances", "measurements"):
            dst[key].extend(_only_dicts(row.get(key)))

    for row in _only_dicts(synth.get("investigated_systems")):
        _merge_system(row)
    for row in _only_dicts(test.get("investigated_systems")):
        _merge_system(row)

    return {
        "study": study,
        "nodes": syn_nodes + tst_nodes,
        "edges": edges,
        "synthesis": synth.get("synthesis") or [],
        "investigated_systems": list(systems_map.values()),
        "_merge_meta": {
            "synth_nodes": len(syn_nodes),
            "test_nodes": len(tst_nodes),
        },
    }


def _looks_like_sample_name(name: str) -> bool:
    n = name.strip()
    if SAMPLE_CODE_RE.search(n):
        return True
    if re.match(r"^\d{1,2}SiC$", n, re.I):
        return True
    return False


def split_composite_systems(extraction: dict) -> dict:
    """将父 System 下以样品名为 component 的结构拆成多个 investigated_system。"""
    out = copy.deepcopy(extraction)
    systems = out.get("investigated_systems") or []
    new_systems: List[dict] = []
    for sys_row in _only_dicts(out.get("investigated_systems")):
        comps = _only_dicts(sys_row.get("components"))
        sample_comps = [c for c in comps if _looks_like_sample_name(str(c.get("material_name") or ""))]
        if len(sample_comps) >= 2 and len(sample_comps) == len(comps):
            parent_chars = _only_dicts(sys_row.get("characterizations"))
            parent_perfs = _only_dicts(sys_row.get("performances"))
            parent_meas = _only_dicts(sys_row.get("measurements"))
            for comp in sample_comps:
                sname = str(comp.get("material_name") or "").strip()
                new_systems.append(
                    {
                        "system_name": sname,
                        "parent_system": sys_row.get("system_name"),
                        "components": [
                            {
                                "material_name": sname,
                                "properties": _only_dicts(comp.get("properties")),
                            }
                        ],
                        "characterizations": list(parent_chars),
                        "performances": list(parent_perfs),
                        "measurements": list(parent_meas),
                    }
                )
            continue
        new_systems.append(sys_row)
    out["investigated_systems"] = new_systems
    return out


def inject_study_metadata(extraction: dict, doi: Optional[str], title: Optional[str] = None) -> dict:
    out = copy.deepcopy(extraction)
    raw_study = out.get("study")
    study = dict(raw_study) if isinstance(raw_study, dict) else {}
    if doi and (not study.get("doi") or study.get("doi") in ("unknown", "", None)):
        study["doi"] = doi
    if title and not study.get("title"):
        study["title"] = title
    out["study"] = study

    nodes = out.get("nodes") or []
    has_study = any(str(n.get("type")) == "Study" for n in nodes)
    if not has_study and doi:
        nodes.insert(
            0,
            {
                "id": "study_1",
                "type": "Study",
                "name": doi,
                "attributes": {"doi": doi, "title": study.get("title", "")},
            },
        )
        out["nodes"] = nodes
    return out


def postprocess_extraction(extraction: dict, *, doi: Optional[str], title: Optional[str] = None) -> dict:
    out = inject_study_metadata(extraction, doi, title)
    out = split_composite_systems(out)
    return out


def flatten_catgraph_extraction(extraction: dict) -> List[dict]:
    """将 CatGraph 终稿 JSON 扁平化为 extraction eval 条目。"""
    from extraction_schema import compute_item_key

    items: List[dict] = []

    def _row(**kwargs: object) -> dict:
        d = {k: v for k, v in kwargs.items() if v is not None}
        d["item_key"] = compute_item_key(d)
        return d

    for sys_row in _only_dicts(extraction.get("investigated_systems")):
        system = str(sys_row.get("system_name") or "")
        for comp in _only_dicts(sys_row.get("components")):
            mat = str(comp.get("material_name") or "").strip()
            if mat:
                items.append(
                    _row(
                        category="material",
                        system=system,
                        subject=system,
                        predicate="CONSISTS_OF",
                        object=mat,
                    )
                )
            for prop in _only_dicts(comp.get("properties")):
                items.append(
                    _row(
                        category="material_property",
                        system=system,
                        subject=mat or system,
                        predicate="HAS_PROPERTY",
                        object=str(prop.get("name") or ""),
                        value=str(prop.get("value") or prop.get("value_text") or ""),
                        unit=str(prop.get("unit") or ""),
                        source=str(prop.get("source") or ""),
                    )
                )
        for ch in _only_dicts(sys_row.get("characterizations")):
            items.append(
                _row(
                    category="characterization",
                    system=system,
                    subject=system,
                    predicate="HAS_CHARACTERIZATION",
                    object=str(ch.get("name") or ""),
                    value=str(ch.get("value") or ch.get("details") or ""),
                    unit=str(ch.get("unit") or ""),
                    source=str(ch.get("source") or ""),
                )
            )
        for pf in _only_dicts(sys_row.get("performances")):
            items.append(
                _row(
                    category="performance",
                    system=system,
                    subject=system,
                    predicate="HAS_PERFORMANCE",
                    object=str(pf.get("name") or ""),
                    value=str(pf.get("value") or pf.get("value_text") or ""),
                    unit=str(pf.get("unit") or ""),
                    source=str(pf.get("source") or pf.get("temperature") or ""),
                )
            )
        for ms in _only_dicts(sys_row.get("measurements")):
            items.append(
                _row(
                    category="material_property",
                    system=system,
                    subject=system,
                    predicate="HAS_PROPERTY",
                    object=str(ms.get("name") or ""),
                    value=str(ms.get("value") or ""),
                    unit=str(ms.get("unit") or ""),
                    source=str(ms.get("method") or ms.get("conditions") or ""),
                )
            )

    return items


def apply_judge_corrections(extraction: dict, judge: dict) -> dict:
    """应用评判返回的结构化 corrections（add/fix/remove）。"""
    out = copy.deepcopy(extraction)
    corrections = judge.get("corrections") or []
    if not corrections:
        return out

    nodes = list(out.get("nodes") or [])
    edges = list(out.get("edges") or [])
    systems = list(out.get("investigated_systems") or [])

    for corr in corrections:
        action = str(corr.get("action") or "").lower()
        fixed = corr.get("fixed")
        if not isinstance(fixed, dict):
            continue
        if action == "add":
            if fixed.get("type") in (
                "Study", "System", "Material", "Process", "Device", "Structure",
                "Property", "Characterization", "Performance", "Measurement",
            ):
                if not fixed.get("id"):
                    fixed["id"] = f"fix_{len(nodes)+1}"
                nodes.append(fixed)
            elif fixed.get("system_name"):
                systems.append(fixed)
            elif fixed.get("source") and fixed.get("target"):
                edges.append(fixed)
        elif action == "fix":
            fid = str(fixed.get("id") or corr.get("target") or "")
            if fid:
                for i, node in enumerate(nodes):
                    if str(node.get("id")) == fid or str(node.get("name")) == fid:
                        nodes[i] = {**node, **fixed}
                        break
            sname = fixed.get("system_name")
            if sname:
                for i, sys_row in enumerate(systems):
                    if str(sys_row.get("system_name")) == sname:
                        systems[i] = {**sys_row, **fixed}
                        break
        elif action == "remove":
            target = str(corr.get("target") or fixed.get("id") or fixed.get("name") or "")
            nodes = [n for n in nodes if str(n.get("id")) != target and str(n.get("name")) != target]

    out["nodes"] = nodes
    out["edges"] = edges
    out["investigated_systems"] = systems
    return out
