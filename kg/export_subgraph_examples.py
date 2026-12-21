#!/usr/bin/env python
"""Export small KG subgraph examples with node labels and properties for figure drawing."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dotenv import load_dotenv
from py2neo import Graph

load_dotenv()


def _get_graph() -> Graph:
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    return Graph(uri, auth=(user, password))


def _node_payload(node: Any) -> dict[str, Any]:
    if node is None:
        return {}
    labels = list(node.labels)
    props = dict(node)
    label = labels[0] if labels else "Node"
    name_keys = {
        "Study": "studyId",
        "System": "sysName",
        "Material": "matName",
        "Process": "procName",
        "Property": "propName",
        "Performance": "perfName",
        "Characterization": "charName",
        "Measurement": "meaName",
        "Device": "originalName",
        "Structure": "structName",
    }
    name = (
        props.get(name_keys.get(label, ""), "")
        or props.get("originalName", "")
        or props.get("studyId", "")
        or props.get("matId", "")
    )
    display_props = {
        k: v
        for k, v in props.items()
        if v is not None and str(v).strip() != ""
    }
    return {"id": props.get(f"{label[:3].lower()}Id") or props.get("matId") or name, "label": label, "name": name, "properties": display_props}


def _edge(src: dict, rel: str, tgt: dict) -> dict[str, Any]:
    return {"source": src, "relation": rel, "target": tgt}


def export_sic_subgraph(g: Graph) -> dict[str, Any]:
    mat_row = g.run(
        """
        MATCH (m:Material {matId: 'SiC|mp-8062'})
        RETURN m LIMIT 1
        """
    ).evaluate()
    if not mat_row:
        mat_row = g.run(
            """
            MATCH (m:Material {mpId: 'mp-8062'})
            WHERE m.matName = 'SiC'
            RETURN m LIMIT 1
            """
        ).evaluate()

    props = g.run(
        """
        MATCH (m:Material {matId: $mat_id})-[:HAS_PROPERTY]->(p:Property)
        OPTIONAL MATCH (p)-[:TESTED_BY]->(mea:Measurement)
        RETURN p, mea
        LIMIT 6
        """,
        mat_id="SiC|mp-8062",
    ).data()

    sy_rows = g.run(
        """
        MATCH (sy:System)-[:CONSIST_OF]->(m:Material {matId: $mat_id})
        MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
        RETURN st, sy LIMIT 1
        """,
        mat_id="SiC|mp-8062",
    ).data()

    nodes: list[dict] = []
    edges: list[dict] = []
    seen: set[str] = set()

    def add_node(n):
        p = _node_payload(n)
        key = f"{p['label']}:{p.get('id') or p['name']}"
        if key not in seen:
            seen.add(key)
            nodes.append(p)
        return p

    mat = add_node(mat_row)
    for row in props:
        prop = add_node(row["p"])
        edges.append(_edge(mat, "HAS_PROPERTY", prop))
        if row.get("mea"):
            mea = add_node(row["mea"])
            edges.append(_edge(prop, "TESTED_BY", mea))

    if sy_rows:
        st = add_node(sy_rows[0]["st"])
        sy = add_node(sy_rows[0]["sy"])
        edges.append(_edge(st, "HAS_SYSTEM", sy))
        edges.append(_edge(sy, "CONSIST_OF", mat))

    return {"title": "SiC thin-film material subgraph (mp-8062)", "nodes": nodes, "edges": edges}


def export_study_subgraph(g: Graph, doi: str) -> dict[str, Any]:
    base = g.run(
        """
        MATCH (st:Study {studyId: $doi})
        RETURN st LIMIT 1
        """,
        doi=doi,
    ).evaluate()
    if not base:
        # fallback: pick a study with performance + material + process
        fb = g.run(
            """
            MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)-[:HAS_PERFORMANCE]->(:Performance)
            MATCH (sy)-[:CONSIST_OF]->(:Material)
            MATCH (st)-[:HAS_PROCESS]->(:Process)
            WITH st LIMIT 1
            RETURN st.studyId AS doi
            """
        ).evaluate()
        if not fb:
            return {"title": doi, "nodes": [], "edges": []}
        doi = fb
        base = g.run(
            """
            MATCH (st:Study {studyId: $doi})
            RETURN st LIMIT 1
            """,
            doi=doi,
        ).evaluate()

    rows = g.run(
        """
        MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System)
        OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
        OPTIONAL MATCH (pr)-[:ACT_ON]->(sy)
        OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
        OPTIONAL MATCH (m)-[:HAS_STRUCTURE]->(stn:Structure)
        OPTIONAL MATCH (m)-[:HAS_PROPERTY]->(prop:Property)
        OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
        OPTIONAL MATCH (prop)-[:TESTED_BY]->(mea1:Measurement)-[:OBTAINED_WITH]->(ch1:Characterization)
        OPTIONAL MATCH (pf)-[:TESTED_BY]->(mea2:Measurement)-[:OBTAINED_WITH]->(ch2:Characterization)
        RETURN st, pr, sy, m, stn, prop, pf, mea1, mea2, ch1, ch2
        LIMIT 40
        """,
        doi=doi,
    ).data()

    nodes: list[dict] = []
    edges: list[dict] = []
    seen: set[str] = set()
    edge_seen: set[str] = set()

    def add_node(n):
        if n is None:
            return None
        p = _node_payload(n)
        key = f"{p['label']}:{p.get('id') or p['name']}"
        if key not in seen:
            seen.add(key)
            nodes.append(p)
        return p

    def add_edge(a, rel, b):
        if a is None or b is None:
            return
        key = f"{a['label']}:{a['name']}|{rel}|{b['label']}:{b['name']}"
        if key in edge_seen:
            return
        edge_seen.add(key)
        edges.append(_edge(a, rel, b))

    st = add_node(base)
    for row in rows:
        pr = add_node(row.get("pr"))
        sy = add_node(row.get("sy"))
        m = add_node(row.get("m"))
        stn = add_node(row.get("stn"))
        prop = add_node(row.get("prop"))
        pf = add_node(row.get("pf"))
        ch1 = add_node(row.get("ch1"))
        ch2 = add_node(row.get("ch2"))
        mea1 = add_node(row.get("mea1"))
        mea2 = add_node(row.get("mea2"))
        add_edge(st, "HAS_PROCESS", pr)
        add_edge(st, "HAS_SYSTEM", sy)
        add_edge(pr, "ACT_ON", sy)
        add_edge(sy, "CONSIST_OF", m)
        add_edge(m, "HAS_STRUCTURE", stn)
        add_edge(m, "HAS_PROPERTY", prop)
        add_edge(sy, "HAS_PERFORMANCE", pf)
        add_edge(prop, "TESTED_BY", mea1)
        add_edge(pf, "TESTED_BY", mea2)
        add_edge(mea1, "OBTAINED_WITH", ch1)
        add_edge(mea2, "OBTAINED_WITH", ch2)

    return {"title": f"Study subgraph: {doi}", "nodes": nodes, "edges": edges}


def export_pd_subgraph(g: Graph) -> dict[str, Any]:
    row = g.run(
        """
        MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)-[:HAS_PERFORMANCE]->(pf:Performance)
        WHERE toLower(pf.useCondition) CONTAINS '1550'
           OR toLower(toString(pf.perfValue)) CONTAINS '1550'
        WITH st, sy LIMIT 1
        RETURN st.studyId AS doi, sy.sysId AS sys_id
        """
    ).data()
    if not row:
        row = g.run(
            """
            MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)-[:HAS_PERFORMANCE]->(pf:Performance)
            WHERE toLower(pf.perfName) CONTAINS 'detectivity'
            WITH st, sy LIMIT 1
            RETURN st.studyId AS doi, sy.sysId AS sys_id
            """
        ).data()
    if not row:
        return {"title": "1550 nm photodetector (not found)", "nodes": [], "edges": []}

    doi = row[0]["doi"]
    sys_id = row[0]["sys_id"]
    rows = g.run(
        """
        MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System {sysId: $sys_id})
        OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
        OPTIONAL MATCH (pr)-[:ACT_ON]->(sy)
        OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
        OPTIONAL MATCH (m)-[:HAS_STRUCTURE]->(stn:Structure)
        OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
        OPTIONAL MATCH (pf)-[:TESTED_BY]->(mea:Measurement)-[:OBTAINED_WITH]->(ch:Characterization)
        RETURN st, sy, pr, m, stn, pf, mea, ch
        LIMIT 30
        """,
        doi=doi,
        sys_id=sys_id,
    ).data()

    nodes: list[dict] = []
    edges: list[dict] = []
    seen: set[str] = set()
    edge_seen: set[str] = set()

    def add_node(n):
        if n is None:
            return None
        p = _node_payload(n)
        key = f"{p['label']}:{p.get('id') or p['name']}"
        if key not in seen:
            seen.add(key)
            nodes.append(p)
        return p

    def add_edge(a, rel, b):
        if a is None or b is None:
            return
        key = f"{a['label']}:{a['name']}|{rel}|{b['label']}:{b['name']}"
        if key in edge_seen:
            return
        edge_seen.add(key)
        edges.append(_edge(a, rel, b))

    for r in rows:
        st = add_node(r["st"])
        sy = add_node(r["sy"])
        pr = add_node(r.get("pr"))
        m = add_node(r.get("m"))
        stn = add_node(r.get("stn"))
        pf = add_node(r.get("pf"))
        mea = add_node(r.get("mea"))
        ch = add_node(r.get("ch"))
        add_edge(st, "HAS_PROCESS", pr)
        add_edge(st, "HAS_SYSTEM", sy)
        add_edge(pr, "ACT_ON", sy)
        add_edge(sy, "CONSIST_OF", m)
        add_edge(m, "HAS_STRUCTURE", stn)
        add_edge(sy, "HAS_PERFORMANCE", pf)
        add_edge(pf, "TESTED_BY", mea)
        add_edge(mea, "OBTAINED_WITH", ch)

    return {"title": f"1550 nm photodetector subgraph ({doi})", "nodes": nodes, "edges": edges}


def to_mermaid(example: dict[str, Any]) -> str:
    lines = ["```mermaid", "graph LR"]
    node_map: dict[str, str] = {}
    for i, n in enumerate(example.get("nodes", [])):
        nid = f"N{i}"
        node_map[f"{n['label']}:{n.get('id') or n['name']}"] = nid
        props = n.get("properties", {})
        kv = []
        for k in ("propValue", "perfValue", "charValue", "unit", "useCondition", "descText", "mpId", "matForm", "objective"):
            if props.get(k) is not None:
                val = str(props[k])
                if len(val) > 40:
                    val = val[:37] + "..."
                kv.append(f"{k}={val}")
        extra = "<br/>".join(kv[:4])
        label = n["label"]
        name = str(n.get("name", "")).replace('"', "'")
        if extra:
            lines.append(f'    {nid}["{label}<br/>{name}<br/>{extra}"]')
        else:
            lines.append(f'    {nid}["{label}<br/>{name}"]')

    for e in example.get("edges", []):
        sk = f"{e['source']['label']}:{e['source'].get('id') or e['source']['name']}"
        tk = f"{e['target']['label']}:{e['target'].get('id') or e['target']['name']}"
        if sk in node_map and tk in node_map:
            lines.append(f"    {node_map[sk]} -->|{e['relation']}| {node_map[tk]}")
    lines.append("```")
    return "\n".join(lines)


def main() -> None:
    g = _get_graph()
    out_dir = Path(__file__).resolve().parent / "subgraph_examples"
    out_dir.mkdir(exist_ok=True)

    examples = [
        export_sic_subgraph(g),
        export_study_subgraph(g, "10.1002/adem.201700101"),
        export_pd_subgraph(g),
        export_study_subgraph(g, "10.1002/adem.201600835"),
    ]

    json_path = out_dir / "kg_subgraph_examples.json"
    json_path.write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = ["# OptoMatKG subgraph examples for figure drawing\n"]
    for ex in examples:
        md_lines.append(f"## {ex['title']}\n")
        md_lines.append(to_mermaid(ex))
        md_lines.append("\n### Node table\n")
        md_lines.append("| Label | Name | Key properties |")
        md_lines.append("| --- | --- | --- |")
        for n in ex.get("nodes", []):
            props = n.get("properties", {})
            brief = "; ".join(
                f"{k}={v}" for k, v in list(props.items())[:6]
            ).replace("|", "/")
            md_lines.append(f"| {n['label']} | {n.get('name','')} | {brief} |")
        md_lines.append("\n### Edges\n")
        for e in ex.get("edges", []):
            md_lines.append(
                f"- **{e['source']['label']}** ({e['source'].get('name','')}) "
                f"--[{e['relation']}]--> **{e['target']['label']}** ({e['target'].get('name','')})"
            )
        md_lines.append("\n")

    md_path = out_dir / "kg_subgraph_examples.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
