#!/usr/bin/env python
"""Faster strict clean examples: query one device type at a time."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from py2neo import Graph

load_dotenv()
g = Graph(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
)

OUT_JSON = Path(__file__).resolve().parent / "clean_examples_strict.json"
OUT_MD = Path(__file__).resolve().parent / "clean_examples_strict.md"

DEVICE_SYS = [
    "Photodetector",
    "Optical Waveguide",
    "LED",
    "Laser",
    "Diode",
    "FET",
    "HEMT",
]

BAD_MAT = {"air", "oxygen", "nitrogen", "vacuum", "laser", "plasma", "beam", "water"}
BAD_BLOB = ("not explicitly", "not specified", "n/a", "unknown", "inferred")


def formula_like(s: str) -> bool:
    s = (s or "").strip()
    return bool(re.search(r"[A-Z][a-z]?\d|\d\.\d+[A-Za-z]", s))


def is_clean(r: dict) -> bool:
    mats = r["materials"]
    procs = r["procs"]
    perfs = r["perfs"]
    orig = r["originalName"] or ""
    if not mats or not procs or not perfs:
        return False
    if any(m["matName"].strip().lower() in BAD_MAT for m in mats):
        return False
    if any(orig.strip().lower() == m["matName"].strip().lower() for m in mats):
        return False
    if formula_like(orig) and any(m["matName"].lower() in orig.lower() for m in mats):
        if "phase" in orig.lower() or len(orig) < 25:
            return False
    # process not all vague
    if all(
        p["name"].lower() in {"fabrication methods", "device fabrication", "synthesis"}
        or any(b in (p.get("detail") or "").lower() for b in BAD_BLOB)
        for p in procs
    ):
        return False
    # reject placeholder chars-only noise if present as only content
    chars = r.get("chars") or []
    if chars and all(
        any(b in f"{ch.get('value') or ''} {ch.get('desc') or ''}".lower() for b in BAD_BLOB)
        or not f"{ch.get('value') or ''}{ch.get('desc') or ''}".strip()
        for ch in chars
    ):
        r["chars"] = []
    # crystalline phase alone with material-like system
    if r["chars"] and all(
        "phase" in (ch.get("name") or "").lower() or "crystalline" in (ch.get("name") or "").lower()
        for ch in r["chars"]
    ) and formula_like(orig):
        return False
    return True


candidates = []
for sys_name in DEVICE_SYS:
    rows = g.run(
        """
        MATCH (sy:System {sysName: $sys_name})-[:HAS_PERFORMANCE]->(pf:Performance)
        WHERE pf.perfValue IS NOT NULL AND pf.unit IS NOT NULL
          AND sy.originalName IS NOT NULL AND size(trim(sy.originalName)) > 10
        WITH sy, count(pf) AS n LIMIT 25
        MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
        WHERE EXISTS { MATCH (sy)-[:CONSIST_OF]->(:Material) }
          AND EXISTS { MATCH (st)-[:HAS_PROCESS]->(:Process) }
        RETURN st.studyId AS doi, sy.sysId AS sys_id, $sys_name AS sys_name
        LIMIT 15
        """,
        sys_name=sys_name,
    ).data()
    print(sys_name, len(rows))
    candidates.extend(rows)

print("total candidates", len(candidates))

kept = []
seen_doi = set()
for c in candidates:
    if c["doi"] in seen_doi:
        continue
    r = g.run(
        """
        MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System {sysId: $sys_id})
        OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
        OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
        OPTIONAL MATCH (m)-[:HAS_PROPERTY]->(prop:Property)
        OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
        OPTIONAL MATCH (sy)-[:HAS_CHARACTERIZATION]->(ch:Characterization)
        OPTIONAL MATCH (pf)-[:TEST_BY]->(mea:Measurement)
        RETURN
          st.studyId AS doi,
          sy.sysId AS sysId,
          sy.sysName AS sysName,
          sy.originalName AS originalName,
          sy.deviceFunc AS deviceFunc,
          sy.formGeo AS formGeo,
          collect(DISTINCT {name: pr.procName, detail: pr.procDetail, step: pr.stepOrder})[0..6] AS procs,
          collect(DISTINCT {matName: m.matName, mpId: m.mpId, matForm: m.matForm})[0..5] AS materials,
          collect(DISTINCT {name: prop.propName, value: prop.propValue, unit: prop.unit, desc: prop.descText})[0..6] AS props,
          collect(DISTINCT {name: pf.perfName, value: pf.perfValue, unit: pf.unit, cond: pf.useCondition, mea: mea.meaName})[0..6] AS perfs,
          collect(DISTINCT {name: ch.charName, value: ch.charValue, desc: ch.descText})[0..5] AS chars
        """,
        doi=c["doi"],
        sys_id=c["sys_id"],
    ).data()[0]

    r["materials"] = [m for m in r["materials"] if m and m.get("matName")]
    r["procs"] = [
        p
        for p in r["procs"]
        if p and p.get("name") and p["name"].lower() not in {"fabrication methods"}
    ]
    r["props"] = [
        p for p in r["props"] if p and p.get("name") and (p.get("value") or p.get("desc"))
    ]
    r["perfs"] = [
        p for p in r["perfs"] if p and p.get("name") and p.get("value") and p.get("unit")
    ]
    r["chars"] = [
        ch
        for ch in r["chars"]
        if ch
        and ch.get("name")
        and not any(
            b in f"{ch.get('value') or ''} {ch.get('desc') or ''}".lower() for b in BAD_BLOB
        )
        and f"{ch.get('value') or ''}{ch.get('desc') or ''}".strip()
    ]

    if not is_clean(r):
        continue

    # prefer photodetector/LED/laser with numeric performance
    score = 0
    if r["sysName"] in {"Photodetector", "LED", "Laser", "Optical Waveguide"}:
        score += 3
    score += min(3, len(r["perfs"])) + min(2, len(r["procs"])) + min(2, len(r["materials"]))
    if any(m.get("mpId") for m in r["materials"]):
        score += 1
    if r["chars"]:
        score += 1
    r["score"] = score
    seen_doi.add(r["doi"])
    kept.append(r)

kept.sort(key=lambda x: x["score"], reverse=True)
final = kept[:6]
OUT_JSON.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")

lines = ["# Clean OptoMatKG subgraph examples\n", "筛选标准：\n"]
lines += [
    "- `sysName` 为器件类（Photodetector / LED / Laser / Waveguide 等），不是 Materials and Thin Films",
    "- `originalName` 是器件/样品描述，不等于 Material 化学式，也不把相结构塞进 System 名",
    "- 至少有 Process、Material、带 unit 的 Performance",
    "- 排除 Air 等无效材料、空壳 Characterization、纯相结构重复\n",
]
for i, r in enumerate(final, 1):
    lines.append(f"## Example {i}: {r['sysName']} — {r['originalName']}\n")
    lines.append(f"- **DOI**: `{r['doi']}`")
    lines.append(f"- **System**: `{r['sysName']}` / `{r['originalName']}`")
    lines.append(
        "- **Materials**: "
        + ", ".join(
            f"{m['matName']}" + (f" ({m['mpId']})" if m.get("mpId") else "")
            for m in r["materials"]
        )
    )
    lines.append("- **Processes**: " + "; ".join(p["name"] for p in r["procs"][:4]))
    lines.append("- **Performances**:")
    for p in r["perfs"][:4]:
        cond = f" ({p['cond']})" if p.get("cond") else ""
        mea = f" ← {p['mea']}" if p.get("mea") else ""
        lines.append(f"  - {p['name']}: {p['value']} {p['unit']}{cond}{mea}")
    if r["props"]:
        lines.append("- **Properties**:")
        for p in r["props"][:4]:
            val = p.get("value") or p.get("desc")
            unit = f" {p['unit']}" if p.get("unit") else ""
            lines.append(f"  - {p['name']}: {val}{unit}")
    if r["chars"]:
        lines.append("- **Characterizations**:")
        for ch in r["chars"][:3]:
            val = ch.get("value") or ch.get("desc")
            lines.append(f"  - {ch['name']}: {val}")
    lines.append("\n```")
    lines.append(f"Study ({r['doi']})")
    for p in r["procs"][:2]:
        lines.append(f"  ├─[HAS_PROCESS]→ Process ({p['name']})")
    lines.append(f"  └─[HAS_SYSTEM]→ System ({r['sysName']}: {r['originalName']})")
    for j, m in enumerate(r["materials"][:3]):
        more = j < len(r["materials"][:3]) - 1 or r["perfs"] or r["chars"]
        b = "├" if more else "└"
        mid = f", {m['mpId']}" if m.get("mpId") else ""
        lines.append(f"       {b}─[CONSIST_OF]→ Material ({m['matName']}{mid})")
        if j == 0:
            for p in r["props"][:2]:
                val = p.get("value") or p.get("desc") or ""
                unit = f" {p['unit']}" if p.get("unit") else ""
                lines.append(f"       │    └─[HAS_PROPERTY]→ Property ({p['name']}: {val}{unit})")
    for j, p in enumerate(r["perfs"][:3]):
        last = j == len(r["perfs"][:3]) - 1 and not r["chars"]
        b = "└" if last else "├"
        lines.append(
            f"       {b}─[HAS_PERFORMANCE]→ Performance ({p['name']}: {p['value']} {p['unit']})"
        )
        if p.get("mea"):
            lines.append(f"       │    └─[TEST_BY]→ Measurement ({p['mea']})")
    for j, ch in enumerate(r["chars"][:2]):
        b = "└" if j == len(r["chars"][:2]) - 1 else "├"
        val = ch.get("value") or ch.get("desc") or ""
        lines.append(f"       {b}─[HAS_CHARACTERIZATION]→ Characterization ({ch['name']}: {val})")
    lines.append("```\n")

OUT_MD.write_text("\n".join(lines), encoding="utf-8")
print("final", len(final))
for r in final:
    print(r["score"], r["sysName"], r["originalName"][:60], r["doi"])
