#!/usr/bin/env python
"""Strict clean OptoMatKG examples for figure drawing."""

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

OUT = Path(__file__).resolve().parent / "clean_examples_strict.json"

DEVICE_SYS = [
    "Photodetector",
    "Diode",
    "Laser",
    "LED",
    "FET",
    "HEMT",
    "Optical Waveguide",
    "Thin-Film Transistor (TFT)",
]

BAD_MAT = {"air", "oxygen", "nitrogen", "vacuum", "laser", "plasma", "beam"}
BAD_CHAR_DESC = {"not explicitly", "not specified", "n/a", "unknown"}
BAD_PROC = {"fabrication methods", "device fabrication", "synthesis"}


def formula_like(s: str) -> bool:
    s = (s or "").strip()
    if not s:
        return False
    return bool(re.search(r"[A-Z][a-z]?\d|\d\.\d+[A-Za-z]", s))


rows = g.run(
    """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)-[:HAS_PERFORMANCE]->(pf:Performance)
    WHERE sy.sysName IN $device_sys
      AND sy.originalName IS NOT NULL AND size(trim(sy.originalName)) > 8
      AND pf.perfValue IS NOT NULL AND size(trim(toString(pf.perfValue))) > 0
      AND pf.unit IS NOT NULL AND size(trim(toString(pf.unit))) > 0
      AND EXISTS { MATCH (sy)-[:CONSIST_OF]->(m:Material) WHERE m.matName IS NOT NULL }
      AND EXISTS {
        MATCH (st)-[:HAS_PROCESS]->(pr:Process)
        WHERE pr.procName IS NOT NULL AND size(trim(pr.procName)) > 3
      }
    WITH st, sy, collect(DISTINCT pf) AS pfs
    WHERE size(pfs) >= 1
    RETURN st.studyId AS doi, sy.sysId AS sys_id
    LIMIT 120
    """,
    device_sys=DEVICE_SYS,
).data()

print("candidates", len(rows))

kept = []
for c in rows:
    r = g.run(
        """
        MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System {sysId: $sys_id})
        OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
        OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
        OPTIONAL MATCH (m)-[:HAS_PROPERTY]->(prop:Property)
        OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
        OPTIONAL MATCH (sy)-[:HAS_CHARACTERIZATION]->(ch:Characterization)
        OPTIONAL MATCH (prop)-[:TEST_BY]->(mea1:Measurement)
        OPTIONAL MATCH (pf)-[:TEST_BY]->(mea2:Measurement)
        RETURN
          st.studyId AS doi,
          sy.sysId AS sysId,
          sy.sysName AS sysName,
          sy.originalName AS originalName,
          sy.deviceFunc AS deviceFunc,
          sy.formGeo AS formGeo,
          collect(DISTINCT {
            name: pr.procName, detail: pr.procDetail, step: pr.stepOrder
          })[0..6] AS procs,
          collect(DISTINCT {
            matName: m.matName, mpId: m.mpId, matForm: m.matForm
          })[0..6] AS materials,
          collect(DISTINCT {
            name: prop.propName, value: prop.propValue, unit: prop.unit,
            desc: prop.descText, mea: mea1.meaName
          })[0..8] AS props,
          collect(DISTINCT {
            name: pf.perfName, value: pf.perfValue, unit: pf.unit,
            cond: pf.useCondition, mea: mea2.meaName
          })[0..8] AS perfs,
          collect(DISTINCT {
            name: ch.charName, value: ch.charValue, desc: ch.descText
          })[0..6] AS chars
        """,
        doi=c["doi"],
        sys_id=c["sys_id"],
    ).data()[0]

    mats = [m for m in r["materials"] if m and m.get("matName")]
    procs = [p for p in r["procs"] if p and p.get("name")]
    props = [p for p in r["props"] if p and p.get("name") and (p.get("value") or p.get("desc"))]
    perfs = [
        p
        for p in r["perfs"]
        if p and p.get("name") and p.get("value") and p.get("unit")
    ]
    chars = [ch for ch in r["chars"] if ch and ch.get("name")]

    if not mats or not perfs or not procs:
        continue

    # reject bad materials
    if any(m["matName"].strip().lower() in BAD_MAT for m in mats):
        continue

    orig = r["originalName"] or ""
    # System must not be just a chemical formula
    if formula_like(orig) and len(orig) < 40 and " " not in orig.strip():
        continue
    # originalName != material name
    if any(orig.strip().lower() == m["matName"].strip().lower() for m in mats):
        continue
    # reject if originalName is essentially "Material (phase...)" pattern only
    if formula_like(orig) and any(
        m["matName"].lower() in orig.lower() for m in mats
    ) and ("phase" in orig.lower() or "1t" in orig.lower() or "2h" in orig.lower()):
        continue

    # at least one concrete process (not vague)
    good_procs = [
        p
        for p in procs
        if p["name"].strip().lower() not in BAD_PROC
        and "not explicitly" not in (p.get("detail") or "").lower()
    ]
    if not good_procs:
        continue

    # chars should not be empty placeholders
    bad_chars = 0
    for ch in chars:
        blob = f"{ch.get('value') or ''} {ch.get('desc') or ''}".lower()
        if any(b in blob for b in BAD_CHAR_DESC) or not blob.strip():
            bad_chars += 1
    if chars and bad_chars == len(chars):
        chars = []  # drop all-bad; still OK if no chars

    # crystalline phase as only char + formula-ish system -> skip
    if chars and all(
        "phase" in (ch.get("name") or "").lower() or "crystalline" in (ch.get("name") or "").lower()
        for ch in chars
    ):
        if formula_like(orig):
            continue

    # Material names should look like materials, System like device
    if r["sysName"] not in DEVICE_SYS:
        continue

    r["materials"] = mats
    r["procs"] = good_procs[:5]
    r["props"] = props[:6]
    r["perfs"] = perfs[:6]
    r["chars"] = chars[:4]
    r["score"] = (
        5
        + min(3, len(good_procs))
        + min(3, len(perfs))
        + min(2, len(props))
        + (1 if chars else 0)
        + (1 if any(m.get("mpId") for m in mats) else 0)
    )
    kept.append(r)

# dedup by doi
kept.sort(key=lambda x: x["score"], reverse=True)
seen = set()
final = []
for r in kept:
    if r["doi"] in seen:
        continue
    seen.add(r["doi"])
    final.append(r)
    if len(final) >= 6:
        break

OUT.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
print("kept", len(final), "->", OUT)

# also write a short markdown for the user
md = ["# Clean OptoMatKG subgraph examples\n"]
for i, r in enumerate(final, 1):
    md.append(f"## Example {i}: {r['sysName']} — {r['originalName']}\n")
    md.append(f"- **DOI**: `{r['doi']}`")
    md.append(f"- **System**: sysName=`{r['sysName']}` · originalName=`{r['originalName']}`")
    if r.get("deviceFunc"):
        md.append(f"- **deviceFunc**: {r['deviceFunc']}")
    md.append("- **Materials**: " + ", ".join(
        f"{m['matName']}" + (f" ({m['mpId']})" if m.get("mpId") else "")
        for m in r["materials"]
    ))
    md.append("- **Processes**: " + "; ".join(p["name"] for p in r["procs"]))
    md.append("- **Performances**:")
    for p in r["perfs"]:
        cond = f" · {p['cond']}" if p.get("cond") else ""
        mea = f" · TEST_BY {p['mea']}" if p.get("mea") else ""
        md.append(f"  - {p['name']}: {p['value']} {p['unit']}{cond}{mea}")
    if r["props"]:
        md.append("- **Properties** (on Material):")
        for p in r["props"]:
            val = p.get("value") or p.get("desc")
            unit = f" {p['unit']}" if p.get("unit") else ""
            md.append(f"  - {p['name']}: {val}{unit}")
    if r["chars"]:
        md.append("- **Characterizations**:")
        for ch in r["chars"]:
            val = ch.get("value") or ch.get("desc")
            md.append(f"  - {ch['name']}: {val}")
    md.append("")
    # ascii tree
    md.append("```")
    md.append(f"Study ({r['doi']})")
    for p in r["procs"][:2]:
        md.append(f"  ├─[HAS_PROCESS]→ Process ({p['name']})")
    md.append(f"  └─[HAS_SYSTEM]→ System ({r['sysName']}: {r['originalName']})")
    for j, m in enumerate(r["materials"][:3]):
        branch = "├" if j < len(r["materials"][:3]) - 1 or r["perfs"] or r["chars"] else "└"
        md.append(f"       {branch}─[CONSIST_OF]→ Material ({m['matName']}" + (f", {m['mpId']}" if m.get("mpId") else "") + ")")
        mat_props = [p for p in r["props"] if True][:2]
        # attach first props under first material only for brevity
        if j == 0:
            for k, p in enumerate(r["props"][:2]):
                val = p.get("value") or p.get("desc") or ""
                unit = f" {p['unit']}" if p.get("unit") else ""
                md.append(f"       │    └─[HAS_PROPERTY]→ Property ({p['name']}: {val}{unit})")
    for j, p in enumerate(r["perfs"][:3]):
        last = j == len(r["perfs"][:3]) - 1 and not r["chars"]
        branch = "└" if last else "├"
        md.append(f"       {branch}─[HAS_PERFORMANCE]→ Performance ({p['name']}: {p['value']} {p['unit']})")
        if p.get("mea"):
            md.append(f"       │    └─[TEST_BY]→ Measurement ({p['mea']})")
    for j, ch in enumerate(r["chars"][:2]):
        branch = "└" if j == len(r["chars"][:2]) - 1 else "├"
        val = ch.get("value") or ch.get("desc") or ""
        md.append(f"       {branch}─[HAS_CHARACTERIZATION]→ Characterization ({ch['name']}: {val})")
    md.append("```\n")

(Path(__file__).resolve().parent / "clean_examples_strict.md").write_text(
    "\n".join(md), encoding="utf-8"
)
print("md written")
