#!/usr/bin/env python
"""Find clean OptoMatKG subgraphs where System != Material and roles are clear."""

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

OUT = Path(__file__).resolve().parent / "clean_examples.json"

# Prefer device-like systems, not thin-film sample buckets
DEVICE_SYS = [
    "Photodetector",
    "Diode",
    "Laser",
    "LED",
    "FET",
    "HEMT",
    "Sensor",
    "Gas Sensor",
    "Biosensor",
    "Optical Waveguide",
    "Thin-Film Transistor (TFT)",
]


def looks_like_formula(name: str) -> bool:
    if not name:
        return False
    n = name.strip()
    # chemical-ish tokens
    if re.search(r"[A-Z][a-z]?\d", n):
        return True
    if re.search(r"\d+\.\d+", n) and re.search(r"[A-Z][a-z]?", n):
        return True
    return False


def clean_score(row: dict) -> int:
    score = 0
    sys_name = row.get("sysName") or ""
    orig = row.get("originalName") or ""
    raw_mats = [m for m in (row.get("materials") or []) if m]
    mats = [
        (m.get("matName") if isinstance(m, dict) else m)
        for m in raw_mats
    ]
    mats = [m for m in mats if m]
    perfs = [p for p in (row.get("perfs") or []) if p and p.get("name")]
    props = [p for p in (row.get("props") or []) if p and p.get("name")]
    chars = [c for c in (row.get("chars") or []) if c and c.get("name")]
    procs = [p for p in (row.get("procs") or []) if p]

    if sys_name in DEVICE_SYS:
        score += 5
    if orig and not looks_like_formula(orig):
        score += 3
    # originalName should not equal material name
    if mats and orig:
        if any(orig.strip().lower() == m.strip().lower() for m in mats):
            score -= 10
        elif any(m.lower() in orig.lower() and looks_like_formula(orig) for m in mats):
            score -= 5
        else:
            score += 2
    if 1 <= len(mats) <= 4:
        score += 2
    if len(perfs) >= 1:
        score += 2
    # performance should have numeric/value content
    if any(p.get("value") for p in perfs):
        score += 2
    if any(p.get("unit") for p in perfs):
        score += 1
    if len(props) >= 1:
        score += 1
    if len(procs) >= 1:
        score += 1
    # penalize crystalline-phase-only characterization that duplicates formula naming
    for c in chars:
        nm = (c.get("name") or "").lower()
        val = str(c.get("value") or c.get("desc") or "").lower()
        if "phase" in nm or "crystalline" in nm:
            if looks_like_formula(orig) or "1t" in val or "2h" in val:
                score -= 2
    return score


# Candidate systems: device category + has material + performance with value
candidates = g.run(
    """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)-[:HAS_PERFORMANCE]->(pf:Performance)
    WHERE sy.sysName IN $device_sys
      AND sy.originalName IS NOT NULL AND trim(sy.originalName) <> ''
      AND pf.perfValue IS NOT NULL AND trim(toString(pf.perfValue)) <> ''
      AND EXISTS { MATCH (sy)-[:CONSIST_OF]->(:Material) }
      AND EXISTS { MATCH (st)-[:HAS_PROCESS]->(:Process) }
    WITH st, sy, count(DISTINCT pf) AS n_perf
    WHERE n_perf >= 1
    RETURN st.studyId AS doi, sy.sysId AS sys_id
    LIMIT 80
    """,
    device_sys=DEVICE_SYS,
).data()

print(f"candidate pairs: {len(candidates)}")

detailed = []
for c in candidates:
    row = g.run(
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
          st.objective AS objective,
          sy.sysId AS sysId,
          sy.sysName AS sysName,
          sy.originalName AS originalName,
          sy.deviceFunc AS deviceFunc,
          sy.formGeo AS formGeo,
          sy.phase AS phase,
          collect(DISTINCT pr.procName)[0..5] AS procs,
          collect(DISTINCT {
            matName: m.matName, mpId: m.mpId, matForm: m.matForm, matId: m.matId
          })[0..6] AS materials,
          collect(DISTINCT {
            name: prop.propName, value: prop.propValue, unit: prop.unit, desc: prop.descText, mea: mea1.meaName
          })[0..6] AS props,
          collect(DISTINCT {
            name: pf.perfName, value: pf.perfValue, unit: pf.unit, cond: pf.useCondition, mea: mea2.meaName
          })[0..8] AS perfs,
          collect(DISTINCT {
            name: ch.charName, value: ch.charValue, desc: ch.descText
          })[0..5] AS chars
        """,
        doi=c["doi"],
        sys_id=c["sys_id"],
    ).data()
    if not row:
        continue
    r = row[0]
    # drop null material dicts
    r["materials"] = [m for m in r["materials"] if m and m.get("matName")]
    r["props"] = [p for p in r["props"] if p and p.get("name")]
    r["perfs"] = [p for p in r["perfs"] if p and p.get("name")]
    r["chars"] = [ch for ch in r["chars"] if ch and ch.get("name")]
    r["procs"] = [p for p in r["procs"] if p]
    r["score"] = clean_score(r)
    detailed.append(r)

detailed.sort(key=lambda x: x["score"], reverse=True)

# Dedup by doi keep best
seen_doi = set()
top = []
for r in detailed:
    if r["doi"] in seen_doi:
        continue
    if r["score"] < 10:
        continue
    # extra hard filters for "completely correct" feel
    mats = [m["matName"] for m in r["materials"]]
    orig = r["originalName"] or ""
    if any(orig.strip().lower() == m.strip().lower() for m in mats):
        continue
    if looks_like_formula(orig) and any(m.lower() in orig.lower() for m in mats):
        continue
    seen_doi.add(r["doi"])
    top.append(r)
    if len(top) >= 8:
        break

OUT.write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {len(top)} clean examples -> {OUT}")
for i, r in enumerate(top, 1):
    print("\n===", i, "score=", r["score"], "===")
    print("DOI:", r["doi"])
    print("System:", r["sysName"], "|", r["originalName"])
    print("Materials:", [m["matName"] for m in r["materials"]])
    print("Processes:", r["procs"][:3])
    print("Performances:", [(p["name"], p["value"], p.get("unit")) for p in r["perfs"][:4]])
    print("Props:", [(p["name"], p["value"], p.get("unit")) for p in r["props"][:3]])
    print("Chars:", [(c["name"], c.get("value") or c.get("desc")) for c in r["chars"][:3]])
