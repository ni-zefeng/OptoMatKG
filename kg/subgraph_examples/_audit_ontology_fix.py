#!/usr/bin/env python
import json
import os
from dotenv import load_dotenv
from py2neo import Graph

load_dotenv()
g = Graph(
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "")),
)

print("HAS_STRUCTURE from:", json.dumps(
    g.run("MATCH (a)-[:HAS_STRUCTURE]->(s:Structure) RETURN labels(a)[0] AS lab, count(*) AS n ORDER BY n DESC").data(),
    ensure_ascii=False, indent=2))

print("TEST_BY from Property to:", json.dumps(
    g.run("MATCH (:Property)-[:TEST_BY]->(t) RETURN labels(t)[0] AS lab, count(*) AS n").data(),
    ensure_ascii=False))

print("TEST_BY from Perf to:", json.dumps(
    g.run("MATCH (:Performance)-[:TEST_BY]->(t) RETURN labels(t)[0] AS lab, count(*) AS n").data(),
    ensure_ascii=False))

print("TEST_BY from Char to:", json.dumps(
    g.run("MATCH (:Characterization)-[:TEST_BY]->(t) RETURN labels(t)[0] AS lab, count(*) AS n").data(),
    ensure_ascii=False))

doi = "10.1002adfm.201504464"
rows = g.run(
    """
    MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy)-[:CONSIST_OF]->(m:Material)
    OPTIONAL MATCH (m)-[:HAS_STRUCTURE]->(s:Structure)
    OPTIONAL MATCH (m)-[:HAS_PROPERTY]->(p:Property)
    OPTIONAL MATCH (p)-[:TEST_BY]->(mea:Measurement)
    OPTIONAL MATCH (d:Device)-[:HAS_STRUCTURE]->(s2:Structure)
    WHERE EXISTS { MATCH (st)-[:HAS_SYSTEM]->(sy2)-[:CONSIST_OF]->(:Material) }
    RETURN m.matName AS mat,
           collect(DISTINCT coalesce(s.structName, s.descText))[0..5] AS structs,
           collect(DISTINCT {n:p.propName, v:p.propValue, u:p.unit, mea:mea.meaName})[0..6] AS props
    """,
    doi=doi,
).data()
print("EXA mats", json.dumps(rows, ensure_ascii=False, indent=2))

# device structures for this study
dev = g.run(
    """
    MATCH (st:Study {studyId: $doi})
    OPTIONAL MATCH (st)-[:HAS_SYSTEM]->(sy)
    OPTIONAL MATCH (d:Device)-[:HAS_STRUCTURE]->(s:Structure)
    WHERE d IS NOT NULL AND (
      toLower(coalesce(d.originalName,'')) CONTAINS 'tio' OR
      toLower(coalesce(s.structName,'')) CONTAINS 'nanorod' OR
      EXISTS { MATCH (sy)-[:CONSIST_OF]->(:Material) }
    )
    RETURN labels(d) AS dlab, d.originalName AS dname, collect(DISTINCT s.structName)[0..5] AS structs
    LIMIT 10
    """,
    doi=doi,
).data()
print("DEV", json.dumps(dev, ensure_ascii=False, indent=2))

# find clean Material-HAS_STRUCTURE examples in photodetectors
clean = g.run(
    """
    MATCH (sy:System {sysName:'Photodetector'})-[:CONSIST_OF]->(m:Material)-[:HAS_STRUCTURE]->(s:Structure)
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy)
    MATCH (m)-[:HAS_PROPERTY]->(p:Property)-[:TEST_BY]->(mea:Measurement)
    MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)-[:TEST_BY]->(mea2:Measurement)
    WHERE sy.originalName IS NOT NULL
      AND pf.perfValue IS NOT NULL AND pf.unit IS NOT NULL
      AND p.propValue IS NOT NULL
      AND NOT toLower(m.matName) IN ['air','oxygen','water']
    RETURN st.studyId AS doi, sy.originalName AS sys,
           m.matName AS mat, s.structName AS structure,
           p.propName AS prop, p.propValue AS pval, p.unit AS punits, mea.meaName AS pmea,
           pf.perfName AS perf, pf.perfValue AS fval, pf.unit AS funit, mea2.meaName AS fmea
    LIMIT 15
    """
).data()
print("CLEAN_CAND", json.dumps(clean, ensure_ascii=False, indent=2))
