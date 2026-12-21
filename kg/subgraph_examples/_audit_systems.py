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

dist = g.run(
    """
    MATCH (sy:System)
    RETURN coalesce(sy.sysName, '(null)') AS sysName, count(*) AS cnt
    ORDER BY cnt DESC LIMIT 20
    """
).data()
print("SYSNAME_DIST")
print(json.dumps(dist, ensure_ascii=False, indent=2))

# how often originalName looks like material formula / same as material
same = g.run(
    """
    MATCH (sy:System)-[:CONSIST_OF]->(m:Material)
    WITH sy, collect(DISTINCT m.matName) AS mats
    WHERE size(mats) = 1
      AND sy.originalName IS NOT NULL
      AND (
        toLower(toString(sy.originalName)) CONTAINS toLower(mats[0])
        OR toLower(mats[0]) CONTAINS toLower(split(toString(sy.originalName), ' ')[0])
      )
    RETURN count(*) AS n_overlap
    """
).data()
print("OVERLAP_SYS_MAT", json.dumps(same, ensure_ascii=False))

total = g.run("MATCH (sy:System) RETURN count(sy) AS n").evaluate()
print("TOTAL_SYSTEMS", total)

for doi in ["10.1002adem.201700858", "10.10022016JA022559", "10.1002adfm.202003264"]:
    r = g.run(
        """
        MATCH (st:Study {studyId: $doi})-[:HAS_SYSTEM]->(sy:System)
        OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
        OPTIONAL MATCH (sy)-[:HAS_CHARACTERIZATION]->(ch:Characterization)
        RETURN sy.sysId AS sysId,
               sy.sysName AS sysName,
               sy.originalName AS originalName,
               sy.phase AS phase,
               collect(DISTINCT m.matName) AS materials,
               collect(DISTINCT {name: ch.charName, value: ch.charValue, desc: ch.descText}) AS chars
        """,
        doi=doi,
    ).data()
    print("DOI", doi)
    print(json.dumps(r, ensure_ascii=False, indent=2))
