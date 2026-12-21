"""
Schema v3 定稿：共享 Cypher 片段与字段名。

实体：Study, Process, System, Material, Structure, Property, Performance, Measurement, Characterization
"""

from __future__ import annotations

# 指标关键词匹配（候选筛选）
METRIC_EXISTS_CLAUSE = """
        OR EXISTS {
            MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
            WHERE (pf.perfName IS NOT NULL AND toLower(toString(pf.perfName)) CONTAINS t)
               OR (pf.perfValue IS NOT NULL AND toLower(toString(pf.perfValue)) CONTAINS t)
               OR (pf.useCondition IS NOT NULL AND toLower(toString(pf.useCondition)) CONTAINS t)
        }
        OR EXISTS {
            MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_PROPERTY]->(prop:Property)
            WHERE (prop.propName IS NOT NULL AND toLower(toString(prop.propName)) CONTAINS t)
               OR (prop.propValue IS NOT NULL AND toLower(toString(prop.propValue)) CONTAINS t)
               OR (prop.descText IS NOT NULL AND toLower(toString(prop.descText)) CONTAINS t)
        }
        OR EXISTS {
            MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_STRUCTURE]->(st:Structure)
            WHERE (st.structName IS NOT NULL AND toLower(toString(st.structName)) CONTAINS t)
               OR (st.structValue IS NOT NULL AND toLower(toString(st.structValue)) CONTAINS t)
               OR (st.descText IS NOT NULL AND toLower(toString(st.descText)) CONTAINS t)
        }
        OR EXISTS {
            MATCH (sy)-[:HAS_PERFORMANCE]->(:Performance)-[:TESTED_BY]->(:Measurement)-[:OBTAINED_WITH]->(ch:Characterization)
            WHERE ch.charName IS NOT NULL AND toLower(toString(ch.charName)) CONTAINS t
        }
        OR EXISTS {
            MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_PROPERTY]->(:Property)-[:TESTED_BY]->(:Measurement)-[:OBTAINED_WITH]->(ch2:Characterization)
            WHERE ch2.charName IS NOT NULL AND toLower(toString(ch2.charName)) CONTAINS t
        }
"""

# 体系详情聚合（阶段 2）
SYSTEM_DETAIL_RETURN = """
    OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m:Material)
    WITH st, sy, collect(DISTINCT m.matName)[0..10] AS materials
    OPTIONAL MATCH (st)-[:HAS_PROCESS]->(pr:Process)
    WITH st, sy, materials, collect(DISTINCT pr.procName)[0..10] AS processes
    OPTIONAL MATCH (pr2:Process)-[:ACT_ON]->(sy)
    WITH st, sy, materials, processes,
         collect(DISTINCT pr2.procName)[0..10] AS act_on_processes
    OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
    WITH st, sy, materials, processes, act_on_processes,
         collect(DISTINCT {
             name: pf.perfName,
             value: pf.perfValue,
             value_text: pf.useCondition,
             unit: pf.unit,
             value_numeric: pf.perfValueNumeric
         })[0..20] AS performances
    OPTIONAL MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_STRUCTURE]->(stn:Structure)
    WITH st, sy, materials, processes, act_on_processes, performances,
         collect(DISTINCT {
             name: stn.structName,
             value: stn.structValue,
             desc: stn.descText
         })[0..10] AS structures
    OPTIONAL MATCH (sy)-[:HAS_PERFORMANCE]->(:Performance)-[:TESTED_BY]->(:Measurement)-[:OBTAINED_WITH]->(ch:Characterization)
    WITH st, sy, materials, processes, act_on_processes, performances, structures,
         collect(DISTINCT ch.charName)[0..10] AS characterization_techniques
    OPTIONAL MATCH (sy)-[:CONSIST_OF]->(m2:Material)-[:HAS_PROPERTY]->(prop:Property)
    RETURN
        st.studyId AS doi,
        sy.sysId AS sys_id,
        sy.originalName AS device_name,
        sy.sysName AS system_name,
        materials AS materials,
        processes AS processes,
        act_on_processes AS act_on_processes,
        performances AS performances,
        structures AS structures,
        characterization_techniques AS characterization_techniques,
        collect(DISTINCT {
            name: prop.propName,
            value: prop.propValue,
            desc: prop.descText,
            unit: prop.unit,
            material: m2.matName
        })[0..15] AS material_properties
"""

CYPHER_SYSTEM_DETAILS = f"""
UNWIND $candidates AS c
MATCH (st:Study {{studyId: c.doi}})-[:HAS_SYSTEM]->(sy:System {{sysId: c.sys_id}})
{SYSTEM_DETAIL_RETURN}
LIMIT $limit
"""
