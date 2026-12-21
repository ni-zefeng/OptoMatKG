import json
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from py2neo import Graph

from kg.neo4j_schema_v3 import CYPHER_SYSTEM_DETAILS, METRIC_EXISTS_CLAUSE


def _get_graph() -> Graph:
    load_dotenv()
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "")
    if not password:
        raise RuntimeError("NEO4J_PASSWORD is not set")
    return Graph(uri, auth=(user, password))


def _to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return str(value)


def _normalize_evidence_row(row: dict) -> dict:
    """兼容下游仍读取 characterizations 字段的代码。"""
    techs = row.get("characterization_techniques") or []
    if techs and not row.get("characterizations"):
        row["characterizations"] = [{"name": t} for t in techs if t]
    return row


def _normalize_evidence_rows(rows: List[dict]) -> List[dict]:
    return [_normalize_evidence_row(dict(r)) for r in rows]


@tool
def cypher_read(query: str, params_json: str = "{}") -> str:
    """
    只读执行一条 Cypher，并返回 JSON 字符串。图结构为 schema v3（Study/System/Material/Structure 等）。

    - query: Cypher 查询（勿含 CREATE/MERGE/DELETE/SET）
    - params_json: 参数 JSON，如 {"studyId":"10.1002/adbi.201700136","limit":5}
    """
    q_upper = (query or "").upper()
    forbidden = [" CREATE ", " MERGE ", " DELETE ", " DETACH ", " SET ", " DROP ", " REMOVE ", " CALL DBMS", " CALL APOC"]
    if any(tok in f" {q_upper} " for tok in forbidden):
        raise ValueError("Only read-only Cypher queries are allowed.")

    try:
        params = json.loads(params_json or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"params_json must be valid JSON: {e}") from e

    g = _get_graph()
    rows = list(g.run(query, parameters=params))
    data = [_to_jsonable(dict(r)) for r in rows]
    return json.dumps(data, ensure_ascii=False)


@tool
def kg_search_inverse_design(
    metric_keywords: str,
    material_keywords: str = "",
    topk: int = 10,
) -> str:
    """
    逆向设计候选检索（schema v3）：Study → System → Material / Process / Performance / Structure。

    返回 JSON 数组，每项含：doi(studyId)、sys_id、device_name(originalName)、system_name、
    materials、processes、act_on_processes、performances、structures、
    characterization_techniques、material_properties。
    """
    metric_terms = [t.strip() for t in (metric_keywords or "").split(",") if t.strip()]
    material_terms = [t.strip() for t in (material_keywords or "").split(",") if t.strip()]
    if not metric_terms:
        raise ValueError("metric_keywords is required")

    limit = max(1, min(int(topk), 50))
    params = {
        "metric_terms": [t.lower() for t in metric_terms],
        "material_terms": [t.lower() for t in material_terms],
        "limit": limit,
        # 先筛候选再聚合，避免全库 collect 导致 5.5GB 事务内存 OOM
        "candidate_limit": min(max(limit * 5, 20), 80),
    }

    # 阶段 1：仅用 EXISTS / 属性匹配，不 collect 全图
    cypher_candidates = """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)
    WHERE any(t IN $metric_terms WHERE
        (st.objective IS NOT NULL AND toLower(toString(st.objective)) CONTAINS t)
        OR (sy.sysName IS NOT NULL AND toLower(toString(sy.sysName)) CONTAINS t)
        OR (sy.originalName IS NOT NULL AND toLower(toString(sy.originalName)) CONTAINS t)
    """ + METRIC_EXISTS_CLAUSE + """
    )
    AND (
        size($material_terms) = 0
        OR any(mt IN $material_terms WHERE
            (sy.originalName IS NOT NULL AND toLower(toString(sy.originalName)) CONTAINS mt)
            OR EXISTS {
                MATCH (sy)-[:CONSIST_OF]->(m:Material)
                WHERE m.matName IS NOT NULL AND toLower(toString(m.matName)) CONTAINS mt
            }
            OR EXISTS {
                MATCH (sy)-[:CONSIST_OF]->(:Material)-[:HAS_PROPERTY]->(prop:Property)
                WHERE prop.propName IS NOT NULL AND toLower(toString(prop.propName)) CONTAINS mt
            }
        )
    )
    RETURN st.studyId AS doi, sy.sysId AS sys_id
    LIMIT $candidate_limit
    """

    # 阶段 2：仅对少量候选体系做 collect
    cypher_details = CYPHER_SYSTEM_DETAILS

    g = _get_graph()
    candidates = [
        {"doi": r["doi"], "sys_id": r["sys_id"]}
        for r in g.run(cypher_candidates, parameters=params)
        if r.get("doi") and r.get("sys_id")
    ]
    if not candidates:
        return json.dumps([], ensure_ascii=False)

    params["candidates"] = candidates[: params["candidate_limit"]]
    rows = list(g.run(cypher_details, parameters=params))
    data = _normalize_evidence_rows([_to_jsonable(dict(r)) for r in rows])
    return json.dumps(data, ensure_ascii=False)


def kg_fetch_systems_by_candidates(
    candidates: List[Dict[str, str]],
    limit: int = 20,
) -> str:
    """
    按 (doi, sys_id) 列表拉取 System 详情（供 MatReason 语义检索后使用）。
    """
    if not candidates:
        return json.dumps([], ensure_ascii=False)

    cypher = CYPHER_SYSTEM_DETAILS
    g = _get_graph()
    rows = list(
        g.run(
            cypher,
            parameters={
                "candidates": candidates,
                "limit": max(1, min(int(limit), 50)),
            },
        )
    )
    data = _normalize_evidence_rows([_to_jsonable(dict(r)) for r in rows])
    return json.dumps(data, ensure_ascii=False)


def kg_search_by_materials(
    material_terms: List[str],
    metric_keywords: str = "",
    topk: int = 15,
) -> str:
    """
    按候选材料名反查 KG：返回含该材料的 System 及工艺/性能（成分驱动检索）。
    """
    terms = [t.strip().lower() for t in (material_terms or []) if t and t.strip()]
    if not terms:
        return json.dumps([], ensure_ascii=False)

    metric_terms = [t.strip().lower() for t in (metric_keywords or "").split(",") if t.strip()]
    limit = max(1, min(int(topk), 40))
    params: Dict[str, Any] = {
        "material_terms": terms,
        "metric_terms": metric_terms,
        "limit": limit,
        "candidate_limit": min(max(limit * 4, 20), 100),
    }

    cypher_candidates = """
    MATCH (st:Study)-[:HAS_SYSTEM]->(sy:System)
    WHERE any(mt IN $material_terms WHERE
        EXISTS {
            MATCH (sy)-[:CONSIST_OF]->(m:Material)
            WHERE m.matName IS NOT NULL AND toLower(toString(m.matName)) CONTAINS mt
        }
        OR (sy.originalName IS NOT NULL AND toLower(toString(sy.originalName)) CONTAINS mt)
        OR (sy.sysName IS NOT NULL AND toLower(toString(sy.sysName)) CONTAINS mt)
    )
    AND (
        size($metric_terms) = 0
        OR any(t IN $metric_terms WHERE
            (st.objective IS NOT NULL AND toLower(toString(st.objective)) CONTAINS t)
            OR EXISTS {
                MATCH (sy)-[:HAS_PERFORMANCE]->(pf:Performance)
                WHERE toLower(toString(pf.perfName)) CONTAINS t
                   OR toLower(toString(pf.perfValue)) CONTAINS t
            }
        )
    )
    RETURN st.studyId AS doi, sy.sysId AS sys_id
    LIMIT $candidate_limit
    """

    cypher_details = CYPHER_SYSTEM_DETAILS

    g = _get_graph()
    candidates = [
        {"doi": r["doi"], "sys_id": r["sys_id"]}
        for r in g.run(cypher_candidates, parameters=params)
        if r.get("doi") and r.get("sys_id")
    ]
    if not candidates:
        return json.dumps([], ensure_ascii=False)

    params["candidates"] = candidates
    rows = list(g.run(cypher_details, parameters=params))
    data = _normalize_evidence_rows([_to_jsonable(dict(r)) for r in rows])
    for row in data:
        row["retrieval_source"] = "material_kg"
        mats = [str(m).lower() for m in (row.get("materials") or []) if m]
        row["material_match_terms"] = [t for t in terms if any(t in m for m in mats)]
    return json.dumps(data, ensure_ascii=False)
